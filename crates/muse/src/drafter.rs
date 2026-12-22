//! Meta's DFlash-2 drafter for Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant),
//! ported from the Python engine's tinyengine/muse/dflash.py (README A8), which was written from
//! SGLang's implementation. It fills a whole block of guesses in one forward:
//!
//! * Context. Muse's outputs of layers 1, 13, 25, 37, 49 for each token, side by side, go through
//!   `fc` and an RMS norm; each drafter layer turns that into context K/V at the token's position
//!   (k_proj, k_norm, RoPE; v_proj), kept in a ring of window + CHUNK slots (DraftCache). Muse
//!   hands the states over while its forward runs (model::Tap), in the same command buffer.
//! * Block. [anchor, MASK x (B-1)] at positions P .. P+B-1, embedded with Muse's table (without
//!   Muse's embedding norm), through 5 layers. Attention is bidirectional inside the block and sees
//!   the context through a sliding window. Each sub-layer is wrapped in a 2-tap dynamic
//!   convolution over the block's rows, with per-row coefficients projected from the row.
//! * Drafts. Rows 1..=k, final-normed, through Muse's lm_head (raw logits) keep their top 16
//!   tokens each; a learned bigram term rescores them and a greedy walk picks one per slot (CPU).

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context as _, Result};
use mtl::{Arg, Batch, Buffer, Gpu, Pipeline};
use serde_json::Value;

use crate::checkpoint::Checkpoint;
use crate::model::{kernel_defines, profile_cut, Cache, Muse, Tap, Q4, SRC};

/// The drafter's own kernels (drafter.metal); tests and examples build them with its defines.
pub const DSRC: &str = include_str!("drafter.metal");
const DMV_ROWS: usize = 4; // DR
const DMV_TOKENS: usize = 8; // DTB
/// SIMD groups per threadgroup of dattn_split (Drafter::attn_split), each taking a slice of a row's
/// keys; fewer if the pipeline allows fewer threads. 1 ..= 32 all work.
pub const ATTN_SPLITS: usize = 16;

#[derive(Clone, Debug)]
pub struct DrafterConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    /// the block the drafter was trained on: anchor + block - 1 masks
    pub block_size: usize,
    pub mask_token_id: u32,
    /// Muse layers whose outputs it reads
    pub target_layers: Vec<usize>,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub vocab_size: usize,
    pub quant_group: usize,
}

impl DrafterConfig {
    pub fn from_json(d: &Value) -> Result<Self> {
        let n = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).with_context(|| format!("config has no {k}"));
        let f = d.get("dflash_config").context("not a DFlash config: no dflash_config")?;
        if d.get("is_causal").and_then(Value::as_bool).unwrap_or(false) {
            bail!("expected a bidirectional (is_causal: false) DFlash-2 drafter");
        }
        if let Some(Value::Array(t)) = d.get("layer_types") {
            if t.iter().any(|x| x.as_str() != Some("sliding_attention")) {
                bail!("expected sliding-window layers only");
            }
        }
        if f.get("conv_kernel_size").and_then(Value::as_u64).unwrap_or(2) != 2 {
            bail!("expected a 2-tap convolution");
        }
        let theta = d
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| d.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500_000.0);
        let quant = d.get("quantization_config").context("expected a quantized (packed INT4) drafter")?;
        Ok(Self {
            hidden_size: n(d, "hidden_size")? as usize,
            intermediate_size: n(d, "intermediate_size")? as usize,
            num_layers: n(d, "num_hidden_layers")? as usize,
            num_heads: n(d, "num_attention_heads")? as usize,
            num_kv_heads: n(d, "num_key_value_heads")? as usize,
            head_dim: n(d, "head_dim")? as usize,
            rms_norm_eps: d.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_theta: theta as f32,
            sliding_window: d.get("sliding_window").and_then(Value::as_u64).unwrap_or(2048) as usize,
            block_size: n(f, "block_size")? as usize,
            mask_token_id: n(f, "mask_token_id")? as u32,
            target_layers: f
                .get("target_layer_ids")
                .and_then(Value::as_array)
                .context("no target_layer_ids")?
                .iter()
                .map(|x| x.as_u64().map(|x| x as usize).context("bad target_layer_ids"))
                .collect::<Result<_>>()?,
            conv_group_size: f.get("conv_group_size").and_then(Value::as_u64).unwrap_or(16) as usize,
            selector_rank: f.get("selector_rank").and_then(Value::as_u64).unwrap_or(256) as usize,
            selector_top_k: f.get("selector_top_k").and_then(Value::as_u64).unwrap_or(16) as usize,
            vocab_size: n(d, "vocab_size")? as usize,
            quant_group: n(quant, "group_size")? as usize,
        })
    }
}

/// A dense weight [n, k] kept as the checkpoint stores it: bfloat16 in Meta's, float32 in tests.
struct Dense {
    w: Buffer<u8>,
    n: usize,
    k: usize,
    bf16: bool,
}

impl Dense {
    fn load(gpu: &Gpu, ck: &Checkpoint, name: &str) -> Result<Self> {
        let t = ck.get(name)?;
        let bf16 = match t.dtype.as_str() {
            "BF16" => true,
            "F32" => false,
            d => bail!("{name}: expected BF16 or F32, got {d}"),
        };
        if t.shape.len() != 2 || t.shape[1] % 128 != 0 {
            bail!("{name}: expected [n, k] with k a multiple of 128, got {:?}", t.shape);
        }
        // dmv reads 4 weights at a time: bfloat4 (8 bytes) or float4 (16)
        let w = ck.buffer_aligned(gpu, name, if bf16 { 8 } else { 16 })?;
        Ok(Self { w, n: t.shape[0], k: t.shape[1], bf16 })
    }
}

/// The selector's codebooks, [vocab, rank] each, as stored (both bfloat16 or both float32).
struct Codebooks {
    predecessor: Buffer<u8>,
    successor: Buffer<u8>,
    bf16: bool,
}

impl Codebooks {
    fn load(gpu: &Gpu, ck: &Checkpoint, vocab: usize, rank: usize) -> Result<Self> {
        let get = |name: &str| -> Result<(Buffer<u8>, bool)> {
            let name = format!("candidate_selector.{name}_codebook");
            let t = ck.get(&name)?;
            let bf16 = match t.dtype.as_str() {
                "BF16" => true,
                "F32" => false,
                d => bail!("{name}: expected BF16 or F32, got {d}"),
            };
            if t.shape != [vocab, rank] {
                bail!("{name}: expected [{vocab}, {rank}], got {:?}", t.shape);
            }
            Ok((ck.buffer(gpu, &name)?, bf16))
        };
        let ((predecessor, a), (successor, b)) = (get("predecessor")?, get("successor")?);
        if a != b {
            bail!("the selector's codebooks differ in type");
        }
        Ok(Self { predecessor, successor, bf16: a })
    }
}

/// One drafting forward's activations, sized for the trained block, kept between calls.
struct Scratch {
    ids: Buffer<i32>,
    x: Buffer<f32>,
    h: Buffer<f32>,
    hc: Buffer<f32>,
    delta: Buffer<f32>,
    q: Buffer<f32>,
    kb: Buffer<f32>,
    vb: Buffer<f32>,
    o: Buffer<f32>,
    a: Buffer<f32>,
    m1: Buffer<f32>,
    m2: Buffer<f32>,
    /// Muse's raw logits for the drafted rows, and the selector's projection of their states
    logits: Buffer<f32>,
    hp: Buffer<f32>,
    /// each row's top-K candidates and their logits, then the walk's picks
    cand: Buffer<u32>,
    val: Buffer<f32>,
    drafts: Buffer<u32>,
}

struct Layer {
    q: Q4,
    k: Q4,
    v: Q4,
    o: Q4,
    gate: Q4,
    up: Q4,
    down: Q4,
    q_norm: Buffer<f32>,
    k_norm: Buffer<f32>,
    input_norm: Buffer<f32>,
    post_attn_norm: Buffer<f32>,
    attn_base: Buffer<f32>, // [2 sides, 2 taps, hidden]
    mlp_base: Buffer<f32>,
    attn_proj: Dense, // hidden -> [2 sides, 2 taps, groups]
    mlp_proj: Dense,
}

struct Kernels {
    embed: Pipeline, // Muse's table, without its norm
    norm: Pipeline,  // weighted RMS norm
    qk: Pipeline,    // weighted per-head RMS norm + RoPE
    kv_store: Pipeline,
    swiglu: Pipeline,
    dmv: [Pipeline; 2], // float32, bfloat16 weights
    conv: Pipeline,
    attn: Pipeline,
    attn_split: Pipeline,
    topk: Pipeline,
    walk: [Pipeline; 2], // float32, bfloat16 codebooks
}

pub struct Drafter {
    pub cfg: DrafterConfig,
    /// rows per drafting forward (anchor + masks), 2 ..= cfg.block_size; drafts at most block - 1.
    /// The Python engine found 8 as good as the trained 16 at k = 7, for half the rows (A8).
    pub block: usize,
    /// The block's attention as dattn_split, keys split across SIMD groups and K/V read once for 4
    /// query heads, rather than dattn: the same result up to float32 rounding (needs the heads in
    /// fours; else dattn). Default on (phase C item 6b: the drafter's attention 4.60 -> 1.51 ms per
    /// draft step at 2k, drafted decode at T 0 on arani-bench tasks 44.3 -> 45.0 tok/s, median of 3);
    /// ARANI_ATTN_SPLIT=0 at Drafter::load turns it off.
    pub attn_split: bool,
    gpu: Arc<Gpu>,
    kn: Kernels,
    fc: Q4,
    hidden_norm: Buffer<f32>,
    layers: Vec<Layer>,
    norm: Buffer<f32>,
    hidden_projection: Dense,
    codebooks: Codebooks,
    scratch: std::sync::Mutex<Scratch>,
    /// Muse's layer outputs for one chunk, [chunk, target layers x hidden]
    capture: Buffer<f32>,
    chunk: usize,
    /// GPU seconds of drafting forwards so far (f64 bits)
    gpu_seconds: std::sync::atomic::AtomicU64,
    /// profiling, as Muse::profile: with Some, a drafting forward runs each kind of kernel in a
    /// command buffer of its own and adds the GPU seconds and dispatches per kind here
    /// (examples/draft_profile.rs). The context work runs in Muse's forward, as its "drafter
    /// context".
    pub profile: Option<std::sync::Mutex<Vec<(&'static str, f64, usize)>>>,
}

/// One sequence's drafter context: K/V of positions 0 .. len in a ring of window + chunk slots
/// (position p in slot p % ring), and the tokens they are of.
pub struct DraftCache {
    k: Vec<Buffer<f32>>,
    v: Vec<Buffer<f32>>,
    ring: usize,
    tokens: Vec<u32>,
    /// positions before this have no K/V in the ring (never computed, or overwritten)
    valid_from: usize,
}

impl DraftCache {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|b| b.bytes()).sum()
    }
    /// the oldest position whose K/V the ring holds
    pub fn valid_from(&self) -> usize {
        self.valid_from
    }

    /// Forgets positions n ..
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        self.valid_from = self.valid_from.min(n);
    }

    /// Holds `prefix` from now on: keeps the common prefix's context, and has none for the rest.
    fn rewind(&mut self, prefix: &[u32]) {
        let common = self.tokens.iter().zip(prefix).take_while(|(a, b)| a == b).count();
        self.truncate(common);
        if common < prefix.len() {
            self.tokens.extend_from_slice(&prefix[common..]);
            self.valid_from = prefix.len();
        }
    }

    /// Muse ran `ids` at pos0 ..; `read`: their K/V went into the ring.
    fn ran(&mut self, pos0: usize, ids: &[u32], read: bool) {
        if pos0 != self.len() {
            // not continuing what it holds: keep nothing older
            self.tokens.resize(pos0, u32::MAX);
            self.valid_from = pos0;
        }
        self.tokens.extend_from_slice(ids);
        self.valid_from = if read { self.valid_from.max(self.len().saturating_sub(self.ring)) } else { self.len() };
    }
}

/// The scratch a chunk's context work runs in, kept until the chunk ran.
struct ContextScratch {
    _bufs: Vec<Buffer<f32>>,
}

/// The drafter reading Muse's hidden states into a DraftCache (a model::Tap). `from`: it skips
/// chunks that end at or before this position (a long prompt needs only its last window).
pub struct Context<'a> {
    drafter: &'a Drafter,
    cache: &'a mut DraftCache,
    from: usize,
    scratch: Option<ContextScratch>,
}

impl Tap<Muse> for Context<'_> {
    fn layers(&self) -> &[usize] {
        &self.drafter.cfg.target_layers
    }
    fn buffer(&self) -> &Buffer<f32> {
        &self.drafter.capture
    }
    fn wants(&self, pos0: usize, t: usize) -> bool {
        pos0 + t > self.from && t <= self.drafter.chunk
    }

    fn encode(&mut self, muse: &Muse, b: &mut Batch, pos0: usize, t: usize) {
        let d = self.drafter;
        let c = &d.cfg;
        let (hid, row) = (c.hidden_size, c.num_kv_heads * c.head_dim);
        let z = |n: usize| d.gpu.zeros::<f32>(n);
        let (ctx, h, k, v) = (z(t * hid), z(t * hid), z(t * row), z(t * row));
        muse.qmv(b, &d.fc, d.capture.arg(), ctx.arg(), t);
        d.norm(b, ctx.arg(), &d.hidden_norm, h.arg(), t);
        for (i, l) in d.layers.iter().enumerate() {
            muse.qmv_many(b, &[(&l.k, k.arg()), (&l.v, v.arg())], h.arg(), t);
            d.qk_norm_rope(b, &k, c.num_kv_heads, &l.k_norm, pos0, t);
            b.threads(
                &d.kn.kv_store,
                &[k.arg(), v.arg(), self.cache.k[i].arg(), self.cache.v[i].arg(), Arg::u32((t * row) as u32),
                  Arg::u32(row as u32), Arg::i32(pos0 as i32), Arg::u32(self.cache.ring as u32)],
                [t * row, 1, 1],
                [256, 1, 1],
            );
        }
        self.scratch = Some(ContextScratch { _bufs: vec![ctx, h, k, v] });
    }

    fn ran(&mut self, pos0: usize, ids: &[u32], read: bool) {
        self.cache.ran(pos0, ids, read);
        self.scratch = None;
    }

    fn rewind(&mut self, prefix: &[u32]) {
        self.cache.rewind(prefix);
    }
}

impl Drafter {
    /// Loads the drafter for `muse`, whose embedding table and lm_head it uses.
    pub fn load(muse: &Muse, dir: &Path) -> Result<Self> {
        let cfg = DrafterConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?)?;
        let m = &muse.cfg;
        if cfg.hidden_size != m.hidden_size || cfg.vocab_size != m.vocab_size {
            bail!("the drafter is for hidden {} / vocab {}, Muse has {} / {}", cfg.hidden_size, cfg.vocab_size, m.hidden_size, m.vocab_size);
        }
        if let Some(&l) = cfg.target_layers.iter().find(|&&l| l >= m.num_layers) {
            bail!("the drafter reads layer {l}, Muse has {}", m.num_layers);
        }
        if cfg.quant_group != crate::mlx::GROUP || cfg.hidden_size % cfg.conv_group_size != 0 || cfg.head_dim % 64 != 0 {
            bail!("unsupported drafter shape: group {}, conv group {}, head_dim {}", cfg.quant_group, cfg.conv_group_size, cfg.head_dim);
        }
        let gpu = muse.gpu.clone();
        let ck = Checkpoint::open_file(&dir.join("model.safetensors"))?; // one file, the drafter's own names
        let q4 = |stem: &str| Q4::load(&gpu, &ck, stem, cfg.quant_group);
        let f = |name: &str| -> Result<Buffer<f32>> { Ok(gpu.buffer(&ck.f32s(name)?)) };
        let mut layers = vec![];
        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            layers.push(Layer {
                q: q4(&format!("{p}.self_attn.q_proj"))?,
                k: q4(&format!("{p}.self_attn.k_proj"))?,
                v: q4(&format!("{p}.self_attn.v_proj"))?,
                o: q4(&format!("{p}.self_attn.o_proj"))?,
                gate: q4(&format!("{p}.mlp.gate_proj"))?,
                up: q4(&format!("{p}.mlp.up_proj"))?,
                down: q4(&format!("{p}.mlp.down_proj"))?,
                q_norm: f(&format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: f(&format!("{p}.self_attn.k_norm.weight"))?,
                input_norm: f(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: f(&format!("{p}.post_attention_layernorm.weight"))?,
                attn_base: f(&format!("{p}.attention_conv.base_kernel"))?,
                mlp_base: f(&format!("{p}.mlp_conv.base_kernel"))?,
                attn_proj: Dense::load(&gpu, &ck, &format!("{p}.attention_conv.kernel_projection.weight"))?,
                mlp_proj: Dense::load(&gpu, &ck, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
            });
        }
        let defs = |extra: &[(&'static str, &str)]| {
            let mut v = kernel_defines(cfg.head_dim);
            for (k, val) in extra {
                v.retain(|(name, _)| name != k);
                v.push((*k, val.to_string()));
            }
            v
        };
        let dp = |f: &str, wt: &str| {
            let defs = [
                ("D", cfg.head_dim.to_string()),
                ("WT", wt.to_string()),
                ("GS", cfg.conv_group_size.to_string()),
                ("DR", DMV_ROWS.to_string()),
                ("DTB", DMV_TOKENS.to_string()),
                ("TOPK", cfg.selector_top_k.to_string()),
            ];
            gpu.pipeline(DSRC, f, &defs)
        };
        let kn = Kernels {
            embed: gpu.pipeline(SRC, "embed", &defs(&[("EMBED_NORM", "0")]))?,
            norm: gpu.pipeline(SRC, "rms_norm", &defs(&[("MODE", "2")]))?,
            qk: gpu.pipeline(SRC, "qk_norm_rope", &defs(&[("QKW", "1")]))?,
            kv_store: gpu.pipeline(SRC, "kv_store", &defs(&[]))?,
            swiglu: gpu.pipeline(SRC, "swiglu", &defs(&[]))?,
            dmv: [dp("dmv", "float")?, dp("dmv", "bfloat")?],
            conv: dp("dconv", "float")?,
            attn: dp("dattn", "float")?,
            attn_split: dp("dattn_split", "float")?,
            topk: dp("topk", "float")?,
            walk: [dp("walk", "float")?, dp("walk", "bfloat")?],
        };
        if !(1..=32).contains(&cfg.selector_top_k) || cfg.selector_top_k * 32 > kn.walk[0].max_threads() {
            bail!("the selector keeps {} candidates; the GPU walk takes 1 ..= 32", cfg.selector_top_k);
        }
        let (rows, z) = (cfg.block_size.max(2), |n: usize| gpu.zeros::<f32>(n));
        let (hid, hd, row) = (cfg.hidden_size, cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim);
        let scratch = Scratch {
            ids: gpu.zeros(rows),
            x: z(rows * hid),
            h: z(rows * hid),
            hc: z(rows * hid),
            delta: z(rows * 4 * hid / cfg.conv_group_size),
            q: z(rows * hd),
            kb: z(rows * row),
            vb: z(rows * row),
            o: z(rows * hd),
            a: z(rows * hid),
            m1: z(rows * cfg.intermediate_size),
            m2: z(rows * cfg.intermediate_size),
            logits: z(rows * cfg.vocab_size),
            hp: z(rows * cfg.selector_rank),
            cand: gpu.zeros(rows * cfg.selector_top_k),
            val: z(rows * cfg.selector_top_k),
            drafts: gpu.zeros(rows),
        };
        let chunk = muse.chunk;
        Ok(Self {
            block: cfg.block_size.min(8),
            attn_split: crate::env::var("ARANI_ATTN_SPLIT").map_or(true, |v| v != "0"),
            fc: q4("fc")?,
            hidden_norm: f("hidden_norm.weight")?,
            norm: f("norm.weight")?,
            hidden_projection: Dense::load(&gpu, &ck, "candidate_selector.hidden_projection.weight")?,
            codebooks: Codebooks::load(&gpu, &ck, cfg.vocab_size, cfg.selector_rank)?,
            scratch: std::sync::Mutex::new(scratch),
            capture: gpu.zeros(chunk * cfg.target_layers.len() * cfg.hidden_size),
            chunk,
            gpu_seconds: std::sync::atomic::AtomicU64::new(0f64.to_bits()),
            profile: None,
            layers,
            kn,
            cfg,
            gpu,
        })
    }

    /// GPU seconds spent drafting so far.
    pub fn gpu_seconds(&self) -> f64 {
        f64::from_bits(self.gpu_seconds.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Of weight_bytes(), what is read in place from the mapped checkpoint rather than copied.
    pub fn mapped_bytes(&self) -> usize {
        let q: usize = self
            .layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down])
            .chain([&self.fc])
            .map(|w| w.mapped_bytes())
            .sum();
        let dense = self.layers.iter().flat_map(|l| [&l.attn_proj.w, &l.mlp_proj.w]).chain([&self.hidden_projection.w]);
        let other = dense.chain([&self.codebooks.predecessor, &self.codebooks.successor]).filter(|b| b.is_mapped()).map(|b| b.bytes());
        q + other.sum::<usize>()
    }

    pub fn weight_bytes(&self) -> usize {
        let l: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down].iter().map(|w| w.bytes()).sum::<usize>()
                    + l.attn_proj.w.bytes()
                    + l.mlp_proj.w.bytes()
            })
            .sum();
        l + self.fc.bytes() + self.hidden_projection.w.bytes() + self.codebooks.predecessor.bytes() + self.codebooks.successor.bytes()
    }

    pub fn new_cache(&self) -> DraftCache {
        let ring = self.cfg.sliding_window + self.chunk;
        let row = self.cfg.num_kv_heads * self.cfg.head_dim;
        DraftCache {
            k: (0..self.cfg.num_layers).map(|_| self.gpu.zeros(ring * row)).collect(),
            v: (0..self.cfg.num_layers).map(|_| self.gpu.zeros(ring * row)).collect(),
            ring,
            tokens: vec![],
            valid_from: 0,
        }
    }

    /// A tap for Muse's forward that adds the tokens it runs to `cache`'s context, skipping
    /// chunks that end at or before `from`.
    pub fn context<'a>(&'a self, cache: &'a mut DraftCache, from: usize) -> Context<'a> {
        Context { drafter: self, cache, from, scratch: None }
    }

    /// Profiling only: runs what `b` holds as `kind` and starts a new batch (see `profile`).
    fn cut(&self, b: &mut Batch, kind: &'static str) -> Result<()> {
        profile_cut(&self.gpu, self.profile.as_ref(), b, kind)
    }

    fn norm(&self, b: &mut Batch, x: Arg, w: &Buffer<f32>, out: Arg, t: usize) {
        b.groups(&self.kn.norm, &[x, w.arg(), out, Arg::u32(self.cfg.hidden_size as u32), Arg::f32(self.cfg.rms_norm_eps)], [t, 1, 1], [256, 1, 1]);
    }

    fn qk_norm_rope(&self, b: &mut Batch, x: &Buffer<f32>, heads: usize, w: &Buffer<f32>, pos0: usize, t: usize) {
        let c = &self.cfg;
        b.groups(
            &self.kn.qk,
            &[x.arg(), Arg::u32(heads as u32), Arg::f32(c.rms_norm_eps), Arg::f32(1.0), Arg::f32(c.rope_theta), Arg::i32(pos0 as i32), w.arg()],
            [t * heads, 1, 1],
            [32, 1, 1],
        );
    }

    fn dmv(&self, b: &mut Batch, w: &Dense, x: Arg, y: Arg, t: usize) {
        b.groups(
            &self.kn.dmv[w.bf16 as usize],
            &[w.w.arg(), x, y, Arg::u32(w.n as u32), Arg::u32(w.k as u32), Arg::u32(t as u32)],
            [w.n.div_ceil(4 * DMV_ROWS), t.div_ceil(DMV_TOKENS), 1],
            [128, 1, 1],
        );
    }

    /// out (+)= one side of a convolution of x [t, hidden]; delta: rows of [2 sides, 2 taps, groups].
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, b: &mut Batch, x: Arg, delta: &Buffer<f32>, base: &Buffer<f32>, out: Arg, side: usize, add: bool, t: usize) {
        let hid = self.cfg.hidden_size;
        let groups = hid / self.cfg.conv_group_size;
        b.threads(
            &self.kn.conv,
            &[x, delta.arg_at(side * 2 * groups), base.arg_at(side * 2 * hid), out, Arg::u32(hid as u32),
              Arg::u32((4 * groups) as u32), Arg::u32(add as u32), Arg::u32((t * hid) as u32)],
            [t * hid, 1, 1],
            [256, 1, 1],
        );
    }

    /// Runs the block for `anchor` at position `pos` (the cache's length), leaving the final-normed
    /// hidden states of rows first .. first + k in s.h, [k, hidden]. With `draft`, also picks k
    /// drafts from them into s.drafts: Muse's raw logits, each row's top-K, and the selector's walk,
    /// all on the GPU. One command buffer; with `profile`, one per group of kernels, cut by kind:
    /// "embed", "norms", "conv kernel projection" (dmv: a row's convolution coefficients), "conv
    /// apply", "matmul q k v", "q/k norm + rope", "attention", "matmul o", "matmul gate up",
    /// "swiglu", "matmul down", then with `draft` "lm_head", "hidden projection", "topk", "walk".
    #[allow(clippy::too_many_arguments)]
    fn block(&self, muse: &Muse, cache: &DraftCache, s: &mut Scratch, anchor: u32, pos: usize, first: usize, k: usize, draft: bool)
        -> Result<()> {
        let c = &self.cfg;
        let (t, hid, inter) = (self.block, c.hidden_size, c.intermediate_size);
        let ids = &mut s.ids.as_mut_slice()[..t];
        ids.fill(c.mask_token_id as i32);
        ids[0] = anchor as i32;
        let Scratch { ids, x, h, hc, delta, q, kb, vb, o, a, m1, m2, logits, hp, cand, val, drafts } = s;
        let (delta, ids) = (&*delta, &*ids);
        let mut b = self.gpu.batch();
        let e = &muse.embed;
        b.groups(
            &self.kn.embed,
            &[e.codes.arg(), e.scales.arg(), e.offsets.arg(), ids.arg(), x.arg(), Arg::u32(hid as u32), Arg::f32(0.0)],
            [t, 1, 1],
            [256, 1, 1],
        );
        self.cut(&mut b, "embed")?;
        for (i, l) in self.layers.iter().enumerate() {
            // attention, wrapped in its convolution
            self.norm(&mut b, x.arg(), &l.input_norm, h.arg(), t);
            self.cut(&mut b, "norms")?;
            self.dmv(&mut b, &l.attn_proj, h.arg(), delta.arg(), t);
            self.cut(&mut b, "conv kernel projection")?;
            self.conv(&mut b, h.arg(), delta, &l.attn_base, hc.arg(), 0, false, t);
            self.cut(&mut b, "conv apply")?;
            muse.qmv_many(&mut b, &[(&l.q, q.arg()), (&l.k, kb.arg()), (&l.v, vb.arg())], hc.arg(), t);
            self.cut(&mut b, "matmul q k v")?;
            self.qk_norm_rope(&mut b, q, c.num_heads, &l.q_norm, pos, t);
            self.qk_norm_rope(&mut b, kb, c.num_kv_heads, &l.k_norm, pos, t);
            self.cut(&mut b, "q/k norm + rope")?;
            let args = [q.arg(), kb.arg(), vb.arg(), cache.k[i].arg(), cache.v[i].arg(), o.arg(), Arg::u32(c.num_heads as u32),
                        Arg::u32(c.num_kv_heads as u32), Arg::u32(t as u32), Arg::i32(pos as i32), Arg::i32(cache.valid_from as i32),
                        Arg::i32(c.sliding_window as i32), Arg::u32(cache.ring as u32), Arg::f32((c.head_dim as f32).powf(-0.5))];
            if self.attn_split && c.num_heads % 4 == 0 {
                // a threadgroup per (row, 4 heads), its SIMD groups splitting the row's keys
                let splits = ATTN_SPLITS.min(self.kn.attn_split.max_threads() / 32).max(1);
                b.groups(&self.kn.attn_split, &args, [t * c.num_heads / 4, 1, 1], [32 * splits, 1, 1]);
            } else {
                b.groups(&self.kn.attn, &args, [t * c.num_heads, 1, 1], [32, 1, 1]);
            }
            self.cut(&mut b, "attention")?;
            muse.qmv(&mut b, &l.o, o.arg(), a.arg(), t);
            self.cut(&mut b, "matmul o")?;
            self.conv(&mut b, a.arg(), delta, &l.attn_base, x.arg(), 1, true, t);
            self.cut(&mut b, "conv apply")?;
            // MLP, wrapped in its convolution
            self.norm(&mut b, x.arg(), &l.post_attn_norm, h.arg(), t);
            self.cut(&mut b, "norms")?;
            self.dmv(&mut b, &l.mlp_proj, h.arg(), delta.arg(), t);
            self.cut(&mut b, "conv kernel projection")?;
            self.conv(&mut b, h.arg(), delta, &l.mlp_base, hc.arg(), 0, false, t);
            self.cut(&mut b, "conv apply")?;
            muse.qmv_many(&mut b, &[(&l.gate, m1.arg()), (&l.up, m2.arg())], hc.arg(), t);
            self.cut(&mut b, "matmul gate up")?;
            b.threads(&self.kn.swiglu, &[m1.arg(), m2.arg(), Arg::u32((t * inter) as u32)], [t * inter, 1, 1], [256, 1, 1]);
            self.cut(&mut b, "swiglu")?;
            muse.qmv(&mut b, &l.down, m1.arg(), a.arg(), t);
            self.cut(&mut b, "matmul down")?;
            self.conv(&mut b, a.arg(), delta, &l.mlp_base, x.arg(), 1, true, t);
            self.cut(&mut b, "conv apply")?;
        }
        self.norm(&mut b, x.arg_at(first * hid), &self.norm, h.arg(), k);
        self.cut(&mut b, "norms")?;
        if draft {
            muse.qmv(&mut b, &muse.lm_head, h.arg(), logits.arg(), k); // raw: no output multiplier, no softcap
            self.cut(&mut b, "lm_head")?;
            self.dmv(&mut b, &self.hidden_projection, h.arg(), hp.arg(), k);
            self.cut(&mut b, "hidden projection")?;
            let threads = self.kn.topk.max_threads().min(1024) / 32 * 32;
            b.groups(&self.kn.topk, &[logits.arg(), cand.arg(), val.arg(), Arg::u32(c.vocab_size as u32)], [k, 1, 1], [threads, 1, 1]);
            self.cut(&mut b, "topk")?;
            let cb = &self.codebooks;
            b.groups(
                &self.kn.walk[cb.bf16 as usize],
                &[cand.arg(), val.arg(), hp.arg(), cb.predecessor.arg(), cb.successor.arg(), drafts.arg(), Arg::u32(anchor),
                  Arg::u32(k as u32), Arg::u32(c.selector_rank as u32)],
                [1, 1, 1],
                [c.selector_top_k * 32, 1, 1],
            );
            self.cut(&mut b, "walk")?;
        }
        // with `profile`, what is left is empty: it only adds a command buffer's start-up to
        // gpu_seconds (which, as Muse's, leaves out the profiled kinds)
        let gpu = b.run()?;
        let _ = self.gpu_seconds.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |x| {
            Some((f64::from_bits(x) + gpu).to_bits())
        });
        Ok(())
    }

    /// The block's final-normed hidden states, all rows, [block, hidden].
    pub fn hidden(&self, muse: &Muse, cache: &DraftCache, anchor: u32, pos: usize) -> Result<Vec<f32>> {
        self.check(cache, pos, 1)?;
        let mut s = self.scratch.lock().unwrap();
        self.block(muse, cache, &mut s, anchor, pos, 0, self.block, false)?;
        Ok(s.h.as_slice()[..self.block * self.cfg.hidden_size].to_vec())
    }

    fn check(&self, cache: &DraftCache, pos: usize, k: usize) -> Result<()> {
        if pos != cache.len() {
            bail!("anchor at {pos}, but the drafter has context up to {}", cache.len());
        }
        if k >= self.block || self.block < 2 || self.block > self.cfg.block_size {
            bail!("a block of {} drafts 1 ..= {} tokens (trained block {})", self.block, self.block - 1, self.cfg.block_size);
        }
        Ok(())
    }

    /// k guesses for positions pos+1 .. pos+k, given `anchor` at `pos` (the cache's length).
    pub fn propose(&self, muse: &Muse, cache: &DraftCache, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>> {
        if k == 0 {
            return Ok(vec![]);
        }
        self.check(cache, pos, k)?;
        // rows 1 ..= k: slot e's pick depends only on slots before it
        let mut s = self.scratch.lock().unwrap();
        self.block(muse, cache, &mut s, anchor, pos, 1, k, true)?;
        Ok(s.drafts.as_slice()[..k].to_vec())
    }

    /// The selector walk of the last `propose`, re-scored on the CPU from what it left in the
    /// scratch (each slot's top-K candidates and raw logits, the hidden projection) and the
    /// codebooks: for slot e, with prev the anchor (e = 0) or drafts[e - 1], each candidate's
    /// (token, raw logit, walk score), in the walk's candidate order, EMPTY slots left out.
    /// `anchor` and `drafts` must be that propose's. Measurement only (sampled-walk proposals):
    /// the walk kernel's sum is mirrored in float32 (each lane's strided partial sum, then a
    /// butterfly over the 32 lanes, a guess at simd_sum's order), so a near-tie can still pick
    /// differently from the GPU; a caller checks the first best score against drafts[e].
    pub fn walk_scores(&self, anchor: u32, drafts: &[u32]) -> Result<Vec<Vec<(u32, f32, f32)>>> {
        const EMPTY: u32 = u32::MAX; // drafter.metal's EMPTY
        let (topk, rank) = (self.cfg.selector_top_k, self.cfg.selector_rank);
        let s = self.scratch.lock().unwrap();
        let (cand, val, hp) = (s.cand.as_slice(), s.val.as_slice(), s.hp.as_slice());
        if drafts.len() * topk > cand.len() || drafts.len() * rank > hp.len() {
            bail!("{} drafts, but the scratch holds {} slots", drafts.len(), cand.len() / topk);
        }
        let cb = &self.codebooks;
        let (pred, succ) = (cb.predecessor.as_slice(), cb.successor.as_slice());
        let bytes = if cb.bf16 { 2 } else { 4 };
        let vocab = pred.len() / (rank * bytes);
        // codebook row `tok`, as float32
        let row = |table: &[u8], tok: u32| -> Result<Vec<f32>> {
            if tok as usize >= vocab {
                bail!("token {tok} outside the selector's vocabulary of {vocab}");
            }
            let b = &table[tok as usize * rank * bytes..(tok as usize + 1) * rank * bytes];
            Ok(if cb.bf16 {
                b.chunks_exact(2).map(|x| half::bf16::from_bits(u16::from_le_bytes([x[0], x[1]])).to_f32()).collect::<Vec<f32>>()
            } else {
                b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect::<Vec<f32>>()
            })
        };
        let mut out = Vec::with_capacity(drafts.len());
        let mut prev = anchor;
        for (e, &d) in drafts.iter().enumerate() {
            let p = row(pred, prev)?;
            let h = &hp[e * rank..(e + 1) * rank];
            let mut slot = Vec::with_capacity(topk);
            for j in 0..topk {
                let c = cand[e * topk + j];
                if c == EMPTY {
                    continue;
                }
                let sc = row(succ, c)?;
                let mut lanes = [0f32; 32];
                for (lane, part) in lanes.iter_mut().enumerate() {
                    for r in (lane..rank).step_by(32) {
                        *part += p[r] * h[r] * sc[r];
                    }
                }
                let mut w = 16;
                while w > 0 {
                    let (lo, hi) = lanes.split_at_mut(w);
                    lo.iter_mut().zip(&hi[..w]).for_each(|(a, b)| *a += *b);
                    w /= 2;
                }
                let v = val[e * topk + j];
                slot.push((c, v, v + lanes[0]));
            }
            out.push(slot);
            prev = d;
        }
        Ok(out)
    }
}

/// The drafter's context as arani_core's draft state: `reset` forgets every position.
impl arani_core::DraftState for DraftCache {
    type Snap = ();

    fn len(&self) -> usize {
        DraftCache::len(self)
    }
    fn bytes(&self) -> usize {
        DraftCache::bytes(self)
    }
    fn reset(&mut self) {
        self.truncate(0)
    }
    fn snapshot(&self) {}
    fn restore(&mut self, _: &()) -> Result<()> {
        self.truncate(0);
        Ok(())
    }
}

/// The DFlash drafter as arani_core's drafter for Muse: each method calls the drafter's own, and
/// `commit` is the truncate the speculative loop always did. Its block's rows bound the drafts.
impl arani_core::Drafter<Muse> for Drafter {
    type State = DraftCache;
    type Context<'a> = Context<'a> where Self: 'a;

    fn new_state(&self) -> DraftCache {
        self.new_cache()
    }
    fn context<'a>(&'a self, st: &'a mut DraftCache, from: usize) -> Context<'a> {
        Drafter::context(self, st, from)
    }
    fn context_window(&self) -> usize {
        self.cfg.sliding_window
    }
    fn propose(&self, m: &Muse, _target: &Cache, st: &mut DraftCache, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>> {
        Drafter::propose(self, m, st, anchor, pos, k)
    }
    fn commit(&self, _m: &Muse, _target: &Cache, st: &mut DraftCache, keep: usize, _next: u32) -> Result<()> {
        st.truncate(keep);
        Ok(())
    }
    fn max_drafts(&self) -> usize {
        self.block - 1
    }
    fn gpu_seconds(&self) -> f64 {
        Drafter::gpu_seconds(self)
    }
    fn weight_bytes(&self) -> usize {
        Drafter::weight_bytes(self)
    }
    fn mapped_bytes(&self) -> usize {
        Drafter::mapped_bytes(self)
    }
}

#[cfg(test)]
mod tests {
    //! The selector's GPU kernels against plain CPU versions: top-k (ties to the lower index, as
    //! a stable sort), and the greedy walk with float32 and bfloat16 codebooks.
    use super::*;

    /// The indices of the k largest values, largest first, ties to the lower index.
    fn top_k(x: &[f32], k: usize) -> Vec<u32> {
        let mut i: Vec<u32> = (0..x.len() as u32).collect();
        i.sort_by(|&a, &b| x[b as usize].total_cmp(&x[a as usize]).then(a.cmp(&b)));
        i.truncate(k);
        i
    }

    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn pipeline(gpu: &Gpu, f: &str, wt: &str, topk: usize) -> Pipeline {
        let defs = [("D", "64".to_string()), ("WT", wt.to_string()), ("GS", "16".to_string()), ("DR", DMV_ROWS.to_string()),
                    ("DTB", DMV_TOKENS.to_string()), ("TOPK", topk.to_string())];
        gpu.pipeline(DSRC, f, &defs).unwrap()
    }

    #[test]
    fn gpu_top_k_matches_a_stable_sort() {
        let gpu = Gpu::new().unwrap();
        let mut r = Rng(3);
        for (topk, v, rows, threads) in [(16, 202048, 7, 1024), (4, 512, 3, 1024), (16, 1000, 2, 256), (32, 4099, 2, 1024), (16, 37, 1, 64)] {
            let p = pipeline(&gpu, "topk", "float", topk);
            let threads = threads.min(p.max_threads()) / 32 * 32;
            // coarse values, so many ties; a few -inf
            let mut x: Vec<f32> = (0..rows * v).map(|i| if i % 97 == 5 { f32::NEG_INFINITY } else { (r.f() * 8.0).round() / 4.0 }).collect();
            if v > (topk + 1) * threads {
                // row 0: thread 0's whole list ties (at 5, below the maximum), then a larger value
                // comes: it must drop the tie with the highest index
                for j in 0..topk {
                    x[j * threads] = 5.0;
                }
                x[topk * threads] = 10.0;
                for y in &mut x[..v] {
                    if *y > 5.0 {
                        *y = 0.0;
                    }
                }
                x[topk * threads] = 10.0;
            }
            let xb = gpu.buffer(&x);
            let (cand, val) = (gpu.zeros::<u32>(rows * topk), gpu.zeros::<f32>(rows * topk));
            let mut b = gpu.batch();
            b.groups(&p, &[xb.arg(), cand.arg(), val.arg(), Arg::u32(v as u32)], [rows, 1, 1], [threads, 1, 1]);
            b.run().unwrap();
            for row in 0..rows {
                let want = top_k(&x[row * v..(row + 1) * v], topk);
                let got = &cand.as_slice()[row * topk..(row + 1) * topk];
                assert_eq!(got, &want[..], "top {topk} of {v}, row {row}");
                let vals: Vec<f32> = want.iter().map(|&i| x[row * v + i as usize]).collect();
                assert_eq!(&val.as_slice()[row * topk..(row + 1) * topk], &vals[..]);
            }
        }
    }

    #[test]
    fn gpu_walk_matches_the_cpu() {
        let gpu = Gpu::new().unwrap();
        let mut r = Rng(11);
        let (vocab, rank, topk, k) = (1000usize, 64usize, 16usize, 7usize);
        for bf in [false, true] {
            let p = pipeline(&gpu, "walk", if bf { "bfloat" } else { "float" }, topk);
            let round = |x: f32| if bf { half::bf16::from_f32(x).to_f32() } else { x };
            let pred: Vec<f32> = (0..vocab * rank).map(|_| round(r.f())).collect();
            let succ: Vec<f32> = (0..vocab * rank).map(|_| round(r.f())).collect();
            let hp: Vec<f32> = (0..k * rank).map(|_| r.f() * 4.0).collect();
            let cand: Vec<u32> = (0..k * topk).map(|_| ((r.f() + 1.0) * 499.0) as u32).collect();
            let val: Vec<f32> = (0..k * topk).map(|_| r.f() * 2.0).collect();
            let table = |t: &[f32]| -> Buffer<u8> {
                if bf {
                    gpu.buffer(&t.iter().flat_map(|&x| half::bf16::from_f32(x).to_le_bytes()).collect::<Vec<u8>>())
                } else {
                    gpu.buffer(&t.iter().flat_map(|&x| x.to_le_bytes()).collect::<Vec<u8>>())
                }
            };
            let (pb, sb) = (table(&pred), table(&succ));
            let (cb, vb, hb, drafts) = (gpu.buffer(&cand), gpu.buffer(&val), gpu.buffer(&hp), gpu.zeros::<u32>(k));
            let anchor = 123u32;
            let mut b = gpu.batch();
            b.groups(&p, &[cb.arg(), vb.arg(), hb.arg(), pb.arg(), sb.arg(), drafts.arg(), Arg::u32(anchor), Arg::u32(k as u32), Arg::u32(rank as u32)],
                     [1, 1, 1], [topk * 32, 1, 1]);
            b.run().unwrap();
            let mut prev = anchor as usize;
            let mut want = vec![];
            for e in 0..k {
                let score = |j: usize| {
                    let c = cand[e * topk + j] as usize;
                    val[e * topk + j] + (0..rank).map(|i| pred[prev * rank + i] * hp[e * rank + i] * succ[c * rank + i]).sum::<f32>()
                };
                let best = (0..topk).fold(0, |b, j| if score(j) > score(b) { j } else { b });
                prev = cand[e * topk + best] as usize;
                want.push(prev as u32);
            }
            assert_eq!(drafts.to_vec(), want, "bfloat16 codebooks: {bf}");
        }
    }
}
