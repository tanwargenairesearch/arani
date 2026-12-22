//! The Muse Glimmer 1.5 text decoder, one forward pass encoded into one Metal command buffer.
//!
//! Per layer (the Python engine's tinyengine/muse/model.py):
//!     x += norm(attention(centered_norm(x)))      q/k: weightless RMS norm, q * qk_scale, RoPE on local
//!     x += norm(mlp(centered_norm(x)))             layers; output gated by sigmoid(gate_proj(x))
//! logits = softcap * tanh(lm_head(norm(x)) * output_multiplier / softcap)

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Result};
use mtl::{f16, Arg, Batch, Buffer, Gpu, Pipeline};

use crate::attention::Attention;
use crate::checkpoint::Checkpoint;
use crate::config::Config;

pub const SRC: &str = include_str!("kernels.metal");
const NORM_THREADS: usize = 256;
const QMV_ROWS: usize = 4; // R: rows per SIMD group
const QMV_SIMD_GROUPS: usize = 4; // NSG
const QMV_TOKENS: usize = 8; // TB: tokens per weight read, when a forward has more than one
/// NU: elements per step of rms_norm_add_norm's elementwise passes (fuse_norms); a thread holds 26
/// of Muse's 6656 per row, so 8 takes 3 steps of 8 and 2 of 1, against rms_norm's 26
const NORM_UNROLL: usize = 8;
/// qmm's tiles: SGM x SGN SIMD groups of FM x FN 8x8 fragments: 32 tokens x 64 rows
pub const QMM: [(&str, usize); 4] = [("SGM", 2), ("SGN", 2), ("FM", 2), ("FN", 4)];
/// forwards of at least this many tokens use qmm
pub const QMM_MIN_TOKENS: usize = 16;

/// What a prefill's matmuls (MLX's 32-row tiles, past 16 tokens) take and give: float32, or
/// activations, scales and biases rounded to half precision. Half is 14% more matmul throughput on
/// an M4 Pro and moves the logits about as much as a bf16 KV cache does (README, "Prefill");
/// bfloat16 was as fast and 7x further off. Everything else, decode and speculative verify
/// included, stays float32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefill {
    F32,
    F16,
}

/// Whose 4-bit matmul kernels run the projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Matmul {
    /// ours: qmv, qmv with TB tokens per weight read, qmm
    Ours,
    /// MLX's (vendored) matrix-vector kernel for 1-4 tokens and 32-row tiles from 17, and the
    /// Python engine's small-batch kernels (A9, smallbatch.rs) for 5-16
    Mlx,
}

/// The defines every pipeline of kernels.metal is compiled with (each pipeline compiles the
/// whole file); a pipeline overrides some.
pub fn kernel_defines(head_dim: usize) -> Vec<(&'static str, String)> {
    let mut v: Vec<(&'static str, String)> = vec![
        ("D", head_dim.to_string()),
        ("R", QMV_ROWS.to_string()),
        ("NSG", QMV_SIMD_GROUPS.to_string()),
        ("TB", "1".into()),
        ("MODE", "0".into()),
        ("RESID", "0".into()),
        ("NU", NORM_UNROLL.to_string()),
        ("KVT", "float".into()),
        ("EMBED_NORM", "1".into()),
        ("QKW", "0".into()),
        ("T16", "half".into()),
    ];
    v.extend(QMM.iter().map(|&(k, n)| (k, n.to_string())));
    v
}
/// Longest forward pass; longer prompts run in chunks. Sliding-window layers keep window + this.
pub const CHUNK: usize = 512;

// How the KV cache stores keys and values: arani_core's, shared with the kernels there.
pub use arani_core::KvType;

/// A linear layer [n out, k in] in Meta's packed INT4 format, as stored.
pub struct Q4 {
    pub(crate) codes: Buffer<u8>,
    pub(crate) scales: Buffer<f16>,
    pub(crate) offsets: Buffer<f16>,
    /// MLX's form of the group parameters: float32 scale and bias = offset * scale
    mlx_scales: Buffer<f32>,
    mlx_biases: Buffer<f32>,
    /// the same rounded to half, for half-precision prefill
    mlx16: (Buffer<u16>, Buffer<u16>),
    pub n: usize,
    pub k: usize,
}

impl Q4 {
    pub(crate) fn load(gpu: &Gpu, ck: &Checkpoint, stem: &str, group: usize) -> Result<Self> {
        let packed = ck.get(&format!("{stem}.weight_packed"))?;
        let scale = ck.get(&format!("{stem}.weight_scale"))?;
        let offset = ck.get(&format!("{stem}.weight_offset"))?;
        let (n, k) = (packed.shape[0], packed.shape[1] * 2);
        if packed.dtype != "U8" || scale.dtype != "F16" || offset.dtype != "F16" || scale.shape != [n, k / group]
            || offset.shape != scale.shape || k % group != 0
        {
            bail!("{stem}: unexpected packed layout {:?} {:?}", packed.shape, scale.shape);
        }
        // the checkpoint's own tensors are read in place (views of the mapped file); MLX's forms of
        // the group parameters are computed, so they are copies
        let (scales, offsets) = (ck.buffer::<f16>(gpu, &format!("{stem}.weight_scale"))?, ck.buffer::<f16>(gpu, &format!("{stem}.weight_offset"))?);
        let (ms, mb) = crate::mlx::scales_and_biases(scales.as_slice(), offsets.as_slice());
        Ok(Self {
            codes: ck.buffer(gpu, &format!("{stem}.weight_packed"))?,
            scales,
            offsets,
            mlx16: (
                gpu.buffer(&ms.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<_>>()),
                gpu.buffer(&mb.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<_>>()),
            ),
            mlx_scales: gpu.buffer(&ms),
            mlx_biases: gpu.buffer(&mb),
            n,
            k,
        })
    }

    pub fn bytes(&self) -> usize {
        self.codes.bytes() + self.scales.bytes() + self.offsets.bytes()
    }

    /// Of bytes(), what is read in place from the mapped checkpoint rather than copied.
    pub fn mapped_bytes(&self) -> usize {
        [self.codes.is_mapped().then(|| self.codes.bytes()), self.scales.is_mapped().then(|| self.scales.bytes()),
         self.offsets.is_mapped().then(|| self.offsets.bytes())].iter().flatten().sum()
    }

    /// The group parameters in MLX's forms, computed at load (copies): float32 and half.
    pub fn derived_bytes(&self) -> usize {
        self.mlx_scales.bytes() + self.mlx_biases.bytes() + self.mlx16.0.bytes() + self.mlx16.1.bytes()
    }
}

struct Layer {
    q: Q4,
    k: Q4,
    v: Q4,
    gate: Q4,
    o: Q4,
    mlp_gate: Q4,
    up: Q4,
    down: Q4,
    input_norm: Buffer<f32>,
    post_attn_norm: Buffer<f32>,
    pre_ff_norm: Buffer<f32>,
    post_ff_norm: Buffer<f32>,
    window: Option<usize>,
    theta: f32,
}

struct Kernels {
    embed: Pipeline,
    norm_plain: Pipeline,
    norm_centered: Pipeline,
    norm_centered_add: Pipeline,
    norm_scaled: Pipeline,
    /// norm_centered_add then norm_centered, as one kernel (fuse_norms)
    norm_add_norm: Pipeline,
    qmv: Pipeline,
    qmv_batch: Pipeline,
    qmm: Pipeline,
    mlx: crate::mlx::MlxMatmul,
    /// MLX's qmv from half scales and offsets, one matrix or several (Muse::qmv16)
    qmv16: crate::qmv16::Qmv16,
    small: crate::smallbatch::SmallBatch,
    to16: Pipeline,
    from16: Pipeline,
    qk: Pipeline,
    kv_store: [Pipeline; 2], // by KvType
    /// qk on q and on k, then kv_store, as one kernel (fuse_norms); by KvType
    qk_store: [Pipeline; 2],
    gate_mul: Pipeline,
    swiglu: Pipeline,
    softcap: Pipeline,
    copy_cols: Pipeline,
}

impl Kernels {
    fn new(gpu: &Gpu, cfg: &Config) -> Result<Self> {
        let p = |f: &str, extra: &[(&'static str, String)]| -> Result<Pipeline> {
            let mut v = kernel_defines(cfg.head_dim);
            for (k, val) in extra {
                v.retain(|(name, _)| name != k);
                v.push((*k, val.clone()));
            }
            gpu.pipeline(SRC, f, &v)
        };
        Ok(Self {
            embed: p("embed", &[])?,
            norm_plain: p("rms_norm", &[])?,
            norm_centered: p("rms_norm", &[("MODE", "1".into())])?,
            norm_centered_add: p("rms_norm", &[("MODE", "1".into()), ("RESID", "1".into())])?,
            norm_scaled: p("rms_norm", &[("MODE", "2".into())])?,
            norm_add_norm: p("rms_norm_add_norm", &[])?,
            qmv: p("qmv", &[])?,
            qmv_batch: p("qmv", &[("TB", QMV_TOKENS.to_string())])?,
            qmm: p("qmm", &[])?,
            mlx: crate::mlx::MlxMatmul::new(gpu)?,
            qmv16: crate::qmv16::Qmv16::new(gpu)?,
            small: crate::smallbatch::SmallBatch::new(gpu, cfg.quant_group)?,
            to16: p("to16", &[])?,
            from16: p("from16", &[])?,
            qk: p("qk_norm_rope", &[])?,
            kv_store: [p("kv_store", &[("KVT", KvType::F32.msl().into())])?, p("kv_store", &[("KVT", KvType::BF16.msl().into())])?],
            qk_store: [
                p("qk_norm_rope_store", &[("KVT", KvType::F32.msl().into())])?,
                p("qk_norm_rope_store", &[("KVT", KvType::BF16.msl().into())])?,
            ],
            gate_mul: p("gate_mul", &[])?,
            swiglu: p("swiglu", &[])?,
            softcap: p("softcap", &[])?,
            copy_cols: p("copy_cols", &[])?,
        })
    }
}

/// One sequence's K/V in every layer. Position p lives in slot p % ring[layer]: global layers have a
/// slot per position, sliding-window layers window + CHUNK slots, so their memory stays fixed.
pub struct Cache {
    k: Vec<Buffer<u8>>,
    v: Vec<Buffer<u8>>,
    ring: Vec<usize>,
    pub kv: KvType,
    pub max_len: usize,
    /// the tokens at positions 0 .. len whose K/V the cache holds
    pub tokens: Vec<u32>,
    /// the sliding-window rings as they were at a position (see Muse::prefill)
    checkpoint: Option<RingCheckpoint>,
}

/// Copies of the sliding-window layers' rings at position `pos`. With the global layers' rows
/// 0 .. pos, which are never overwritten while the cache stays at or past pos, they are the cache's
/// whole state at pos.
struct RingCheckpoint {
    pos: usize,
    k: Vec<Vec<u8>>, // per sliding-window layer, in layer order
    v: Vec<Vec<u8>>,
}

impl Cache {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|b| b.bytes()).sum()
    }
    fn min_ring(&self) -> usize {
        self.ring.iter().copied().min().unwrap_or(0)
    }

    fn local(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.ring.len()).filter(|&i| self.ring[i] < self.max_len)
    }

    /// Moves the checkpoint (see Muse::prefill) to where the cache is now. arani-server calls it
    /// where a prompt ends, before decoding: a next prompt that leaves the reply out (a client that
    /// strips reasoning, say) branches there, and rewinds to it instead of starting over once the
    /// reply has pushed that point out of the rings. Costs a copy of the sliding-window rings.
    pub fn checkpoint(&mut self) {
        let here = self.checkpoint.as_ref().is_some_and(|cp| cp.pos == self.len());
        if !self.is_empty() && self.local().next().is_some() && !here {
            self.take_checkpoint();
        }
    }

    fn take_checkpoint(&mut self) {
        let k = self.local().map(|i| self.k[i].as_slice().to_vec()).collect();
        let v = self.local().map(|i| self.v[i].as_slice().to_vec()).collect();
        self.checkpoint = Some(RingCheckpoint { pos: self.len(), k, v });
    }

    fn restore_checkpoint(&mut self, cp: &RingCheckpoint) {
        let layers: Vec<usize> = self.local().collect();
        for (j, &i) in layers.iter().enumerate() {
            self.k[i].as_mut_slice().copy_from_slice(&cp.k[j]);
            self.v[i].as_mut_slice().copy_from_slice(&cp.v[j]);
        }
        self.tokens.truncate(cp.pos);
    }

    /// A copy of this cache as it is now, to start other caches from (`restore`). Global layers
    /// copy their positions so far, sliding-window layers their whole ring.
    pub fn snapshot(&self) -> Snapshot {
        let n = self.len();
        let copy = |bufs: &[Buffer<u8>]| -> Vec<Vec<u8>> {
            bufs.iter()
                .zip(&self.ring)
                .map(|(b, &ring)| {
                    let row = b.as_slice().len() / ring;
                    b.as_slice()[..row * if ring >= self.max_len { n } else { ring }].to_vec()
                })
                .collect()
        };
        Snapshot { tokens: self.tokens.clone(), k: copy(&self.k), v: copy(&self.v), kv: self.kv, ring: self.ring.clone() }
    }

    /// Forgets positions n .. (a speculative step's rejected drafts). Their slots are rewritten before
    /// anything reads them, as long as at most CHUNK positions past n were written.
    pub fn truncate(&mut self, n: usize) {
        self.tokens.truncate(n);
        if self.checkpoint.as_ref().is_some_and(|cp| cp.pos > n) {
            self.checkpoint = None;
        }
    }

    /// Puts a snapshot's state in this cache (of the same shape).
    pub fn restore(&mut self, snap: &Snapshot) -> Result<()> {
        if snap.kv != self.kv || snap.ring != self.ring {
            bail!("the snapshot is of a cache with another shape");
        }
        for (dst, src) in self.k.iter_mut().zip(&snap.k).chain(self.v.iter_mut().zip(&snap.v)) {
            dst.as_mut_slice()[..src.len()].copy_from_slice(src);
        }
        self.tokens = snap.tokens.clone();
        self.checkpoint = None;
        Ok(())
    }
}

/// A cache's state at some length, held in CPU memory (see Cache::snapshot).
pub struct Snapshot {
    pub tokens: Vec<u32>,
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    kv: KvType,
    ring: Vec<usize>,
}

impl Snapshot {
    pub fn bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(Vec::len).sum()
    }
}

pub struct Muse {
    pub cfg: Config,
    /// whose matmul kernels run the projections (default: MLX's)
    pub matmul: Matmul,
    /// with Matmul::Ours: prefill with qmm (tiles and matrix units) rather than qmv
    pub use_qmm: bool,
    /// with Matmul::Mlx: the precision of prefill matmuls (default F32)
    pub prefill: Prefill,
    /// with Prefill::F16: how the 16-bit prefill matmuls (MLX's qmm_t: past the small-batch
    /// kernel's 16 rows, the drafter's context matmuls included) pick their tile for t rows.
    /// Default ByRows (phase C item 8c): mlx::BY_ROWS's tile for t's 32-row block, because qmm_t
    /// multiplies whole BM-row tiles of x: a larger tile dequantizes each weight fewer times per
    /// multiply-add, but pads t to a multiple of its BM rows. Fixed(T64x64) is item 8b's choice
    /// for every t, faster at 512 rows. The same values with any tile, bit for bit (tests/qmm.rs).
    pub qmm_tile: crate::mlx::TileChoice,
    /// with Matmul::Mlx: run the matrices that read the same input (q, k, v and gate; the MLP's
    /// gate and up; the drafter's q, k and v) as one dispatch where the small-batch kernel takes
    /// them (5-8 rows: a speculative verify, a drafter block). Default true; the same values.
    pub fuse_qkvg: bool,
    /// with Matmul::Mlx: 5-8-row matmuls (the small-batch kernel) read each matrix's own half
    /// scales and offsets, mapped from the checkpoint, rather than MLX's float32 scales and biases
    /// computed from them at load: half the bytes, read once per group. Default true; the same
    /// values, bit for bit.
    pub sbmm_f16_params: bool,
    /// with Matmul::Mlx: 1-4-row matmuls (MLX's qmv: a decode row) read each matrix's own half
    /// scales and offsets, as sbmm_f16_params does for 5-8 rows (qmv16.rs), and with fuse_qkvg
    /// also on run q|k|v|gate and the MLP's gate|up as one dispatch each. The same values, bit for
    /// bit. Default true: phase C item 4b's gate (examples/qmv16.rs) gave the 1-row matmuls 5.1%
    /// and a decode token at 1k 63.4 -> 60.2 ms.
    pub qmv16: bool,
    /// run each post-norm's residual add with the norm after it (the pre-FF norm; the next layer's
    /// input norm) as one kernel, and the q and k norms + RoPE with the KV store as one: 207 fewer
    /// small dispatches per forward (of 992 for a decode row). Default true; the same values.
    pub fuse_norms: bool,
    /// the 16-bit prefill matmuls' input and output, grown as needed
    scratch16: std::sync::Mutex<(Buffer<u16>, Buffer<u16>)>,
    /// GPU seconds of all forwards so far (f64 bits), to tell GPU time from CPU overhead
    gpu_seconds: std::sync::atomic::AtomicU64,
    /// profiling: with Some, a forward runs each kind of kernel in a command buffer of its own and
    /// adds the GPU seconds and dispatches per kind here (examples/profile.rs, examples/decode.rs);
    /// a tap's copies and its own work go under "drafter context" (examples/draft_profile.rs)
    pub profile: Option<std::sync::Mutex<Vec<(&'static str, f64, usize)>>>,
    pub attn: Attention,
    /// longest forward pass (default CHUNK); sliding-window layers keep window + chunk slots
    pub chunk: usize,
    pub(crate) gpu: Arc<Gpu>,
    kn: Kernels,
    pub(crate) embed: Q4,
    layers: Vec<Layer>,
    norm: Buffer<f32>,
    pub(crate) lm_head: Q4,
}

// Something that reads Muse's hidden states while a forward runs (the DFlash drafter's context,
// drafter.rs) is a Tap<Muse>, arani_core's: per chunk, Muse copies the outputs of `layers()` side
// by side into `buffer()` rows (at least CHUNK x layers().len() x hidden floats), lets the tap
// encode its own work on them into the chunk's command buffer, and reports when the chunk ran.
pub use arani_core::Tap;

/// One forward's activations, for T tokens.
struct Scratch {
    ids: Buffer<i32>,
    x: Buffer<f32>,
    h: Buffer<f32>,
    q: Buffer<f32>,
    k: Buffer<f32>,
    v: Buffer<f32>,
    g: Buffer<f32>,
    o: Buffer<f32>,
    a: Buffer<f32>,
    m1: Buffer<f32>,
    m2: Buffer<f32>,
    logits: Buffer<f32>,
}

impl Muse {
    pub fn load(gpu: Arc<Gpu>, dir: &Path) -> Result<Self> {
        let cfg = Config::from_dir(dir)?;
        if cfg.quant_group != crate::mlx::GROUP {
            bail!("the MLX kernels are built for groups of {}, the checkpoint has {}", crate::mlx::GROUP, cfg.quant_group);
        }
        let ck = Checkpoint::open(dir)?;
        let g = cfg.quant_group;
        let q4 = |stem: &str| Q4::load(&gpu, &ck, stem, g);
        let f = |name: &str| -> Result<Buffer<f32>> { Ok(gpu.buffer(&ck.f32s(name)?)) };
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("model.layers.{i}");
            layers.push(Layer {
                q: q4(&format!("{p}.self_attn.q_proj"))?,
                k: q4(&format!("{p}.self_attn.k_proj"))?,
                v: q4(&format!("{p}.self_attn.v_proj"))?,
                gate: q4(&format!("{p}.self_attn.gate_proj"))?,
                o: q4(&format!("{p}.self_attn.o_proj"))?,
                mlp_gate: q4(&format!("{p}.mlp.gate_proj"))?,
                up: q4(&format!("{p}.mlp.up_proj"))?,
                down: q4(&format!("{p}.mlp.down_proj"))?,
                input_norm: f(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: f(&format!("{p}.post_attention_layernorm.weight"))?,
                pre_ff_norm: f(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                post_ff_norm: f(&format!("{p}.post_feedforward_layernorm.weight"))?,
                window: (!cfg.global[i]).then_some(cfg.sliding_window),
                theta: cfg.rope_theta[i],
            });
        }
        let kn = Kernels::new(&gpu, &cfg)?;
        let attn = Attention::new(&gpu, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim)?;
        Ok(Self {
            embed: q4("model.embed_tokens")?,
            lm_head: q4("lm_head")?,
            norm: f("model.norm.weight")?,
            layers,
            kn,
            cfg,
            chunk: CHUNK,
            attn,
            matmul: Matmul::Mlx,
            use_qmm: true,
            prefill: Prefill::F32,
            qmm_tile: crate::mlx::TileChoice::ByRows,
            fuse_qkvg: true,
            sbmm_f16_params: true,
            qmv16: true,
            fuse_norms: true,
            scratch16: std::sync::Mutex::new((gpu.zeros(0), gpu.zeros(0))),
            gpu_seconds: std::sync::atomic::AtomicU64::new(0f64.to_bits()),
            profile: None,
            gpu,
        })
    }

    /// GPU seconds spent in forwards so far.
    pub fn gpu_seconds(&self) -> f64 {
        f64::from_bits(self.gpu_seconds.load(std::sync::atomic::Ordering::Relaxed))
    }

    pub fn weight_bytes(&self) -> usize {
        self.q4s().map(Q4::bytes).sum()
    }

    /// Of weight_bytes(), what is read in place from the mapped checkpoint rather than copied.
    pub fn mapped_bytes(&self) -> usize {
        self.q4s().map(Q4::mapped_bytes).sum()
    }

    /// The group parameters in MLX's forms, computed at load: process memory on top of the weights.
    pub fn derived_bytes(&self) -> usize {
        self.q4s().map(Q4::derived_bytes).sum()
    }

    fn q4s(&self) -> impl Iterator<Item = &Q4> {
        self.layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.gate, &l.o, &l.mlp_gate, &l.up, &l.down])
            .chain([&self.embed, &self.lm_head])
    }

    pub fn new_cache(&self, max_len: usize, kv: KvType) -> Cache {
        let row = self.cfg.num_kv_heads * self.cfg.head_dim * kv.size();
        let ring: Vec<usize> = self
            .layers
            .iter()
            .map(|l| l.window.map_or(max_len, |w| (w + self.chunk).min(max_len)))
            .collect();
        Cache {
            k: ring.iter().map(|&r| self.gpu.zeros(r * row)).collect(),
            v: ring.iter().map(|&r| self.gpu.zeros(r * row)).collect(),
            ring,
            kv,
            max_len,
            tokens: vec![],
            checkpoint: None,
        }
    }

    /// How many tokens of `ids` `prefill` would keep from `cache` (it runs the rest), without
    /// running anything: the server plans its snapshots with it.
    pub fn reusable(&self, cache: &Cache, ids: &[u32]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        common_reachable(&cache.tokens, ids, cache.min_ring(), self.cfg.sliding_window).unwrap_or_else(|| {
            cache.checkpoint.as_ref().map_or(0, |cp| if cp.pos <= common_keep(&cache.tokens, ids) { cp.pos } else { 0 })
        })
    }

    /// The same for a cache just restored from `snap` (Cache::restore; it has no checkpoint).
    pub fn reusable_from(&self, snap: &Snapshot, ids: &[u32]) -> usize {
        if ids.is_empty() {
            return 0;
        }
        let min_ring = snap.ring.iter().copied().min().unwrap_or(0);
        common_reachable(&snap.tokens, ids, min_ring, self.cfg.sliding_window).unwrap_or(0)
    }

    /// Make the cache hold a prefix of `ids`, as long as it can reuse, run the rest, and return the
    /// last token's logits and the number of tokens reused.
    ///
    /// A sliding-window layer can rewind only while its ring still holds the window before the
    /// rewind point. Past that, the cache goes back to its checkpoint if that is at or before the
    /// rewind point (and recomputes from there), else it starts over. The checkpoint is taken here,
    /// where each prefill starts running tokens: the point where a prompt left the previous one. So
    /// prompts that branch from the same point (questions after one long transcript, say) rewind
    /// to it whatever was generated in between.
    pub fn prefill(&self, cache: &mut Cache, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prefill_tap(cache, ids, None)
    }

    /// prefill, with a tap reading the hidden states of the tokens it runs.
    pub fn prefill_tap(&self, cache: &mut Cache, ids: &[u32], mut tap: Option<&mut dyn Tap<Muse>>) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("an empty prompt");
        }
        let mut keep = common_reachable(&cache.tokens, ids, cache.min_ring(), self.cfg.sliding_window);
        if keep.is_none() {
            match cache.checkpoint.take() {
                Some(cp) if cp.pos <= common_keep(&cache.tokens, ids) => {
                    cache.restore_checkpoint(&cp);
                    keep = Some(cp.pos);
                    cache.checkpoint = Some(cp);
                }
                _ => keep = Some(0),
            }
        }
        let keep = keep.unwrap();
        if cache.checkpoint.as_ref().is_some_and(|cp| cp.pos > keep) {
            cache.checkpoint = None; // positions before it are about to be overwritten
        }
        cache.tokens.truncate(keep);
        let worth = keep > 0 && cache.local().next().is_some();
        if worth && cache.checkpoint.as_ref().is_none_or(|cp| cp.pos != keep) {
            cache.take_checkpoint();
        }
        if let Some(t) = tap.as_deref_mut() {
            t.rewind(&cache.tokens);
        }
        Ok((self.forward_tap(&ids[keep..], cache, false, tap)?, keep))
    }

    fn scratch(&self, t: usize, rows_out: usize) -> Scratch {
        let c = &self.cfg;
        let (hd, kv) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        let z = |n: usize| self.gpu.zeros::<f32>(n);
        Scratch {
            ids: self.gpu.zeros(t),
            x: z(t * c.hidden_size),
            h: z(t * c.hidden_size),
            q: z(t * hd),
            k: z(t * kv),
            v: z(t * kv),
            g: z(t * hd),
            o: z(t * hd),
            a: z(t * c.hidden_size),
            m1: z(t * c.intermediate_size),
            m2: z(t * c.intermediate_size),
            logits: z(rows_out * c.vocab_size),
        }
    }

    /// `qmv` for several matrices of the same x: one dispatch where the small-batch kernel takes
    /// them all (fuse_qkvg), or for 1-4 rows MLX's qmv from half parameters (fuse_qkvg and qmv16),
    /// otherwise one each. The same values either way.
    pub(crate) fn qmv_many(&self, b: &mut Batch, ws: &[(&Q4, mtl::Arg)], x: mtl::Arg, t: usize) {
        let k = ws[0].0.k;
        let ns: Vec<usize> = ws.iter().map(|(w, _)| w.n).collect();
        let fusable = self.fuse_qkvg && self.matmul == Matmul::Mlx && ws.iter().all(|(w, _)| w.k == k);
        if fusable && self.qmv16 && t <= 4 && crate::qmv16::Qmv16::supports_many(&ns, k) {
            let mats: Vec<_> = ws.iter().map(|(w, y)| (w.codes.arg(), w.scales.arg(), w.offsets.arg(), y.clone(), w.n)).collect();
            self.kn.qmv16.encode_many(b, &mats, x, k, t);
        } else if fusable && crate::smallbatch::SmallBatch::supports_many(&ns, k, t) {
            let half = self.sbmm_f16_params;
            let mats: Vec<_> = ws
                .iter()
                .map(|(w, y)| {
                    let (sc, bi) = if half { (w.scales.arg(), w.offsets.arg()) } else { (w.mlx_scales.arg(), w.mlx_biases.arg()) };
                    (w.codes.arg(), sc, bi, y.clone(), w.n)
                })
                .collect();
            if half {
                self.kn.small.encode_many16(b, &mats, x, k, t);
            } else {
                self.kn.small.encode_many(b, &mats, x, k, t);
            }
        } else {
            for (w, y) in ws {
                self.qmv(b, w, x.clone(), y.clone(), t);
            }
        }
    }

    pub(crate) fn qmv(&self, b: &mut Batch, w: &Q4, x: mtl::Arg, y: mtl::Arg, t: usize) {
        if self.matmul == Matmul::Mlx {
            let (codes, s, bias) = (w.codes.arg(), w.mlx_scales.arg(), w.mlx_biases.arg());
            if self.sbmm_f16_params && crate::smallbatch::SmallBatch::supports16(w.n, w.k, t) {
                self.kn.small.encode16(b, codes, w.scales.arg(), w.offsets.arg(), x, y, w.n, w.k, t);
            } else if crate::smallbatch::SmallBatch::supports(w.n, w.k, t) {
                self.kn.small.encode(b, codes, s, bias, x, y, w.n, w.k, t);
            } else if t > 4 && self.prefill == Prefill::F16 {
                let mut sc = self.scratch16.lock().unwrap();
                if sc.0.len() < t * w.k {
                    sc.0 = self.gpu.zeros(t * w.k);
                }
                if sc.1.len() < t * w.n {
                    sc.1 = self.gpu.zeros(t * w.n);
                }
                let (nx, ny) = (t * w.k, t * w.n);
                b.threads(&self.kn.to16, &[x, sc.0.arg(), Arg::u32(nx as u32)], [nx, 1, 1], [256, 1, 1]);
                let (s16, b16) = &w.mlx16;
                self.kn.mlx.encode16_tiled(b, codes, s16.arg(), b16.arg(), sc.0.arg(), sc.1.arg(), w.n, w.k, t, self.qmm_tile.tile(t));
                b.threads(&self.kn.from16, &[sc.1.arg(), y, Arg::u32(ny as u32)], [ny, 1, 1], [256, 1, 1]);
            } else if self.qmv16 && t <= 4 && crate::qmv16::Qmv16::supports(w.n, w.k) {
                // MLX's qmv (below, tiles = false), from the half parameters
                self.kn.qmv16.encode(b, codes, w.scales.arg(), w.offsets.arg(), x, y, w.n, w.k, t);
            } else {
                self.kn.mlx.encode(b, codes, s, bias, x, y, w.n, w.k, t, t > 4);
            }
            return;
        }
        if t >= QMM_MIN_TOKENS && self.use_qmm {
            let q = |k: &str| QMM.iter().find(|x| x.0 == k).unwrap().1;
            let (bm, bn) = (q("SGM") * q("FM") * 8, q("SGN") * q("FN") * 8);
            b.groups(
                &self.kn.qmm,
                &[w.codes.arg(), w.scales.arg(), w.offsets.arg(), x, y, Arg::u32(w.n as u32), Arg::u32(w.k as u32), Arg::u32(t as u32)],
                [w.n.div_ceil(bn), t.div_ceil(bm), 1],
                [q("SGM") * q("SGN") * 32, 1, 1],
            );
            return;
        }
        let per_group = QMV_ROWS * QMV_SIMD_GROUPS;
        let (p, tb) = if t == 1 { (&self.kn.qmv, 1) } else { (&self.kn.qmv_batch, QMV_TOKENS) };
        b.groups(
            p,
            &[w.codes.arg(), w.scales.arg(), w.offsets.arg(), x, y, Arg::u32(w.n as u32), Arg::u32(w.k as u32), Arg::u32(t as u32)],
            [w.n.div_ceil(per_group), t.div_ceil(tb), 1],
            [QMV_SIMD_GROUPS * 32, 1, 1],
        );
    }

    /// Profiling only: runs what `b` holds as `kind` and starts a new batch.
    fn cut(&self, b: &mut Batch, kind: &'static str) -> Result<()> {
        profile_cut(&self.gpu, self.profile.as_ref(), b, kind)
    }

    fn norm(&self, b: &mut Batch, p: &Pipeline, x: Arg, w: Arg, out: Arg, n: usize, eps: f32, t: usize) {
        b.groups(p, &[x, w, out, Arg::u32(n as u32), Arg::f32(eps)], [t, 1, 1], [NORM_THREADS, 1, 1]);
    }

    /// x += norm(a) * (1 + w1), then h = norm(x) * (1 + w2), in one dispatch (fuse_norms): what
    /// norm_centered_add then norm_centered compute, bit for bit.
    fn add_norm(&self, b: &mut Batch, a: Arg, w1: Arg, eps1: f32, x: Arg, w2: Arg, eps2: f32, h: Arg, t: usize) {
        let n = self.cfg.hidden_size as u32;
        b.groups(
            &self.kn.norm_add_norm,
            &[a, w1, x, w2, h, Arg::u32(n), Arg::f32(eps1), Arg::f32(eps2)],
            [t, 1, 1],
            [NORM_THREADS, 1, 1],
        );
    }

    /// Runs `ids` at positions cache.len() .., appends their K/V to the cache, and returns float32
    /// logits: for every token if `all`, else for the last one only. Runs in chunks of CHUNK.
    pub fn forward(&self, ids: &[u32], cache: &mut Cache, all: bool) -> Result<Vec<f32>> {
        self.forward_tap(ids, cache, all, None)
    }

    /// forward, with a tap reading the hidden states.
    pub fn forward_tap(&self, ids: &[u32], cache: &mut Cache, all: bool, mut tap: Option<&mut dyn Tap<Muse>>) -> Result<Vec<f32>> {
        if ids.is_empty() || cache.len() + ids.len() > cache.max_len {
            bail!("{} tokens don't fit: the cache holds {} of {}", ids.len(), cache.len(), cache.max_len);
        }
        let mut out = vec![];
        let chunks: Vec<&[u32]> = ids.chunks(self.chunk).collect();
        for (i, chunk) in chunks.iter().enumerate() {
            let logits = self.forward_chunk(chunk, cache, all, reborrow(&mut tap))?; // not `all`: the chunk's last row
            if all {
                out.extend(logits);
            } else if i + 1 == chunks.len() {
                out = logits;
            }
        }
        Ok(out)
    }

    fn forward_chunk(&self, ids: &[u32], cache: &mut Cache, all: bool, mut tap: Option<&mut dyn Tap<Muse>>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let t = ids.len();
        let (hid, inter, d) = (c.hidden_size, c.intermediate_size, c.head_dim);
        let (hd, kv) = (c.num_heads * d, c.num_kv_heads * d);
        let pos0 = cache.len() as i32;
        let kvi = cache.kv.index();
        let rows_out = if all { t } else { 1 };
        let mut s = self.scratch(t, rows_out);
        s.ids.as_mut_slice().iter_mut().zip(ids).for_each(|(a, &b)| *a = b as i32);
        let kn = &self.kn;
        let longest = |l: &Layer| l.window.map_or(cache.len() + t, |w| w.min(cache.len() + t));
        let splits = self.layers.iter().map(|l| self.attn.splits(t, longest(l))).max().unwrap_or(1);
        let partials = self.attn.partials(&self.gpu, t, splits);
        let read = tap.as_ref().is_some_and(|tp| tp.wants(pos0 as usize, t));
        let mut b = self.gpu.batch();
        b.groups(
            &kn.embed,
            &[self.embed.codes.arg(), self.embed.scales.arg(), self.embed.offsets.arg(), s.ids.arg(), s.x.arg(),
              Arg::u32(hid as u32), Arg::f32(c.rms_norm_eps)],
            [t, 1, 1],
            [NORM_THREADS, 1, 1],
        );
        self.cut(&mut b, "embed")?;
        let fuse = self.fuse_norms;
        for (i, l) in self.layers.iter().enumerate() {
            if !fuse || i == 0 {
                // (fused, the previous layer's last kernel wrote h)
                self.norm(&mut b, &kn.norm_centered, s.x.arg(), l.input_norm.arg(), s.h.arg(), hid, c.rms_norm_eps, t);
                self.cut(&mut b, "norms")?;
            }
            self.qmv_many(&mut b, &[(&l.q, s.q.arg()), (&l.k, s.k.arg()), (&l.v, s.v.arg()), (&l.gate, s.g.arg())], s.h.arg(), t);
            self.cut(&mut b, "matmul q k v gate")?;
            if fuse {
                b.groups(
                    &kn.qk_store[kvi],
                    &[s.q.arg(), s.k.arg(), s.v.arg(), cache.k[i].arg(), cache.v[i].arg(), Arg::u32(c.num_heads as u32),
                      Arg::u32(c.num_kv_heads as u32), Arg::u32(t as u32), Arg::f32(c.rms_norm_eps), Arg::f32(c.qk_scale),
                      Arg::f32(1.0), Arg::f32(l.theta), Arg::i32(pos0), Arg::u32(cache.ring[i] as u32)],
                    [t * (c.num_heads + c.num_kv_heads), 1, 1],
                    [32, 1, 1],
                );
                self.cut(&mut b, "q/k norm + rope + kv store")?;
            } else {
                for (buf, heads, mult) in [(&s.q, c.num_heads, c.qk_scale), (&s.k, c.num_kv_heads, 1.0)] {
                    b.groups(
                        &kn.qk,
                        &[buf.arg(), Arg::u32(heads as u32), Arg::f32(c.rms_norm_eps), Arg::f32(mult), Arg::f32(l.theta), Arg::i32(pos0)],
                        [t * heads, 1, 1],
                        [32, 1, 1],
                    );
                }
                self.cut(&mut b, "q/k norm + rope")?;
                b.threads(
                    &kn.kv_store[kvi],
                    &[s.k.arg(), s.v.arg(), cache.k[i].arg(), cache.v[i].arg(), Arg::u32((t * kv) as u32), Arg::u32(kv as u32),
                      Arg::i32(pos0), Arg::u32(cache.ring[i] as u32)],
                    [t * kv, 1, 1],
                    [256, 1, 1],
                );
                self.cut(&mut b, "kv store")?;
            }
            self.attn.encode(
                &mut b, cache.kv, s.q.arg(), cache.k[i].arg(), cache.v[i].arg(), s.o.arg(), &partials, t,
                pos0 as usize, l.window, cache.ring[i], None,
            );
            self.cut(&mut b, if l.window.is_some() { "attention (window)" } else { "attention (global)" })?;
            b.threads(&kn.gate_mul, &[s.o.arg(), s.g.arg(), Arg::u32((t * hd) as u32)], [t * hd, 1, 1], [256, 1, 1]);
            self.cut(&mut b, "elementwise")?;
            self.qmv(&mut b, &l.o, s.o.arg(), s.a.arg(), t);
            self.cut(&mut b, "matmul o")?;
            if fuse {
                self.add_norm(
                    &mut b, s.a.arg(), l.post_attn_norm.arg(), c.post_norm_eps, s.x.arg(), l.pre_ff_norm.arg(), c.rms_norm_eps,
                    s.h.arg(), t,
                );
            } else {
                self.norm(&mut b, &kn.norm_centered_add, s.a.arg(), l.post_attn_norm.arg(), s.x.arg(), hid, c.post_norm_eps, t);
                self.norm(&mut b, &kn.norm_centered, s.x.arg(), l.pre_ff_norm.arg(), s.h.arg(), hid, c.rms_norm_eps, t);
            }
            self.cut(&mut b, "norms")?;
            self.qmv_many(&mut b, &[(&l.mlp_gate, s.m1.arg()), (&l.up, s.m2.arg())], s.h.arg(), t);
            self.cut(&mut b, "matmul mlp gate up")?;
            b.threads(&kn.swiglu, &[s.m1.arg(), s.m2.arg(), Arg::u32((t * inter) as u32)], [t * inter, 1, 1], [256, 1, 1]);
            self.cut(&mut b, "elementwise")?;
            self.qmv(&mut b, &l.down, s.m1.arg(), s.a.arg(), t);
            self.cut(&mut b, "matmul mlp down")?;
            // fused, with the next layer's input norm (the last layer's output goes to norm_scaled,
            // on the rows that need logits only)
            match self.layers.get(i + 1).filter(|_| fuse) {
                Some(next) => self.add_norm(
                    &mut b, s.a.arg(), l.post_ff_norm.arg(), c.post_norm_eps, s.x.arg(), next.input_norm.arg(), c.rms_norm_eps,
                    s.h.arg(), t,
                ),
                None => self.norm(&mut b, &kn.norm_centered_add, s.a.arg(), l.post_ff_norm.arg(), s.x.arg(), hid, c.post_norm_eps, t),
            }
            self.cut(&mut b, "norms")?;
            if let Some(tp) = tap.as_ref().filter(|_| read) {
                if let Some(j) = tp.layers().iter().position(|&x| x == i) {
                    let stride = tp.layers().len() * hid;
                    b.threads(
                        &kn.copy_cols,
                        &[s.x.arg(), tp.buffer().arg_at(j * hid), Arg::u32(hid as u32), Arg::u32(stride as u32), Arg::u32((t * hid) as u32)],
                        [t * hid, 1, 1],
                        [256, 1, 1],
                    );
                    // the copy is the drafter's work: profiled with its context
                    self.cut(&mut b, "drafter context")?;
                }
            }
        }
        let first = t - rows_out;
        self.norm(&mut b, &kn.norm_scaled, s.x.arg_at(first * hid), self.norm.arg(), s.h.arg(), hid, c.rms_norm_eps, rows_out);
        self.cut(&mut b, "norms")?;
        self.qmv(&mut b, &self.lm_head, s.h.arg(), s.logits.arg(), rows_out);
        self.cut(&mut b, "lm_head")?;
        let n = rows_out * c.vocab_size;
        b.threads(
            &kn.softcap,
            &[s.logits.arg(), Arg::u32(n as u32), Arg::f32(c.softcap), Arg::f32(c.output_multiplier)],
            [n, 1, 1],
            [256, 1, 1],
        );
        let _ = &kn.norm_plain;
        self.cut(&mut b, "elementwise")?;
        if let Some(tp) = tap.as_deref_mut().filter(|_| read) {
            tp.encode(self, &mut b, pos0 as usize, t);
        }
        self.cut(&mut b, "drafter context")?;
        let gpu = b.run()?;
        let total = &self.gpu_seconds;
        let _ = total.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |x| {
            Some((f64::from_bits(x) + gpu).to_bits())
        });
        cache.tokens.extend_from_slice(ids);
        if let Some(tp) = tap {
            tp.ran(pos0 as usize, ids, read);
        }
        Ok(s.logits.to_vec())
    }
}

/// Profiling only (Muse::profile, Drafter::profile): with a profile, runs what `b` holds as a
/// command buffer of its own, adds its GPU seconds and dispatches to `kind`, and leaves `b` a new,
/// empty batch. Without one it does nothing: the work stays in one command buffer, in order.
pub(crate) fn profile_cut(
    gpu: &Gpu,
    profile: Option<&std::sync::Mutex<Vec<(&'static str, f64, usize)>>>,
    b: &mut Batch,
    kind: &'static str,
) -> Result<()> {
    if let Some(p) = profile {
        let done = std::mem::replace(b, gpu.batch());
        let n = done.dispatches;
        let t = done.run()?;
        let mut p = p.lock().unwrap();
        match p.iter_mut().find(|(k, _, _)| *k == kind) {
            Some(e) => {
                e.1 += t;
                e.2 += n;
            }
            None => p.push((kind, t, n)),
        }
    }
    Ok(())
}

/// The tap for one more call, keeping it for the next.
fn reborrow<'s>(tap: &'s mut Option<&mut dyn Tap<Muse>>) -> Option<&'s mut dyn Tap<Muse>> {
    match tap {
        Some(t) => {
            let t: &'s mut dyn Tap<Muse> = &mut **t;
            Some(t)
        }
        None => None,
    }
}

/// The tokens of `ids` a prefill keeps from a cache holding `tokens`, before the ring check: their
/// common prefix, less one (at least one token runs, for its logits).
fn common_keep(tokens: &[u32], ids: &[u32]) -> usize {
    tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1))
}

/// common_keep, if the sliding-window rings (min_ring slots) still hold the window before it;
/// None: the cache must go back to its checkpoint or start over.
fn common_reachable(tokens: &[u32], ids: &[u32], min_ring: usize, window: usize) -> Option<usize> {
    let keep = common_keep(tokens, ids);
    let oldest = tokens.len().saturating_sub(min_ring); // oldest position still in every ring
    ((keep + 1).saturating_sub(window) >= oldest).then_some(keep)
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

/// Muse's cache as arani_core's sequence state: each method is Cache's own, and `commit` is
/// `truncate` (a speculative step writes at most a chunk past what it keeps).
impl arani_core::SeqState for Cache {
    type Snap = Snapshot;

    fn len(&self) -> usize {
        Cache::len(self)
    }
    fn max_len(&self) -> usize {
        self.max_len
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn bytes(&self) -> usize {
        Cache::bytes(self)
    }
    fn checkpoint(&mut self) {
        Cache::checkpoint(self)
    }
    fn commit(&mut self, keep: usize) {
        self.truncate(keep)
    }
    fn snapshot(&self) -> Snapshot {
        Cache::snapshot(self)
    }
    fn restore(&mut self, s: &Snapshot) -> Result<()> {
        Cache::restore(self, s)
    }
}

/// Muse as arani_core's model: each method calls Muse's own (prefill is prefill_tap, forward is
/// forward_tap), so the code path is the same.
impl arani_core::Model for Muse {
    type State = Cache;

    fn name(&self) -> &str {
        "muse"
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab_size
    }
    fn eos(&self) -> &[u32] {
        &self.cfg.eos_token_ids
    }
    fn chunk(&self) -> usize {
        self.chunk
    }
    fn new_state(&self, max_len: usize, kv: KvType) -> Cache {
        self.new_cache(max_len, kv)
    }
    fn reusable(&self, st: &Cache, ids: &[u32]) -> usize {
        Muse::reusable(self, st, ids)
    }
    fn reusable_from(&self, s: &Snapshot, ids: &[u32]) -> usize {
        Muse::reusable_from(self, s, ids)
    }
    fn prefill(&self, st: &mut Cache, ids: &[u32], tap: Option<&mut dyn Tap<Muse>>) -> Result<(Vec<f32>, usize)> {
        self.prefill_tap(st, ids, tap)
    }
    fn forward(&self, ids: &[u32], st: &mut Cache, all: bool, tap: Option<&mut dyn Tap<Muse>>) -> Result<Vec<f32>> {
        self.forward_tap(ids, st, all, tap)
    }
    fn gpu_seconds(&self) -> f64 {
        Muse::gpu_seconds(self)
    }
    fn weight_bytes(&self) -> usize {
        Muse::weight_bytes(self)
    }
    fn mapped_bytes(&self) -> usize {
        Muse::mapped_bytes(self)
    }
    fn derived_bytes(&self) -> usize {
        Muse::derived_bytes(self)
    }
}
