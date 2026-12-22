//! Attention over the ring-buffer KV cache (attention.metal): the naive reference kernel; v5, the
//! Python engine's matrix-unit kernel, with the keys split across threadgroups when there are few
//! tokens (decode) and merged by a second pass; and attn_prefill, v5 for blocks of tokens, which
//! reads each key once per block rather than once per token.

use anyhow::Result;
use mtl::{Arg, Batch, Buffer, Gpu, Pipeline};

use crate::model::KvType;

pub const SRC: &str = include_str!("attention.metal");
/// v5 splits the keys until about this many threadgroups run, each with at least MIN_KEYS keys
/// (the Python engine's defaults, measured on an M4 Pro)
const TARGET_THREADGROUPS: usize = 160;
const MIN_KEYS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    Naive,
    V5,
    /// v5 below PREFILL_MIN_TOKENS tokens, attn_prefill from there. Not faster than v5 on an M4
    /// Pro (README, "Prefill attention: a negative result"), so not the default.
    Blocked,
}

/// forwards of at least this many tokens use attn_prefill (with AttnKind::Blocked)
pub const PREFILL_MIN_TOKENS: usize = 32;

pub struct Attention {
    pub kind: AttnKind,
    heads: usize,
    kv_heads: usize,
    d: usize,
    naive: [Pipeline; 2], // by KvType
    v5: [Pipeline; 2],
    v5_partial: [Pipeline; 2],
    merge: Pipeline,
    prefill: [Pipeline; 2],
    simd_groups: usize,
    /// attn_prefill's tokens per threadgroup, and its SIMD groups
    pub block_tokens: usize,
    prefill_groups: usize,
}

/// Scratch for v5's per-split partials, sized for `tokens x heads x splits`.
pub struct Partials {
    acc: Buffer<f32>,
    m: Buffer<f32>,
    l: Buffer<f32>,
    rows: usize, // tokens x heads x splits it holds
}

impl Attention {
    pub fn new(gpu: &Gpu, heads: usize, kv_heads: usize, d: usize) -> Result<Self> {
        // about 64 rows (8 SIMD groups) per threadgroup: 4 tokens of Muse's 16 heads per KV head
        Self::with_block(gpu, heads, kv_heads, d, 64usize.div_ceil(heads / kv_heads).max(1))
    }

    /// With attn_prefill taking `tq` tokens per threadgroup.
    pub fn with_block(gpu: &Gpu, heads: usize, kv_heads: usize, d: usize, tq: usize) -> Result<Self> {
        let prefill_groups = (tq * heads / kv_heads).div_ceil(8);
        let row_tiles = (heads / kv_heads).div_ceil(8);
        let simd_groups = row_tiles * 1.max(2 / row_tiles); // the Python engine's choice: 2 SIMD groups
        let p = |f: &str, kv: KvType, partial: bool| {
            gpu.pipeline(
                SRC,
                f,
                &[
                    ("D", d.to_string()),
                    ("H", heads.to_string()),
                    ("KVH", kv_heads.to_string()),
                    ("KVT", kv.msl().to_string()),
                    ("NSG", simd_groups.to_string()),
                    ("PARTIAL", u8::from(partial).to_string()),
                    ("TQ", tq.to_string()),
                    // keys per staged tile: K and V as stored, in 16 KB of threadgroup memory
                    ("KT", (if kv == KvType::BF16 { 32 } else { 16 }).to_string()),
                    ("NSGP", prefill_groups.to_string()),
                ],
            )
        };
        let both = |f: &str, partial: bool| -> Result<[Pipeline; 2]> { Ok([p(f, KvType::F32, partial)?, p(f, KvType::BF16, partial)?]) };
        Ok(Self {
            kind: AttnKind::V5,
            prefill: both("attn_prefill", false)?,
            block_tokens: tq,
            prefill_groups,
            heads,
            kv_heads,
            d,
            naive: both("attn", false)?,
            v5: both("attn_v5", false)?,
            v5_partial: both("attn_v5", true)?,
            merge: p("attn_merge", KvType::F32, false)?,
            simd_groups,
        })
    }

    /// v5's number of splits for `t` tokens whose longest row has `keys` keys.
    pub fn splits(&self, t: usize, keys: usize) -> usize {
        if self.kind == AttnKind::Naive {
            return 1;
        }
        TARGET_THREADGROUPS.div_ceil(t * self.kv_heads).min(keys / MIN_KEYS).max(1)
    }

    pub fn partials(&self, gpu: &Gpu, t: usize, splits: usize) -> Partials {
        let rows = if splits > 1 { t * self.heads * splits } else { 1 };
        Partials { acc: gpu.zeros(rows * self.d), m: gpu.zeros(rows), l: gpu.zeros(rows), rows }
    }

    /// Encodes attention for q [t, H, D] at positions pos0 .. into out [t, H, D]. `splits`: v5's
    /// key splits (None: the default for these sizes).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        b: &mut Batch,
        kv: KvType,
        q: Arg,
        kc: Arg,
        vc: Arg,
        out: Arg,
        part: &Partials,
        t: usize,
        pos0: usize,
        window: Option<usize>,
        ring: usize,
        splits: Option<usize>,
    ) {
        let scale = Arg::f32((self.d as f32).powf(-0.5));
        let (pos, win, ring) = (Arg::i32(pos0 as i32), Arg::i32(window.unwrap_or(0) as i32), Arg::u32(ring as u32));
        let k = kv as usize;
        if self.kind == AttnKind::Naive {
            b.groups(
                &self.naive[k],
                &[q, kc, vc, out, Arg::u32(self.heads as u32), Arg::u32(self.kv_heads as u32), pos, win, scale, ring],
                [t * self.heads, 1, 1],
                [32, 1, 1],
            );
            return;
        }
        if self.kind == AttnKind::Blocked && t >= PREFILL_MIN_TOKENS && splits.is_none() {
            b.groups(
                &self.prefill[k],
                &[q, kc, vc, out, pos, win, scale, ring, Arg::u32(t as u32)],
                [t.div_ceil(self.block_tokens) * self.kv_heads, 1, 1],
                [self.prefill_groups * 32, 1, 1],
            );
            return;
        }
        let keys = window.map_or(pos0 + t, |w| w.min(pos0 + t));
        let ns = splits.unwrap_or_else(|| self.splits(t, keys));
        let grid = [t * self.kv_heads * ns, 1, 1];
        let threads = [self.simd_groups * 32, 1, 1];
        if ns == 1 {
            b.groups(&self.v5[k], &[q, kc, vc, out.clone(), out.clone(), out, pos, win, scale, ring, Arg::u32(1)], grid, threads);
            return;
        }
        assert!(t * self.heads * ns <= part.rows, "v5 partials hold {} rows, need {}", part.rows, t * self.heads * ns);
        let (acc, m, l) = (part.acc.arg(), part.m.arg(), part.l.arg());
        b.groups(&self.v5_partial[k], &[q, kc, vc, acc, m, l, pos, win, scale, ring, Arg::u32(ns as u32)], grid, threads);
        let (acc, m, l) = (part.acc.arg(), part.m.arg(), part.l.arg());
        b.groups(&self.merge, &[acc, m, l, out, Arg::u32(ns as u32)], [t * self.heads, 1, 1], [32, 1, 1]);
    }
}
