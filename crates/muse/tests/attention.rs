//! v5 attention against the naive kernel (and the naive kernel against the CPU), on random data at
//! Muse's shapes and the tiny model's: decode and prefill rows, ring buffers that have wrapped,
//! sliding windows, key splits (some empty), float32 and bfloat16 caches.

use std::sync::Arc;

use mtl::{bf16, Buffer, Gpu};
use muse::{AttnKind, Attention, KvType};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

struct Case {
    heads: usize,
    kv_heads: usize,
    d: usize,
    t: usize,
    pos0: usize,
    window: Option<usize>,
    ring: usize,
}

/// q, K, V (K/V as stored in the ring: slot p % ring holds position p), with q scaled up so the
/// softmax is peaked, as trained models' are.
fn data(c: &Case, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut r = Rng(seed);
    let q = (0..c.t * c.heads * c.d).map(|_| r.f() * 3.0).collect();
    let n = c.ring * c.kv_heads * c.d;
    let k = (0..n).map(|_| r.f()).collect();
    let v = (0..n).map(|_| r.f()).collect();
    (q, k, v)
}

fn cpu(c: &Case, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let (rep, d) = (c.heads / c.kv_heads, c.d);
    let mut out = vec![0.0; q.len()];
    for t in 0..c.t {
        let l = c.pos0 + t + 1;
        let t0 = c.window.map_or(0, |w| l.saturating_sub(w));
        for h in 0..c.heads {
            let kvh = h / rep;
            let qv = &q[(t * c.heads + h) * d..][..d];
            let row = |p: usize| ((p % c.ring) * c.kv_heads + kvh) * d;
            let s: Vec<f64> = (t0..l).map(|p| (0..d).map(|i| (qv[i] * k[row(p) + i]) as f64).sum::<f64>() / (d as f64).sqrt()).collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = w.iter().sum();
            for i in 0..d {
                out[(t * c.heads + h) * d + i] = ((t0..l).zip(&w).map(|(p, w)| w * v[row(p) + i] as f64).sum::<f64>() / z) as f32;
            }
        }
    }
    out
}

fn gpu_run(gpu: &Gpu, a: &Attention, c: &Case, kv: KvType, q: &[f32], k: &[f32], v: &[f32], splits: Option<usize>) -> Vec<f32> {
    let qb = gpu.buffer(q);
    let out: Buffer<f32> = gpu.zeros(q.len());
    let keys = c.window.map_or(c.pos0 + c.t, |w| w.min(c.pos0 + c.t));
    let ns = splits.unwrap_or_else(|| a.splits(c.t, keys));
    let part = a.partials(gpu, c.t, ns);
    let mut b = gpu.batch();
    match kv {
        KvType::F32 => {
            let (kb, vb) = (gpu.buffer(k), gpu.buffer(v));
            a.encode(&mut b, kv, qb.arg(), kb.arg(), vb.arg(), out.arg(), &part, c.t, c.pos0, c.window, c.ring, splits);
            b.run().unwrap();
        }
        KvType::BF16 => {
            let cv = |x: &[f32]| gpu.buffer(&x.iter().map(|&f| bf16::from_f32(f)).collect::<Vec<_>>());
            let (kb, vb) = (cv(k), cv(v));
            a.encode(&mut b, kv, qb.arg(), kb.arg(), vb.arg(), out.arg(), &part, c.t, c.pos0, c.window, c.ring, splits);
            b.run().unwrap();
        }
    }
    out.to_vec()
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn cases() -> Vec<Case> {
    let muse = |t, pos0, window, ring| Case { heads: 32, kv_heads: 2, d: 128, t, pos0, window, ring };
    let tiny = |t, pos0, window, ring| Case { heads: 4, kv_heads: 2, d: 64, t, pos0, window, ring };
    vec![
        muse(1, 0, None, 64),              // the first token: one key
        muse(1, 4999, None, 8192),         // decode, a global layer: many splits
        muse(1, 9000, Some(2048), 2560),   // decode, a local layer whose ring has wrapped
        muse(3, 700, None, 1024),          // speculative-style rows
        muse(64, 300, None, 512),          // a prefill chunk
        muse(40, 130, Some(64), 104),      // a prefill chunk through a small window, wrapped
        muse(37, 0, None, 64),             // the first chunk: a partial block, causal from key 0
        muse(70, 2500, Some(2048), 2560),  // a local layer mid-prompt: per-row window starts
        muse(48, 9000, None, 16384),       // a global layer deep in the context
        tiny(1, 37, None, 64),
        tiny(24, 0, Some(8), 12),
        tiny(45, 20, Some(8), 53),        // blocks whose rows span several tokens (REP 2)
        tiny(5, 17, Some(8), 12),
    ]
}

#[test]
fn v5_matches_the_naive_kernel_and_both_match_the_cpu() {
    let gpu = Arc::new(Gpu::new().unwrap());
    for (i, c) in cases().iter().enumerate() {
        let mut a = Attention::new(&gpu, c.heads, c.kv_heads, c.d).unwrap();
        let (q, k, v) = data(c, i as u64 + 1);
        let want = cpu(c, &q, &k, &v);
        a.kind = AttnKind::Naive;
        let naive = gpu_run(&gpu, &a, c, KvType::F32, &q, &k, &v, None);
        assert!(max_err(&naive, &want) < 2e-5, "case {i}: naive vs cpu {}", max_err(&naive, &want));
        a.kind = AttnKind::Blocked; // attn_prefill from PREFILL_MIN_TOKENS tokens on, else v5
        for tq in [1, 3, a.block_tokens] {
            let mut ab = Attention::with_block(&gpu, c.heads, c.kv_heads, c.d, tq).unwrap();
            ab.kind = AttnKind::Blocked;
            for kv in [KvType::F32, KvType::BF16] {
                ab.kind = AttnKind::Naive;
                let reference = gpu_run(&gpu, &ab, c, kv, &q, &k, &v, None);
                ab.kind = AttnKind::Blocked;
                let got = gpu_run(&gpu, &ab, c, kv, &q, &k, &v, None);
                assert!(max_err(&got, &reference) < 2e-5, "case {i}, {kv:?}, {tq} tokens per block: blocked vs naive {}", max_err(&got, &reference));
            }
        }
        a.kind = AttnKind::V5;
        let ns = a.splits(c.t, c.window.map_or(c.pos0 + c.t, |w| w.min(c.pos0 + c.t)));
        for splits in [None, Some(1), Some(7)] {
            let got = gpu_run(&gpu, &a, c, KvType::F32, &q, &k, &v, splits);
            assert!(max_err(&got, &want) < 2e-5, "case {i} (default splits {ns}) splits {splits:?}: v5 vs cpu {}", max_err(&got, &want));
        }
        // bfloat16 cache: the same rounding in both kernels
        a.kind = AttnKind::Naive;
        let naive16 = gpu_run(&gpu, &a, c, KvType::BF16, &q, &k, &v, None);
        a.kind = AttnKind::V5;
        let v516 = gpu_run(&gpu, &a, c, KvType::BF16, &q, &k, &v, None);
        assert!(max_err(&v516, &naive16) < 2e-5, "case {i}: bf16 v5 vs naive {}", max_err(&v516, &naive16));
        assert!(max_err(&naive16, &want) > 1e-5, "case {i}: bf16 should round");
    }
}
