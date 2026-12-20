//! Prefill attention on Muse's shapes (32 query heads, 2 KV heads, head_dim 128, bf16 cache): v5
//! (a threadgroup per token) against attn_prefill (a threadgroup per block of tokens), for one
//! 512-token chunk. Random data; GPU time, fastest of 7 runs.
//!
//!     cargo run --release -p muse --example attention

use mtl::{bf16, Gpu};
use muse::{AttnKind, Attention, KvType};

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let (h, kvh, d, t) = (32usize, 2usize, 128usize, 512usize);
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    };
    let q: Vec<f32> = (0..t * h * d).map(|_| rnd() * 3.0).collect();
    let qb = gpu.buffer(&q);
    let out = gpu.zeros::<f32>(t * h * d);
    // (label, keys before the chunk, window, ring)
    let cases = [("global, after 16k", 16384usize, None, 16384 + t), ("global, after 128k", 131072, None, 131072 + t),
                 ("window 2048, after 128k", 131072, Some(2048usize), 2048 + t)];
    for (label, pos0, window, ring) in cases {
        let kv: Vec<bf16> = (0..ring * kvh * d).map(|_| bf16::from_f32(rnd())).collect();
        let (kb, vb) = (gpu.buffer(&kv), gpu.buffer(&kv));
        let keys = window.map_or(pos0 + t, |w| w.min(pos0 + t)) as f64;
        let flops = 4.0 * (t * h * d) as f64 * keys; // QK and PV, roughly (the causal part is small)
        println!("{label}:");
        for (name, kind, tq) in [("v5", AttnKind::V5, 4), ("blocked, 2 tokens", AttnKind::Blocked, 2),
                                 ("blocked, 4 tokens", AttnKind::Blocked, 4), ("blocked, 8 tokens", AttnKind::Blocked, 8)] {
            let mut a = Attention::with_block(&gpu, h, kvh, d, tq)?;
            a.kind = kind;
            let part = a.partials(&gpu, t, 1);
            let mut best = f64::MAX;
            for _ in 0..7 {
                let mut b = gpu.batch();
                a.encode(&mut b, KvType::BF16, qb.arg(), kb.arg(), vb.arg(), out.arg(), &part, t, pos0, window, ring, None);
                best = best.min(b.run()?);
            }
            println!("  {name:18} {:8.2} ms  {:5.2} TFLOPS", best * 1e3, flops / best / 1e12);
        }
    }
    Ok(())
}
