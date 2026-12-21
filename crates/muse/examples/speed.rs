//! Prefill and decode speed of the Rust engine on real Muse, bf16 KV cache, our matmul kernels
//! against MLX's (vendored). Wall time per forward, and the GPU's share of it.
//!
//!     cargo run --release -p muse --example speed -- $MUSE_DIR [contexts, default 1024,16384,65536,131072]
//!
//! Decode and long-context prefill fake the cache's length (zeros as K/V): attention's work
//! depends only on how many keys there are, and this avoids prefilling 128k tokens first.
//! MUSE_FUSE_NORMS=0 turns off Muse::fuse_norms; MUSE_QMV16=0 turns off Muse::qmv16.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use muse::{KvType, Matmul, Muse, Prefill};

/// Wall and GPU seconds of `f`.
fn timed(m: &Muse, f: impl FnOnce()) -> (f64, f64) {
    let (t0, g0) = (Instant::now(), m.gpu_seconds());
    f();
    (t0.elapsed().as_secs_f64(), m.gpu_seconds() - g0)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: speed MUSE_DIR [contexts]"));
    let contexts: Vec<usize> = args
        .next()
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1024, 16384, 65536, 131072]);
    let t0 = Instant::now();
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    m.fuse_norms = std::env::var("MUSE_FUSE_NORMS").map_or(true, |v| v != "0");
    m.qmv16 = std::env::var("MUSE_QMV16").map_or(true, |v| v != "0");
    println!("fuse_norms {}, qmv16 {}", m.fuse_norms, m.qmv16);
    println!("loaded {:.1} GB in {:.1}s", m.weight_bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
    let ids: Vec<u32> = (0..2048u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let paths = [("ours qmm", Matmul::Ours, Prefill::F32), ("mlx", Matmul::Mlx, Prefill::F32), ("mlx f16", Matmul::Mlx, Prefill::F16)];

    println!("\nprefill 2048 tokens from an empty cache (chunks of {})", m.chunk);
    for &(name, mm, p) in &paths {
        (m.matmul, m.prefill) = (mm, p);
        let mut c = m.new_cache(4096, KvType::BF16);
        m.forward(&ids[..64], &mut c, false)?; // warm up
        c.tokens.clear();
        let (s, g) = timed(&m, || {
            m.forward(&ids, &mut c, false).unwrap();
        });
        println!("  {name:8}: {:6.1} tok/s ({s:.2}s, GPU {g:.2}s)", 2048.0 / s);
    }

    println!("\ndecode, one token after `context` tokens (mean of 12)");
    for &ctx in &contexts {
        for &(name, mm, _) in &paths[..2] {
            m.matmul = mm;
            let mut c = m.new_cache(ctx + 64, KvType::BF16);
            c.tokens = vec![0; ctx];
            m.forward(&[1], &mut c, false)?;
            let (s, g) = timed(&m, || {
                for _ in 0..12 {
                    m.forward(&[1], &mut c, false).unwrap();
                }
            });
            let (s, g) = (s / 12.0, g / 12.0);
            println!("  {ctx:>7} {name:8}: {:6.1} ms/token (GPU {:5.1} ms), {:5.1} tok/s", s * 1e3, g * 1e3, 1.0 / s);
        }
    }

    println!("\nprefill a {}-token chunk after `context` tokens", m.chunk);
    for &ctx in &contexts {
        for &(name, mm, p) in &paths {
            (m.matmul, m.prefill) = (mm, p);
            let mut c = m.new_cache(ctx + m.chunk, KvType::BF16);
            c.tokens = vec![0; ctx];
            let (s, g) = timed(&m, || {
                m.forward(&ids[..m.chunk], &mut c, false).unwrap();
            });
            println!("  {ctx:>7} {name:8}: {:6.1} tok/s ({s:.2}s, GPU {g:.2}s)", m.chunk as f64 / s);
        }
    }
    Ok(())
}
