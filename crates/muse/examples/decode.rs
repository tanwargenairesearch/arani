//! Where a decode step's time goes, on real Muse with a bf16 KV cache (contexts faked, as in
//! examples/speed.rs):
//! - wall time against GPU time per token;
//! - GPU time and dispatches by kind of kernel (Muse::profile: each kind in its own command
//!   buffer), with each matmul's bandwidth against the M4 Pro's 273 GB/s;
//! - what one dispatch costs in a serial compute encoder, on its own.
//!
//!     cargo run --release -p muse --example decode -- $MUSE_DIR [contexts, default 1024,32768,131072]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use muse::{KvType, Muse};

const PEAK: f64 = 273e9; // M4 Pro memory bandwidth, bytes/s
const STEPS: usize = 16;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: decode MUSE_DIR [contexts]"));
    let contexts: Vec<usize> =
        args.next().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![1024, 32768, 131072]);
    let gpu = Arc::new(mtl::Gpu::new()?);
    let mut m = Muse::load(gpu.clone(), &dir)?;
    let c = m.cfg.clone();
    let (hid, inter, hd, kv) = (c.hidden_size, c.intermediate_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    // bytes a token reads per matmul kind: 4-bit codes plus a float32 scale and bias per 256
    let per_weight = 0.5 + 8.0 / 256.0;
    let bytes = |kind: &str| -> f64 {
        let w = match kind {
            "matmul q k v gate" => hid * (2 * hd + 2 * kv) * c.num_layers,
            "matmul o" => hd * hid * c.num_layers,
            "matmul mlp gate up" => 2 * hid * inter * c.num_layers,
            "matmul mlp down" => inter * hid * c.num_layers,
            "lm_head" => hid * c.vocab_size,
            _ => return 0.0,
        };
        w as f64 * per_weight
    };
    let all: f64 = ["matmul q k v gate", "matmul o", "matmul mlp gate up", "matmul mlp down", "lm_head"].iter().map(|k| bytes(k)).sum();
    println!("a token reads {:.2} GB of weights: {:.1} ms at {:.0} GB/s", all / 1e9, all / PEAK * 1e3, PEAK / 1e9);

    for &ctx in &contexts {
        let mut cache = m.new_cache(ctx + STEPS + 4, KvType::BF16);
        cache.tokens = vec![0; ctx];
        m.profile = None;
        m.forward(&[1], &mut cache, false)?; // warm up
        let (t0, g0) = (Instant::now(), m.gpu_seconds());
        for _ in 0..STEPS {
            m.forward(&[1], &mut cache, false)?;
        }
        let (wall, gpu_t) = (t0.elapsed().as_secs_f64() / STEPS as f64, (m.gpu_seconds() - g0) / STEPS as f64);
        m.profile = Some(Mutex::new(vec![]));
        m.forward(&[1], &mut cache, false)?;
        let p = m.profile.take().unwrap().into_inner().unwrap();
        let total: f64 = p.iter().map(|x| x.1).sum();
        let n: usize = p.iter().map(|x| x.2).sum();
        println!("\ndecode after {ctx}: {:.2} ms/token wall, {:.2} ms GPU ({:.2} ms not on the GPU)", wall * 1e3, gpu_t * 1e3, (wall - gpu_t) * 1e3);
        println!("  profiled: {:.2} ms of GPU time in {n} dispatches", total * 1e3);
        for (kind, s, d) in &p {
            if *d == 0 {
                continue;
            }
            let b = bytes(kind);
            let rate = if b > 0.0 { format!("{:5.0} GB/s ({:3.0}% of peak)", b / s / 1e9, 100.0 * b / s / PEAK) } else { String::new() };
            println!("  {kind:20} {:7.2} ms {:5.1}%  {d:5} dispatches  {rate}", s * 1e3, 100.0 * s / total);
        }
    }

    // a dispatch on its own: N tiny dependent kernels in one serial command buffer
    let src = "kernel void tick(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0) x[0] += 1.0f; }\n\
               kernel void wide(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i] * 0.5f + 1.0f; }";
    let (tick, wide) = (gpu.pipeline(src, "tick", &[])?, gpu.pipeline(src, "wide", &[])?);
    let x = gpu.zeros::<f32>(1 << 16);
    println!();
    for (name, p, threads) in [("1 threadgroup", &tick, 32usize), ("6656 threads", &wide, 6656)] {
        let time = |n: usize| -> anyhow::Result<f64> {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut b = gpu.batch();
                for _ in 0..n {
                    b.threads(p, &[x.arg()], [threads, 1, 1], [32.min(threads), 1, 1]);
                }
                best = best.min(b.run()?);
            }
            Ok(best)
        };
        let (one, many) = (time(1)?, time(1001)?);
        println!("a serial dispatch, {name}: {:.2} µs of GPU time each", (many - one) / 1000.0 * 1e6);
    }
    Ok(())
}
