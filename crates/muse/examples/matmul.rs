//! 4-bit matmul throughput on Muse's MLP shape (6656 -> 19968) for a prefill chunk: MLX's 32-row
//! tiles with float32, half and bfloat16 activations, and ours. Random weights; min of 10 runs.
//!
//!     cargo run --release -p muse --example matmul [rows, default 512]

use std::time::Instant;

use muse::mlx::{qmm_16bit, MlxMatmul};
use mtl::{Arg, Gpu};

fn main() -> anyhow::Result<()> {
    let t: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(512);
    let (n, k) = (19968usize, 6656usize);
    let gpu = Gpu::new()?;
    let mut seed = 1u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let codes: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
    let g = n * k / 256;
    let scales: Vec<f32> = (0..g).map(|_| 0.01 + (rnd() % 100) as f32 * 1e-4).collect();
    let biases: Vec<f32> = scales.iter().map(|s| -8.0 * s).collect();
    let x: Vec<f32> = (0..t * k).map(|_| (rnd() % 2000) as f32 / 1000.0 - 1.0).collect();
    let cb = gpu.buffer(&codes);
    let flops = 2.0 * (t * n * k) as f64;
    let time = |f: &dyn Fn(&mut mtl::Batch)| -> anyhow::Result<f64> {
        let mut best = f64::MAX;
        for _ in 0..10 {
            let mut b = gpu.batch();
            f(&mut b);
            let t0 = Instant::now();
            let gt = b.run()?;
            best = best.min(gt.min(t0.elapsed().as_secs_f64()));
        }
        Ok(best)
    };
    let report = |name: &str, s: f64| println!("  {name:28} {:7.2} ms  {:5.2} TFLOPS", s * 1e3, flops / s / 1e12);
    println!("{t} rows x {k} -> {n}");

    let mlx = MlxMatmul::new(&gpu)?;
    let (sb, bb, xb, y) = (gpu.buffer(&scales), gpu.buffer(&biases), gpu.buffer(&x), gpu.zeros::<f32>(t * n));
    report("MLX qmm_t float32", time(&|b| mlx.encode(b, cb.arg(), sb.arg(), bb.arg(), xb.arg(), y.arg(), n, k, t, true))?);

    for ty in ["half", "bf16"] {
        let p = qmm_16bit(&gpu, ty)?;
        let to16 = |v: &[f32]| -> Vec<u16> {
            v.iter().map(|&f| if ty == "half" { half::f16::from_f32(f).to_bits() } else { half::bf16::from_f32(f).to_bits() }).collect()
        };
        let (s16, b16, x16) = (gpu.buffer(&to16(&scales)), gpu.buffer(&to16(&biases)), gpu.buffer(&to16(&x)));
        let y16 = gpu.zeros::<u16>(t * n);
        let unused: Vec<Arg> = (0..8).map(|_| Arg::Bytes(vec![0; 8])).collect();
        let s = time(&|b| {
            let mut args = vec![cb.arg(), s16.arg(), b16.arg(), x16.arg(), y16.arg(), Arg::i32(k as i32), Arg::i32(n as i32), Arg::i32(t as i32)];
            args.extend(unused.iter().cloned());
            b.groups(&p, &args, [n.div_ceil(32), t.div_ceil(32), 1], [128, 1, 1]);
        })?;
        report(&format!("MLX qmm_t {ty}"), s);
    }
    Ok(())
}
