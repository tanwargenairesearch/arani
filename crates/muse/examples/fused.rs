//! Phase C item 2's gate: the 8-row small-batch matmuls that read the same input, one dispatch
//! per matrix against one dispatch for all of them, at Muse's shapes (52 layers: q 4096, k 256,
//! v 256, gate 4096 of 6656; MLP gate and up 19968 of 6656) and the drafter's (5 layers: q 4096,
//! k 1024, v 1024; gate and up 19968). Random weights, 8 distinct sets cycled so every layer reads
//! its weights from memory; one command buffer per pass; min and median of 10 passes.
//!
//!     cargo run --release -p muse --example fused [rows, default 8]

use std::time::Instant;

use muse::mlx::scales_and_biases;
use muse::smallbatch::SmallBatch;
use mtl::{f16, Buffer, Gpu};

struct Mat {
    codes: Buffer<u8>,
    scales: Buffer<f32>,
    biases: Buffer<f32>,
    y: Buffer<f32>,
    n: usize,
}

fn main() -> anyhow::Result<()> {
    let t: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(8);
    let k = 6656usize;
    let gpu = Gpu::new()?;
    let sb = SmallBatch::new(&gpu, 256)?;
    let mut seed = 7u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut mat = |n: usize| -> Mat {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let g = n * k / 256;
        let scales: Vec<f16> = (0..g).map(|_| f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4)).collect();
        let offsets: Vec<f16> = (0..g).map(|_| f16::from_f32(-8.0)).collect();
        let (s, b) = scales_and_biases(&scales, &offsets);
        Mat { codes: gpu.buffer(&codes), scales: gpu.buffer(&s), biases: gpu.buffer(&b), y: gpu.zeros(t * n), n }
    };
    let x: Vec<f32> = (0..t * k).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
    let xb = gpu.buffer(&x);
    const SETS: usize = 8;
    let groups: [(&str, usize, Vec<usize>); 4] = [
        ("Muse q|k|v|gate", 52, vec![4096, 256, 256, 4096]),
        ("Muse MLP gate|up", 52, vec![19968, 19968]),
        ("drafter q|k|v", 5, vec![4096, 1024, 1024]),
        ("drafter MLP gate|up", 5, vec![19968, 19968]),
    ];
    println!("{t} rows; ms per pass over the layers (min / median of 10), separate dispatches -> one");
    for (name, layers, ns) in groups {
        let sets: Vec<Vec<Mat>> = (0..SETS.min(layers)).map(|_| ns.iter().map(|&n| mat(n)).collect()).collect();
        let pass = |fused: bool| -> anyhow::Result<f64> {
            let mut b = gpu.batch();
            for l in 0..layers {
                let ms = &sets[l % sets.len()];
                if fused {
                    let args: Vec<_> = ms.iter().map(|m| (m.codes.arg(), m.scales.arg(), m.biases.arg(), m.y.arg(), m.n)).collect();
                    sb.encode_many(&mut b, &args, xb.arg(), k, t);
                } else {
                    for m in ms {
                        sb.encode(&mut b, m.codes.arg(), m.scales.arg(), m.biases.arg(), xb.arg(), m.y.arg(), m.n, k, t);
                    }
                }
            }
            let t0 = Instant::now();
            b.run()?;
            Ok(t0.elapsed().as_secs_f64() * 1e3)
        };
        let stats = |fused: bool| -> anyhow::Result<(f64, f64)> {
            pass(fused)?; // warm-up
            let mut v: Vec<f64> = (0..10).map(|_| pass(fused)).collect::<anyhow::Result<_>>()?;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Ok((v[0], v[5]))
        };
        // interleave so drift hits both
        let (s1, f1, s2, f2) = (stats(false)?, stats(true)?, stats(false)?, stats(true)?);
        let (s, f) = ((s1.0.min(s2.0), (s1.1 + s2.1) / 2.0), (f1.0.min(f2.0), (f1.1 + f2.1) / 2.0));
        let bytes: usize = ns.iter().map(|n| n * k / 2 + n * k / 256 * 8).sum::<usize>() * layers;
        println!(
            "{name:22} separate {:7.2} / {:7.2}   one {:7.2} / {:7.2}   saves {:5.2} ms ({:+.1}%), {:.0} GB/s -> {:.0} GB/s",
            s.0,
            s.1,
            f.0,
            f.1,
            s.1 - f.1,
            100.0 * (f.1 / s.1 - 1.0),
            bytes as f64 / s.1 / 1e6,
            bytes as f64 / f.1 / 1e6
        );
    }
    Ok(())
}
