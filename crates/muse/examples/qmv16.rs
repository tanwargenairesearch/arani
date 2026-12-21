//! Phase C item 4b's gate: a decode row's matmuls (MLX's qmv_fast, 1 row) in three arms, at Muse's
//! shapes, 52 layers each:
//! - A: MLX's kernel from its float32 scale and bias tables, one dispatch per matrix (today);
//! - B: the same kernel from Meta's half scales and offsets (Qmv16::encode), one dispatch per matrix;
//! - C: B with q|k|v|gate (4096, 256, 256, 4096 of 6656) and the MLP's gate|up (2 x 19968 of 6656)
//!   as one dispatch each (Qmv16::encode_many), as Muse runs them with qmv16 and fuse_qkvg on.
//!
//! Then o (6656 of 4096) and down (6656 of 19968), one dispatch each in every arm, and lm_head
//! (202048 of 6656) once. Random weights, 8 distinct sets cycled so every layer reads its weights
//! from memory; the GPU time of one command buffer per pass; min and median of 10 passes, the three
//! arms interleaved twice. Every output of B and C is compared with A's bit for bit, with some
//! offsets tiny (where q + offset is not a float). The gate: the sum of the medians >= 3% under A's.
//!
//!     cargo run --release -p muse --example qmv16 [rows 1-4, default 1]

use mtl::{f16, Buffer, Gpu};
use muse::mlx::{scales_and_biases, MlxMatmul};
use muse::qmv16::Qmv16;

struct Mat {
    codes: Buffer<u8>,
    scales: Buffer<f32>,
    biases: Buffer<f32>,
    scales16: Buffer<f16>,
    offsets16: Buffer<f16>,
    /// by arm
    y: [Buffer<f32>; 3],
    n: usize,
}

const ARMS: [&str; 3] = ["A f32 tables", "B f16", "C f16 fused"];

fn main() -> anyhow::Result<()> {
    let t: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(1);
    assert!((1..=4).contains(&t), "MLX's qmv runs 1-4 rows in Muse");
    let gpu = Gpu::new()?;
    let mlx = MlxMatmul::new(&gpu)?;
    let q16 = Qmv16::new(&gpu)?;
    let mut seed = 7u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut mat = |n: usize, k: usize| -> Mat {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let g = n * k / 256;
        let s16: Vec<f16> = (0..g).map(|_| f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4)).collect();
        // near -8 like Meta's; one in 16 a tiny half of either sign (exponent field 0-7)
        let o16: Vec<f16> = (0..g)
            .map(|_| {
                let r = rnd();
                if r % 16 == 0 {
                    f16::from_bits((r >> 8) as u16 & 0x9fff)
                } else {
                    f16::from_f32(-8.0 + ((r >> 8) as u16) as f32 / 65536.0)
                }
            })
            .collect();
        let (s, b) = scales_and_biases(&s16, &o16);
        Mat {
            codes: gpu.buffer(&codes),
            scales: gpu.buffer(&s),
            biases: gpu.buffer(&b),
            scales16: gpu.buffer(&s16),
            offsets16: gpu.buffer(&o16),
            y: [gpu.zeros(t * n), gpu.zeros(t * n), gpu.zeros(t * n)],
            n,
        }
    };
    const SETS: usize = 8;
    let shapes: [(&str, usize, usize, Vec<usize>); 5] = [
        ("q|k|v|gate", 52, 6656, vec![4096, 256, 256, 4096]),
        ("o", 52, 4096, vec![6656]),
        ("MLP gate|up", 52, 6656, vec![19968, 19968]),
        ("down", 52, 19968, vec![6656]),
        ("lm_head", 1, 6656, vec![202048]),
    ];
    println!("{t} row(s); GPU ms per pass over the layers (min / median of 10), and the median's change against A");
    let mut total = [0.0f64; 3];
    let mut same = [true; 2]; // B's and C's outputs all bit-identical to A's
    for (name, layers, k, ns) in shapes {
        let sets: Vec<Vec<Mat>> = (0..SETS.min(layers)).map(|_| ns.iter().map(|&n| mat(n, k)).collect()).collect();
        let x: Vec<f32> = (0..t * k).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
        let xb = gpu.buffer(&x);
        let pass = |arm: usize| -> anyhow::Result<f64> {
            let mut b = gpu.batch();
            for l in 0..layers {
                let ms = &sets[l % sets.len()];
                if arm == 2 && ms.len() > 1 {
                    let args: Vec<_> =
                        ms.iter().map(|m| (m.codes.arg(), m.scales16.arg(), m.offsets16.arg(), m.y[2].arg(), m.n)).collect();
                    q16.encode_many(&mut b, &args, xb.arg(), k, t);
                    continue;
                }
                for m in ms {
                    let y = m.y[arm].arg();
                    match arm {
                        0 => mlx.encode(&mut b, m.codes.arg(), m.scales.arg(), m.biases.arg(), xb.arg(), y, m.n, k, t, false),
                        _ => q16.encode(&mut b, m.codes.arg(), m.scales16.arg(), m.offsets16.arg(), xb.arg(), y, m.n, k, t),
                    }
                }
            }
            Ok(b.run()? * 1e3)
        };
        let stats = |arm: usize| -> anyhow::Result<(f64, f64)> {
            pass(arm)?; // warm-up
            let mut v: Vec<f64> = (0..10).map(|_| pass(arm)).collect::<anyhow::Result<_>>()?;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Ok((v[0], v[5]))
        };
        // interleaved, so drift hits all three
        let mut runs = [[(0.0f64, 0.0f64); 2]; 3];
        for round in 0..2 {
            for (arm, r) in runs.iter_mut().enumerate() {
                r[round] = stats(arm)?;
            }
        }
        let st: Vec<(f64, f64)> = runs.iter().map(|r| (r[0].0.min(r[1].0), (r[0].1 + r[1].1) / 2.0)).collect();
        let mut line = format!("{name:12}");
        for (arm, &(min, med)) in st.iter().enumerate() {
            total[arm] += med;
            line += &format!("  {} {min:7.2} / {med:7.2}", ARMS[arm]);
            if arm > 0 {
                line += &format!(" ({:+5.1}%)", 100.0 * (med / st[0].1 - 1.0));
            }
        }
        // every pass computed the same outputs: compare the last ones
        let mut differ = [0usize; 2];
        for m in sets.iter().flatten() {
            let want = m.y[0].as_slice();
            assert!(want.iter().any(|v| *v != 0.0), "{name}: no output");
            for (d, y) in differ.iter_mut().zip(&m.y[1..]) {
                *d += want.iter().zip(y.as_slice()).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
            }
        }
        for (s, d) in same.iter_mut().zip(differ) {
            *s &= d == 0;
        }
        line += &if differ == [0, 0] { "  bit-identical".to_string() } else { format!("  OUTPUTS DIFFER (B, C) {differ:?}") };
        println!("{line}");
    }
    println!("\na {t}-row forward's matmuls, medians summed:");
    for (arm, &sum) in total.iter().enumerate() {
        let change = if arm > 0 { format!(" ({:+.1}%)", 100.0 * (sum / total[0] - 1.0)) } else { String::new() };
        println!("  {}: {sum:7.2} ms{change}", ARMS[arm]);
    }
    for (arm, &sum) in total.iter().enumerate().skip(1) {
        let gain = 100.0 * (1.0 - sum / total[0]);
        let bits = same[arm - 1];
        println!("  {}: every output bit-identical to A: {}", ARMS[arm], if bits { "yes" } else { "NO" });
        let verdict = if gain >= 3.0 && bits { "pass" } else { "FAIL" };
        println!("gate, {}: the {t}-row matmuls' sum >= 3% faster than A: {verdict} ({gain:.1}% faster)", ARMS[arm]);
    }
    Ok(())
}
