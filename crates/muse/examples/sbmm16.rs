//! Phase C item 4's gate: the 5-8-row small-batch matmuls from MLX's float32 scale and bias tables
//! (today) against Meta's half scales and offsets (SmallBatch::encode16, encode_many16), in the
//! half kernels' default tiles (1, 4, 1) and in (1, 2, 2), at Muse's shapes, 52 layers each:
//! q|k|v|gate (4096, 256, 256, 4096 of 6656) and the MLP's gate|up (2 x 19968 of 6656) as one
//! dispatch each, as Muse runs them, o (6656 of 4096) and down (6656 of 19968); then lm_head
//! (202048 of 6656) once. Random weights, 8 distinct sets cycled so every layer reads its weights
//! from memory; the GPU time of one command buffer per pass; min and median of 10 passes, the
//! three interleaved twice. Every output is also compared with the float32 tables' bit for bit,
//! with some offsets tiny (where q + offset is not a float). The gate: MLP gate|up 8% faster.
//!
//!     cargo run --release -p muse --example sbmm16 [rows 5-8, default 8]

use mtl::{f16, Arg, Buffer, Gpu};
use muse::mlx::scales_and_biases;
use muse::smallbatch::SmallBatch;

struct Mat {
    codes: Buffer<u8>,
    scales: Buffer<f32>,
    biases: Buffer<f32>,
    scales16: Buffer<f16>,
    offsets16: Buffer<f16>,
    /// by mode: float32 tables, half (1, 4, 1), half (1, 2, 2)
    y: [Buffer<f32>; 3],
    n: usize,
}

const MODES: [&str; 3] = ["f32 tables", "f16 (1,4,1)", "f16 (1,2,2)"];

/// A matrix's group parameters in `mode`: the float32 scales and biases, or the half scales and
/// offsets.
fn params(m: &Mat, mode: usize) -> (Arg<'_>, Arg<'_>) {
    if mode == 0 {
        (m.scales.arg(), m.biases.arg())
    } else {
        (m.scales16.arg(), m.offsets16.arg())
    }
}

fn main() -> anyhow::Result<()> {
    let t: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(8);
    assert!((5..=8).contains(&t), "the half-parameter kernels run 5-8 rows");
    let gpu = Gpu::new()?;
    let sbs = [SmallBatch::with_half_tiles(&gpu, 256, (1, 4, 1))?, SmallBatch::with_half_tiles(&gpu, 256, (1, 2, 2))?];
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
        ("MLP gate|up", 52, 6656, vec![19968, 19968]),
        ("o", 52, 4096, vec![6656]),
        ("down", 52, 19968, vec![6656]),
        ("lm_head", 1, 6656, vec![202048]),
    ];
    println!("{t} rows; GPU ms per pass over the layers (min / median of 10), and the median's change");
    let mut total = [0.0f64; 3];
    for (name, layers, k, ns) in shapes {
        let sets: Vec<Vec<Mat>> = (0..SETS.min(layers)).map(|_| ns.iter().map(|&n| mat(n, k)).collect()).collect();
        let x: Vec<f32> = (0..t * k).map(|i| ((i * 7919) % 2000) as f32 / 1000.0 - 1.0).collect();
        let xb = gpu.buffer(&x);
        let pass = |mode: usize| -> anyhow::Result<f64> {
            let mut b = gpu.batch();
            for l in 0..layers {
                let ms = &sets[l % sets.len()];
                if ms.len() > 1 {
                    let args: Vec<_> = ms
                        .iter()
                        .map(|m| {
                            let (s, o) = params(m, mode);
                            (m.codes.arg(), s, o, m.y[mode].arg(), m.n)
                        })
                        .collect();
                    match mode {
                        0 => sbs[0].encode_many(&mut b, &args, xb.arg(), k, t),
                        _ => sbs[mode - 1].encode_many16(&mut b, &args, xb.arg(), k, t),
                    }
                } else {
                    let m = &ms[0];
                    let (s, o) = params(m, mode);
                    match mode {
                        0 => sbs[0].encode(&mut b, m.codes.arg(), s, o, xb.arg(), m.y[0].arg(), m.n, k, t),
                        _ => sbs[mode - 1].encode16(&mut b, m.codes.arg(), s, o, xb.arg(), m.y[mode].arg(), m.n, k, t),
                    }
                }
            }
            Ok(b.run()? * 1e3)
        };
        let stats = |mode: usize| -> anyhow::Result<(f64, f64)> {
            pass(mode)?; // warm-up
            let mut v: Vec<f64> = (0..10).map(|_| pass(mode)).collect::<anyhow::Result<_>>()?;
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            Ok((v[0], v[5]))
        };
        // interleaved, so drift hits all three
        let mut runs = [[(0.0f64, 0.0f64); 2]; 3];
        for round in 0..2 {
            for (mode, r) in runs.iter_mut().enumerate() {
                r[round] = stats(mode)?;
            }
        }
        let st: Vec<(f64, f64)> = runs.iter().map(|r| (r[0].0.min(r[1].0), (r[0].1 + r[1].1) / 2.0)).collect();
        let mut line = format!("{name:12}");
        for (mode, &(min, med)) in st.iter().enumerate() {
            total[mode] += med;
            line += &format!("  {} {min:7.2} / {med:7.2}", MODES[mode]);
            if mode > 0 {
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
        line += &if differ == [0, 0] { "  bit-identical".to_string() } else { format!("  OUTPUTS DIFFER {differ:?}") };
        println!("{line}");
        if name == "MLP gate|up" {
            for (mode, &(_, med)) in st.iter().enumerate().skip(1) {
                let gain = 100.0 * (1.0 - med / st[0].1);
                let verdict = if gain >= 8.0 { "passes (>= 8%)" } else { "FAILS (< 8%)" };
                println!("  gate, {}: {gain:.1}% faster, {verdict}", MODES[mode]);
            }
        }
    }
    println!(
        "all of an 8-row forward's matmuls (medians summed): {:.2} ms -> {:.2} ms (1,4,1), {:.2} ms (1,2,2)",
        total[0], total[1], total[2]
    );
    Ok(())
}
