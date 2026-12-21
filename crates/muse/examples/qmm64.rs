//! Item 8b's gate: Muse's prefill matmuls (MLX's qmm_t on half activations, scales and biases:
//! MlxMatmul::encode16_tiled, what Muse::qmv runs with Prefill::F16) at 512 rows, in four tiles of
//! BM rows of x by BN rows of W: 32x32 (MLX's own, today), 64x32, 32x64 and 64x64.
//!
//! The four groups as Muse runs them at prefill. 512 rows is past the small-batch kernels (5-16
//! rows, several matrices in one dispatch for 5-8), so qmv_many runs one dispatch per matrix: q, k,
//! v and gate (4096, 256, 256 and 4096 of 6656) as four, o (6656 of 4096), the MLP's gate and up
//! (19968 of 6656 each) as two, and down (6656 of 19968). Not lm_head: a prefill takes the last row's logits only (one row, qmv). Not
//! the half <-> float32 conversions around each matmul either: the same in every arm.
//!
//! Random 4-bit codes; half scales and biases (a Meta-like scale and offset, MLX's bias = offset *
//! scale, both rounded to half as Q4::load does); 8 distinct weight sets cycled so every layer
//! reads its weights from memory; 52 layers per pass; the GPU time of one command buffer per pass;
//! 10 passes after a warm-up, the arms interleaved pass by pass; min and median. Then every set
//! once more in each tile, every output compared with 32x32's bit for bit, else the max relative
//! error (max |a - b| / max |b| per output matrix). The gate per tile: the four groups' medians
//! summed >= 5% under 32x32's, with outputs bit-identical or within 1e-3.
//!
//!     cargo run --release -p muse --example qmm64 [rows, default 512]

use mtl::{f16, Batch, Buffer, Gpu};
use muse::mlx::{scales_and_biases, MlxMatmul, QmmTile};

const SETS: usize = 8;
const LAYERS: usize = 52;
const PASSES: usize = 10;
const GAIN: f64 = 5.0; // % the gate wants
const MAX_REL_ERR: f64 = 1e-3;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        for c in v.chunks_mut(8) {
            let w = self.next().to_le_bytes();
            c.copy_from_slice(&w[..c.len()]);
        }
        v
    }
}

/// W [n, k]: codes, and MLX's half scales and biases per group of 256.
struct Mat {
    codes: Buffer<u8>,
    scales: Buffer<u16>,
    biases: Buffer<u16>,
    n: usize,
}

fn mat(gpu: &Gpu, r: &mut Rng, n: usize, k: usize) -> Mat {
    let g = n * k / 256;
    let s16: Vec<f16> = (0..g).map(|_| f16::from_f32(0.01 + (r.next() % 100) as f32 * 1e-4)).collect();
    let o16: Vec<f16> = (0..g).map(|_| f16::from_f32(-8.0 + (r.next() % 65536) as f32 / 65536.0)).collect();
    let (s, b) = scales_and_biases(&s16, &o16);
    let half = |v: &[f32]| -> Vec<u16> { v.iter().map(|&x| f16::from_f32(x).to_bits()).collect() };
    Mat { codes: gpu.buffer(&r.bytes(n * k / 2)), scales: gpu.buffer(&half(&s)), biases: gpu.buffer(&half(&b)), n }
}

/// (min, median)
fn stats(v: &[f64]) -> (f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[0], (s[(s.len() - 1) / 2] + s[s.len() / 2]) / 2.0)
}

fn main() -> anyhow::Result<()> {
    let t: usize = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(512);
    let gpu = Gpu::new()?;
    let mlx = MlxMatmul::new(&gpu)?;
    let tiles = QmmTile::ALL;
    let arms = tiles.len();
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    // (name, K, N of each dispatch), as Muse::forward_chunk runs them
    let groups: [(&str, usize, Vec<usize>); 4] = [
        ("q k v gate", 6656, vec![4096, 256, 256, 4096]),
        ("o", 4096, vec![6656]),
        ("mlp gate up", 6656, vec![19968, 19968]),
        ("mlp down", 19968, vec![6656]),
    ];
    println!("{t} rows, half; GPU ms per pass of {LAYERS} layers (min / median of {PASSES}), TFLOPS at the median");
    let mut sums = vec![0.0f64; arms]; // medians summed, by arm
    let mut flops_sum = 0.0f64;
    let mut differ = vec![0usize; arms]; // outputs not bit-identical to 32x32's
    let mut max_rel = vec![0.0f64; arms];
    for (name, k, ns) in &groups {
        let k = *k;
        let sets: Vec<Vec<Mat>> = (0..SETS).map(|_| ns.iter().map(|&n| mat(&gpu, &mut r, n, k)).collect()).collect();
        let x: Vec<u16> = (0..t * k).map(|_| f16::from_f32((r.next() % 2001) as f32 / 1000.0 - 1.0).to_bits()).collect();
        let xb = gpu.buffer(&x);
        // by arm, by matrix: rewritten by every layer, as Muse's scratch is
        let ys: Vec<Vec<Buffer<u16>>> = tiles.iter().map(|_| ns.iter().map(|&n| gpu.zeros::<u16>(t * n)).collect()).collect();
        let encode = |b: &mut Batch, arm: usize, set: &[Mat]| {
            for (m, y) in set.iter().zip(&ys[arm]) {
                mlx.encode16_tiled(b, m.codes.arg(), m.scales.arg(), m.biases.arg(), xb.arg(), y.arg(), m.n, k, t, tiles[arm]);
            }
        };
        let pass = |arm: usize| -> anyhow::Result<f64> {
            let mut b = gpu.batch();
            for l in 0..LAYERS {
                encode(&mut b, arm, &sets[l % SETS][..]);
            }
            Ok(b.run()? * 1e3)
        };
        for arm in 0..arms {
            pass(arm)?; // warm-up
        }
        let mut times = vec![Vec::with_capacity(PASSES); arms];
        for _ in 0..PASSES {
            // interleaved, so drift hits every arm
            for (arm, v) in times.iter_mut().enumerate() {
                v.push(pass(arm)?);
            }
        }
        let st: Vec<(f64, f64)> = times.iter().map(|v| stats(v)).collect();

        // every set once more in each tile; compare with 32x32's
        let mut g_differ = vec![0usize; arms];
        let mut g_rel = vec![0.0f64; arms];
        let mut outputs = 0usize;
        for set in &sets {
            let mut b = gpu.batch();
            for arm in 0..arms {
                encode(&mut b, arm, &set[..]);
            }
            b.run()?;
            for (i, &n) in ns.iter().enumerate() {
                outputs += t * n;
                let want_bits = ys[0][i].as_slice();
                let want: Vec<f32> = want_bits.iter().map(|&h| f16::from_bits(h).to_f32()).collect();
                let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                assert!(scale > 0.0, "{name}: 32x32 gave no output");
                for arm in 1..arms {
                    let got = ys[arm][i].as_slice();
                    g_differ[arm] += want_bits.iter().zip(got).filter(|(a, b)| a != b).count();
                    let err = want
                        .iter()
                        .zip(got)
                        .map(|(w, &g)| {
                            let d = (f16::from_bits(g).to_f32() - w).abs();
                            if d.is_nan() { f32::INFINITY } else { d }
                        })
                        .fold(0.0f32, f32::max);
                    g_rel[arm] = g_rel[arm].max((err / scale) as f64);
                }
            }
        }

        let flops = 2.0 * (t * k * ns.iter().sum::<usize>() * LAYERS) as f64;
        flops_sum += flops;
        let shape = ns.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ");
        let fastest = (0..arms).min_by(|&a, &b| st[a].1.partial_cmp(&st[b].1).unwrap()).unwrap();
        println!("\n{name}: {shape} of {k}, {} dispatch(es) a layer", ns.len());
        for arm in 0..arms {
            let (min, med) = st[arm];
            sums[arm] += med;
            let mut line = format!("  {:5}  {min:8.2} / {med:8.2} ms  {:5.2} TFLOPS", tiles[arm].name(), flops / (med * 1e-3) / 1e12);
            if arm > 0 {
                line += &format!("  ({:+5.1}%)", 100.0 * (med / st[0].1 - 1.0));
                line += &if g_differ[arm] == 0 {
                    "  bit-identical".to_string()
                } else {
                    format!("  {} of {outputs} outputs differ, max rel err {:.2e}", g_differ[arm], g_rel[arm])
                };
                differ[arm] += g_differ[arm];
                max_rel[arm] = max_rel[arm].max(g_rel[arm]);
            }
            if arm == fastest {
                line += "  *fastest";
            }
            println!("{line}");
        }
    }

    println!("\nthe four groups' medians summed (a {t}-row chunk's matmuls over {LAYERS} layers):");
    for arm in 0..arms {
        let change = if arm > 0 { format!("  ({:+.1}%)", 100.0 * (sums[arm] / sums[0] - 1.0)) } else { String::new() };
        println!("  {:5}  {:8.2} ms  {:5.2} TFLOPS{change}", tiles[arm].name(), sums[arm], flops_sum / (sums[arm] * 1e-3) / 1e12);
    }
    let mut best: Option<usize> = None;
    for arm in 1..arms {
        let gain = 100.0 * (1.0 - sums[arm] / sums[0]);
        let exact = differ[arm] == 0;
        let close = exact || max_rel[arm] <= MAX_REL_ERR;
        let pass = gain >= GAIN && close;
        let bits = if exact { "bit-identical: yes".to_string() } else { format!("bit-identical: no, max rel err {:.2e}", max_rel[arm]) };
        println!(
            "gate, {}: sum >= {GAIN}% faster than 32x32: {} ({gain:.1}% faster; {bits})",
            tiles[arm].name(),
            if pass { "pass" } else { "FAIL" }
        );
        if pass && best.is_none_or(|b| sums[arm] < sums[b]) {
            best = Some(arm);
        }
    }
    match best {
        Some(arm) => println!("best: {}", tiles[arm].name()),
        None => println!("best: {} (no larger tile passes)", tiles[0].name()),
    }
    Ok(())
}
