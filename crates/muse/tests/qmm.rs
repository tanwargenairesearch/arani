//! The 4-bit matmuls against the CPU: qmv (one token, and TB tokens per weight read) and qmm
//! (tiles with matrix units), with N not a multiple of qmm's 64-row tile and T around its 32.

use mtl::{f16, Arg, Gpu};
use muse::mlx::{scales_and_biases, MlxMatmul};
use muse::smallbatch::SmallBatch;
use muse::{kernel_defines, QMM, SRC};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }
}

#[test]
fn qmm_and_qmv_match_the_cpu() {
    let gpu = Gpu::new().unwrap();
    let (n, k) = (96usize, 768usize);
    let groups = k / 256;
    let mut r = Rng(3);
    let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
    let scales: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(0.02 + 0.03 * r.f().abs())).collect();
    let offsets: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(-8.0 + r.f())).collect();
    let w = |row: usize, col: usize| {
        let byte = codes[row * k / 2 + col / 2];
        let q = if col % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
        let g = row * groups + col / 256;
        (q + offsets[g].to_f32()) * scales[g].to_f32()
    };
    let (cb, sb, ob) = (gpu.buffer(&codes), gpu.buffer(&scales), gpu.buffer(&offsets));
    let pipe = |f: &str, extra: &[(&'static str, String)]| {
        let mut d = kernel_defines(64);
        for (key, v) in extra {
            d.retain(|(name, _)| name != key);
            d.push((*key, v.clone()));
        }
        gpu.pipeline(SRC, f, &d).unwrap()
    };
    let (qmv1, qmv8, qmm) = (pipe("qmv", &[]), pipe("qmv", &[("TB", "8".into())]), pipe("qmm", &[]));
    let q = |name: &str| QMM.iter().find(|x| x.0 == name).unwrap().1;
    let (bm, bn) = (q("SGM") * q("FM") * 8, q("SGN") * q("FN") * 8);
    for t in [1usize, 5, 16, 31, 33, 70] {
        let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
        let want: Vec<f32> = (0..t * n).map(|i| (0..k).map(|c| x[(i / n) * k + c] as f64 * w(i % n, c) as f64).sum::<f64>() as f32).collect();
        let xb = gpu.buffer(&x);
        let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        for (name, p, grid, threads) in [
            ("qmv", &qmv1, [n.div_ceil(16), t, 1], [128, 1, 1]),
            ("qmv TB=8", &qmv8, [n.div_ceil(16), t.div_ceil(8), 1], [128, 1, 1]),
            ("qmm", &qmm, [n.div_ceil(bn), t.div_ceil(bm), 1], [q("SGM") * q("SGN") * 32, 1, 1]),
        ] {
            let y = gpu.zeros::<f32>(t * n);
            let mut b = gpu.batch();
            let args = [cb.arg(), sb.arg(), ob.arg(), xb.arg(), y.arg(), Arg::u32(n as u32), Arg::u32(k as u32), Arg::u32(t as u32)];
            b.groups(p, &args, grid, threads);
            b.run().unwrap();
            let err = y.to_vec().iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale;
            assert!(err < 1e-5, "{name}, {t} tokens: relative error {err}");
        }
    }
}

/// MLX's kernels (vendored) on Meta's codes, with (scale, bias) converted at load: qmv general and
/// fast (K a multiple of 512), qmm_t with N a multiple of its 32-row tile and not.
#[test]
fn mlx_kernels_match_the_cpu() {
    let gpu = Gpu::new().unwrap();
    let mlx = MlxMatmul::new(&gpu).unwrap();
    let mut r = Rng(11);
    for (n, k) in [(96usize, 768usize), (64, 1024), (100, 512), (4, 256)] {
        let groups = k / 256;
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(0.02 + 0.03 * r.f().abs())).collect();
        let offsets: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(-8.0 + r.f())).collect();
        let (ms, mb) = scales_and_biases(&scales, &offsets);
        let w = |row: usize, col: usize| {
            let byte = codes[row * k / 2 + col / 2];
            let q = if col % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
            let g = row * groups + col / 256;
            (q + offsets[g].to_f32()) * scales[g].to_f32()
        };
        let (cb, sb, bb) = (gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb));
        for t in [1usize, 3, 16, 33, 70] {
            let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
            let want: Vec<f32> =
                (0..t * n).map(|i| (0..k).map(|c| x[(i / n) * k + c] as f64 * w(i % n, c) as f64).sum::<f64>() as f32).collect();
            let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let xb = gpu.buffer(&x);
            for tiles in [false, true] {
                let y = gpu.zeros::<f32>(t * n);
                let mut b = gpu.batch();
                mlx.encode(&mut b, cb.arg(), sb.arg(), bb.arg(), xb.arg(), y.arg(), n, k, t, tiles);
                b.run().unwrap();
                let err = y.to_vec().iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale;
                assert!(err < 1e-5, "{} n={n} k={k} t={t}: relative error {err}", if tiles { "qmm_t" } else { "qmv" });
            }
        }
    }
}

/// The small-batch kernels (5-16 rows, both variants, with and without padding rows).
#[test]
fn small_batch_kernels_match_the_cpu() {
    let gpu = Gpu::new().unwrap();
    let sb = SmallBatch::new(&gpu, 256).unwrap();
    let mut r = Rng(13);
    for (n, k) in [(96usize, 768usize), (48, 256), (32, 1024)] {
        let groups = k / 256;
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(0.02 + 0.03 * r.f().abs())).collect();
        let offsets: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(-8.0 + r.f())).collect();
        let (ms, mb) = scales_and_biases(&scales, &offsets);
        let w = |row: usize, col: usize| {
            let byte = codes[row * k / 2 + col / 2];
            let q = if col % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
            let g = row * groups + col / 256;
            (q + offsets[g].to_f32()) * scales[g].to_f32()
        };
        let (cb, sb_, bb) = (gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb));
        for t in 5..=16 {
            let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
            let want: Vec<f32> =
                (0..t * n).map(|i| (0..k).map(|c| x[(i / n) * k + c] as f64 * w(i % n, c) as f64).sum::<f64>() as f32).collect();
            let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let (xb, y) = (gpu.buffer(&x), gpu.zeros::<f32>(t * n));
            let mut b = gpu.batch();
            sb.encode(&mut b, cb.arg(), sb_.arg(), bb.arg(), xb.arg(), y.arg(), n, k, t);
            b.run().unwrap();
            let err = y.to_vec().iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max) / scale;
            assert!(err < 1e-5, "n={n} k={k} t={t}: relative error {err}");
        }
    }
}

/// Several matrices of the same input in one dispatch: every output bit-identical to one
/// dispatch per matrix (both read the same rows the same way), for 1-4 matrices and 5-8 rows,
/// including matrices of different row counts (q 4096, k and v 256, gate 4096 in Muse).
#[test]
fn several_matrices_in_one_dispatch_match_one_dispatch_each_bit_for_bit() {
    let gpu = Gpu::new().unwrap();
    let sb = SmallBatch::new(&gpu, 256).unwrap();
    let mut r = Rng(29);
    let k = 512;
    let groups = k / 256;
    let mut mats = vec![];
    for n in [128usize, 32, 64, 96] {
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let scales: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(0.02 + 0.03 * r.f().abs())).collect();
        let offsets: Vec<f16> = (0..n * groups).map(|_| f16::from_f32(-8.0 + r.f())).collect();
        let (ms, mb) = scales_and_biases(&scales, &offsets);
        mats.push((gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb), n));
    }
    for count in 1..=4 {
        for t in 5..=8 {
            let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
            let xb = gpu.buffer(&x);
            let one: Vec<_> = mats[..count].iter().map(|m| gpu.zeros::<f32>(t * m.3)).collect();
            let many: Vec<_> = mats[..count].iter().map(|m| gpu.zeros::<f32>(t * m.3)).collect();
            let mut b = gpu.batch();
            for (m, y) in mats.iter().zip(&one) {
                sb.encode(&mut b, m.0.arg(), m.1.arg(), m.2.arg(), xb.arg(), y.arg(), m.3, k, t);
            }
            let args: Vec<_> = mats.iter().zip(&many).map(|(m, y)| (m.0.arg(), m.1.arg(), m.2.arg(), y.arg(), m.3)).collect();
            assert!(SmallBatch::supports_many(&mats[..count].iter().map(|m| m.3).collect::<Vec<_>>(), k, t));
            sb.encode_many(&mut b, &args, xb.arg(), k, t);
            b.run().unwrap();
            for (i, (a, c)) in one.iter().zip(&many).enumerate() {
                let (a, c) = (a.to_vec(), c.to_vec());
                assert!(a.iter().any(|v| *v != 0.0));
                assert!(a.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()), "{count} matrices, {t} rows: matrix {i} differs");
            }
        }
    }
    // what it does not take: 1-4 rows, 9+ rows, a matrix whose rows are not a multiple of 32
    assert!(!SmallBatch::supports_many(&[128], k, 4));
    assert!(!SmallBatch::supports_many(&[128], k, 9));
    assert!(!SmallBatch::supports_many(&[128, 40], k, 8));
    assert!(!SmallBatch::supports_many(&[32, 32, 32, 32, 32], k, 8));
}
