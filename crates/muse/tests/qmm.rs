//! The 4-bit matmuls against the CPU: qmv (one token, and TB tokens per weight read) and qmm
//! (tiles with matrix units), with N not a multiple of qmm's 64-row tile and T around its 32.

use mtl::{f16, Arg, Gpu};
use muse::mlx::{scales_and_biases, MlxMatmul, QmmTile, TileChoice, BY_ROWS};
use muse::qmv16::Qmv16;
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

/// Random group parameters for `count` groups. Plain: like the tests above. Hard: what the half
/// parameter kernels must get right on the GPU. A third of the offsets are tiny halves with all
/// their significant bits (|o| < 2^-7, subnormal ones included), where q + o is not a float: so
/// (q + o) * s, what fast-math could make of q * s + o * s, rounds differently. A third are any
/// finite half within ±64, a third near -8 like Meta's. One scale in eight is a subnormal half.
fn group_params(r: &mut Rng, count: usize, hard: bool) -> (Vec<f16>, Vec<f16>) {
    let mut scales = Vec::with_capacity(count);
    let mut offsets = Vec::with_capacity(count);
    for _ in 0..count {
        let s = if hard && r.next() % 8 == 0 {
            f16::from_bits(1 + (r.next() % 1023) as u16)
        } else {
            f16::from_f32(0.02 + 0.03 * r.f().abs())
        };
        let kind = if hard { r.next() % 3 } else { 0 };
        let o = match kind {
            0 => f16::from_f32(-8.0 + r.f()),
            1 => f16::from_bits((r.next() as u16) & 0x9fff), // either sign, exponent field 0-7
            _ => loop {
                let h = f16::from_bits(r.next() as u16);
                if h.is_finite() && h.to_f32().abs() <= 64.0 {
                    break h;
                }
            },
        };
        scales.push(s);
        offsets.push(o);
    }
    (scales, offsets)
}

/// Whether factoring q * s + s * o into (q + o) * s changes some weight (q 0-15) in float32.
fn factoring_changes_a_weight(scales: &[f16], offsets: &[f16]) -> bool {
    scales.iter().zip(offsets).any(|(s, o)| {
        let (s, o) = (s.to_f32(), o.to_f32());
        (0..16).any(|q| {
            let q = q as f32;
            (q + o) * s != q * s + s * o
        })
    })
}

fn differing(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(p, q)| p.to_bits() != q.to_bits()).count()
}

/// The 5-8-row kernels from Meta's half scales and offsets (encode16, encode_many16) give what
/// the same kernels give from MLX's float32 tables (encode, encode_many), bit for bit: one matrix
/// at a time and several in one dispatch, with plain and hard group parameters (group_params), in
/// both tile shapes the half kernels take.
#[test]
fn half_scales_and_offsets_give_the_float32_tables_bits() {
    let gpu = Gpu::new().unwrap();
    let sbs = [
        ("tiles (1, 4, 1)", SmallBatch::with_half_tiles(&gpu, 256, (1, 4, 1)).unwrap()),
        ("tiles (1, 2, 2)", SmallBatch::with_half_tiles(&gpu, 256, (1, 2, 2)).unwrap()),
    ];
    let mut r = Rng(31);
    for hard in [false, true] {
        // one matrix at a time
        for (n, k) in [(96usize, 768usize), (48, 256), (32, 1024)] {
            let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
            let (s16, o16) = group_params(&mut r, n * k / 256, hard);
            assert!(!hard || factoring_changes_a_weight(&s16, &o16), "n={n} k={k}: the hard parameters test nothing");
            let (ms, mb) = scales_and_biases(&s16, &o16);
            let (cb, s32, b32) = (gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb));
            let (sh, oh) = (gpu.buffer(&s16), gpu.buffer(&o16));
            for t in 5..=8 {
                assert!(SmallBatch::supports16(n, k, t));
                let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
                let xb = gpu.buffer(&x);
                let want = gpu.zeros::<f32>(t * n);
                let got: Vec<_> = sbs.iter().map(|_| gpu.zeros::<f32>(t * n)).collect();
                let mut b = gpu.batch();
                sbs[0].1.encode(&mut b, cb.arg(), s32.arg(), b32.arg(), xb.arg(), want.arg(), n, k, t);
                for ((_, sb), y) in sbs.iter().zip(&got) {
                    sb.encode16(&mut b, cb.arg(), sh.arg(), oh.arg(), xb.arg(), y.arg(), n, k, t);
                }
                b.run().unwrap();
                let want = want.to_vec();
                assert!(want.iter().any(|v| *v != 0.0));
                for ((tiles, _), y) in sbs.iter().zip(&got) {
                    let d = differing(&want, &y.to_vec());
                    assert_eq!(d, 0, "{tiles}, hard {hard}, n={n} k={k} t={t}: {d} of {} outputs differ", want.len());
                }
            }
        }
        // several in one dispatch, of different row counts (q|k|v|gate's shape)
        let k = 512;
        let mut mats = vec![];
        for n in [128usize, 32, 64, 96] {
            let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
            let (s16, o16) = group_params(&mut r, n * k / 256, hard);
            let (ms, mb) = scales_and_biases(&s16, &o16);
            mats.push((gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb), gpu.buffer(&s16), gpu.buffer(&o16), n));
        }
        for count in 1..=4 {
            for t in 5..=8 {
                let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
                let xb = gpu.buffer(&x);
                let ms = &mats[..count];
                let want: Vec<_> = ms.iter().map(|m| gpu.zeros::<f32>(t * m.5)).collect();
                let got: Vec<Vec<_>> = sbs.iter().map(|_| ms.iter().map(|m| gpu.zeros::<f32>(t * m.5)).collect()).collect();
                let mut b = gpu.batch();
                let args: Vec<_> = ms.iter().zip(&want).map(|(m, y)| (m.0.arg(), m.1.arg(), m.2.arg(), y.arg(), m.5)).collect();
                sbs[0].1.encode_many(&mut b, &args, xb.arg(), k, t);
                for ((_, sb), ys) in sbs.iter().zip(&got) {
                    let args: Vec<_> = ms.iter().zip(ys).map(|(m, y)| (m.0.arg(), m.3.arg(), m.4.arg(), y.arg(), m.5)).collect();
                    sb.encode_many16(&mut b, &args, xb.arg(), k, t);
                }
                b.run().unwrap();
                for ((tiles, _), ys) in sbs.iter().zip(&got) {
                    for (i, (w, y)) in want.iter().zip(ys).enumerate() {
                        let (w, y) = (w.to_vec(), y.to_vec());
                        assert!(w.iter().any(|v| *v != 0.0));
                        let d = differing(&w, &y);
                        let what = format!("{tiles}, hard {hard}, {count} matrices, {t} rows: matrix {i}");
                        assert_eq!(d, 0, "{what}, {d} of {} outputs differ", w.len());
                    }
                }
            }
        }
    }
}

/// MLX's 1-4-row kernels ported to Meta's half scales and offsets (Qmv16: qmv_fast and qmv) give
/// what MLX's own give from its float32 tables (MlxMatmul::encode, tiles = false), bit for bit, for
/// 1-4 rows, with plain and hard group parameters (group_params): one matrix at a time, at
/// qmv_fast's shapes (K a multiple of 512, N of 8; (256, 6656) is Muse's k and v) and qmv's (K not
/// a multiple of 512, N not of 8, N under a threadgroup's 8 rows), and 1-4 matrices of different
/// row counts in one dispatch (encode_many), with K for each kernel.
#[test]
fn qmv_from_half_parameters_gives_the_float32_tables_bits() {
    let gpu = Gpu::new().unwrap();
    let mlx = MlxMatmul::new(&gpu).unwrap();
    let q16 = Qmv16::new(&gpu).unwrap();
    let mut r = Rng(37);
    let mut factored = false; // whether the hard parameters test anything anywhere
    for hard in [false, true] {
        // one matrix at a time: qmv_fast's, then qmv's
        for (n, k) in [(96usize, 1024usize), (256, 6656), (32, 512), (96, 768), (100, 512), (13, 1280), (4, 256)] {
            assert!(Qmv16::supports(n, k));
            let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
            let (s16, o16) = group_params(&mut r, n * k / 256, hard);
            let changes = factoring_changes_a_weight(&s16, &o16);
            factored |= hard && changes;
            // the few groups of the smallest shapes may all be ordinary
            assert!(!hard || s16.len() < 32 || changes, "n={n} k={k}: the hard parameters test nothing");
            let (ms, mb) = scales_and_biases(&s16, &o16);
            let (cb, s32, b32) = (gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb));
            let (sh, oh) = (gpu.buffer(&s16), gpu.buffer(&o16));
            for t in 1..=4 {
                let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
                let xb = gpu.buffer(&x);
                let (want, got) = (gpu.zeros::<f32>(t * n), gpu.zeros::<f32>(t * n));
                let mut b = gpu.batch();
                mlx.encode(&mut b, cb.arg(), s32.arg(), b32.arg(), xb.arg(), want.arg(), n, k, t, false);
                q16.encode(&mut b, cb.arg(), sh.arg(), oh.arg(), xb.arg(), got.arg(), n, k, t);
                b.run().unwrap();
                let want = want.to_vec();
                assert!(want.iter().any(|v| *v != 0.0));
                let d = differing(&want, &got.to_vec());
                assert_eq!(d, 0, "hard {hard}, n={n} k={k} t={t}: {d} of {} outputs differ", want.len());
            }
        }
        // several in one dispatch, of different row counts (q|k|v|gate's shape), for qmv_fast's K
        // and qmv's
        for k in [1024usize, 768] {
            let mut mats = vec![];
            for n in [128usize, 32, 8, 96] {
                let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
                let (s16, o16) = group_params(&mut r, n * k / 256, hard);
                factored |= hard && factoring_changes_a_weight(&s16, &o16);
                let (ms, mb) = scales_and_biases(&s16, &o16);
                mats.push((gpu.buffer(&codes), gpu.buffer(&ms), gpu.buffer(&mb), gpu.buffer(&s16), gpu.buffer(&o16), n));
            }
            for count in 1..=4 {
                let ms = &mats[..count];
                assert!(Qmv16::supports_many(&ms.iter().map(|m| m.5).collect::<Vec<_>>(), k));
                for t in 1..=4 {
                    let x: Vec<f32> = (0..t * k).map(|_| r.f()).collect();
                    let xb = gpu.buffer(&x);
                    let want: Vec<_> = ms.iter().map(|m| gpu.zeros::<f32>(t * m.5)).collect();
                    let got: Vec<_> = ms.iter().map(|m| gpu.zeros::<f32>(t * m.5)).collect();
                    let mut b = gpu.batch();
                    for (m, y) in ms.iter().zip(&want) {
                        mlx.encode(&mut b, m.0.arg(), m.1.arg(), m.2.arg(), xb.arg(), y.arg(), m.5, k, t, false);
                    }
                    let args: Vec<_> = ms.iter().zip(&got).map(|(m, y)| (m.0.arg(), m.3.arg(), m.4.arg(), y.arg(), m.5)).collect();
                    q16.encode_many(&mut b, &args, xb.arg(), k, t);
                    b.run().unwrap();
                    for (i, (w, y)) in want.iter().zip(&got).enumerate() {
                        let (w, y) = (w.to_vec(), y.to_vec());
                        assert!(w.iter().any(|v| *v != 0.0));
                        let d = differing(&w, &y);
                        assert_eq!(d, 0, "hard {hard}, k={k}, {count} matrices, {t} rows: matrix {i}, {d} of {} outputs differ", w.len());
                    }
                }
            }
        }
    }
    assert!(factored, "the hard parameters never change a weight when factored");
    // what encode_many does not take: no matrix or more than 4, rows not a multiple of 8, K not of
    // the group
    assert!(!Qmv16::supports_many(&[], 512));
    assert!(!Qmv16::supports_many(&[8, 8, 8, 8, 8], 512));
    assert!(!Qmv16::supports_many(&[128, 100], 512));
    assert!(!Qmv16::supports_many(&[128], 640));
    assert!(!Qmv16::supports(128, 640));
}

/// The half-precision qmm_t in its larger tiles (QmmTile: BM x BN of 64x32, 32x64, 64x64) gives
/// what MLX's 32 x 32 gives, bit for bit. Every tile is the same template (2 x 2 SIMD groups, BK =
/// 32): x's tile is copied as is, W's dequantized element by element (scale * q + bias in float32,
/// rounded to half) whatever the tile, and each output's accumulator, a float32 8 x 8 fragment
/// starting at 0, takes the same simdgroup_multiply_accumulate on the same 8-row and 8-column
/// fragments for each 8 of K in turn; the tile only changes how many fragments a SIMD group holds
/// and in what order it visits them. Rows past M and N are zero in both and never stored. With N
/// a multiple of 64, of 32 only, and of neither (the unaligned kernels), M a multiple of 64 and
/// not, under one tile and over several, K a multiple of the group. M from 17, the fewest rows
/// Muse sends qmm_t, with the small row counts where mlx::BY_ROWS's tiles differ in padding: under
/// one tile of either height (17, 24), over two of 32 rows and under one of 64 (33, 37), just past
/// one of 64 (65); up to a 512-row chunk. 32 x 32 itself against the CPU on every 7th row.
#[test]
fn larger_qmm_tiles_give_the_32x32_bits() {
    let gpu = Gpu::new().unwrap();
    let mlx = MlxMatmul::new(&gpu).unwrap();
    let mut r = Rng(41);
    for (n, k) in [(256usize, 1024usize), (96, 768), (160, 256), (100, 512)] {
        let groups = k / 256;
        let codes: Vec<u8> = (0..n * k / 2).map(|_| r.next() as u8).collect();
        let (s16, o16) = group_params(&mut r, n * groups, false);
        let (ms, mb) = scales_and_biases(&s16, &o16);
        // rounded to half, as Q4::load does for the half-precision prefill
        let sh: Vec<f16> = ms.iter().map(|&v| f16::from_f32(v)).collect();
        let bh: Vec<f16> = mb.iter().map(|&v| f16::from_f32(v)).collect();
        // the half weights the kernels dequantize
        let w: Vec<f32> = (0..n * k)
            .map(|i| {
                let (row, col) = (i / k, i % k);
                let byte = codes[row * k / 2 + col / 2];
                let q = if col % 2 == 0 { byte & 0xF } else { byte >> 4 } as f32;
                let g = row * groups + col / 256;
                f16::from_f32(sh[g].to_f32() * q + bh[g].to_f32()).to_f32()
            })
            .collect();
        let (cb, sb, bb) = (gpu.buffer(&codes), gpu.buffer(&sh), gpu.buffer(&bh));
        for t in [17usize, 24, 33, 37, 65, 100, 512] {
            let x: Vec<f16> = (0..t * k).map(|_| f16::from_f32(r.f())).collect();
            let xb = gpu.buffer(&x);
            let ys: Vec<_> = QmmTile::ALL.iter().map(|_| gpu.zeros::<f16>(t * n)).collect();
            let mut b = gpu.batch();
            for (&tile, y) in QmmTile::ALL.iter().zip(&ys) {
                mlx.encode16_tiled(&mut b, cb.arg(), sb.arg(), bb.arg(), xb.arg(), y.arg(), n, k, t, tile);
            }
            b.run().unwrap();
            let want = ys[0].to_vec();
            // 32 x 32 against the CPU (float64 sums of the same half inputs): within its output's
            // rounding to half
            let rows: Vec<usize> = (0..t).step_by(7).chain([t - 1]).collect();
            let cpu: Vec<f64> = rows
                .iter()
                .flat_map(|&i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| (0..k).map(|c| x[i * k + c].to_f32() as f64 * w[j * k + c] as f64).sum::<f64>())
                .collect();
            let scale = cpu.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let err = rows
                .iter()
                .flat_map(|&i| (0..n).map(move |j| (i, j)))
                .zip(&cpu)
                .map(|((i, j), v)| (want[i * n + j].to_f32() as f64 - v).abs())
                .fold(0.0f64, f64::max);
            assert!(scale > 0.0 && err / scale < 2e-3, "32x32, n={n} k={k} t={t}: relative error {}", err / scale);
            for (tile, y) in QmmTile::ALL.iter().zip(&ys).skip(1) {
                let got = y.to_vec();
                let d = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                assert_eq!(d, 0, "{tile}, n={n} k={k} t={t}: {d} of {} outputs differ from 32x32's", want.len());
            }
        }
    }
    assert_eq!(QmmTile::ALL.map(|t| QmmTile::parse(t.name())), QmmTile::ALL.map(Some));
    assert_eq!(QmmTile::parse("64x128"), None);
    assert_eq!(QmmTile::default(), QmmTile::T32x32);
}

/// TileChoice: "rows" or a tile's name, as Display writes them; ByRows takes mlx::BY_ROWS's entry
/// for t's 32-row block (QmmTile::for_rows), the last past 512 rows; Fixed the same tile at every
/// t. No GPU.
#[test]
fn tile_choice_by_rows() {
    assert_eq!(TileChoice::parse("rows"), Some(TileChoice::ByRows));
    assert_eq!(TileChoice::parse("64x64"), Some(TileChoice::Fixed(QmmTile::T64x64)));
    assert_eq!(TileChoice::parse("auto"), None);
    for t in 1..=600usize {
        let want = BY_ROWS[((t - 1) / 32).min(15)];
        assert_eq!(TileChoice::ByRows.tile(t), want, "{t} rows");
        assert_eq!(QmmTile::for_rows(t), want, "{t} rows");
        for x in QmmTile::ALL {
            assert_eq!(TileChoice::Fixed(x).tile(t), x, "{x}, {t} rows");
        }
    }
    for c in std::iter::once(TileChoice::ByRows).chain(QmmTile::ALL.map(TileChoice::Fixed)) {
        assert_eq!(TileChoice::parse(&c.to_string()), Some(c));
    }
}
