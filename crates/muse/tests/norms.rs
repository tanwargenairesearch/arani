//! Muse::fuse_norms' kernels against the dispatches they replace, at real Muse's shapes, which the
//! tiny model doesn't reach (its hidden size of 256 is one element per thread; head_dim 64): a
//! post-norm's residual add with the next norm, and q/k norm + RoPE with the KV store, each in one
//! kernel, must give the same bits.

use mtl::{Arg, Gpu, Pipeline};
use muse::{kernel_defines, KvType, SRC};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn f(&mut self) -> f32 {
        (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

fn pipe(gpu: &Gpu, head_dim: usize, f: &str, extra: &[(&'static str, &str)]) -> Pipeline {
    let mut d = kernel_defines(head_dim);
    for (key, v) in extra {
        d.retain(|(name, _)| name != key);
        d.push((*key, v.to_string()));
    }
    gpu.pipeline(SRC, f, &d).unwrap()
}

/// Where two runs first differ, bit for bit.
fn diff(a: &[f32], b: &[f32]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

fn diff_bytes(a: &[u8], b: &[u8]) -> Option<usize> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).position(|(x, y)| x != y)
}

#[test]
fn a_residual_add_and_the_next_norm_in_one_kernel_give_the_same_bits() {
    let gpu = Gpu::new().unwrap();
    let add = pipe(&gpu, 128, "rms_norm", &[("MODE", "1"), ("RESID", "1")]);
    let norm = pipe(&gpu, 128, "rms_norm", &[("MODE", "1")]);
    let fused = pipe(&gpu, 128, "rms_norm_add_norm", &[]);
    let mut r = Rng(5);
    // Muse's post_norm_eps and rms_norm_eps
    let (eps1, eps2) = (1e-8f32, 1e-5f32);
    // 6656: Muse's hidden size, 26 elements per thread; 1000, 2300: steps cut short; 256: one each
    for (n, t) in [(6656usize, 1usize), (6656, 8), (1000, 3), (2300, 5), (256, 2)] {
        let a = gpu.buffer(&r.vec(t * n, 30.0));
        let (w1, w2) = (gpu.buffer(&r.vec(n, 1.0)), gpu.buffer(&r.vec(n, 1.0)));
        let x0 = r.vec(t * n, 100.0);
        let (x_two, x_one) = (gpu.buffer(&x0), gpu.buffer(&x0)); // two dispatches; one
        let (h_two, h_one) = (gpu.zeros::<f32>(t * n), gpu.zeros::<f32>(t * n));
        let (len, groups, threads) = (Arg::u32(n as u32), [t, 1, 1], [256, 1, 1]);
        let mut b = gpu.batch();
        b.groups(&add, &[a.arg(), w1.arg(), x_two.arg(), len.clone(), Arg::f32(eps1)], groups, threads);
        b.groups(&norm, &[x_two.arg(), w2.arg(), h_two.arg(), len.clone(), Arg::f32(eps2)], groups, threads);
        b.groups(
            &fused,
            &[a.arg(), w1.arg(), x_one.arg(), w2.arg(), h_one.arg(), len, Arg::f32(eps1), Arg::f32(eps2)],
            groups,
            threads,
        );
        b.run().unwrap();
        let h = h_one.to_vec();
        assert_eq!(diff(&x_one.to_vec(), &x_two.to_vec()), None, "n {n}, {t} rows: x");
        assert_eq!(diff(&h, &h_two.to_vec()), None, "n {n}, {t} rows: h");
        // and they are the norms (float64 on the CPU)
        let (a, w1, w2) = (a.to_vec(), w1.to_vec(), w2.to_vec());
        let inv_rms = |v: &[f64], eps: f32| 1.0 / (v.iter().map(|x| x * x).sum::<f64>() / n as f64 + eps as f64).sqrt();
        let mut err = 0f64;
        for row in 0..t {
            let ar: Vec<f64> = a[row * n..(row + 1) * n].iter().map(|&v| v as f64).collect();
            let ia = inv_rms(&ar, eps1);
            let x: Vec<f64> = (0..n).map(|k| x0[row * n + k] as f64 + ar[k] * ia * (1.0 + w1[k] as f64)).collect();
            let ix = inv_rms(&x, eps2);
            for k in 0..n {
                err = err.max((h[row * n + k] as f64 - x[k] * ix * (1.0 + w2[k] as f64)).abs());
            }
        }
        assert!(err < 1e-4, "n {n}, {t} rows: h is off the CPU's by {err}");
    }
}

#[test]
fn q_k_norm_rope_and_the_kv_store_in_one_kernel_give_the_same_bits() {
    let gpu = Gpu::new().unwrap();
    let (d, nq, nk) = (128usize, 32usize, 2usize); // Muse's head_dim and heads
    let row = nk * d;
    let qk = pipe(&gpu, d, "qk_norm_rope", &[]);
    let (eps, qmult) = (1e-5f32, 3.87f32);
    let mut r = Rng(9);
    for kv in [KvType::F32, KvType::BF16] {
        let store = pipe(&gpu, d, "kv_store", &[("KVT", kv.msl())]);
        let fused = pipe(&gpu, d, "qk_norm_rope_store", &[("KVT", kv.msl())]);
        // (rows, first position, ring slots, theta): a decode step; a verify that wraps a
        // sliding-window ring (window 2048 + chunk 512); a global layer's 12 rows, without RoPE
        for (t, pos0, ring, theta) in [(1usize, 2047i32, 2560usize, 10_000.0f32), (8, 2555, 2560, 10_000.0), (12, 100, 4096, 0.0)] {
            let (q0, k0) = (r.vec(t * nq * d, 4.0), r.vec(t * row, 4.0));
            let v = gpu.buffer(&r.vec(t * row, 4.0));
            let fill: Vec<u8> = (0..ring * row * kv.size()).map(|_| r.next() as u8).collect();
            // q, k, k cache, v cache: three dispatches; one
            let three = (gpu.buffer(&q0), gpu.buffer(&k0), gpu.buffer(&fill), gpu.buffer(&fill));
            let one = (gpu.buffer(&q0), gpu.buffer(&k0), gpu.buffer(&fill), gpu.buffer(&fill));
            let mut b = gpu.batch();
            for (x, heads, mult) in [(&three.0, nq, qmult), (&three.1, nk, 1.0)] {
                b.groups(
                    &qk,
                    &[x.arg(), Arg::u32(heads as u32), Arg::f32(eps), Arg::f32(mult), Arg::f32(theta), Arg::i32(pos0)],
                    [t * heads, 1, 1],
                    [32, 1, 1],
                );
            }
            b.threads(
                &store,
                &[three.1.arg(), v.arg(), three.2.arg(), three.3.arg(), Arg::u32((t * row) as u32), Arg::u32(row as u32),
                  Arg::i32(pos0), Arg::u32(ring as u32)],
                [t * row, 1, 1],
                [256, 1, 1],
            );
            b.groups(
                &fused,
                &[one.0.arg(), one.1.arg(), v.arg(), one.2.arg(), one.3.arg(), Arg::u32(nq as u32), Arg::u32(nk as u32),
                  Arg::u32(t as u32), Arg::f32(eps), Arg::f32(qmult), Arg::f32(1.0), Arg::f32(theta), Arg::i32(pos0),
                  Arg::u32(ring as u32)],
                [t * (nq + nk), 1, 1],
                [32, 1, 1],
            );
            b.run().unwrap();
            let what = format!("{kv:?}, {t} rows at {pos0}, {ring} slots");
            assert_eq!(diff(&one.0.to_vec(), &three.0.to_vec()), None, "{what}: q");
            assert_eq!(diff(&one.1.to_vec(), &three.1.to_vec()), None, "{what}: k");
            assert_eq!(diff_bytes(&one.2.to_vec(), &three.2.to_vec()), None, "{what}: the k cache");
            assert_eq!(diff_bytes(&one.3.to_vec(), &three.3.to_vec()), None, "{what}: the v cache");
            assert!(one.2.to_vec() != fill && one.3.to_vec() != fill, "{what}: the cache was written");
        }
    }
}
