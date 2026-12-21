//! Item 6b's kernel gate: the drafter's attention, dattn (a SIMD group per row and query head, one key
//! at a time), against dattn_split (Drafter::attn_split: a threadgroup per row and 4 query heads, its
//! SIMD groups splitting the row's keys, K/V read once for the 4 heads), at the drafter's shapes:
//! 32 query heads over 8 KV heads, head_dim 128, float32 K/V in a ring of 2048 + 512 slots, a block
//! of 8 rows at context 2048 (a full window: row r reads keys r + 1 .. 2047, then the block's 8).
//!
//! A pass is one draft step's attention: 5 dispatches, one per drafter layer, each layer with a ring
//! of its own (a pass reads 84 MB of K/V, as a draft step does), in one command buffer; its GPU time
//! is the draft step's. 20 passes of each kernel, interleaved (the order alternating),
//! after 2 warm-up passes each; min and median. Then the largest relative error between them (the
//! largest |dattn_split - dattn| over every layer's output over the largest |dattn|; the tolerance
//! is 1e-5), and dattn_split's median and error at other SIMD-group counts per threadgroup (the
//! drafter uses ATTN_SPLITS). Random inputs. The gate: dattn_split's median at least 3 ms per draft
//! step under dattn's.
//!
//!     cargo run --release -p muse --example dattn

use mtl::{Arg, Buffer, Gpu, Pipeline};
use muse::drafter::{ATTN_SPLITS, DSRC};
use muse::CHUNK;

const H: usize = 32;
const KVH: usize = 8;
const D: usize = 128;
/// the drafter's block, its sliding window, and its context (a full window)
const T: usize = 8;
const WINDOW: usize = 2048;
const P: usize = 2048;
const LAYERS: usize = 5;
const PASSES: usize = 20;
const GATE_MS: f64 = 3.0;

fn min(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::INFINITY, f64::min)
}

fn median(x: &[f64]) -> f64 {
    let mut x = x.to_vec();
    x.sort_by(|a, b| a.total_cmp(b));
    x[x.len() / 2]
}

/// The largest |a - b| over the largest |b|, over every layer's output.
fn rel_err(a: &[Buffer<f32>], b: &[Buffer<f32>]) -> f32 {
    let (mut diff, mut top) = (0f32, 0f32);
    for (a, b) in a.iter().zip(b) {
        for (x, y) in a.as_slice().iter().zip(b.as_slice()) {
            diff = diff.max((x - y).abs());
            top = top.max(y.abs());
        }
    }
    if a.iter().chain(b).any(|o| o.as_slice().iter().any(|v| !v.is_finite())) {
        return f32::NAN;
    }
    diff / top
}

fn main() -> anyhow::Result<()> {
    let gpu = Gpu::new()?;
    let defs = [("D", D.to_string()), ("WT", "float".to_string()), ("GS", "16".to_string()), ("DR", "4".to_string()),
                ("DTB", "8".to_string()), ("TOPK", "16".to_string())];
    let plain = gpu.pipeline(DSRC, "dattn", &defs)?;
    let split = gpu.pipeline(DSRC, "dattn_split", &defs)?;
    let most = (split.max_threads() / 32).min(32);
    let splits = ATTN_SPLITS.min(most);

    let mut seed = 7u64;
    let mut rnd = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let (row, ring) = (KVH * D, WINDOW + CHUNK);
    // the block's q, k, v (the same scratch every layer), each layer's ring
    let q = gpu.buffer(&rnd(T * H * D, 4.0));
    let (kb, vb) = (gpu.buffer(&rnd(T * row, 1.0)), gpu.buffer(&rnd(T * row, 1.0)));
    let kc: Vec<Buffer<f32>> = (0..LAYERS).map(|_| gpu.buffer(&rnd(ring * row, 1.0))).collect();
    let vc: Vec<Buffer<f32>> = (0..LAYERS).map(|_| gpu.buffer(&rnd(ring * row, 1.0))).collect();
    let outs = || -> Vec<Buffer<f32>> { (0..LAYERS).map(|_| gpu.buffer(&vec![f32::NAN; T * H * D])).collect() };
    let (out_plain, out_split) = (outs(), outs());

    // one draft step's attention, valid_from 0: GPU ms
    let pass = |p: &Pipeline, groups: usize, threads: usize, out: &[Buffer<f32>]| -> anyhow::Result<f64> {
        let mut b = gpu.batch();
        for l in 0..LAYERS {
            b.groups(
                p,
                &[q.arg(), kb.arg(), vb.arg(), kc[l].arg(), vc[l].arg(), out[l].arg(), Arg::u32(H as u32), Arg::u32(KVH as u32),
                  Arg::u32(T as u32), Arg::i32(P as i32), Arg::i32(0), Arg::i32(WINDOW as i32), Arg::u32(ring as u32),
                  Arg::f32((D as f32).powf(-0.5))],
                [groups, 1, 1],
                [threads, 1, 1],
            );
        }
        Ok(b.run()? * 1e3)
    };
    let run_plain = || pass(&plain, T * H, 32, &out_plain);
    let run_split = |n: usize| pass(&split, T * H / 4, 32 * n, &out_split);

    println!(
        "the drafter's attention: H {H}, KVH {KVH}, D {D}, T {T}, context {P} (window {WINDOW}, ring {ring}), {LAYERS} layers \
         per pass (one draft step), float32 K/V; dattn_split with {splits} SIMD groups per threadgroup (the pipeline allows {most})"
    );
    for _ in 0..2 {
        run_plain()?;
        run_split(splits)?;
    }
    let (mut t_plain, mut t_split) = (vec![], vec![]);
    for i in 0..PASSES {
        if i % 2 == 0 {
            t_plain.push(run_plain()?);
            t_split.push(run_split(splits)?);
        } else {
            t_split.push(run_split(splits)?);
            t_plain.push(run_plain()?);
        }
    }
    let err = rel_err(&out_split, &out_plain);
    for (name, t) in [("dattn", &t_plain), ("dattn_split", &t_split)] {
        println!("  {name:12} min {:6.3} ms  median {:6.3} ms per draft step ({PASSES} passes)", min(t), median(t));
    }
    let ok = |e: f32| if e <= 1e-5 { "within 1e-5" } else { "OVER 1e-5" };
    println!("  max relative error, dattn_split against dattn: {err:.2e} ({})", ok(err));

    println!("  dattn_split by SIMD groups per threadgroup (median of {PASSES} passes, max relative error):");
    for n in [1, 2, 4, 8, 16, 32].into_iter().filter(|&n| n <= most) {
        run_split(n)?;
        let t: Vec<f64> = (0..PASSES).map(|_| run_split(n)).collect::<anyhow::Result<_>>()?;
        let e = rel_err(&out_split, &out_plain);
        println!("    {n:2}: {:6.3} ms  {e:.2e} ({})", median(&t), ok(e));
    }

    let saved = median(&t_plain) - median(&t_split);
    let verdict = if saved >= GATE_MS { "pass" } else { "FAIL" };
    println!("\ngate: dattn_split saves >= {GATE_MS:.0} ms per draft step at 2k: {verdict} ({saved:.2} ms saved)");
    Ok(())
}
