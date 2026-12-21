//! 4-bit matmul for 5-16 rows on the matrix units (smallbatch.metal, ported from the Python
//! engine's tinyengine/metal/qmv.py, README A9): the rows a speculative verify step and the
//! drafter's block run. Below 5 rows MLX's matrix-vector kernel is faster (bound by the weight
//! read); from 17 MLX's 32-row tiles.

use std::ops::RangeInclusive;

use anyhow::Result;
use mtl::{Arg, Batch, Gpu, Pipeline};

const SRC: &str = include_str!("smallbatch.metal");
/// (MT, NSG, TN) of each kernel, the Python engine's choices
const KPERM: (usize, usize, usize) = (1, 4, 1);
const PLAIN: (usize, usize, usize) = (2, 2, 2);

pub struct SmallBatch {
    kperm: [Pipeline; 2], // by FULL
    kperm4: [Pipeline; 2],
    plain: [Pipeline; 2],
}

/// One matrix of `SmallBatch::encode_many`: codes, scales, biases (as for `encode`), output, rows.
pub type Mat<'a> = (Arg<'a>, Arg<'a>, Arg<'a>, Arg<'a>, usize);

impl SmallBatch {
    pub const ROWS: RangeInclusive<usize> = 5..=16;

    pub fn new(gpu: &Gpu, group: usize) -> Result<Self> {
        let p = |f: &str, (mt, nsg, tn): (usize, usize, usize), full: bool| {
            let d = [("MT", mt), ("NSG", nsg), ("TN", tn), ("FULL", full as usize), ("GS", group)];
            gpu.pipeline(SRC, f, &d.map(|(k, v)| (k, v.to_string())))
        };
        Ok(Self {
            kperm: [p("sbmm_kperm", KPERM, false)?, p("sbmm_kperm", KPERM, true)?],
            kperm4: [p("sbmm_kperm4", KPERM, false)?, p("sbmm_kperm4", KPERM, true)?],
            plain: [p("sbmm", PLAIN, false)?, p("sbmm", PLAIN, true)?],
        })
    }

    pub fn supports(n: usize, k: usize, t: usize) -> bool {
        Self::ROWS.contains(&t) && n % 16 == 0 && k % 32 == 0
    }

    /// Whether `encode_many` takes these 1-4 matrices of k columns for t rows: the 5-8-row kernel,
    /// every matrix's rows a multiple of a threadgroup's (32).
    pub fn supports_many(ns: &[usize], k: usize, t: usize) -> bool {
        let rows = 8 * KPERM.2 * KPERM.1;
        (1..=4).contains(&ns.len()) && (5..=8).contains(&t) && k % 32 == 0 && ns.iter().all(|&n| n > 0 && n % rows == 0)
    }

    /// y_i [t, n_i] = x [t, k] W_i^T for 1-4 matrices of the same x in one dispatch, each row of
    /// each y_i computed exactly as `encode` computes it. Fills the grid where one small matrix
    /// alone would not (k and v: 8 threadgroups each for 20 GPU cores).
    pub fn encode_many(&self, b: &mut Batch, mats: &[Mat], x: Arg, k: usize, t: usize) {
        let ns: Vec<usize> = mats.iter().map(|m| m.4).collect();
        assert!(Self::supports_many(&ns, k, t), "small-batch matmul of several: {t} rows of {ns:?} x {k}");
        let (_, nsg, tn) = KPERM;
        let mut args = vec![x];
        let mut n4 = [0u32; 4];
        for i in 0..4 {
            // a missing matrix has no rows: its arguments are never read
            let (codes, scales, biases, y, n) = mats.get(i).unwrap_or(&mats[0]).clone();
            args.extend([codes, scales, biases, y]);
            n4[i] = if i < mats.len() { n as u32 } else { 0 };
        }
        args.extend([Arg::u32(k as u32), Arg::pod(&n4), Arg::u32(t as u32)]);
        let total: usize = ns.iter().sum();
        b.groups(&self.kperm4[(t % 8 == 0) as usize], &args, [total.div_ceil(8 * tn * nsg), 1, 1], [nsg * 32, 1, 1]);
    }

    /// y [t, n] = x [t, k] W^T, W [n, k] as 4-bit codes with MLX's float32 scales and biases.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, b: &mut Batch, codes: Arg, scales: Arg, biases: Arg, x: Arg, y: Arg, n: usize, k: usize, t: usize) {
        assert!(Self::supports(n, k, t), "small-batch matmul: {t} rows of {n} x {k}");
        let ((_, nsg, tn), p) = if t <= 8 { (KPERM, &self.kperm) } else { (PLAIN, &self.plain) };
        let args = [x, codes, scales, biases, y, Arg::u32(k as u32), Arg::u32(n as u32), Arg::u32(t as u32)];
        b.groups(&p[(t % 8 == 0) as usize], &args, [n.div_ceil(8 * tn * nsg), 1, 1], [nsg * 32, 1, 1]);
    }
}
