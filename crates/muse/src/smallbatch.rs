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
    plain: [Pipeline; 2],
}

impl SmallBatch {
    pub const ROWS: RangeInclusive<usize> = 5..=16;

    pub fn new(gpu: &Gpu, group: usize) -> Result<Self> {
        let p = |f: &str, (mt, nsg, tn): (usize, usize, usize), full: bool| {
            let d = [("MT", mt), ("NSG", nsg), ("TN", tn), ("FULL", full as usize), ("GS", group)];
            gpu.pipeline(SRC, f, &d.map(|(k, v)| (k, v.to_string())))
        };
        Ok(Self {
            kperm: [p("sbmm_kperm", KPERM, false)?, p("sbmm_kperm", KPERM, true)?],
            plain: [p("sbmm", PLAIN, false)?, p("sbmm", PLAIN, true)?],
        })
    }

    pub fn supports(n: usize, k: usize, t: usize) -> bool {
        Self::ROWS.contains(&t) && n % 16 == 0 && k % 32 == 0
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
