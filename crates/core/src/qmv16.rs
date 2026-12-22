//! MLX's 4-bit matrix-vector kernels (qmv_fast and qmv, the ones mlx.rs runs for 1-4 rows: a decode
//! row) ported to read the checkpoint's own group parameters, Meta's half scales and offsets
//! (mapped), rather than MLX's float32 scale and bias tables computed from them at load. The same y,
//! bit for bit (qmv16.metal says why), from half the bytes of group parameters: a decode token
//! reads 0.41 GB of them rather than 0.83 GB, of about 14 GB. And up to four matrices of the same x
//! in one dispatch (encode_many: q|k|v|gate, the MLP's gate|up), so that k and v (256 rows, 32
//! threadgroups each) no longer run alone on a mostly idle GPU.
//!
//! qmv16.metal is compiled after MLX's source and calls its helpers, so this is a second compile of
//! that source, with no defines (MLX's templates have parameters named D and T).

use anyhow::Result;
use mtl::{Arg, Batch, Gpu, Pipeline};

use crate::mlx::GROUP;
use crate::smallbatch::Mat;

pub const SRC: &str = concat!(include_str!("mlx/quantized.metal"), include_str!("qmv16.metal"));

/// Rows of W per threadgroup: 2 SIMD groups of 4 rows (MLX's qmv launch).
const ROWS: usize = 8;
const THREADS: usize = 64;

pub struct Qmv16 {
    /// one matrix: [qmv, qmv_fast]
    one: [Pipeline; 2],
    /// 1-4 matrices of the same x: [qmv, qmv_fast]
    many: [Pipeline; 2],
}

impl Qmv16 {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let p = |f: &str| gpu.pipeline(SRC, f, &[]);
        Ok(Self { one: [p("qmv16")?, p("qmv16_fast")?], many: [p("qmv16_many")?, p("qmv16_fast_many")?] })
    }

    /// MLX's choice between its two kernels (MlxMatmul::encode): qmv_fast when K is a multiple of
    /// 512 and N of 8, else qmv. Ours follows it, since the two sum in different orders.
    fn fast(n: usize, k: usize) -> bool {
        k % 512 == 0 && n % 8 == 0
    }

    /// Whether `encode` takes a matrix of n rows and k columns: k a multiple of the group (every
    /// checkpoint matrix's), so that every lane takes part in qmv's last block.
    pub fn supports(n: usize, k: usize) -> bool {
        n > 0 && k > 0 && k % GROUP == 0
    }

    /// y [t, n] = x [t, k] W^T, W [n, k] as 4-bit codes with half scales and offsets per group (w =
    /// (q + offset) * scale): what MlxMatmul::encode (qmv, tiles = false) computes from MLX's
    /// float32 tables, bit for bit. Any t, each row reading the weights; Muse runs 1-4.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, b: &mut Batch, codes: Arg, scales: Arg, offsets: Arg, x: Arg, y: Arg, n: usize, k: usize, t: usize) {
        assert!(Self::supports(n, k) && t > 0, "qmv from half parameters: {t} rows of {n} x {k}, groups of {GROUP}");
        let p = &self.one[Self::fast(n, k) as usize];
        let args = [codes, scales, offsets, x, y, Arg::i32(k as i32), Arg::i32(n as i32)];
        b.groups(p, &args, [t, n.div_ceil(ROWS), 1], [THREADS, 1, 1]);
    }

    /// Whether `encode_many` takes these 1-4 matrices of k columns: every matrix's rows a multiple
    /// of a threadgroup's (8), k of the group.
    pub fn supports_many(ns: &[usize], k: usize) -> bool {
        (1..=4).contains(&ns.len()) && k > 0 && k % GROUP == 0 && ns.iter().all(|&n| n > 0 && n % ROWS == 0)
    }

    /// y_i [t, n_i] = x [t, k] W_i^T for 1-4 matrices of the same x in one dispatch (codes, half
    /// scales, half offsets, y, n per matrix), each row of each y_i computed exactly as `encode`
    /// computes it: the threadgroups are spread over all the matrices' rows.
    pub fn encode_many(&self, b: &mut Batch, mats: &[Mat], x: Arg, k: usize, t: usize) {
        let ns: Vec<usize> = mats.iter().map(|m| m.4).collect();
        assert!(Self::supports_many(&ns, k) && t > 0, "qmv of several from half parameters: {t} rows of {ns:?} x {k}");
        let mut args = vec![x];
        let mut n4 = [0i32; 4];
        for i in 0..4 {
            // a missing matrix has no rows: its arguments are never read
            let (codes, scales, offsets, y, n) = mats.get(i).unwrap_or(&mats[0]).clone();
            args.extend([codes, scales, offsets, y]);
            n4[i] = if i < mats.len() { n as i32 } else { 0 };
        }
        args.extend([Arg::i32(k as i32), Arg::pod(&n4)]);
        // every n a multiple of 8, so MLX's choice depends on k alone: the same for every matrix
        let p = &self.many[Self::fast(ROWS, k) as usize];
        let total: usize = ns.iter().sum();
        b.groups(p, &args, [t, total / ROWS, 1], [THREADS, 1, 1]);
    }
}
