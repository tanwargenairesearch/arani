//! MLX's 4-bit matmul kernels (src/mlx/quantized.metal, vendored by scripts/vendor_mlx.py, MIT),
//! run on Meta's checkpoint: MLX's 4-bit codes are byte for byte Meta's packing (two codes per
//! byte, low nibble first), so the codes are used as stored. Only the group parameters change form:
//! Meta's w = (q + offset) * scale becomes MLX's w = q * scale + bias with bias = offset * scale,
//! computed once at load in float32 (exact: a product of two fp16 values fits in fp32's mantissa).
//!
//! Instantiated with float32 activations, like the rest of the engine, for Meta's group of 256.
//! Launch rules follow MLX's host code: qmv for few tokens (each token reads the weights), qmm_t
//! (32 x 32 tiles on the matrix units) for many.

use anyhow::Result;
use mtl::{Arg, Batch, Gpu, Pipeline};

const SRC: &str = concat!(
    include_str!("mlx/quantized.metal"),
    r#"
#define MUSE_KERNEL(name, func, ...) \
    template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
MUSE_KERNEL("muse_qmv", affine_qmv, float, 256, 4, false)
MUSE_KERNEL("muse_qmv_fast", affine_qmv_fast, float, 256, 4, false)
MUSE_KERNEL("muse_qmm_t", affine_qmm_t, float, 256, 4, true, false)
MUSE_KERNEL("muse_qmm_t_unaligned", affine_qmm_t, float, 256, 4, false, false)
MUSE_KERNEL("muse_qmm_t_half", affine_qmm_t, half, 256, 4, true, false)
MUSE_KERNEL("muse_qmm_t_half_unaligned", affine_qmm_t, half, 256, 4, false, false)
MUSE_KERNEL("muse_qmm_t_bf16", affine_qmm_t, bfloat16_t, 256, 4, true, false)
"#
);

/// The group size the kernels are instantiated for.
pub const GROUP: usize = 256;

/// MLX's 32-row-tile kernel for 16-bit activations, scales and biases (`ty`: "half" or "bf16"),
/// for measuring (examples/matmul.rs).
pub fn qmm_16bit(gpu: &Gpu, ty: &str) -> Result<Pipeline> {
    gpu.pipeline(SRC, &format!("muse_qmm_t_{ty}"), &[])
}

pub struct MlxMatmul {
    qmv: Pipeline,
    qmv_fast: Pipeline,
    qmm: Pipeline,
    qmm_unaligned: Pipeline,
    /// half precision: [aligned, unaligned]
    qmm16: [Pipeline; 2],
}

impl MlxMatmul {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        // no defines: MLX's templates have parameters named D and T
        let p = |f: &str| gpu.pipeline(SRC, f, &[]);
        Ok(Self {
            qmv: p("muse_qmv")?,
            qmv_fast: p("muse_qmv_fast")?,
            qmm: p("muse_qmm_t")?,
            qmm_unaligned: p("muse_qmm_t_unaligned")?,
            qmm16: [p("muse_qmm_t_half")?, p("muse_qmm_t_half_unaligned")?],
        })
    }

    /// y [t, n] = x [t, k] W^T, W [n, k] as 4-bit codes with float32 scales and biases per group.
    /// `tiles`: qmm_t (many tokens) rather than qmv (each token reads the weights).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(&self, b: &mut Batch, codes: Arg, scales: Arg, biases: Arg, x: Arg, y: Arg, n: usize, k: usize, t: usize, tiles: bool) {
        // the batched-launch arguments, unused with batched = false but declared by the kernels
        let unused = || [Arg::i32(0), Arg::Bytes(vec![0; 8]), Arg::Bytes(vec![0; 8]), Arg::i32(0)]
            .into_iter()
            .chain((0..4).map(|_| Arg::Bytes(vec![0; 8])));
        let (k32, n32) = (Arg::i32(k as i32), Arg::i32(n as i32));
        if tiles {
            let p = if n % 32 == 0 { &self.qmm } else { &self.qmm_unaligned };
            let args: Vec<Arg> = [codes, scales, biases, x, y, k32, n32, Arg::i32(t as i32)].into_iter().chain(unused()).collect();
            b.groups(p, &args, [n.div_ceil(32), t.div_ceil(32), 1], [128, 1, 1]);
        } else {
            let p = if k % 512 == 0 && n % 8 == 0 { &self.qmv_fast } else { &self.qmv };
            let args: Vec<Arg> = [codes, scales, biases, x, y, k32, n32].into_iter().chain(unused()).collect();
            b.groups(p, &args, [t, n.div_ceil(8), 1], [64, 1, 1]);
        }
    }
}

impl MlxMatmul {
    /// qmm_t with half-precision x, y, scales and biases.
    #[allow(clippy::too_many_arguments)]
    pub fn encode16(&self, b: &mut Batch, codes: Arg, scales: Arg, biases: Arg, x: Arg, y: Arg, n: usize, k: usize, t: usize) {
        let p = &self.qmm16[(n % 32 != 0) as usize];
        let unused = (0..8).map(|_| Arg::Bytes(vec![0; 8]));
        let args: Vec<Arg> =
            [codes, scales, biases, x, y, Arg::i32(k as i32), Arg::i32(n as i32), Arg::i32(t as i32)].into_iter().chain(unused).collect();
        b.groups(p, &args, [n.div_ceil(32), t.div_ceil(32), 1], [128, 1, 1]);
    }
}

/// MLX's float32 (scale, bias) per group from Meta's fp16 (scale, offset).
pub fn scales_and_biases(scale: &[half::f16], offset: &[half::f16]) -> (Vec<f32>, Vec<f32>) {
    let s: Vec<f32> = scale.iter().map(|x| x.to_f32()).collect();
    let b = s.iter().zip(offset).map(|(s, o)| s * o.to_f32()).collect();
    (s, b)
}
