//! MLX's 4-bit matmul kernels (src/mlx/quantized.metal, vendored by scripts/vendor_mlx.py, MIT),
//! run on Meta's checkpoint: MLX's 4-bit codes are byte for byte Meta's packing (two codes per
//! byte, low nibble first), so the codes are used as stored. Only the group parameters change form:
//! Meta's w = (q + offset) * scale becomes MLX's w = q * scale + bias with bias = offset * scale,
//! computed once at load in float32 (exact: a product of two fp16 values fits in fp32's mantissa).
//!
//! Instantiated with float32 activations, like the rest of the engine, for Meta's group of 256.
//! Launch rules follow MLX's host code: qmv for few tokens (each token reads the weights), qmm_t
//! (32 x 32 tiles on the matrix units) for many. The half-precision qmm_t also comes in larger
//! tiles (QmmTile), MLX's own template with BM and BN of 64, picked by row count (BY_ROWS).

use anyhow::Result;
use mtl::{Arg, Batch, Gpu, Pipeline};

pub const SRC: &str = concat!(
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
// larger tiles for half (QmmTile): <T, group, bits, aligned_N, batched, has_global_scale, BM, BK, BN>
MUSE_KERNEL("muse_qmm_t_half_64x32", affine_qmm_t, half, 256, 4, true, false, false, 64, 32, 32)
MUSE_KERNEL("muse_qmm_t_half_64x32_unaligned", affine_qmm_t, half, 256, 4, false, false, false, 64, 32, 32)
MUSE_KERNEL("muse_qmm_t_half_32x64", affine_qmm_t, half, 256, 4, true, false, false, 32, 32, 64)
MUSE_KERNEL("muse_qmm_t_half_32x64_unaligned", affine_qmm_t, half, 256, 4, false, false, false, 32, 32, 64)
MUSE_KERNEL("muse_qmm_t_half_64x64", affine_qmm_t, half, 256, 4, true, false, false, 64, 32, 64)
MUSE_KERNEL("muse_qmm_t_half_64x64_unaligned", affine_qmm_t, half, 256, 4, false, false, false, 64, 32, 64)
"#
);

/// MLX's template text alone (mlx/quantized.metal), for kernel sources that instantiate its
/// templates in their own source strings, so that the strings above stay as they are.
pub const QUANTIZED_SRC: &str = include_str!("mlx/quantized.metal");

/// The group size the kernels are instantiated for.
pub const GROUP: usize = 256;

/// MLX's 32-row-tile kernel for 16-bit activations, scales and biases (`ty`: "half" or "bf16"),
/// for measuring (examples/matmul.rs).
pub fn qmm_16bit(gpu: &Gpu, ty: &str) -> Result<Pipeline> {
    gpu.pipeline(SRC, &format!("muse_qmm_t_{ty}"), &[])
}

/// The tile of the half-precision qmm_t (`MlxMatmul::encode16_tiled`): BM rows of x (tokens) by BN
/// rows of W (outputs) per threadgroup, BK = 32, always 2 x 2 SIMD groups (128 threads). MLX's own
/// is 32 x 32; a larger tile dequantizes each weight fewer times per multiply-add (BM) and reads each
/// x tile fewer times (BN), with fewer threadgroups to fill the GPU. Every tile sums each output's
/// products in the same order with the same matrix-unit operations, so the same values, bit for
/// bit (tests/qmm.rs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QmmTile {
    #[default]
    T32x32,
    T64x32,
    T32x64,
    T64x64,
}

impl QmmTile {
    pub const ALL: [QmmTile; 4] = [QmmTile::T32x32, QmmTile::T64x32, QmmTile::T32x64, QmmTile::T64x64];

    /// (BM, BN)
    pub fn dims(self) -> (usize, usize) {
        match self {
            QmmTile::T32x32 => (32, 32),
            QmmTile::T64x32 => (64, 32),
            QmmTile::T32x64 => (32, 64),
            QmmTile::T64x64 => (64, 64),
        }
    }

    /// "BMxBN", as `parse` takes it
    pub fn name(self) -> &'static str {
        match self {
            QmmTile::T32x32 => "32x32",
            QmmTile::T64x32 => "64x32",
            QmmTile::T32x64 => "32x64",
            QmmTile::T64x64 => "64x64",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name() == s)
    }

    /// BY_ROWS's tile for a t-row matmul: the entry of t's 32-row block, the last past 512 rows
    pub fn for_rows(t: usize) -> QmmTile {
        BY_ROWS[((t.max(1) - 1) / 32).min(BY_ROWS.len() - 1)]
    }

    /// the aligned kernel's name in SRC (the unaligned one adds "_unaligned")
    fn kernel(self) -> &'static str {
        match self {
            QmmTile::T32x32 => "muse_qmm_t_half",
            QmmTile::T64x32 => "muse_qmm_t_half_64x32",
            QmmTile::T32x64 => "muse_qmm_t_half_32x64",
            QmmTile::T64x64 => "muse_qmm_t_half_64x64",
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

impl std::fmt::Display for QmmTile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The half-precision qmm_t's tile by row count (QmmTile::for_rows, TileChoice::ByRows): one tile
/// per 32-row block of a matmul's rows, entry i for t in 32i+1 ..= 32i+32, the last also for t
/// past 512 (only a chunk over 512 rows). Set from `examples/qmm_rows sweep` (item 8c). Rows 1-16
/// never reach qmm_t for Muse's shapes: the small-batch kernels take them.
///
/// Set by `qmm_rows sweep` (2026-12-22): per block, the tile with the least time per forward summed
/// over the block's first and last row count. 32-row tiles where a 64-row tile pads 32 rows more
/// (t mod 64 in 1-32: 32x32 to 32 rows, then 32x64) and at 33-64 rows (32x32); 64-row tiles in the
/// other blocks past 96 rows (64x32 at 97-128, then 64x64), where both pad alike and 64 rows
/// dequantize each weight half as often.
pub const BY_ROWS: [QmmTile; 16] = [
    QmmTile::T32x32,
    QmmTile::T32x32,
    QmmTile::T32x64,
    QmmTile::T64x32,
    QmmTile::T32x64,
    QmmTile::T64x64,
    QmmTile::T32x64,
    QmmTile::T64x64,
    QmmTile::T32x64,
    QmmTile::T64x64,
    QmmTile::T32x64,
    QmmTile::T64x64,
    QmmTile::T32x64,
    QmmTile::T64x64,
    QmmTile::T32x64,
    QmmTile::T64x64,
];

/// How the half-precision qmm_t's tile is picked for a t-row matmul (Muse::qmm_tile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileChoice {
    /// BY_ROWS's entry for t's 32-row block
    ByRows,
    /// the same tile at every t
    Fixed(QmmTile),
}

impl TileChoice {
    /// the tile for a t-row matmul
    pub fn tile(self, t: usize) -> QmmTile {
        match self {
            TileChoice::ByRows => QmmTile::for_rows(t),
            TileChoice::Fixed(tile) => tile,
        }
    }

    /// "rows" (ByRows) or a tile's name (Fixed), as Display writes them
    pub fn parse(s: &str) -> Option<Self> {
        if s == "rows" {
            Some(TileChoice::ByRows)
        } else {
            QmmTile::parse(s).map(TileChoice::Fixed)
        }
    }
}

impl std::fmt::Display for TileChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TileChoice::ByRows => f.write_str("rows"),
            TileChoice::Fixed(tile) => f.write_str(tile.name()),
        }
    }
}

pub struct MlxMatmul {
    qmv: Pipeline,
    qmv_fast: Pipeline,
    qmm: Pipeline,
    qmm_unaligned: Pipeline,
    /// half precision, by QmmTile::index: [aligned, unaligned]
    qmm16: Vec<[Pipeline; 2]>,
}

impl MlxMatmul {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        // no defines: MLX's templates have parameters named D and T
        let p = |f: &str| gpu.pipeline(SRC, f, &[]);
        let half = |tile: QmmTile| -> Result<[Pipeline; 2]> {
            let name = tile.kernel();
            Ok([p(name)?, p(&format!("{name}_unaligned"))?])
        };
        Ok(Self {
            qmv: p("muse_qmv")?,
            qmv_fast: p("muse_qmv_fast")?,
            qmm: p("muse_qmm_t")?,
            qmm_unaligned: p("muse_qmm_t_unaligned")?,
            qmm16: QmmTile::ALL.into_iter().map(half).collect::<Result<_>>()?,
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
    /// qmm_t with half-precision x, y, scales and biases, in MLX's 32 x 32 tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn encode16(&self, b: &mut Batch, codes: Arg, scales: Arg, biases: Arg, x: Arg, y: Arg, n: usize, k: usize, t: usize) {
        self.encode16_tiled(b, codes, scales, biases, x, y, n, k, t, QmmTile::T32x32);
    }

    /// encode16 in `tile`s. The aligned kernel reads whole BN-row tiles of W unchecked, so it runs
    /// only when BN divides n; the unaligned one checks the last tile's rows. Any t: the last
    /// BM-row tile of x is always checked.
    #[allow(clippy::too_many_arguments)]
    pub fn encode16_tiled(
        &self,
        b: &mut Batch,
        codes: Arg,
        scales: Arg,
        biases: Arg,
        x: Arg,
        y: Arg,
        n: usize,
        k: usize,
        t: usize,
        tile: QmmTile,
    ) {
        let (bm, bn) = tile.dims();
        let p = &self.qmm16[tile.index()][(n % bn != 0) as usize];
        let unused = (0..8).map(|_| Arg::Bytes(vec![0; 8]));
        let args: Vec<Arg> =
            [codes, scales, biases, x, y, Arg::i32(k as i32), Arg::i32(n as i32), Arg::i32(t as i32)].into_iter().chain(unused).collect();
        b.groups(p, &args, [n.div_ceil(bn), t.div_ceil(bm), 1], [128, 1, 1]);
    }
}

/// MLX's float32 (scale, bias) per group from Meta's fp16 (scale, offset).
pub fn scales_and_biases(scale: &[half::f16], offset: &[half::f16]) -> (Vec<f32>, Vec<f32>) {
    let s: Vec<f32> = scale.iter().map(|x| x.to_f32()).collect();
    let b = s.iter().zip(offset).map(|(s, o)| s * o.to_f32()).collect();
    (s, b)
}
