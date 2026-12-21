//! Everything that depends only on the patch grid: pixels to patches, the window order and its
//! segments, the position-table taps, the RoPE tables and the 2 x 2 merge order. These mirror the
//! transformers helpers in vision_utils.py that the fixtures recorded (window.*, pos_interp.*,
//! rope.*, merge.shuffle_index).

use anyhow::{bail, Result};

use crate::{HEAD_DIM, MERGE, PATCH, PATCH_DIM, POS_SIDE, ROPE_THETA, WINDOW};

/// A patch grid (t, h, w) in 14-px patches, as image_grid_thw. Images have t = 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl Grid {
    pub fn from_thw(thw: &[i64]) -> Result<Self> {
        let &[t, h, w] = thw else { bail!("a grid is (t, h, w), got {thw:?}") };
        if t < 1 || h < 1 || w < 1 {
            bail!("a grid needs positive sides, got {thw:?}");
        }
        Ok(Self { t: t as usize, h: h as usize, w: w as usize })
    }

    pub fn patches(&self) -> usize {
        self.t * self.h * self.w
    }

    /// merged tokens: one per 2 x 2 block of patches
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }
}

/// An image already resized to a multiple of 28 px, [height, width, 3] u8 RGB, as the processor's
/// pixel_values [patches, 1176] and its grid. Patches in raster order; within a patch feature
/// t * 588 + channel * 196 + y * 14 + x, the two frames identical. Normalized as
/// (u8 - 127.5) / 127.5 in float32, which is bit-exact to the processor; (u8 / 255 - 0.5) / 0.5 is
/// 1 ulp off on a few percent of the values.
pub fn patchify(rgb: &[u8], height: usize, width: usize) -> Result<(Vec<f32>, Grid)> {
    let cell = PATCH * MERGE;
    if height == 0 || width == 0 || height % cell != 0 || width % cell != 0 {
        bail!("{height} x {width} px isn't a positive multiple of {cell} px on each side");
    }
    if rgb.len() != height * width * 3 {
        bail!("{} bytes for a {height} x {width} RGB image", rgb.len());
    }
    let (gh, gw) = (height / PATCH, width / PATCH);
    let frame = PATCH_DIM / 2;
    let mut out = vec![0f32; gh * gw * PATCH_DIM];
    for r in 0..gh {
        for c in 0..gw {
            let p = &mut out[(r * gw + c) * PATCH_DIM..(r * gw + c + 1) * PATCH_DIM];
            for ch in 0..3 {
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let u = rgb[((r * PATCH + y) * width + c * PATCH + x) * 3 + ch];
                        let v = (u as f32 - 127.5) / 127.5;
                        let f = ch * PATCH * PATCH + y * PATCH + x;
                        p[f] = v;
                        p[frame + f] = v;
                    }
                }
            }
        }
    }
    Ok((out, Grid { t: 1, h: gh, w: gw }))
}

/// The window order: `index[i]` is the raster index of the i-th token in window order, and `cu`
/// the window boundaries. Windows are WINDOW x WINDOW patches from the top-left, the last row and
/// column of windows ragged, enumerated row-major, tokens row-major within each (vision_utils'
/// get_vision_window_index with spatial_merge_size 1; its padding only adds empty windows, which
/// it then drops).
pub fn window_index(grid: Grid) -> (Vec<usize>, Vec<usize>) {
    let (gh, gw) = (grid.h, grid.w);
    let mut index = Vec::with_capacity(grid.patches());
    let mut cu = vec![0];
    for frame in 0..grid.t {
        let base = frame * gh * gw;
        for wr in 0..gh.div_ceil(WINDOW) {
            for wc in 0..gw.div_ceil(WINDOW) {
                for r in wr * WINDOW..((wr + 1) * WINDOW).min(gh) {
                    for c in wc * WINDOW..((wc + 1) * WINDOW).min(gw) {
                        index.push(base + r * gw + c);
                    }
                }
                cu.push(index.len());
            }
        }
    }
    (index, cu)
}

/// The position table resampled to the grid, raster order: four taps (row * 32 + col, taps clamped
/// into the table) and their weights. Separable bilinear with half-pixel centres and zero padding:
/// on an axis of n patches, src = (i + 0.5) * 32 / n - 0.5, taps floor(src) and floor(src) + 1,
/// weight max(0, 1 - |src - tap|), and 0 for a tap outside the table (so border rows lose weight
/// rather than repeat the edge). Same float32 operations, in the same order, as
/// vision_utils._interpolation_axis_taps_weights.
pub fn pos_interp(grid: Grid) -> (Vec<[usize; 4]>, Vec<[f32; 4]>) {
    let rows: Vec<_> = (0..grid.h).map(|i| axis_taps(i, grid.h)).collect();
    let cols: Vec<_> = (0..grid.w).map(|j| axis_taps(j, grid.w)).collect();
    let (mut taps, mut weights) = (Vec::with_capacity(grid.patches()), Vec::with_capacity(grid.patches()));
    for _frame in 0..grid.t {
        for (rt, rw) in &rows {
            for (ct, cw) in &cols {
                taps.push([rt[0] * POS_SIDE + ct[0], rt[0] * POS_SIDE + ct[1], rt[1] * POS_SIDE + ct[0], rt[1] * POS_SIDE + ct[1]]);
                weights.push([rw[0] * cw[0], rw[0] * cw[1], rw[1] * cw[0], rw[1] * cw[1]]);
            }
        }
    }
    (taps, weights)
}

fn axis_taps(i: usize, n: usize) -> ([usize; 2], [f32; 2]) {
    let side = POS_SIDE as i64;
    let src = (i as f32 + 0.5) * POS_SIDE as f32 / n as f32 - 0.5;
    let floor = src.floor();
    let (mut taps, mut weights) = ([0usize; 2], [0f32; 2]);
    for o in 0..2 {
        let raw = floor as i64 + o as i64;
        let distance = (src - floor - o as f32).abs();
        let w = (1.0 - distance).max(0.0);
        weights[o] = if (0..side).contains(&raw) { w } else { 0.0 };
        taps[o] = raw.clamp(0, side - 1) as usize;
    }
    (taps, weights)
}

/// RoPE cos and sin, [tokens, 96] each, one row per position (pw, ph) = (w + 1, h + 1).
/// inv_freq[j] = 1 / 10000^(2j / 48) for j < 24; a row is
/// [ f(pw) | f(ph) | f(pw) | f(ph) ], 24 each, so rotate_half pairs dims d and d + 48: dims 0-23
/// turn by the width angle, 24-47 by the height angle. Angles pw * inv_freq[j] are float32
/// products, as transformers computes them; cos and sin are float32 (the fixtures' precision, not
/// the bfloat16 transformers would use running in bfloat16).
pub fn rope_tables(position_ids: &[[usize; 2]]) -> (Vec<f32>, Vec<f32>) {
    const QUARTER: usize = HEAD_DIM / 4;
    let inv: [f32; QUARTER] = std::array::from_fn(|j| {
        let exponent = (2 * j) as f32 / (HEAD_DIM / 2) as f32;
        1.0 / (ROPE_THETA.powf(exponent as f64) as f32)
    });
    let n = position_ids.len();
    let (mut cos, mut sin) = (vec![0f32; n * HEAD_DIM], vec![0f32; n * HEAD_DIM]);
    for (i, &[pw, ph]) in position_ids.iter().enumerate() {
        for (axis, pos) in [(0, pw), (1, ph)] {
            for (j, &f) in inv.iter().enumerate() {
                let angle = pos as f32 * f;
                let (s, c) = (angle as f64).sin_cos();
                for half in 0..2 {
                    let d = i * HEAD_DIM + half * (HEAD_DIM / 2) + axis * QUARTER + j;
                    cos[d] = c as f32;
                    sin[d] = s as f32;
                }
            }
        }
    }
    (cos, sin)
}

/// The 2 x 2 merge's gather: blocks row-major, within a block (0,0), (0,1), (1,0), (1,1); entry
/// 4b + k is the raster index of block b's k-th patch (transformers' merge.shuffle_index).
pub fn merge_index(grid: Grid) -> Vec<usize> {
    let mut index = Vec::with_capacity(grid.patches());
    for frame in 0..grid.t {
        let base = frame * grid.h * grid.w;
        for br in 0..grid.h / MERGE {
            for bc in 0..grid.w / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        index.push(base + (br * MERGE + dy) * grid.w + bc * MERGE + dx);
                    }
                }
            }
        }
    }
    index
}

/// What the encoder needs from the grid, computed once per image.
pub struct Geometry {
    pub grid: Grid,
    /// raster index of each token in window order
    pub window_index: Vec<usize>,
    /// window-attention segments, in window order
    pub cu_window: Vec<usize>,
    /// full-attention segments: one per frame
    pub cu_full: Vec<usize>,
    /// (w + 1, h + 1) per token, window order
    pub position_ids: Vec<[usize; 2]>,
    /// position-table taps and weights per patch, raster order
    pub pos_taps: Vec<[usize; 4]>,
    pub pos_weights: Vec<[f32; 4]>,
    /// [tokens, 96], window order
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub merge_index: Vec<usize>,
}

impl Geometry {
    pub fn new(grid: Grid) -> Result<Self> {
        if grid.t != 1 {
            bail!("only images (t = 1) are supported, got a grid of {grid:?}");
        }
        if grid.h == 0 || grid.w == 0 || grid.h % MERGE != 0 || grid.w % MERGE != 0 {
            bail!("a grid of {grid:?} can't be merged 2 x 2");
        }
        let (window_index, cu_window) = window_index(grid);
        let position_ids: Vec<[usize; 2]> =
            window_index.iter().map(|&p| [p % grid.w + 1, p / grid.w % grid.h + 1]).collect();
        let (cos, sin) = rope_tables(&position_ids);
        let (pos_taps, pos_weights) = pos_interp(grid);
        let cu_full: Vec<usize> = (0..=grid.t).map(|f| f * grid.h * grid.w).collect();
        Ok(Self { grid, window_index, cu_window, cu_full, position_ids, pos_taps, pos_weights, cos, sin, merge_index: merge_index(grid) })
    }
}
