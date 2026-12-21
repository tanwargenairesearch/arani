//! The forward pass, recording every stage the fixtures hold.

use anyhow::{bail, Result};

use crate::geometry::{Geometry, Grid};
use crate::ops::{add, attention, gather_rows, rms_norm, rope, scatter_rows, Act};
use crate::weights::{Layer, VisionWeights};
use crate::{is_full_attention, HIDDEN, LAYERS, MERGE, MERGED, PATCH_DIM, RMS_EPS, TEXT_HIDDEN};

/// Layers whose outputs `encode` keeps (the fixtures' layer00.out, layer03.out, layer49.out): the
/// first window layer, the first full-attention layer and the last.
pub const KEEP_LAYERS: [usize; 3] = [0, 3, 49];

/// Layer 0's internals, window order (the fixtures' layer00.*).
pub struct Layer0 {
    pub norm1: Vec<f32>,
    /// q_proj and k_proj outputs before RoPE (rows in the stored half-split order)
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// attention after proj, before the residual add
    pub attn: Vec<f32>,
    /// norm2 of input + attn
    pub norm2: Vec<f32>,
    /// fc2(gelu(fc1(.))), before the residual add
    pub mlp: Vec<f32>,
}

/// Every stage of one image. Row-major float32; [patches, 1536] tensors are in raster order except
/// the layer tensors, which are in window order like the fixtures'.
pub struct Stages {
    pub geometry: Geometry,
    /// patch embedding, before the position embedding
    pub pre_pos: Vec<f32>,
    pub post_pos: Vec<f32>,
    pub ln_pre: Vec<f32>,
    pub layer0: Option<Layer0>,
    /// (layer, output) for KEEP_LAYERS, window order
    pub layers: Vec<(usize, Vec<f32>)>,
    /// raster order again
    pub ln_post: Vec<f32>,
    /// [tokens, 6144]
    pub merged: Vec<f32>,
    /// [tokens, 4096]
    pub adapted: Vec<f32>,
    /// [tokens, 6656]
    pub projected: Vec<f32>,
    /// [tokens, 6656]: perception_emb_norm's output, the rows that replace the image tokens'
    /// embeddings in the decoder
    pub last: Vec<f32>,
}

impl Stages {
    /// A stage by the fixture tensor's name (manifest.json `tensors`); None if not recorded.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        let l0 = self.layer0.as_ref();
        let v: &Vec<f32> = match name {
            "patch_embed.pre_pos" => &self.pre_pos,
            "patch_embed.post_pos" => &self.post_pos,
            "ln_pre.out" => &self.ln_pre,
            "rope.cos" => &self.geometry.cos,
            "rope.sin" => &self.geometry.sin,
            "layer00.norm1_out" => &l0?.norm1,
            "layer00.q_proj_out" => &l0?.q,
            "layer00.k_proj_out" => &l0?.k,
            "layer00.v_proj_out" => &l0?.v,
            "layer00.attn_out" => &l0?.attn,
            "layer00.norm2_out" => &l0?.norm2,
            "layer00.mlp_out" => &l0?.mlp,
            "ln_post.out" => &self.ln_post,
            "merge.out" => &self.merged,
            "adapter.out" => &self.adapted,
            "projection.out" => &self.projected,
            "perception_emb_norm.out" => &self.last,
            _ => {
                // layerNN.out
                let layer: usize = name.strip_prefix("layer")?.strip_suffix(".out")?.parse().ok()?;
                &self.layers.iter().find(|(l, _)| *l == layer)?.1
            }
        };
        (!v.is_empty()).then_some(v.as_slice())
    }
}

/// The whole path for one image's pixel_values [patches, 1176] (raster order, as the processor or
/// `patchify` gives them), keeping every stage.
pub fn encode(w: &VisionWeights, pixels: &[f32], grid: Grid) -> Result<Stages> {
    run(w, pixels, grid, true)
}

/// The image's embeddings only: [tokens, 6656], token k the merged cell (k / (w/2), k % (w/2)).
pub fn embed(w: &VisionWeights, pixels: &[f32], grid: Grid) -> Result<Vec<f32>> {
    Ok(run(w, pixels, grid, false)?.last)
}

fn keep(record: bool, x: &[f32]) -> Vec<f32> {
    if record {
        x.to_vec()
    } else {
        Vec::new()
    }
}

fn run(w: &VisionWeights, pixels: &[f32], grid: Grid, record: bool) -> Result<Stages> {
    let geo = Geometry::new(grid)?;
    let n = grid.patches();
    if pixels.len() != n * PATCH_DIM {
        bail!("{} pixel values for a grid of {grid:?} ({n} patches of {PATCH_DIM})", pixels.len());
    }
    if w.layers.len() != LAYERS {
        bail!("{} layers loaded, the encoder has {LAYERS}", w.layers.len());
    }

    let mut x = w.patch.forward(pixels, n, Act::None);
    let pre_pos = keep(record, &x);
    add_position(&mut x, &geo, &w.pos_table);
    let post_pos = keep(record, &x);
    let x = w.ln_pre.forward(&x);
    let ln_pre = keep(record, &x);

    let mut x = gather_rows(&x, HIDDEN, &geo.window_index);
    let mut layer0: Option<Layer0> = None;
    let mut layers: Vec<(usize, Vec<f32>)> = Vec::new();
    for (l, layer) in w.layers.iter().enumerate() {
        let cu = if is_full_attention(l) { &geo.cu_full } else { &geo.cu_window };
        let internals = layer_forward(layer, &mut x, &geo.cos, &geo.sin, cu, record && l == 0);
        if l == 0 {
            layer0 = internals;
        }
        if record && KEEP_LAYERS.contains(&l) {
            layers.push((l, x.clone()));
        }
    }
    let x = scatter_rows(&x, HIDDEN, &geo.window_index);

    let x = w.ln_post.forward(&x);
    let ln_post = keep(record, &x);
    let x = merge(&x, &geo.merge_index);
    let merged = keep(record, &x);
    let tokens = grid.tokens();
    let x = w.adapter_fc1.forward(&x, tokens, Act::Gelu);
    let x = w.adapter_fc2.forward(&x, tokens, Act::Gelu);
    let adapted = keep(record, &x);
    let x = w.projection.forward(&x, tokens, Act::None);
    let projected = keep(record, &x);
    let last = rms_norm(&x, TEXT_HIDDEN, RMS_EPS);
    Ok(Stages { geometry: geo, pre_pos, post_pos, ln_pre, layer0, layers, ln_post, merged, adapted, projected, last })
}

/// The interpolated position table added to each patch (raster order): the four taps' weighted
/// sum, taps in order, then added.
fn add_position(x: &mut [f32], geo: &Geometry, table: &[f32]) {
    for (i, row) in x.chunks_exact_mut(HIDDEN).enumerate() {
        let (taps, weights) = (&geo.pos_taps[i], &geo.pos_weights[i]);
        for (d, y) in row.iter_mut().enumerate() {
            let mut s = 0f32;
            for (&t, &wt) in taps.iter().zip(weights) {
                s += table[t * HIDDEN + d] * wt;
            }
            *y += s;
        }
    }
}

/// One pre-LN layer on x [tokens, 1536] (window order) in place:
/// x += proj(attn(rope(q(norm1 x)), rope(k(norm1 x)), v(norm1 x))); x += fc2(gelu(fc1(norm2 x))).
fn layer_forward(l: &Layer, x: &mut [f32], cos: &[f32], sin: &[f32], cu: &[usize], record: bool) -> Option<Layer0> {
    let n = x.len() / HIDDEN;
    let h1 = l.norm1.forward(x);
    let mut q = l.q.forward(&h1, n, Act::None);
    let mut k = l.k.forward(&h1, n, Act::None);
    let v = l.v.forward(&h1, n, Act::None);
    let (q0, k0) = (keep(record, &q), keep(record, &k));
    rope(&mut q, cos, sin);
    rope(&mut k, cos, sin);
    let o = attention(&q, &k, &v, cu);
    let a = l.proj.forward(&o, n, Act::None);
    add(x, &a);
    let h2 = l.norm2.forward(x);
    let f = l.fc1.forward(&h2, n, Act::Gelu);
    let m = l.fc2.forward(&f, n, Act::None);
    add(x, &m);
    record.then(|| Layer0 { norm1: h1, q: q0, k: k0, v, attn: a, norm2: h2, mlp: m })
}

/// The 2 x 2 merge: token b gets its block's four patches (index 4b + k, from merge_index)
/// feature-major, out[b][d * 4 + k] = x[patch k][d]; not [p0 | p1 | p2 | p3].
fn merge(x: &[f32], index: &[usize]) -> Vec<f32> {
    let unit = MERGE * MERGE;
    let mut out = vec![0f32; index.len() / unit * MERGED];
    for (slot, &p) in index.iter().enumerate() {
        let (b, k) = (slot / unit, slot % unit);
        let src = &x[p * HIDDEN..(p + 1) * HIDDEN];
        let dst = &mut out[b * MERGED..(b + 1) * MERGED];
        for (d, &v) in src.iter().enumerate() {
            dst[d * unit + k] = v;
        }
    }
    out
}
