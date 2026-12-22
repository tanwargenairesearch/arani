//! The float32 kernels: a blocked matmul against [out, in] weights, LayerNorm, RMSNorm, GELU, RoPE
//! and segmented non-causal attention, each split across std threads by rows.

use std::sync::OnceLock;

use crate::{HEADS, HEAD_DIM, HIDDEN};

/// Worker threads: ARANI_VISION_THREADS, else the machine's parallelism.
pub fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        muse::env::var("ARANI_VISION_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
    })
}

/// Splits `out` (rows of `width`) into one contiguous run of whole rows per thread, each a multiple
/// of `align` rows but the last, and calls `f(first_row, rows)` on each.
pub(crate) fn par_rows<F>(out: &mut [f32], width: usize, align: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    assert!(width > 0 && out.len() % width == 0, "{} values aren't rows of {width}", out.len());
    let rows = out.len() / width;
    let align = align.max(1);
    let t = threads().min(rows.div_ceil(align)).max(1);
    if t == 1 {
        f(0, out);
        return;
    }
    let per = rows.div_ceil(t).div_ceil(align) * align;
    let f = &f;
    std::thread::scope(|s| {
        for (c, chunk) in out.chunks_mut(per * width).enumerate() {
            s.spawn(move || f(c * per, chunk));
        }
    });
}

/// Rounds to bfloat16 (to nearest, ties to even) and back: torch's `.to(torch.bfloat16)`, which
/// ends packed_quant_config.json's dequantization formulas.
pub fn bf16_round(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
}

extern "C" {
    // the C library's erf (libSystem on macOS, libm elsewhere); std has no stable erf
    fn erf(x: f64) -> f64;
}

/// Exact GELU, x * (1 + erf(x / sqrt 2)) / 2 (hidden_act and projector_hidden_act "gelu"; not the
/// tanh form), in float64 and rounded once.
pub fn gelu(x: f32) -> f32 {
    let x = x as f64;
    // safe: erf is a pure function of its argument
    let e = unsafe { erf(x * std::f64::consts::FRAC_1_SQRT_2) };
    (0.5 * x * (1.0 + e)) as f32
}

/// What follows a matmul's bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Gelu,
}

/// out[m, n] = act(x[m, k] . w[n, k]^T + bias), w in nn.Linear's [out, in] layout.
pub(crate) fn matmul(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, bias: Option<&[f32]>, act: Act) -> Vec<f32> {
    assert_eq!(x.len(), m * k, "matmul input");
    assert_eq!(w.len(), n * k, "matmul weight");
    if let Some(b) = bias {
        assert_eq!(b.len(), n, "matmul bias");
    }
    let mut out = vec![0f32; m * n];
    if m == 0 || n == 0 {
        return out;
    }
    par_rows(&mut out, n, 4, |i0, chunk| {
        let rows = chunk.len() / n;
        gemm_bt(&x[i0 * k..(i0 + rows) * k], rows, k, w, n, chunk);
        for row in chunk.chunks_exact_mut(n) {
            if let Some(b) = bias {
                for (y, &c) in row.iter_mut().zip(b) {
                    *y += c;
                }
            }
            if act == Act::Gelu {
                for y in row.iter_mut() {
                    *y = gelu(*y);
                }
            }
        }
    });
    out
}

/// out[m, n] = x[m, k] . w[n, k]^T for one thread's rows, in 4 x 4 tiles over 32 x 32 blocks.
fn gemm_bt(x: &[f32], m: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    const MB: usize = 32;
    const NB: usize = 32;
    for i0 in (0..m).step_by(MB) {
        let i1 = (i0 + MB).min(m);
        for j0 in (0..n).step_by(NB) {
            let j1 = (j0 + NB).min(n);
            for i in (i0..i1).step_by(4) {
                // a ragged tile repeats its last row; the extra results are dropped
                let a: [&[f32]; 4] = std::array::from_fn(|t| {
                    let r = (i + t).min(i1 - 1);
                    &x[r * k..(r + 1) * k]
                });
                for j in (j0..j1).step_by(4) {
                    let b: [&[f32]; 4] = std::array::from_fn(|t| {
                        let r = (j + t).min(j1 - 1);
                        &w[r * k..(r + 1) * k]
                    });
                    let acc = tile4x4(a, b);
                    for (ti, row) in acc.iter().enumerate().take(i1 - i) {
                        for (tj, &v) in row.iter().enumerate().take(j1 - j) {
                            out[(i + ti) * n + j + tj] = v;
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn quads(s: &[f32], n4: usize) -> &[[f32; 4]] {
    &bytemuck::cast_slice::<f32, [f32; 4]>(&s[..n4 * 4])[..n4]
}

/// 16 dot products of 4 rows of x with 4 rows of w, four lanes each, summed (l0 + l1) + (l2 + l3).
#[inline(always)]
fn tile4x4(a: [&[f32]; 4], b: [&[f32]; 4]) -> [[f32; 4]; 4] {
    let k = a[0].len();
    let n4 = k / 4;
    let (a0, a1, a2, a3) = (quads(a[0], n4), quads(a[1], n4), quads(a[2], n4), quads(a[3], n4));
    let (b0, b1, b2, b3) = (quads(b[0], n4), quads(b[1], n4), quads(b[2], n4), quads(b[3], n4));
    let mut acc = [[[0f32; 4]; 4]; 4];
    for c in 0..n4 {
        let x = [a0[c], a1[c], a2[c], a3[c]];
        let y = [b0[c], b1[c], b2[c], b3[c]];
        for i in 0..4 {
            for j in 0..4 {
                for l in 0..4 {
                    acc[i][j][l] += x[i][l] * y[j][l];
                }
            }
        }
    }
    let mut out = [[0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let s = acc[i][j];
            let mut v = (s[0] + s[1]) + (s[2] + s[3]);
            for p in n4 * 4..k {
                v += a[i][p] * b[j][p];
            }
            out[i][j] = v;
        }
    }
    out
}

/// LayerNorm over rows of weight.len(): biased variance, mean and variance accumulated in float64.
pub(crate) fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f64) -> Vec<f32> {
    let d = weight.len();
    assert_eq!(bias.len(), d);
    let mut out = vec![0f32; x.len()];
    par_rows(&mut out, d, 1, |i0, chunk| {
        for (r, o) in chunk.chunks_exact_mut(d).enumerate() {
            let row = &x[(i0 + r) * d..(i0 + r + 1) * d];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / d as f64;
            let rstd = 1.0 / (var + eps).sqrt();
            for (((o, &v), &g), &b) in o.iter_mut().zip(row).zip(weight).zip(bias) {
                *o = ((v as f64 - mean) * rstd) as f32 * g + b;
            }
        }
    });
    out
}

/// Scale-free RMSNorm over rows of d: x * (mean(x^2) + eps)^-0.5 (perception_emb_norm).
pub(crate) fn rms_norm(x: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (o, row) in out.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
        let mean_sq = (row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / d as f64) as f32 + eps;
        let s = (mean_sq as f64).powf(-0.5) as f32;
        for (o, &v) in o.iter_mut().zip(row) {
            *o = v * s;
        }
    }
    out
}

/// RoPE on [tokens, 1536] in place, per 96-wide head: x * cos + rotate_half(x) * sin with
/// rotate_half(x) = [-x[48..96], x[0..48]], for the q and k rows as the checkpoint stores them
/// (already in half-split order, so no permutation). cos and sin are [tokens, 96].
pub(crate) fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    const HALF: usize = HEAD_DIM / 2;
    assert_eq!(x.len() / HIDDEN * HEAD_DIM, cos.len());
    par_rows(x, HIDDEN, 1, |i0, chunk| {
        for (r, row) in chunk.chunks_exact_mut(HIDDEN).enumerate() {
            let c = &cos[(i0 + r) * HEAD_DIM..(i0 + r + 1) * HEAD_DIM];
            let s = &sin[(i0 + r) * HEAD_DIM..(i0 + r + 1) * HEAD_DIM];
            for head in row.chunks_exact_mut(HEAD_DIM) {
                for d in 0..HALF {
                    let (x1, x2) = (head[d], head[d + HALF]);
                    head[d] = x1 * c[d] + -x2 * s[d];
                    head[d + HALF] = x2 * c[d + HALF] + x1 * s[d + HALF];
                }
            }
        }
    });
}

#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (mut ca, mut cb) = (a.chunks_exact(8), b.chunks_exact(8));
    for (x, y) in (&mut ca).zip(&mut cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

/// [tokens, 1536] -> [16][tokens][96]
fn heads_major(x: &[f32], n: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * HIDDEN];
    for i in 0..n {
        for h in 0..HEADS {
            out[(h * n + i) * HEAD_DIM..(h * n + i + 1) * HEAD_DIM]
                .copy_from_slice(&x[i * HIDDEN + h * HEAD_DIM..i * HIDDEN + (h + 1) * HEAD_DIM]);
        }
    }
    out
}

/// Non-causal multi-head attention ([tokens, 1536] each, 16 heads of 96, scale 96^-0.5) in which
/// a token attends only to the tokens of its own segment [cu[s], cu[s + 1]).
pub(crate) fn attention(q: &[f32], k: &[f32], v: &[f32], cu: &[usize]) -> Vec<f32> {
    let n = q.len() / HIDDEN;
    assert!(k.len() == q.len() && v.len() == q.len());
    assert!(
        cu.first() == Some(&0) && cu.last() == Some(&n) && cu.windows(2).all(|w| w[0] < w[1]),
        "segments {cu:?} don't cover {n} tokens"
    );
    let (kh, vh) = (heads_major(k, n), heads_major(v, n));
    let mut segment = vec![(0usize, 0usize); n];
    for w in cu.windows(2) {
        for s in &mut segment[w[0]..w[1]] {
            *s = (w[0], w[1]);
        }
    }
    let longest = cu.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    let scale = (HEAD_DIM as f64).powf(-0.5) as f32;
    let mut out = vec![0f32; n * HIDDEN];
    par_rows(&mut out, HIDDEN, 1, |i0, chunk| {
        let mut scores = vec![0f32; longest];
        let mut acc = [0f32; HEAD_DIM];
        for (r, orow) in chunk.chunks_exact_mut(HIDDEN).enumerate() {
            let i = i0 + r;
            let (s0, s1) = segment[i];
            for h in 0..HEADS {
                let qi = &q[i * HIDDEN + h * HEAD_DIM..i * HIDDEN + (h + 1) * HEAD_DIM];
                let keys = &kh[(h * n + s0) * HEAD_DIM..(h * n + s1) * HEAD_DIM];
                let vals = &vh[(h * n + s0) * HEAD_DIM..(h * n + s1) * HEAD_DIM];
                let p = &mut scores[..s1 - s0];
                let mut max = f32::NEG_INFINITY;
                for (pj, kj) in p.iter_mut().zip(keys.chunks_exact(HEAD_DIM)) {
                    *pj = dot(qi, kj) * scale;
                    max = max.max(*pj);
                }
                let mut sum = 0f64;
                acc.fill(0.0);
                for (&pj, vj) in p.iter().zip(vals.chunks_exact(HEAD_DIM)) {
                    let e = (pj - max).exp();
                    sum += e as f64;
                    for (a, &x) in acc.iter_mut().zip(vj) {
                        *a += e * x;
                    }
                }
                let sum = sum as f32;
                for (o, &a) in orow[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(&acc) {
                    *o = a / sum;
                }
            }
        }
    });
    out
}

/// rows of x in the order `index` gives: out[i] = x[index[i]]
pub(crate) fn gather_rows(x: &[f32], d: usize, index: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(index.len() * d);
    for &i in index {
        out.extend_from_slice(&x[i * d..(i + 1) * d]);
    }
    out
}

/// gather_rows undone: out[index[i]] = x[i]
pub(crate) fn scatter_rows(x: &[f32], d: usize, index: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (r, &i) in index.iter().enumerate() {
        out[i * d..(i + 1) * d].copy_from_slice(&x[r * d..(r + 1) * d]);
    }
    out
}

pub(crate) fn add(x: &mut [f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
