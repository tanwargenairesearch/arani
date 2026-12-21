//! The drafter's split-key attention (dattn_split, Drafter::attn_split) against its attention
//! (dattn), on random float32 inputs: at the drafter's shapes (32 query heads over 8 KV heads,
//! head_dim 128) and a few others (the tiny drafter's 4 over 2 at 64; one and eight query heads per
//! KV head), 1 and 8 rows, threadgroups of 1, 3, Drafter's count and the most SIMD groups. The key
//! ranges: none but the block's own, fewer keys than SIMD groups, a full window, a ring that wrapped,
//! valid_from past the window's start, and windows shorter than the context and than the block.
//! Ring slots no row may read hold NaN K and V, so reading one shows, and outputs start as NaN, so
//! one left unwritten shows. The error: the largest |dattn_split - dattn| over a case's outputs,
//! relative to its largest |dattn|, at most 1e-5 (float32 rounding in another order).

use mtl::{Arg, Buffer, Gpu, Pipeline};
use muse::drafter::{ATTN_SPLITS, DSRC};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f() * scale).collect()
    }
}

/// drafter.metal's kernel `f` for head_dim `d`. The attention kernels use only D; the other
/// defines are what the rest of the source needs to compile (Drafter::load's values).
fn pipe(gpu: &Gpu, d: usize, f: &str) -> Pipeline {
    let defs = [("D", d.to_string()), ("WT", "float".to_string()), ("GS", "16".to_string()), ("DR", "4".to_string()),
                ("DTB", "8".to_string()), ("TOPK", "16".to_string())];
    gpu.pipeline(DSRC, f, &defs).unwrap()
}

/// The attention's arguments: shapes, the cache's length P, valid_from lo, the window W, the ring's
/// slots, and the scale of q's random values (larger: a more peaked softmax)
#[derive(Clone, Copy, Debug)]
struct Case {
    h: usize,
    kvh: usize,
    d: usize,
    t: usize,
    p: i32,
    lo: i32,
    w: i32,
    ring: usize,
    qs: f32,
}

struct Inputs {
    q: Buffer<f32>,
    kb: Buffer<f32>,
    vb: Buffer<f32>,
    kc: Buffer<f32>,
    vc: Buffer<f32>,
}

impl Inputs {
    fn new(gpu: &Gpu, c: &Case, r: &mut Rng) -> Self {
        let row = c.kvh * c.d;
        // the context positions some row reads (row 0 starts first) must each have a slot
        let first = c.lo.max(c.p + 1 - c.w);
        assert!(c.lo >= 0 && c.lo <= c.p && c.p - first <= c.ring as i32, "{c:?}: not a ring the drafter keeps");
        let mut seen = vec![false; c.ring];
        for s in first..c.p {
            seen[s as usize % c.ring] = true;
        }
        let (mut kc, mut vc) = (r.vec(c.ring * row, 1.0), r.vec(c.ring * row, 1.0));
        for slot in (0..c.ring).filter(|&s| !seen[s]) {
            kc[slot * row..(slot + 1) * row].fill(f32::NAN);
            vc[slot * row..(slot + 1) * row].fill(f32::NAN);
        }
        Self {
            q: gpu.buffer(&r.vec(c.t * c.h * c.d, c.qs)),
            kb: gpu.buffer(&r.vec(c.t * row, 1.0)),
            vb: gpu.buffer(&r.vec(c.t * row, 1.0)),
            kc: gpu.buffer(&kc),
            vc: gpu.buffer(&vc),
        }
    }

    /// dattn's and dattn_split's arguments, as Drafter::block passes them
    fn args<'a>(&'a self, out: &'a Buffer<f32>, c: &Case) -> Vec<Arg<'a>> {
        vec![
            self.q.arg(),
            self.kb.arg(),
            self.vb.arg(),
            self.kc.arg(),
            self.vc.arg(),
            out.arg(),
            Arg::u32(c.h as u32),
            Arg::u32(c.kvh as u32),
            Arg::u32(c.t as u32),
            Arg::i32(c.p),
            Arg::i32(c.lo),
            Arg::i32(c.w),
            Arg::u32(c.ring as u32),
            Arg::f32((c.d as f32).powf(-0.5)),
        ]
    }
}

/// One kernel's output [t, h, d], every element NaN until written.
fn attend(gpu: &Gpu, p: &Pipeline, x: &Inputs, c: &Case, groups: usize, threads: usize) -> Vec<f32> {
    let out = gpu.buffer(&vec![f32::NAN; c.t * c.h * c.d]);
    let mut b = gpu.batch();
    b.groups(p, &x.args(&out, c), [groups, 1, 1], [threads, 1, 1]);
    b.run().unwrap();
    out.to_vec()
}

#[test]
fn split_attention_matches_dattn() {
    let gpu = Gpu::new().unwrap();
    let mut r = Rng(17);
    // the drafter's shapes and ring (window 2048 + Muse's chunk of 512)
    let drafter = |t: usize, p: i32, lo: i32, qs: f32| Case { h: 32, kvh: 8, d: 128, t, p, lo, w: 2048, ring: 2560, qs };
    let mut cases = vec![];
    for t in [1, 8] {
        cases.extend([
            drafter(t, 0, 0, 4.0),                 // a sequence's start: only the block's own keys
            drafter(t, 5, 0, 4.0),                 // fewer keys than SIMD groups
            drafter(t, 2048, 0, 4.0),              // a full window: row r reads r + 1 .. 2047, then the block
            drafter(t, 2048, 0, 30.0),             // the same, peaked: the running max moves late
            drafter(t, 3000, 440, 4.0),            // the ring wrapped: 953 + r .. 2999, slot 0 at 2560
            drafter(t, 3000, 2500, 4.0),           // valid_from past the window's start (and the wrap)
            drafter(t, 100_003, 100_003 - 2560, 4.0), // deep into a long sequence
            Case { w: 100, ring: 612, ..drafter(t, 300, 0, 4.0) }, // a window shorter than the context
            Case { w: 3, ring: 515, ..drafter(t, 50, 0, 4.0) },    // and than the block: rows 2.. start in it
            // the tiny drafter's 4 heads over 2 at 64 (a SIMD group spans 2 KV heads), its ring wrapped
            Case { h: 4, kvh: 2, d: 64, t, p: 37, lo: 21, w: 12, ring: 16, qs: 4.0 },
            // one query head per KV head (4 KV heads in a SIMD group), and eight (2 threadgroups each)
            Case { h: 8, kvh: 8, d: 128, t, p: 700, lo: 0, w: 512, ring: 1024, qs: 4.0 },
            Case { h: 32, kvh: 4, d: 128, t, p: 2100, lo: 0, w: 2048, ring: 2560, qs: 4.0 },
        ]);
    }
    for c in &cases {
        let (plain, split) = (pipe(&gpu, c.d, "dattn"), pipe(&gpu, c.d, "dattn_split"));
        let most = (split.max_threads() / 32).min(32);
        let x = Inputs::new(&gpu, c, &mut r);
        let want = attend(&gpu, &plain, &x, c, c.t * c.h, 32);
        assert!(want.iter().all(|v| v.is_finite()), "{c:?}: dattn read a slot no row sees");
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for splits in [ATTN_SPLITS.min(most), 1, 3, most] {
            let got = attend(&gpu, &split, &x, c, c.t * c.h / 4, 32 * splits);
            let unwritten = got.iter().position(|v| !v.is_finite());
            assert_eq!(unwritten, None, "{c:?}, {splits} SIMD groups: an output not written, or a slot no row sees read");
            let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / top;
            assert!(e <= 1e-5, "{c:?}, {splits} SIMD groups: relative error {e}");
        }
    }
}
