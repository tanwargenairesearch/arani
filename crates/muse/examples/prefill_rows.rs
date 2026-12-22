//! Item 8c's end-to-end check: prefill speed on real Muse at the sizes where the 16-bit prefill
//! matmuls' tile matters, with the tile by row count (TileChoice::ByRows, Muse's default, from
//! mlx::BY_ROWS) against 32 x 32 and 64 x 64 at every row count. 64 x 64 is item 8b's choice: it
//! dequantizes each weight half as often, but MLX's qmm_t multiplies whole tiles, so it pads a
//! matmul's rows to a multiple of 64 where 32 x 32 pads them to one of 32. The server's path:
//! Matmul::Mlx, Prefill::F16, bf16 KV cache.
//!
//! Per size, a forward of that many tokens after `context` tokens (faked, as in examples/speed.rs:
//! zeros as K/V), each on a fresh cache made outside the timed part: one warm-up per arm, then REPS
//! rounds, round r running the arms in turn from arm r % 3; wall and GPU time, the median of REPS.
//! Then 2048 tokens from an empty cache (in chunks of 512), ByRows against 64 x 64, as speed.rs
//! times it. Lines starting "row," are for machines: size, arm, median wall ms, median GPU ms, and
//! each rep's wall ms joined by ';'.
//!
//! Does not load the drafter: its context matmuls (fc, and its 5 layers' k and v, at each chunk's
//! row count) are timed in examples/qmm_rows.rs.
//!
//!     cargo run --release -p muse --example prefill_rows -- $MUSE_DIR [sizes, default 16,24,32,48,64,80,128,256,512] [context, default 16384]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use muse::mlx::{QmmTile, TileChoice, BY_ROWS};
use muse::{KvType, Matmul, Muse, Prefill};

const REPS: usize = 3;

/// Wall and GPU seconds of `f`.
fn timed(m: &Muse, f: impl FnOnce()) -> (f64, f64) {
    let (t0, g0) = (Instant::now(), m.gpu_seconds());
    f();
    (t0.elapsed().as_secs_f64(), m.gpu_seconds() - g0)
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (s[(s.len() - 1) / 2] + s[s.len() / 2]) / 2.0
}

/// Wall and GPU seconds of one forward of `ids` after `context` faked tokens, on a fresh cache.
fn after_context(m: &Muse, ids: &[u32], context: usize) -> (f64, f64) {
    let mut c = m.new_cache(context + ids.len(), KvType::BF16);
    c.tokens = vec![0; context];
    timed(m, || {
        m.forward(ids, &mut c, false).unwrap();
    })
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: prefill_rows MUSE_DIR [sizes] [context]"));
    let sizes: Vec<usize> = args
        .next()
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![16, 24, 32, 48, 64, 80, 128, 256, 512]);
    let context: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(16384);
    let ids: Vec<u32> = (0..2048u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    anyhow::ensure!(sizes.iter().all(|&s| (1..=ids.len()).contains(&s)), "sizes: want 1 to {} tokens", ids.len());
    println!("context {context}, sizes {sizes:?}, REPS {REPS}, compiled BY_ROWS {:?}", BY_ROWS.map(QmmTile::name));

    let t0 = Instant::now();
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    (m.matmul, m.prefill) = (Matmul::Mlx, Prefill::F16);
    println!("loaded {:.1} GB in {:.1}s; Matmul::Mlx, Prefill::F16, bf16 KV", m.weight_bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
    let arms = [
        ("rows", TileChoice::ByRows),
        ("32x32", TileChoice::Fixed(QmmTile::T32x32)),
        ("64x64", TileChoice::Fixed(QmmTile::T64x64)),
    ];

    println!("\nprefill `size` tokens after {context} (median of {REPS}, arms rotated each round)");
    for &size in &sizes {
        let ids = &ids[..size];
        for &(_, tile) in &arms {
            m.qmm_tile = tile;
            after_context(&m, ids, context); // warm up
        }
        let mut wall = vec![Vec::with_capacity(REPS); arms.len()];
        let mut gpu = vec![Vec::with_capacity(REPS); arms.len()];
        for r in 0..REPS {
            for i in 0..arms.len() {
                let a = (r + i) % arms.len();
                m.qmm_tile = arms[a].1;
                let (s, g) = after_context(&m, ids, context);
                wall[a].push(s * 1e3);
                gpu[a].push(g * 1e3);
            }
        }
        for (a, (name, tile)) in arms.iter().enumerate() {
            let (w, g) = (median(&wall[a]), median(&gpu[a]));
            let each = wall[a].iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(";");
            println!("row,{size},{name},{w:.2},{g:.2},{each}");
            println!(
                "  {size:>4} tokens, {name:5} ({}): {:7.1} tok/s (wall {w:.2} ms, GPU {g:.2} ms)",
                tile.tile(size),
                size as f64 / (w * 1e-3)
            );
        }
    }

    println!("\nprefill 2048 tokens from an empty cache (chunks of {})", m.chunk);
    for (name, tile) in [arms[0], arms[2]] {
        m.qmm_tile = tile;
        let mut c = m.new_cache(4096, KvType::BF16);
        m.forward(&ids[..64], &mut c, false)?; // warm up
        c.tokens.clear();
        let (s, g) = timed(&m, || {
            m.forward(&ids, &mut c, false).unwrap();
        });
        println!("row,2048e,{name},{:.2},{:.2},{:.2}", s * 1e3, g * 1e3, s * 1e3);
        println!("  {name:5}: {:6.1} tok/s ({s:.2}s, GPU {g:.2}s)", 2048.0 / s);
    }
    Ok(())
}
