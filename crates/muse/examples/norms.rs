//! Phase C item 3's gate: Muse::fuse_norms on real Muse with a bf16 KV cache (the context faked,
//! as in examples/speed.rs), for a decode row and a speculative verify's 8 rows:
//! - wall and GPU ms per forward, min and median of 20, the flag on and off interleaved;
//! - dispatches per forward, and the GPU ms of the kernels the flag fuses (one profiled forward
//!   each way: Muse::profile, each kind in a command buffer of its own);
//! - whether the logits are the same bits either way.
//!
//!     cargo run --release -p muse --example norms -- $MUSE_DIR [context, default 1024]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use muse::{Cache, KvType, Muse};

const RUNS: usize = 20;
/// the profile kinds of the kernels fuse_norms fuses, on and off
const FUSED: [&str; 4] = ["norms", "q/k norm + rope", "kv store", "q/k norm + rope + kv store"];

/// One forward of `ids` after the context, then back to it: (logits, wall s, GPU s).
fn step(m: &Muse, cache: &mut Cache, ids: &[u32], ctx: usize) -> anyhow::Result<(Vec<f32>, f64, f64)> {
    let (t0, g0) = (Instant::now(), m.gpu_seconds());
    let logits = m.forward(ids, cache, ids.len() > 1)?; // a verify reads every row's logits
    let (wall, gpu) = (t0.elapsed().as_secs_f64(), m.gpu_seconds() - g0);
    cache.tokens.truncate(ctx);
    Ok((logits, wall, gpu))
}

/// (min, median), ms
fn stats(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    (v[0] * 1e3, (v[(n - 1) / 2] + v[n / 2]) / 2.0 * 1e3)
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: norms MUSE_DIR [context]"));
    let ctx: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(1024);
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    let mut cache = m.new_cache(ctx + 16, KvType::BF16);
    cache.tokens = vec![0; ctx];
    println!("after {ctx} tokens, bf16 KV: ms per forward, min / median of {RUNS}, fuse_norms on and off interleaved");
    for rows in [1usize, 8] {
        let ids: Vec<u32> = (0..rows as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let (mut wall, mut gpu): ([Vec<f64>; 2], [Vec<f64>; 2]) = ([vec![], vec![]], [vec![], vec![]]); // [on, off]
        let mut logits: [Vec<f32>; 2] = [vec![], vec![]];
        for run in 0..=RUNS {
            for (j, fuse) in [true, false].into_iter().enumerate() {
                m.fuse_norms = fuse;
                let (l, w, g) = step(&m, &mut cache, &ids, ctx)?;
                if run > 0 {
                    // run 0 warms up
                    wall[j].push(w);
                    gpu[j].push(g);
                }
                logits[j] = l;
            }
        }
        let same = logits[0].len() == logits[1].len() && logits[0].iter().zip(&logits[1]).all(|(a, b)| a.to_bits() == b.to_bits());
        // (dispatches, of them fused kinds, their GPU ms)
        let mut profiled = [(0usize, 0usize, 0.0f64); 2];
        for (j, fuse) in [true, false].into_iter().enumerate() {
            m.fuse_norms = fuse;
            m.profile = Some(Mutex::new(vec![]));
            step(&m, &mut cache, &ids, ctx)?;
            let p = m.profile.take().unwrap().into_inner().unwrap();
            let fused: Vec<_> = p.iter().filter(|e| FUSED.contains(&e.0)).collect();
            profiled[j] =
                (p.iter().map(|e| e.2).sum::<usize>(), fused.iter().map(|e| e.2).sum::<usize>(), fused.iter().map(|e| e.1).sum::<f64>() * 1e3);
        }
        m.fuse_norms = true;
        let (w_on, w_off) = (stats(&mut wall[0]), stats(&mut wall[1]));
        let (g_on, g_off) = (stats(&mut gpu[0]), stats(&mut gpu[1]));
        println!("\n{rows} row{}", if rows > 1 { "s" } else { "" });
        println!("  wall  on {:6.2} / {:6.2}   off {:6.2} / {:6.2}   median saves {:5.2} ms", w_on.0, w_on.1, w_off.0, w_off.1, w_off.1 - w_on.1);
        println!("  GPU   on {:6.2} / {:6.2}   off {:6.2} / {:6.2}   median saves {:5.2} ms", g_on.0, g_on.1, g_off.0, g_off.1, g_off.1 - g_on.1);
        println!(
            "  dispatches: on {}, off {}; of them norms, q/k norm + RoPE, KV stores: on {} in {:.2} ms, off {} in {:.2} ms (profiled)",
            profiled[0].0, profiled[1].0, profiled[0].1, profiled[0].2, profiled[1].1, profiled[1].2
        );
        println!("  logits the same bits on and off: {}", if same { "yes" } else { "NO" });
    }
    Ok(())
}
