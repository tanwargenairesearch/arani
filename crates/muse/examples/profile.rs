//! Where a prefill chunk's GPU time goes, by kind of kernel (Muse::profile), on real Muse with a
//! bf16 KV cache, at several context lengths (faked, as in examples/speed.rs).
//!
//! Also the unprofiled forward's wall time (median of 10, cache rewound in between).
//! ARANI_FUSE_QKVG=0 runs the matrices that share an input one dispatch each (Muse::fuse_qkvg);
//! ARANI_FUSE_NORMS=0 and ARANI_SBMM_F16=0 turn off Muse::fuse_norms and Muse::sbmm_f16_params;
//! ARANI_QMV16=0 turns off Muse::qmv16 (1-4-row matmuls from half parameters).
//! ARANI_QMM_TILE=rows|32x32|64x32|32x64|64x64 sets Muse::qmm_tile, the f16 prefill matmuls' tile
//! (default rows: Muse's table by row count, item 8c).
//!
//!     cargo run --release -p muse --example profile -- $MUSE_DIR [contexts, default 0,16384,131072] [chunk tokens, default 512] [f32|f16]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use muse::mlx::TileChoice;
use muse::{KvType, Muse};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: profile MUSE_DIR [contexts] [tokens]"));
    let contexts: Vec<usize> =
        args.next().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![0, 16384, 131072]);
    let t: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(512);
    let t_load = std::time::Instant::now();
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    println!("loaded in {:.2} s", t_load.elapsed().as_secs_f64());
    m.prefill = match args.next().as_deref() {
        Some("f16") => muse::Prefill::F16,
        _ => muse::Prefill::F32,
    };
    m.fuse_qkvg = muse::env::var("ARANI_FUSE_QKVG").map_or(true, |v| v != "0");
    m.fuse_norms = muse::env::var("ARANI_FUSE_NORMS").map_or(true, |v| v != "0");
    m.sbmm_f16_params = muse::env::var("ARANI_SBMM_F16").map_or(true, |v| v != "0");
    m.qmv16 = muse::env::var("ARANI_QMV16").map_or(true, |v| v != "0");
    if let Ok(v) = muse::env::var("ARANI_QMM_TILE") {
        m.qmm_tile = TileChoice::parse(&v).ok_or_else(|| anyhow::anyhow!("ARANI_QMM_TILE={v}: want rows, 32x32, 64x32, 32x64 or 64x64"))?;
    }
    println!(
        "prefill matmuls: {:?}, qmm_tile {}, fuse_qkvg {}, fuse_norms {}, sbmm_f16_params {}, qmv16 {}",
        m.prefill, m.qmm_tile, m.fuse_qkvg, m.fuse_norms, m.sbmm_f16_params, m.qmv16
    );
    let c = m.cfg.clone();
    let ids: Vec<u32> = (0..t as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
    let (hid, inter, hd, kv) = (c.hidden_size, c.intermediate_size, c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    // multiply-adds x 2 per token, by matmul kind, over all layers
    let flops = |kind: &str| -> f64 {
        let per_layer = match kind {
            "matmul q k v gate" => hid * (2 * hd + 2 * kv),
            "matmul o" => hd * hid,
            "matmul mlp gate up" => 2 * hid * inter,
            "matmul mlp down" => inter * hid,
            "lm_head" => return 2.0 * (hid * c.vocab_size) as f64, // the last token only
            _ => return 0.0,
        };
        2.0 * (per_layer * c.num_layers * t) as f64
    };
    for &ctx in &contexts {
        let mut cache = m.new_cache(ctx + t, KvType::BF16);
        cache.tokens = vec![0; ctx];
        m.profile = None;
        m.forward(&ids, &mut cache, false)?; // warm up, unprofiled
        cache.tokens.truncate(ctx);
        let mut wall: Vec<f64> = (0..10)
            .map(|_| {
                let t0 = std::time::Instant::now();
                m.forward(&ids, &mut cache, false).map(|_| {
                    cache.tokens.truncate(ctx);
                    t0.elapsed().as_secs_f64() * 1e3
                })
            })
            .collect::<anyhow::Result<_>>()?;
        wall.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("\n{t} tokens after {ctx}: unprofiled forward {:.2} ms median of 10 (min {:.2})", wall[5], wall[0]);
        m.profile = Some(Mutex::new(vec![]));
        m.forward(&ids, &mut cache, false)?;
        let p = m.profile.take().unwrap().into_inner().unwrap();
        let total: f64 = p.iter().map(|x| x.1).sum();
        println!("\n{t} tokens after {ctx}: {:.2} s of GPU time ({:.1} tok/s)", total, t as f64 / total);
        for (kind, s, _) in &p {
            let f = flops(kind);
            let rate = if f > 0.0 { format!("{:5.2} TFLOPS", f / s / 1e12) } else { String::new() };
            println!("  {kind:20} {:8.1} ms {:5.1}%  {rate}", s * 1e3, 100.0 * s / total);
        }
    }
    Ok(())
}
