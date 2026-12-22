//! Sampling-aware speculative decoding against plain sampling on real Muse, at the server's
//! defaults (T 1, top-k 64, top-p 0.95). Prefills the first `ctx` tokens of a token file (little-
//! endian u32, e.g. a rendered agent transcript), then, from the same caches, decodes `new` tokens
//! with plain sampling and with sampled speculation (k 7, block 8, a fresh adaptive SpecPolicy per
//! repetition, as a new server session), `reps` times each, rewinding both caches to the prompt in
//! between. Wall time of the decode only.
//! T0=1: greedy instead (argmax one token per forward against decode_each), deterministic, so
//! two builds or flags compare on the same tokens and steps. ARANI_FUSE_QKVG=0 turns off
//! Muse::fuse_qkvg, ARANI_FUSE_NORMS=0 Muse::fuse_norms, ARANI_SBMM_F16=0 Muse::sbmm_f16_params.
//!
//!     cargo run --release -p muse --example spec_sampling -- $MUSE_DIR $DFLASH_DIR TOKENS.u32 [ctx 2048] [new 256] [reps 3] [seed 1]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use muse::spec::{decode_each, decode_each_sampled, sample, Sampling, SpecPolicy};
use muse::{KvType, Muse, Prefill};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("MUSE_DIR"));
    let ddir = PathBuf::from(args.next().expect("DFLASH_DIR"));
    let file = PathBuf::from(args.next().expect("TOKENS.u32"));
    let mut num = |d: usize| args.next().map_or(d, |s| s.parse().unwrap());
    let (ctx, new, reps, seed) = (num(2048), num(256), num(3), num(1) as u64);
    let bytes = std::fs::read(&file)?;
    let ids: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    anyhow::ensure!(ids.len() >= ctx, "{} holds {} tokens, fewer than {ctx}", file.display(), ids.len());
    let prompt = &ids[..ctx];

    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    m.prefill = Prefill::F16;
    m.fuse_qkvg = muse::env::var("ARANI_FUSE_QKVG").map_or(true, |v| v != "0");
    m.fuse_norms = muse::env::var("ARANI_FUSE_NORMS").map_or(true, |v| v != "0");
    m.sbmm_f16_params = muse::env::var("ARANI_SBMM_F16").map_or(true, |v| v != "0");
    let greedy = std::env::var("T0").is_ok_and(|v| v == "1");
    let d = muse::Drafter::load(&m, &ddir)?;
    let s = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95 };
    let dist = |row: &[f32]| s.dist(row);
    let mut state = seed.max(1);
    let mut rng = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    };

    let mut cache = m.new_cache(ctx + new + 64, KvType::BF16);
    let mut dc = d.new_cache();
    let t0 = Instant::now();
    let from = ctx.saturating_sub(d.cfg.sliding_window);
    let (logits, _) = m.prefill_tap(&mut cache, prompt, Some(&mut d.context(&mut dc, from)))?;
    let law = if greedy { "greedy (T 0)" } else { "T 1, top-k 64, top-p 0.95" };
    println!(
        "{}: prefilled {ctx} tokens in {:.1} s; {new} new tokens, {law}, fuse_qkvg {}, fuse_norms {}, sbmm_f16_params {}",
        file.display(),
        t0.elapsed().as_secs_f64(),
        m.fuse_qkvg,
        m.fuse_norms,
        m.sbmm_f16_params
    );
    let first = if greedy { muse::argmax(&logits) } else { sample(&dist(&logits), rng()) };
    for r in 0..reps {
        // plain sampling, one token per forward
        let t = Instant::now();
        let mut next = first;
        let mut plain_tokens = vec![first];
        for _ in 1..new {
            let l = m.forward(&[next], &mut cache, false)?;
            next = if greedy { muse::argmax(&l) } else { sample(&dist(&l), rng()) };
            plain_tokens.push(next);
        }
        let plain = (new - 1) as f64 / t.elapsed().as_secs_f64();
        cache.truncate(ctx);
        // sampled speculation from the same caches
        let t = Instant::now();
        let mut policy = SpecPolicy::default();
        let (tokens, st) = if greedy {
            decode_each(&m, &d, &mut cache, &mut dc, first, new, 7, &mut |_| true)?
        } else {
            decode_each_sampled(&m, &d, &mut cache, &mut dc, first, new, 7, &dist, &mut rng, &mut policy, &mut |_| true)?
        };
        let spec = (tokens.len() - 1) as f64 / t.elapsed().as_secs_f64();
        let acc = st.accepted.iter().sum::<usize>() as f64 / st.proposed.iter().sum::<usize>().max(1) as f64;
        let ds = st.drafting_steps();
        let per_drafting = (st.accepted.iter().sum::<usize>() + ds) as f64 / ds.max(1) as f64;
        println!(
            "rep {r}: plain {plain:.1} tok/s, speculative {spec:.1} tok/s (x{:.2}), {:.2} tokens/forward, {ds} of {} steps drafted ({per_drafting:.2} tokens/drafting step), accept rate {acc:.3}, draft {:.1} + verify {:.1} ms/step",
            spec / plain,
            st.tokens_per_step(),
            st.steps(),
            st.draft_seconds * 1e3 / st.steps() as f64,
            st.verify_seconds * 1e3 / st.steps() as f64
        );
        if greedy {
            println!("  greedy speculative tokens = plain tokens: {}", tokens == plain_tokens);
        }
        cache.truncate(ctx);
        dc.truncate(ctx);
    }
    Ok(())
}
