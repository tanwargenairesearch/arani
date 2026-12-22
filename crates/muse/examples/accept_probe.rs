//! Item 1b's gate probe: what sampled drafts would accept, measured on today's sampled speculation.
//!
//! For each prompt (little-endian u32 tokens of a chat-rendered prompt ending in the generation
//! prompt), prefills Muse and the drafter's context as spec_sampling does, then decodes `--new`
//! tokens with today's scheme through spec::decode_each_sampled_observed: the drafter's argmax
//! drafts, k 7, T 1, top-k 64, top-p 0.95, a seeded xorshift, speculating every step (SpecPolicy
//! not adaptive). The observer gets every step after the judge and, without changing anything the
//! loop uses, logs one JSON line per step to OUT.jsonl:
//!
//! ```text
//! {"prompt": "prose-0", "step": i, "ctx": position of the anchor, "anchor": token, "k": drafts,
//!  "accepted": drafts kept, "next": the token after them, "e_star": 1 + sum_j prod_{i<=j} p_i(d_i),
//!  "pos": [{"e": slot, "d": draft, "p_d": p(d), "walk_pick": CPU walk argmax, "walk_ok": = d,
//!           "p_cand_mass": p's mass on the candidates,
//!           "cand": [[id, walk score, raw logit, p(id)], ...]}, ...]}
//! ```
//!
//! p is Muse's sampling distribution at the verify row that judged slot e (spec::Sampling::dist on
//! the same logits the judge used), so it is conditioned on the argmax prefix d_1 .. d_e; it is 0
//! outside top-k/top-p. The candidates are the walk's top-K for the slot with their walk scores
//! (Drafter::walk_scores: re-scored on the CPU with prev = the anchor or d_{e-1}), EMPTY left out.
//! walk_ok checks the CPU score's first argmax against the GPU walk's draft; a mismatch is a
//! float-order near-tie or a bug, counted in the summary rather than fatal. The wall time printed
//! includes the logging (a full-vocabulary Dist per row), so it is not a speed measurement.
//!
//!     cargo run --release -p muse --example accept_probe -- $MUSE_DIR $DFLASH_DIR OUT.jsonl PROMPT.u32... [--new 384] [--seed 1]
//!
//! ARANI_FUSE_QKVG=0, ARANI_FUSE_NORMS=0, ARANI_SBMM_F16=0 as in spec_sampling.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context as _, Result};
use muse::spec::{decode_each_sampled_observed, sample, Dist, Sampling, SpecPolicy, StepView};
use muse::{Drafter, KvType, Muse, Prefill};
use serde_json::json;

const K: usize = 7;
const SAMPLING: Sampling = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95 };

/// xorshift64*, uniforms in [0, 1), as spec_sampling's
fn uniforms(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed.max(1);
    move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The walk kernel's choice among (token, raw logit, walk score): the first best score.
fn first_best(cands: &[(u32, f32, f32)]) -> Option<u32> {
    let mut best: Option<&(u32, f32, f32)> = None;
    for c in cands {
        if best.is_none_or(|b| c.2 > b.2) {
            best = Some(c);
        }
    }
    best.map(|b| b.0)
}

/// One prompt's running totals.
#[derive(Default)]
struct Tally {
    /// steps observed (a plain step, without drafts, at the very end included)
    observed: usize,
    /// steps with drafts, the drafts they kept and proposed
    drafting: usize,
    accepted: usize,
    proposed: usize,
    /// sum over drafting steps of E* = 1 + sum_j prod_{i<=j} p_i(d_i)
    expected: f64,
    /// per slot: sum of p(d), slots seen
    p_draft: Vec<(f64, usize)>,
    slots: usize,
    /// slots where the CPU walk's argmax is not the GPU walk's draft
    mismatches: usize,
}

/// Logs one step (one JSON line) and adds it to the prompt's totals.
fn record(sv: &StepView<'_>, d: &Drafter, s: &Sampling, vocab: usize, name: &str, out: &mut BufWriter<File>, t: &mut Tally) -> Result<()> {
    let k = sv.drafts.len();
    let walk = d.walk_scores(sv.anchor, sv.drafts)?;
    let mut slots = Vec::with_capacity(k);
    let (mut run, mut expect) = (1.0f64, 1.0f64);
    for (e, (&dr, cands)) in sv.drafts.iter().zip(&walk).enumerate() {
        // the row that judged slot e: Muse after the anchor and d_1 .. d_e
        let p: Dist = s.dist(&sv.logits[e * vocab..(e + 1) * vocab]);
        let prob = |tok: u32| p.iter().find(|x| x.0 == tok).map_or(0.0, |x| x.1);
        let p_d = prob(dr);
        let pick = first_best(cands);
        let ok = pick == Some(dr);
        let mass: f64 = cands.iter().map(|c| prob(c.0) as f64).sum();
        let rows: Vec<serde_json::Value> = cands.iter().map(|&(id, val, score)| json!([id, score, val, prob(id)])).collect();
        slots.push(json!({"e": e, "d": dr, "p_d": p_d, "walk_pick": pick, "walk_ok": ok, "p_cand_mass": mass, "cand": rows}));
        run *= p_d as f64;
        expect += run;
        if t.p_draft.len() <= e {
            t.p_draft.resize(e + 1, (0.0, 0));
        }
        t.p_draft[e].0 += p_d as f64;
        t.p_draft[e].1 += 1;
        t.slots += 1;
        t.mismatches += usize::from(!ok);
    }
    if k > 0 {
        t.drafting += 1;
        t.accepted += sv.accepted;
        t.proposed += k;
        t.expected += expect;
    }
    let line = json!({
        "prompt": name, "step": t.observed, "ctx": sv.pos, "anchor": sv.anchor, "k": k, "accepted": sv.accepted,
        "next": sv.next, "e_star": expect, "pos": slots
    });
    writeln!(out, "{line}")?;
    t.observed += 1;
    Ok(())
}

fn main() -> Result<()> {
    let usage = "usage: accept_probe MUSE_DIR DFLASH_DIR OUT.jsonl PROMPT.u32... [--new N (384)] [--seed S (1)]";
    let (mut pos, mut new, mut seed) = (vec![], 384usize, 1u64);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--new" {
            new = args.next().context("--new needs N")?.parse::<usize>().context("--new N")?;
        } else if a == "--seed" {
            seed = args.next().context("--seed needs S")?.parse::<u64>().context("--seed S")?;
        } else if a.starts_with("--") {
            bail!("unknown flag {a}; {usage}");
        } else {
            pos.push(a);
        }
    }
    if pos.len() < 4 {
        bail!("{usage}");
    }
    ensure!(new >= 2, "--new must be at least 2");
    let (dir, ddir, out_path) = (PathBuf::from(&pos[0]), PathBuf::from(&pos[1]), PathBuf::from(&pos[2]));

    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    m.prefill = Prefill::F16;
    m.fuse_qkvg = muse::env::var("ARANI_FUSE_QKVG").map_or(true, |v| v != "0");
    m.fuse_norms = muse::env::var("ARANI_FUSE_NORMS").map_or(true, |v| v != "0");
    m.sbmm_f16_params = muse::env::var("ARANI_SBMM_F16").map_or(true, |v| v != "0");
    let d = Drafter::load(&m, &ddir)?;
    ensure!(d.block > K, "the drafter's block of {} rows drafts at most {} tokens, fewer than k = {K}", d.block, d.block - 1);
    let s = SAMPLING;
    let dist = |row: &[f32]| s.dist(row);
    let vocab = m.cfg.vocab_size;
    let mut out = BufWriter::new(File::create(&out_path).with_context(|| format!("creating {}", out_path.display()))?);
    println!(
        "accept_probe: k {K}, block {}, T {}, top-k {}, top-p {}, {new} new tokens, seed {seed}, selector top-{} rank {}; fuse_qkvg {}, fuse_norms {}, sbmm_f16_params {} -> {}",
        d.block,
        s.temperature,
        s.top_k,
        s.top_p,
        d.cfg.selector_top_k,
        d.cfg.selector_rank,
        m.fuse_qkvg,
        m.fuse_norms,
        m.sbmm_f16_params,
        out_path.display()
    );

    for file in &pos[3..] {
        let path = Path::new(file);
        let name = path.file_stem().and_then(|x| x.to_str()).unwrap_or(file).to_string();
        let bytes = std::fs::read(path).with_context(|| format!("reading {file}"))?;
        ensure!(!bytes.is_empty() && bytes.len() % 4 == 0, "{file}: {} bytes, not a u32 token file", bytes.len());
        let ids: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let mut cache = m.new_cache(ids.len() + new + 64, KvType::BF16);
        let mut dc = d.new_cache();
        let from = ids.len().saturating_sub(d.cfg.sliding_window);
        let (logits, _) = m.prefill_tap(&mut cache, &ids, Some(&mut d.context(&mut dc, from)))?;
        // a fresh generator per prompt: a prompt's run doesn't depend on the ones before it
        let mut rng = uniforms(seed);
        let first = sample(&dist(&logits), rng());
        let mut policy = SpecPolicy { adaptive: false, ..SpecPolicy::default() };
        let mut t = Tally::default();
        let t0 = Instant::now();
        let (tokens, stats) = decode_each_sampled_observed(
            &m,
            &d,
            &mut cache,
            &mut dc,
            first,
            new,
            K,
            &dist,
            &mut rng,
            &mut policy,
            &mut |_| true,
            &mut |sv| record(sv, &d, &s, vocab, &name, &mut out, &mut t),
        )?;
        let secs = t0.elapsed().as_secs_f64();
        out.flush()?;
        ensure!(t.observed == stats.steps(), "{name}: observed {} of {} steps", t.observed, stats.steps());

        let ds = t.drafting.max(1) as f64;
        let by_slot: Vec<String> = t.p_draft.iter().map(|&(sum, n)| format!("{:.3}", sum / n.max(1) as f64)).collect();
        println!(
            "{name}: {} prompt tokens, {} new in {secs:.1} s (with logging); {} steps, {} drafting: {:.2} of {:.2} drafts accepted per drafting step ({:.2} tokens/step realized, E* {:.3} expected); mean p(d*) by slot [{}]; walk argmax mismatches {} of {} slots",
            ids.len(),
            tokens.len(),
            stats.steps(),
            t.drafting,
            t.accepted as f64 / ds,
            t.proposed as f64 / ds,
            (t.accepted + t.drafting) as f64 / ds,
            t.expected / ds,
            by_slot.join(" "),
            t.mismatches,
            t.slots
        );
    }
    out.flush()?;
    Ok(())
}
