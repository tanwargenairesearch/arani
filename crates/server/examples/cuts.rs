//! Does where a prompt's cache was cut change what the model computes? A short prompt ("Say OK.",
//! effort medium, 155 tokens) at two dates, its cache cut at k tokens: 39 is where the dates part,
//! 41 where a system block with a tool parts from it. The k tokens come from a 512-token donor that shares exactly
//! those with the prompt, so they were computed in a 512-row chunk, as a session's snapshot holds
//! them. For each date and cut: the last prompt row's logits (a hash of their bits, the argmax,
//! the top-2 margin, the largest difference from the uncut prefill's), then greedy decoding with
//! the drafter, as arani-server runs it (half-precision prefill matmuls, a bf16 cache, 7 drafts
//! per step in blocks of 8, stopping at a stop token or 128 tokens).
//!
//!     cargo run --release -p arani-server --example cuts -- MODEL_DIR DRAFTER_DIR [OUT.jsonl]
//!
//! What the code predicts: cuts 0, 39 and 41 give the same bits (the prompt's rows after the cut
//! are 116 or more, so half-precision matmuls and one attention split, as in the donor's chunk);
//! 100 (55 rows: 2 splits), 145 (10 rows: float32 matmuls) and 154 (1 row) may not.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{ensure, Result};
use chat::{Chat, Render};
use muse::{argmax, Drafter, KvType, Muse, Prefill, Tap};
use serde_json::{json, Value};

const DATES: [&str; 2] = ["2026-12-21", "2026-12-22"];
const CUTS: [usize; 6] = [0, 39, 41, 100, 145, 154];
const DONOR: usize = 512;
const MAX_NEW: usize = 128;
const DRAFT_K: usize = 7;
const DRAFT_BLOCK: usize = 8;

/// FNV-1a 64 over bytes, in hex: a short fingerprint of logits and tokens to compare cases by
fn fnv(bytes: impl Iterator<Item = u8>) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

fn ids_fnv(ids: &[u32]) -> String {
    fnv(ids.iter().flat_map(|t| t.to_le_bytes()))
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The largest logit and the gap to the next.
fn top2(l: &[f32]) -> (f32, f32) {
    let (mut a, mut b) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in l {
        if x > a {
            (a, b) = (x, a);
        } else if x > b {
            b = x;
        }
    }
    (a, a - b)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(args.len() >= 2, "usage: cuts MODEL_DIR DRAFTER_DIR [OUT.jsonl]");
    let (model, drafter) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let mut out: Box<dyn Write> = match args.get(2) {
        Some(p) => Box::new(std::fs::File::create(p)?),
        None => Box::new(std::io::stdout()),
    };
    let gpu = Arc::new(mtl::Gpu::new()?);
    let mut muse = Muse::load(gpu, &model)?;
    muse.prefill = Prefill::F16; // arani-server's default
    let chat = Chat::from_dir(&model)?;
    let mut d = Drafter::load(&muse, &drafter)?;
    d.block = DRAFT_BLOCK;
    let eos = muse.cfg.eos_token_ids.clone();

    let messages = json!([{"role": "user", "content": "Say OK."}]);
    let tool = json!([{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]);
    let render = |date: &str, tools: Option<&Value>| -> Result<Vec<u32>> {
        let r = Render { add_generation_prompt: true, reasoning_effort: "medium", current_date: Some(date) };
        chat.encode(&chat.render(&messages, tools, &r)?)
    };

    // one cache and drafter context, emptied for each case, as a session that takes an evicted
    // one's (the rings are window + chunk slots whatever the length; 4096 holds every case)
    let mut cache = muse.new_cache(4096, KvType::BF16);
    let mut dc = d.new_cache();
    for (i, date) in DATES.iter().enumerate() {
        let ids = render(date, None)?;
        let other_day = render(DATES[1 - i], None)?;
        let with_tool = render(date, Some(&tool))?;
        eprintln!(
            "{date}: {} tokens (FNV-1a {}); parts from the other date at {}, from a block with a tool at {}",
            ids.len(),
            ids_fnv(&ids),
            common(&ids, &other_day),
            common(&ids, &with_tool)
        );
        let mut uncut: Option<Vec<f32>> = None;
        for k in CUTS {
            ensure!(k < ids.len(), "cut {k} past the prompt's {} tokens", ids.len());
            let t0 = std::time::Instant::now();
            cache.truncate(0);
            dc.truncate(0);
            if k > 0 {
                // a donor that parts from the prompt at k: the prompt at the other date (39), with
                // a tool (41), or its first k tokens; then a token that isn't the prompt's k-th
                let mut donor = if common(&ids, &other_day) == k {
                    other_day.clone()
                } else if common(&ids, &with_tool) == k {
                    with_tool.clone()
                } else {
                    ids[..k].to_vec()
                };
                let pad = if ids[k] == 13 { 14 } else { 13 };
                donor.resize(DONOR.max(donor.len()), pad);
                ensure!(common(&donor, &ids) == k, "the donor for cut {k} shares {}", common(&donor, &ids));
                let mut tap = d.context(&mut dc, 0);
                muse.prefill_tap(&mut cache, &donor, Some(&mut tap as &mut dyn Tap<Muse>))?;
                drop(tap);
                // a session restored from a snapshot starts with an empty drafter context (the
                // evicted session's, emptied): the drafter sees the prompt from the cut on
                dc.truncate(0);
            }
            let mut tap = d.context(&mut dc, ids.len().saturating_sub(d.cfg.sliding_window));
            let (logits, kept) = muse.prefill_tap(&mut cache, &ids, Some(&mut tap as &mut dyn Tap<Muse>))?;
            drop(tap);
            ensure!(kept == k, "cut {k}: the cache kept {kept}");
            let (top, margin) = top2(&logits);
            let base = uncut.get_or_insert_with(|| logits.clone());
            let same_bits = base.iter().zip(&logits).all(|(a, b)| a.to_bits() == b.to_bits());
            let diff = base.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let (gen, st) =
                muse::spec::decode_each(&muse, &d, &mut cache, &mut dc, argmax(&logits), MAX_NEW, DRAFT_K, &mut |t| !eos.contains(&t))?;
            let row = json!({
                "date": date, "cut": k, "kept": kept, "prompt_tokens": ids.len(), "prompt_fnv": ids_fnv(&ids),
                "logits_fnv": fnv(logits.iter().flat_map(|x| x.to_bits().to_le_bytes())),
                "same_bits_as_uncut": same_bits, "max_abs_diff_from_uncut": diff,
                "argmax": argmax(&logits), "top_logit": top, "top2_margin": margin,
                "tokens": gen.len(), "tokens_fnv": ids_fnv(&gen),
                "draft_n": st.proposed.iter().sum::<usize>(), "draft_n_accepted": st.accepted.iter().sum::<usize>(),
                "draft_steps": st.drafting_steps(), "steps": st.steps(),
                "wall_s": t0.elapsed().as_secs_f64(),
                "text": chat.decode(&gen)?,
            });
            writeln!(out, "{row}")?;
            eprintln!("{date} cut {k:>3}: same bits {same_bits}, max diff {diff:.3e}, {} tokens (FNV-1a {})", gen.len(), ids_fnv(&gen));
        }
    }
    Ok(())
}
