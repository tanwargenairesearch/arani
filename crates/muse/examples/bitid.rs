//! Bit identity of real Muse and the DFlash drafter: a SHA-256 per case of what the engine
//! computes, so that two builds (before and after a change that must not move any number) can be
//! compared line by line. Run it twice on one build first: the hashes must repeat.
//!
//!     cargo run --release -p muse --example bitid -- $MUSE_DIR $DFLASH_DIR
//!
//! The prompt is the 164-token prompt of tests/fixtures/muse_reference.safetensors, extended to
//! 2,700 tokens by a fixed LCG (x = x * 6364136223846793005 + 1442695040888963407, seed 1; token
//! (x >> 33) % vocab), so that the sliding-window rings (window + chunk = 2,560 slots) wrap and
//! 512-token chunk boundaries fall inside it. The other tokens below come from the same LCG,
//! continued, drawn once for every configuration. For each KV type (f32, bf16) and prefill
//! precision (Muse::prefill: f32, f16), cases named `{kv}-{prefill}-`:
//! - `one`: the prompt in one forward, its last row; `one-next`: then one more token
//! - `pieces4`, `pieces16`, `pieces512`: the first 128, 512 and all 2,700 tokens in forwards of 4,
//!   16 and 512 tokens, the last row of each
//! - `rows{n}`, n = 1, 4, 8, 16, 512: from a snapshot taken after the prompt, n more tokens, every
//!   row
//! - `snapshot`: from that snapshot 100 tokens, back to the snapshot, then one token
//! - `rewind`: prefill the first 1,000 tokens, then all 2,700 (continuing them, so the cache's
//!   checkpoint is at 1,000), then the first 1,000 and 50 others: the rings no longer hold the
//!   window before 1,000, so the cache goes back to its checkpoint. The logits and the tokens
//!   reused (also printed as `rewind-reused,<n>`, not a case).
//! - `spec`: greedy speculative decoding with the drafter (its defaults), k = 7, 128 tokens from
//!   the 164-token prompt, stopping at Muse's end-of-sequence tokens: the tokens, then the drafts
//!   accepted per step.
//!
//! Logits are hashed as their float32 values' little-endian bytes, tokens and counts as
//! little-endian u32. Prints `case,<name>,<sha256>` per case, then `total,<sha256 of the case
//! lines joined by newlines>`; each configuration's seconds go to stderr.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use muse::checkpoint::Checkpoint;
use muse::{Drafter, KvType, Muse, Prefill};
use sha2::{Digest, Sha256};

/// The extended prompt's length, and every cache's.
const PROMPT: usize = 2700;
const MAX_LEN: usize = 4096;
/// rows{n}
const ROWS: [usize; 5] = [1, 4, 8, 16, 512];
/// pieces{n}: (tokens per forward, tokens in all)
const PIECES: [(usize, usize); 3] = [(4, 128), (16, 512), (512, PROMPT)];
/// rewind: the first prefill, and the other tokens after it in the third
const REWIND_AT: usize = 1000;
const REWIND_NEW: usize = 50;
/// snapshot: the tokens run before going back
const EXTEND: usize = 100;
/// spec
const SPEC_NEW: usize = 128;
const SPEC_K: usize = 7;

struct Lcg(u64);

impl Lcg {
    fn token(&mut self, vocab: usize) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) % vocab as u64) as u32
    }

    fn tokens(&mut self, n: usize, vocab: usize) -> Vec<u32> {
        (0..n).map(|_| self.token(vocab)).collect()
    }
}

fn f32s(h: &mut Sha256, x: &[f32]) {
    let mut bytes = Vec::with_capacity(4 << 16);
    for c in x.chunks(1 << 16) {
        bytes.clear();
        bytes.extend(c.iter().flat_map(|v| v.to_le_bytes()));
        h.update(&bytes);
    }
}

fn u32s(h: &mut Sha256, x: &[u32]) {
    for v in x {
        h.update(v.to_le_bytes());
    }
}

fn hex(h: Sha256) -> String {
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Prints the case's line and keeps it for the total.
fn case(lines: &mut Vec<String>, name: &str, h: Sha256) {
    let line = format!("case,{name},{}", hex(h));
    println!("{line}");
    lines.push(line);
}

fn kv_name(kv: KvType) -> &'static str {
    match kv {
        KvType::F32 => "f32",
        KvType::BF16 => "bf16",
    }
}

fn prefill_name(p: Prefill) -> &'static str {
    match p {
        Prefill::F32 => "f32",
        Prefill::F16 => "f16",
    }
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (Some(dir), Some(ddir)) = (args.next(), args.next()) else {
        anyhow::bail!("usage: bitid MUSE_DIR DFLASH_DIR");
    };
    let refs = Checkpoint::open_file(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse_reference.safetensors"))?;
    let prompt: Vec<u32> = refs.ints("prompt")?.iter().map(|&x| x as u32).collect();
    anyhow::ensure!(prompt.len() < PROMPT, "the reference prompt has {} tokens", prompt.len());

    let t0 = Instant::now();
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &PathBuf::from(dir))?;
    let d = Drafter::load(&m, &PathBuf::from(ddir))?;
    eprintln!("loaded Muse and the drafter in {:.1}s", t0.elapsed().as_secs_f64());
    let vocab = m.cfg.vocab_size;
    let eos = m.cfg.eos_token_ids.clone();

    let mut lcg = Lcg(1);
    let mut p = prompt.clone();
    p.extend(lcg.tokens(PROMPT - prompt.len(), vocab));
    let next = lcg.token(vocab);
    let mut rows: Vec<Vec<u32>> = vec![];
    for &n in &ROWS {
        rows.push(lcg.tokens(n, vocab));
    }
    let extend = lcg.tokens(EXTEND, vocab);
    let after = lcg.token(vocab);
    let mut branch = p[..REWIND_AT].to_vec();
    branch.extend(lcg.tokens(REWIND_NEW, vocab));
    eprintln!("prompt: {} reference tokens, {} in all", prompt.len(), p.len());

    let mut lines: Vec<String> = vec![];
    for kv in [KvType::F32, KvType::BF16] {
        for prefill in [Prefill::F32, Prefill::F16] {
            m.prefill = prefill;
            let pre = format!("{}-{}", kv_name(kv), prefill_name(prefill));
            let t0 = Instant::now();

            // one, one-next; the snapshot after the prompt
            let mut c = m.new_cache(MAX_LEN, kv);
            let last = m.forward(&p, &mut c, false)?;
            let snap = c.snapshot();
            let mut h = Sha256::new();
            f32s(&mut h, &last);
            case(&mut lines, &format!("{pre}-one"), h);
            let mut h = Sha256::new();
            f32s(&mut h, &m.forward(&[next], &mut c, false)?);
            case(&mut lines, &format!("{pre}-one-next"), h);

            for (piece, total) in PIECES {
                let mut pc = m.new_cache(MAX_LEN, kv);
                let mut h = Sha256::new();
                for ids in p[..total].chunks(piece) {
                    f32s(&mut h, &m.forward(ids, &mut pc, false)?);
                }
                case(&mut lines, &format!("{pre}-pieces{piece}"), h);
            }

            for (n, ids) in ROWS.iter().zip(&rows) {
                c.restore(&snap)?;
                let mut h = Sha256::new();
                f32s(&mut h, &m.forward(ids, &mut c, true)?);
                case(&mut lines, &format!("{pre}-rows{n}"), h);
            }

            c.restore(&snap)?;
            m.forward(&extend, &mut c, false)?;
            c.restore(&snap)?;
            anyhow::ensure!(c.len() == PROMPT, "restored to {} tokens", c.len());
            let mut h = Sha256::new();
            f32s(&mut h, &m.forward(&[after], &mut c, true)?);
            case(&mut lines, &format!("{pre}-snapshot"), h);
            drop((c, snap));

            let mut c = m.new_cache(MAX_LEN, kv);
            m.prefill(&mut c, &p[..REWIND_AT])?;
            m.prefill(&mut c, &p)?;
            let (logits, reused) = m.prefill(&mut c, &branch)?;
            let mut h = Sha256::new();
            f32s(&mut h, &logits);
            u32s(&mut h, &[reused as u32]);
            case(&mut lines, &format!("{pre}-rewind"), h);
            println!("rewind-reused,{reused}");
            drop(c);

            let mut c = m.new_cache(MAX_LEN, kv);
            let mut dc = d.new_cache();
            let (tokens, _, stats) = muse::spec::generate(&m, &d, &mut c, &mut dc, &prompt, SPEC_NEW, SPEC_K, &|t| eos.contains(&t))?;
            let mut h = Sha256::new();
            u32s(&mut h, &tokens);
            u32s(&mut h, &stats.accepted.iter().map(|&a| a as u32).collect::<Vec<u32>>());
            case(&mut lines, &format!("{pre}-spec"), h);

            eprintln!("{pre}: {:.1}s", t0.elapsed().as_secs_f64());
        }
    }
    let mut h = Sha256::new();
    h.update(lines.join("\n").as_bytes());
    println!("total,{}", hex(h));
    Ok(())
}
