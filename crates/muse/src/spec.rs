//! Greedy speculative decoding (the Python engine's tinyengine/muse/speculative.py, README A8).
//!
//! One step, for the last token `anchor` at position L (not yet run through Muse):
//!
//! ```text
//! drafts = drafter.propose(anchor, L, k)         guesses for positions L+1 .. L+k
//! Muse runs [anchor, d1 .. dk] at L .. L+k in ONE forward, logits for every row
//! y_i = Muse's greedy token after position L+i
//! n = how many drafts match (d1 == y0, d2 == y1, ... up to the first miss)
//! keep anchor + d1 .. dn in both caches, forget the rest; y_n is the next anchor
//! ```
//!
//! Every step yields n + 1 tokens for one (k+1)-row forward, and the output is exactly plain
//! greedy decoding, whatever the drafter proposes. The same forward hands the drafter Muse's
//! hidden states for all k + 1 rows; the rejected rows are forgotten like Muse's.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::drafter::{DraftCache, Drafter};
use crate::model::{argmax, Cache, Muse};

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    /// drafts accepted at each verify step
    pub accepted: Vec<usize>,
    /// drafts proposed at each step
    pub proposed: Vec<usize>,
    pub draft_seconds: f64,
    pub verify_seconds: f64,
}

impl SpecStats {
    pub fn steps(&self) -> usize {
        self.accepted.len()
    }
    /// tokens per verify forward: accepted drafts + Muse's own token
    pub fn tokens_per_step(&self) -> f64 {
        (self.accepted.iter().sum::<usize>() + self.steps()) as f64 / self.steps().max(1) as f64
    }
}

/// Prefills `prompt` (reusing what the caches hold, see Muse::prefill) with the drafter reading
/// the last window of it, then decodes speculatively. Returns the tokens and the number of prompt
/// tokens reused.
#[allow(clippy::too_many_arguments)]
pub fn generate(
    muse: &Muse,
    drafter: &Drafter,
    cache: &mut Cache,
    dc: &mut DraftCache,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    stop: &dyn Fn(u32) -> bool,
) -> Result<(Vec<u32>, usize, SpecStats)> {
    let from = prompt.len().saturating_sub(drafter.cfg.sliding_window);
    let mut tap = drafter.context(dc, from);
    let (logits, reused) = muse.prefill_tap(cache, prompt, Some(&mut tap))?;
    let (tokens, stats) = decode(muse, drafter, cache, dc, argmax(&logits), max_new, k, stop)?;
    Ok((tokens, reused, stats))
}

/// Greedy decoding with up to `k` drafts per step, from `first` (the prefill's greedy token; the
/// caches hold the prompt, `dc` at least its last window). Returns at most `max_new` tokens from
/// `first` on, ending at the first token where `stop` holds. Both caches end up holding every
/// returned token but the last, as after plain decoding.
#[allow(clippy::too_many_arguments)]
pub fn decode(
    muse: &Muse,
    drafter: &Drafter,
    cache: &mut Cache,
    dc: &mut DraftCache,
    first: u32,
    max_new: usize,
    k: usize,
    stop: &dyn Fn(u32) -> bool,
) -> Result<(Vec<u32>, SpecStats)> {
    decode_each(muse, drafter, cache, dc, first, max_new, k, &mut |t| !stop(t))
}

/// decode, handing out each token as it is accepted: `on_token` sees every returned token once,
/// in order, `first` included, while the next step hasn't run yet (a server streams them). It
/// returns whether to go on: false ends decoding at that token (a stop token, or a client that
/// left), with the caches as `decode` leaves them at a stop token. The tokens produced are
/// `decode`'s.
#[allow(clippy::too_many_arguments)]
pub fn decode_each(
    muse: &Muse,
    drafter: &Drafter,
    cache: &mut Cache,
    dc: &mut DraftCache,
    first: u32,
    max_new: usize,
    k: usize,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<u32>, SpecStats)> {
    if dc.len() != cache.len() {
        bail!("the drafter holds {} tokens, the cache {}", dc.len(), cache.len());
    }
    let v = muse.cfg.vocab_size;
    let mut stats = SpecStats::default();
    let mut out = vec![first];
    let mut anchor = first;
    let mut go = on_token(first);
    while go && out.len() < max_new {
        let l = cache.len();
        if l + 1 > cache.max_len {
            bail!("the cache is full ({} tokens)", cache.max_len);
        }
        // a step writes at most CHUNK positions past what it keeps (Cache::truncate)
        let kk = k.min(max_new - out.len() - 1).min(drafter.block - 1).min(muse.chunk - 1).min(cache.max_len - l - 1);
        let t0 = Instant::now();
        let drafts = drafter.propose(muse, dc, anchor, l, kk)?;
        let t1 = Instant::now();
        let feed: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
        let logits = muse.forward_tap(&feed, cache, true, Some(&mut drafter.context(dc, 0)))?;
        stats.draft_seconds += (t1 - t0).as_secs_f64();
        stats.verify_seconds += t1.elapsed().as_secs_f64();
        let y: Vec<u32> = (0..feed.len()).map(|i| argmax(&logits[i * v..(i + 1) * v])).collect();
        let n = drafts.iter().zip(&y).take_while(|(d, y)| d == y).count();
        stats.accepted.push(n);
        stats.proposed.push(drafts.len());
        let mut emitted = 0;
        for &t in drafts[..n].iter().chain(std::iter::once(&y[n])) {
            out.push(t);
            emitted += 1;
            anchor = t;
            go = on_token(t);
            if !go || out.len() >= max_new {
                break;
            }
        }
        // keep the old anchor and every emitted token but the last
        cache.truncate(l + emitted);
        dc.truncate(l + emitted);
    }
    Ok((out, stats))
}
