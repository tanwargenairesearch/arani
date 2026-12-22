//! Speculative decoding (the Python engine's tinyengine/muse/speculative.py, README A8), greedy
//! or sampled.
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
//!
//! With sampling (`decode_each_sampled`), row i's logits become Muse's sampling distribution p_i
//! (`Sampling::dist`: temperature, top-k, top-p, as the server's sampler) and the drafts are
//! judged by rejection sampling. The drafts are the drafter's argmax picks, a one-hot q, so draft
//! d is accepted with probability min(1, p(d) / q(d)) = p(d); at the first rejection the token is
//! drawn from max(p - q, 0) renormalized, which is p with d removed; if every draft is accepted,
//! the next token is drawn from the last row. The tokens are then distributed exactly as plain
//! sampling from Muse (Leviathan et al. 2023, Chen et al. 2023), whatever the drafter proposes.
//!
//! The loop is generic over the model and its drafter (`M: Model, D: Drafter<M>`, statically
//! dispatched): Muse and the DFlash drafter above, whose `commit`s are the truncates it always did.

use std::time::Instant;

use anyhow::{bail, Result};

use crate::argmax;
use crate::model::{DraftState, Drafter, Model, SeqState};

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
    /// steps that drafted (the rest were plain: SpecPolicy, or no room left for drafts)
    pub fn drafting_steps(&self) -> usize {
        self.proposed.iter().filter(|&&p| p > 0).count()
    }
}

/// A sampling distribution: (token, probability) pairs, the probabilities summing to 1 (up to
/// rounding). Tokens not listed have probability 0.
pub type Dist = Vec<(u32, f32)>;

/// Temperature, then top-k, then top-p, as the server's sampler: the `top_k` largest logits,
/// softmax at `temperature`, then the shortest prefix in descending order whose mass reaches
/// `top_p` (the token that crosses it included), renormalized.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
}

impl Sampling {
    /// The distribution sampling draws from, for a row of logits. temperature must be > 0.
    pub fn dist(&self, logits: &[f32]) -> Dist {
        assert!(self.temperature > 0.0, "sampling needs a temperature > 0 (0 is greedy decoding)");
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        let k = self.top_k.clamp(1, logits.len());
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        idx.truncate(k);
        idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let m = logits[idx[0] as usize];
        let w: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - m) / self.temperature).exp()).collect();
        let total: f32 = w.iter().sum();
        let (mut keep, mut acc) = (0, 0.0);
        while keep < w.len() {
            acc += w[keep] / total;
            keep += 1;
            if acc >= self.top_p {
                break;
            }
        }
        let mass: f32 = w[..keep].iter().sum();
        idx[..keep].iter().zip(&w).map(|(&t, &x)| (t, x / mass)).collect()
    }
}

/// The token at uniform `u` in [0, 1) of `p`'s cumulative mass (p need not be normalized).
pub fn sample(p: &[(u32, f32)], u: f64) -> u32 {
    let total: f64 = p.iter().map(|x| x.1 as f64).sum();
    let (mut acc, at) = (0.0, u * total);
    for &(t, w) in p {
        acc += w as f64;
        if at < acc {
            return t;
        }
    }
    p.iter().rev().find(|x| x.1 > 0.0).or(p.last()).expect("an empty distribution").0
}

/// One verify step under sampling, for drafts that are the drafter's argmax picks (a one-hot q).
/// `row(i)` is Muse's sampling distribution after draft i (row 0: after the anchor), asked for
/// only as far as the step gets; `rng` gives uniforms in [0, 1). Draft i is accepted with
/// probability p_i(d_i); at the first rejection the token is drawn from p_i with d_i removed;
/// if every draft is accepted, from row drafts.len(). Returns (drafts accepted, the token after).
pub fn accept_sampled(drafts: &[u32], row: &mut dyn FnMut(usize) -> Dist, rng: &mut dyn FnMut() -> f64) -> (usize, u32) {
    for (i, &d) in drafts.iter().enumerate() {
        let p = row(i);
        let pd = p.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1 as f64);
        if rng() < pd {
            continue;
        }
        let rest: Vec<(u32, f32)> = p.into_iter().filter(|x| x.0 != d).collect();
        // empty only if p(d) = 1, which a uniform below 1 always accepts
        return (i, if rest.iter().any(|x| x.1 > 0.0) { sample(&rest, rng()) } else { d });
    }
    (drafts.len(), sample(&row(drafts.len()), rng()))
}

/// When speculation pays, for sampled decoding. A speculative step costs about 2.2 plain steps
/// (an 8-row verify plus a draft), so it loses whenever fewer tokens than that are accepted per
/// step, as on text the drafter can't predict. The policy averages tokens per speculative step and
/// the wall time of both kinds of step (exponential averages, weight 0.3 on the newest step; tokens
/// per step starts at 4.0, a plain step's time at 1/2.2 of a speculative one's until one is timed).
/// While speculating is slower than plain decoding (tokens per step / speculative seconds < 1 /
/// plain seconds) it takes plain steps (no drafts), then tries one speculative step again after
/// 16 plain tokens, doubling the wait up to 256 while speculation keeps losing and going back to
/// 16 once it pays. The choice is made before a step draws its uniforms, from past steps only, so
/// the output law is unchanged. Sampled decoding only: greedy `decode_each` always speculates.
/// Keep one per session to carry what it learned across requests.
#[derive(Clone, Debug)]
pub struct SpecPolicy {
    /// false: always speculate (the policy only keeps its averages)
    pub adaptive: bool,
    /// tokens per speculative step (accepted drafts + 1), exponentially averaged
    pub tokens_per_step: f64,
    /// seconds per speculative and per plain step, exponentially averaged
    pub spec_seconds: Option<f64>,
    pub plain_seconds: Option<f64>,
    /// plain steps to take before the next speculative one
    pub plain_left: usize,
    /// the next wait, in plain steps
    pub cooldown: usize,
}

impl Default for SpecPolicy {
    fn default() -> Self {
        SpecPolicy { adaptive: true, tokens_per_step: 4.0, spec_seconds: None, plain_seconds: None, plain_left: 0, cooldown: 16 }
    }
}

impl SpecPolicy {
    const SMOOTH: f64 = 0.3;
    /// before a plain step has been timed: a speculative step is taken to cost this many
    const SPEC_OVER_PLAIN: f64 = 2.2;

    fn ema(old: Option<f64>, x: f64) -> f64 {
        old.map_or(x, |o| o + Self::SMOOTH * (x - o))
    }

    pub fn speculate(&self) -> bool {
        !self.adaptive || self.plain_left == 0
    }

    /// after a speculative step that accepted `accepted` drafts in `seconds`
    pub fn spec_step(&mut self, accepted: usize, seconds: f64) {
        self.tokens_per_step = Self::ema(Some(self.tokens_per_step), (accepted + 1) as f64);
        let spec = Self::ema(self.spec_seconds, seconds);
        self.spec_seconds = Some(spec);
        let plain = self.plain_seconds.unwrap_or(spec / Self::SPEC_OVER_PLAIN);
        if self.adaptive && self.tokens_per_step / spec < 1.0 / plain {
            self.plain_left = self.cooldown;
            self.cooldown = (self.cooldown * 2).min(256);
        } else {
            self.cooldown = 16;
        }
    }

    /// after a plain step of `seconds`
    pub fn plain_step(&mut self, seconds: f64) {
        self.plain_seconds = Some(Self::ema(self.plain_seconds, seconds));
        self.plain_left = self.plain_left.saturating_sub(1);
    }
}

/// Prefills `prompt` (reusing what the caches hold, see Muse::prefill) with the drafter reading
/// the last window of it, then decodes speculatively. Returns the tokens and the number of prompt
/// tokens reused.
#[allow(clippy::too_many_arguments)]
pub fn generate<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    stop: &dyn Fn(u32) -> bool,
) -> Result<(Vec<u32>, usize, SpecStats)> {
    let from = prompt.len().saturating_sub(d.context_window());
    let mut tap = d.context(ds, from);
    let (logits, reused) = m.prefill(st, prompt, Some(&mut tap))?;
    // the tap borrows ds, and a drafter's Context may use the borrow when dropped: gone before
    // decode takes ds
    drop(tap);
    let (tokens, stats) = decode(m, d, st, ds, argmax(&logits), max_new, k, stop)?;
    Ok((tokens, reused, stats))
}

/// Greedy decoding with up to `k` drafts per step, from `first` (the prefill's greedy token; the
/// caches hold the prompt, `dc` at least its last window). Returns at most `max_new` tokens from
/// `first` on, ending at the first token where `stop` holds. Both caches end up holding every
/// returned token but the last, as after plain decoding.
#[allow(clippy::too_many_arguments)]
pub fn decode<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    first: u32,
    max_new: usize,
    k: usize,
    stop: &dyn Fn(u32) -> bool,
) -> Result<(Vec<u32>, SpecStats)> {
    decode_each(m, d, st, ds, first, max_new, k, &mut |t| !stop(t))
}

/// decode, handing out each token as it is accepted: `on_token` sees every returned token once,
/// in order, `first` included, while the next step hasn't run yet (a server streams them). It
/// returns whether to go on: false ends decoding at that token (a stop token, or a client that
/// left), with the caches as `decode` leaves them at a stop token. The tokens produced are
/// `decode`'s.
#[allow(clippy::too_many_arguments)]
pub fn decode_each<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    first: u32,
    max_new: usize,
    k: usize,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<u32>, SpecStats)> {
    let v = m.vocab();
    // the drafts that match Muse's greedy picks, then Muse's own pick after them
    let mut greedy = |drafts: &[u32], logits: &[f32]| {
        let y: Vec<u32> = (0..=drafts.len()).map(|i| argmax(&logits[i * v..(i + 1) * v])).collect();
        let n = drafts.iter().zip(&y).take_while(|(d, y)| d == y).count();
        (n, y[n])
    };
    steps(m, d, st, ds, first, max_new, k, &mut greedy, None, on_token, None)
}

/// decode_each with sampling: `first` is the token sampled after the prompt, `dist` turns a row of
/// logits into Muse's sampling distribution (`Sampling::dist`, or the server's own), `rng` gives
/// uniforms in [0, 1). The tokens are distributed exactly as plain sampling with `dist` and `rng`
/// (see the module doc); with the same seed they differ from plain sampling's, not in law.
/// `policy` decides, step by step, whether to draft at all (SpecPolicy).
#[allow(clippy::too_many_arguments)]
pub fn decode_each_sampled<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    first: u32,
    max_new: usize,
    k: usize,
    dist: &dyn Fn(&[f32]) -> Dist,
    rng: &mut dyn FnMut() -> f64,
    policy: &mut SpecPolicy,
    on_token: &mut dyn FnMut(u32) -> bool,
) -> Result<(Vec<u32>, SpecStats)> {
    let v = m.vocab();
    let mut judge = |drafts: &[u32], logits: &[f32]| accept_sampled(drafts, &mut |i| dist(&logits[i * v..(i + 1) * v]), rng);
    steps(m, d, st, ds, first, max_new, k, &mut judge, Some(policy), on_token, None)
}

/// One step of the speculative loop as the judge saw it, for an observer (measurement probes):
/// the anchor at position `pos` (the cache's length before the step), the drafts, Muse's logits
/// for the verify's rows ([drafts.len() + 1, vocab]; row i judged drafts[i]), and the verdict.
/// The drafter's scratch still holds this step's proposal (Drafter::walk_scores).
pub struct StepView<'a> {
    pub pos: usize,
    pub anchor: u32,
    pub drafts: &'a [u32],
    pub logits: &'a [f32],
    pub accepted: usize,
    pub next: u32,
}

/// decode_each_sampled, showing `observe` every step once the judge has spoken, before its tokens
/// are emitted and the caches rewound; an error from `observe` ends decoding with that error. The
/// observer sees and changes nothing the loop uses, so the tokens are decode_each_sampled's.
#[allow(clippy::too_many_arguments)]
pub fn decode_each_sampled_observed<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    first: u32,
    max_new: usize,
    k: usize,
    dist: &dyn Fn(&[f32]) -> Dist,
    rng: &mut dyn FnMut() -> f64,
    policy: &mut SpecPolicy,
    on_token: &mut dyn FnMut(u32) -> bool,
    observe: &mut dyn FnMut(&StepView<'_>) -> Result<()>,
) -> Result<(Vec<u32>, SpecStats)> {
    let v = m.vocab();
    let mut judge = |drafts: &[u32], logits: &[f32]| accept_sampled(drafts, &mut |i| dist(&logits[i * v..(i + 1) * v]), rng);
    steps(m, d, st, ds, first, max_new, k, &mut judge, Some(policy), on_token, Some(observe))
}

/// The speculative loop: draft, verify in one forward, let `judge` (drafts, logits of every row)
/// say how many drafts to keep and which token follows them, show `observe` the step, emit,
/// rewind both caches.
#[allow(clippy::too_many_arguments)]
fn steps<M: Model, D: Drafter<M>>(
    m: &M,
    d: &D,
    st: &mut M::State,
    ds: &mut D::State,
    first: u32,
    max_new: usize,
    k: usize,
    judge: &mut dyn FnMut(&[u32], &[f32]) -> (usize, u32),
    mut policy: Option<&mut SpecPolicy>,
    on_token: &mut dyn FnMut(u32) -> bool,
    mut observe: Option<&mut dyn FnMut(&StepView<'_>) -> Result<()>>,
) -> Result<(Vec<u32>, SpecStats)> {
    if ds.len() != st.len() {
        bail!("the drafter holds {} tokens, the cache {}", ds.len(), st.len());
    }
    let mut stats = SpecStats::default();
    let mut out = vec![first];
    let mut anchor = first;
    let mut go = on_token(first);
    while go && out.len() < max_new {
        let l = st.len();
        if l + 1 > st.max_len() {
            bail!("the cache is full ({} tokens)", st.max_len());
        }
        // a step writes at most CHUNK positions past what it keeps (Cache::truncate)
        let kk = k.min(max_new - out.len() - 1).min(d.max_drafts()).min(m.chunk() - 1).min(st.max_len() - l - 1);
        // a plain step is a step without drafts: one row, the drafter's context kept in step
        let kk = if policy.as_ref().is_none_or(|p| p.speculate()) { kk } else { 0 };
        let t0 = Instant::now();
        let drafts = d.propose(m, st, ds, anchor, l, kk)?;
        let t1 = Instant::now();
        let feed: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
        let logits = m.forward(&feed, st, true, Some(&mut d.context(ds, 0)))?;
        stats.draft_seconds += (t1 - t0).as_secs_f64();
        stats.verify_seconds += t1.elapsed().as_secs_f64();
        let (n, next) = judge(&drafts, &logits);
        if let Some(p) = policy.as_deref_mut() {
            let secs = t0.elapsed().as_secs_f64();
            if drafts.is_empty() {
                p.plain_step(secs);
            } else {
                p.spec_step(n, secs);
            }
        }
        // after the policy has timed the step, so an observer's time doesn't count
        if let Some(f) = observe.as_deref_mut() {
            f(&StepView { pos: l, anchor, drafts: &drafts[..], logits: &logits[..], accepted: n, next })?;
        }
        stats.accepted.push(n);
        stats.proposed.push(drafts.len());
        let mut emitted = 0;
        for &t in drafts[..n].iter().chain(std::iter::once(&next)) {
            out.push(t);
            emitted += 1;
            anchor = t;
            go = on_token(t);
            if !go || out.len() >= max_new {
                break;
            }
        }
        // keep the old anchor and every emitted token but the last; the anchor is now the last
        st.commit(l + emitted);
        d.commit(m, st, ds, l + emitted, anchor)?;
    }
    Ok((out, stats))
}
