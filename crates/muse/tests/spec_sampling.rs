//! Sampling-aware speculative decoding (spec::accept_sampled), checked on the CPU against exact
//! plain sampling, as in research/measurements/scripts/phase-a/spec_sampling_proto.py (A4).
//!
//! A synthetic target over V tokens whose logits depend on the last two tokens (a fixed random
//! table), turned into distributions by spec::Sampling exactly as the engine does, and a synthetic
//! drafter with its own table that proposes its argmax (a one-hot q, like DFlash). Speculative
//! steps of K drafts run until M tokens are out; the joint law of those M tokens (V^M cells) is
//! compared with the exact plain-sampling law by a chi-square test, small cells merged. Every RNG
//! is seeded, so the outcome is fixed.
//!
//! Planted bugs, each re-implemented here and required to FAIL the same test: resampling from p
//! without removing the draft, judging draft i against the wrong row, reusing the accept uniform
//! for the resample, resampling from a different distribution than the one that judged, and
//! accepting a draft only when it is Muse's argmax (the greedy rule at T > 0). Leaving out the
//! division by q is not a bug here: q(d) = 1 for an argmax draft.

use std::collections::HashMap;

use muse::spec::{accept_sampled, sample, Dist, Sampling, SpecPolicy};

const V: usize = 6;
const M: usize = 3;
const K: usize = 3;
const N: usize = 20_000;

/// xorshift64*, uniforms in [0, 1) with 53 bits
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.next().max(1e-300), self.next());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

/// next-token logits from the last two tokens
struct Table(Vec<f32>);
impl Table {
    fn new(seed: u64, scale: f32) -> Self {
        let mut r = Rng(seed);
        Table((0..V * V * V).map(|_| r.normal() * scale).collect())
    }
    fn negated(&self) -> Self {
        Table(self.0.iter().map(|x| -x).collect())
    }
    fn logits(&self, ctx: &[u32]) -> &[f32] {
        let (a, b) = (ctx[ctx.len() - 2] as usize, ctx[ctx.len() - 1] as usize);
        &self.0[(a * V + b) * V..(a * V + b + 1) * V]
    }
}

fn argmax(x: &[f32]) -> u32 {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32
}

fn prob(p: &Dist, t: u32) -> f64 {
    p.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1 as f64)
}

/// the exact law of the first M tokens under plain sampling
fn exact(target: &Table, s: Sampling, prompt: &[u32]) -> HashMap<Vec<u32>, f64> {
    let mut out = HashMap::new();
    let mut seq = vec![0u32; M];
    loop {
        let mut ctx = prompt.to_vec();
        let mut pr = 1.0;
        for &x in &seq {
            pr *= prob(&s.dist(target.logits(&ctx)), x);
            ctx.push(x);
        }
        out.insert(seq.clone(), pr);
        // next sequence in base V
        let mut i = M;
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            seq[i] += 1;
            if (seq[i] as usize) < V {
                break;
            }
            seq[i] = 0;
        }
    }
}

type Judge = dyn Fn(&[u32], &mut dyn FnMut(usize) -> Dist, &mut dyn FnMut() -> f64) -> (usize, u32);

/// N speculative runs from `prompt` to M tokens; the counts of the first M tokens, and the number
/// of drafts accepted that had probability 0 under the row that judged them
fn run(target: &Table, drafter: &Table, s: Sampling, prompt: &[u32], seed: u64, judge: &Judge) -> (HashMap<Vec<u32>, usize>, usize) {
    let mut rng = Rng(seed);
    let (mut counts, mut impossible_accepts) = (HashMap::new(), 0);
    for _ in 0..N {
        let mut ctx = prompt.to_vec();
        let mut out = vec![];
        while out.len() < M {
            let mut c = ctx.clone();
            let drafts: Vec<u32> = (0..K)
                .map(|_| {
                    let d = argmax(drafter.logits(&c));
                    c.push(d);
                    d
                })
                .collect();
            // row i: the target after ctx + d_1 .. d_i (one forward in the engine)
            let rows: Vec<Dist> = (0..=K).map(|i| s.dist(target.logits(&[&ctx[..], &drafts[..i]].concat()))).collect();
            let (n, next) = judge(&drafts, &mut |i| rows[i].clone(), &mut || rng.next());
            impossible_accepts += (0..n).filter(|&i| prob(&rows[i], drafts[i]) == 0.0).count();
            let emitted: Vec<u32> = drafts[..n].iter().copied().chain(std::iter::once(next)).collect();
            out.extend(&emitted);
            ctx.extend(&emitted);
        }
        *counts.entry(out[..M].to_vec()).or_insert(0) += 1;
    }
    (counts, impossible_accepts)
}

/// chi-square statistic, degrees of freedom (cells with expected < 5 merged, smallest first), and
/// the count of sequences seen that are impossible under plain sampling
fn chi2(counts: &HashMap<Vec<u32>, usize>, ex: &HashMap<Vec<u32>, f64>) -> (f64, usize, usize) {
    let mut cells: Vec<(&Vec<u32>, f64)> = ex.iter().filter(|x| *x.1 > 0.0).map(|(s, &p)| (s, p * N as f64)).collect();
    cells.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (mut obs, mut exp) = (vec![], vec![]);
    let (mut o, mut e) = (0.0, 0.0);
    for (s, x) in cells {
        o += *counts.get(s).unwrap_or(&0) as f64;
        e += x;
        if e >= 5.0 {
            obs.push(o);
            exp.push(e);
            (o, e) = (0.0, 0.0);
        }
    }
    if e > 0.0 {
        *obs.last_mut().unwrap() += o;
        *exp.last_mut().unwrap() += e;
    }
    let impossible = counts.iter().filter(|(s, _)| ex.get(*s).copied().unwrap_or(0.0) == 0.0).map(|x| x.1).sum();
    let stat = obs.iter().zip(&exp).map(|(o, e)| (o - e) * (o - e) / e).sum();
    (stat, obs.len() - 1, impossible)
}

/// the chi-square value a p-value of 1e-4 needs (Wilson-Hilferty, z = 3.719)
fn critical(df: usize) -> f64 {
    let d = df as f64;
    d * (1.0 - 2.0 / (9.0 * d) + 3.719 * (2.0 / (9.0 * d)).sqrt()).powi(3)
}

fn without(p: Dist, d: u32) -> Dist {
    p.into_iter().filter(|x| x.0 != d).collect()
}

fn correct(drafts: &[u32], row: &mut dyn FnMut(usize) -> Dist, rng: &mut dyn FnMut() -> f64) -> (usize, u32) {
    accept_sampled(drafts, row, rng)
}

const PROMPT: [u32; 2] = [1, 4];
const SERVER: Sampling = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95 };
const CONFIGS: [(&str, Sampling); 4] = [
    ("server default: T 1, top-k 64, top-p 0.95", SERVER),
    ("plain temperature: T 1", Sampling { temperature: 1.0, top_k: V, top_p: 1.0 }),
    ("top-k truncated: T 0.7, top-k 3", Sampling { temperature: 0.7, top_k: 3, top_p: 1.0 }),
    ("top-p truncated: T 1, top-p 0.8", Sampling { temperature: 1.0, top_k: V, top_p: 0.8 }),
];

fn check(name: &str, target: &Table, drafter: &Table, s: Sampling, judge: &Judge) -> (f64, f64, usize, usize) {
    let ex = exact(target, s, &PROMPT);
    let (counts, bad) = run(target, drafter, s, &PROMPT, 7, judge);
    let (stat, df, impossible) = chi2(&counts, &ex);
    eprintln!("{name}: chi2 {stat:.1} on {df} df (critical {:.1}), impossible sequences {impossible}, impossible accepts {bad}", critical(df));
    (stat, critical(df), impossible, bad)
}

#[test]
fn sampled_speculation_matches_plain_sampling() {
    let (target, drafter) = (Table::new(1, 2.0), Table::new(2, 1.0));
    for (name, s) in CONFIGS {
        let (stat, crit, impossible, bad) = check(name, &target, &drafter, s, &correct);
        assert!(stat < crit && impossible == 0 && bad == 0, "{name}: chi2 {stat:.1} >= {crit:.1}, impossible {impossible}, {bad}");
    }
}

#[test]
fn a_draft_outside_the_truncated_support_is_never_accepted() {
    // the drafter proposes the target's least likely token, which top-k 2 always cuts
    let target = Table::new(1, 2.0);
    let drafter = target.negated();
    let s = Sampling { temperature: 1.0, top_k: 2, top_p: 1.0 };
    let (stat, crit, impossible, bad) = check("draft outside top-k 2", &target, &drafter, s, &correct);
    assert_eq!(bad, 0, "a draft with probability 0 was accepted");
    assert!(stat < crit && impossible == 0);
}

#[test]
fn every_planted_bug_fails_the_test() {
    let (target, drafter) = (Table::new(1, 2.0), Table::new(2, 1.0));
    let resample_from_p: &Judge = &|drafts, row, rng| {
        for (i, &d) in drafts.iter().enumerate() {
            let p = row(i);
            if rng() < prob(&p, d) {
                continue;
            }
            return (i, sample(&p, rng()));
        }
        (drafts.len(), sample(&row(drafts.len()), rng()))
    };
    let row_off_by_one: &Judge = &|drafts, row, rng| accept_sampled(drafts, &mut |i| row((i + 1).min(drafts.len())), rng);
    let reused_uniform: &Judge = &|drafts, row, rng| {
        for (i, &d) in drafts.iter().enumerate() {
            let p = row(i);
            let u = rng();
            if u < prob(&p, d) {
                continue;
            }
            return (i, sample(&without(p, d), u));
        }
        (drafts.len(), sample(&row(drafts.len()), rng()))
    };
    let greedy_rule: &Judge = &|drafts, row, rng| {
        for (i, &d) in drafts.iter().enumerate() {
            let p = row(i);
            let top = p.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
            if d == top {
                continue;
            }
            return (i, sample(&p, rng()));
        }
        (drafts.len(), sample(&row(drafts.len()), rng()))
    };
    let bugs: [(&str, &Judge); 4] =
        [("resample from p", resample_from_p), ("row off by one", row_off_by_one), ("reused uniform", reused_uniform), ("greedy rule at T > 0", greedy_rule)];
    for (name, judge) in bugs {
        let (stat, crit, impossible, _) = check(name, &target, &drafter, SERVER, judge);
        assert!(stat >= crit || impossible > 0, "planted bug '{name}' passed: chi2 {stat:.1} < {crit:.1}");
    }
    // judged with T 1, resampled with T 0.5: a distribution mismatch between verify and resample
    let (target2, drafter2) = (Table::new(1, 2.0), Table::new(2, 1.0));
    let cold = Sampling { temperature: 0.5, ..SERVER };
    let tlog = &target2;
    let mismatch = move |drafts: &[u32], row: &mut dyn FnMut(usize) -> Dist, rng: &mut dyn FnMut() -> f64, ctx: &[u32]| {
        for (i, &d) in drafts.iter().enumerate() {
            if rng() < prob(&row(i), d) {
                continue;
            }
            let c = [ctx, &drafts[..i]].concat();
            let rest = without(cold.dist(tlog.logits(&c)), d);
            return (i, if rest.is_empty() { d } else { sample(&rest, rng()) });
        }
        (drafts.len(), sample(&row(drafts.len()), rng()))
    };
    // run() does not pass the context to a judge, so this one runs its own loop
    let ex = exact(&target2, SERVER, &PROMPT);
    let mut rng = Rng(7);
    let mut counts = HashMap::new();
    for _ in 0..N {
        let mut ctx = PROMPT.to_vec();
        let mut out = vec![];
        while out.len() < M {
            let mut c = ctx.clone();
            let drafts: Vec<u32> = (0..K)
                .map(|_| {
                    let d = argmax(drafter2.logits(&c));
                    c.push(d);
                    d
                })
                .collect();
            let rows: Vec<Dist> = (0..=K).map(|i| SERVER.dist(target2.logits(&[&ctx[..], &drafts[..i]].concat()))).collect();
            let (n, next) = mismatch(&drafts, &mut |i| rows[i].clone(), &mut || rng.next(), &ctx);
            let emitted: Vec<u32> = drafts[..n].iter().copied().chain(std::iter::once(next)).collect();
            out.extend(&emitted);
            ctx.extend(&emitted);
        }
        *counts.entry(out[..M].to_vec()).or_insert(0) += 1;
    }
    let (stat, df, impossible) = chi2(&counts, &ex);
    eprintln!("dist mismatch: chi2 {stat:.1} on {df} df (critical {:.1}), impossible {impossible}", critical(df));
    assert!(stat >= critical(df) || impossible > 0, "planted bug 'dist mismatch' passed");
}

#[test]
fn sampling_dist_is_the_server_samplers_law() {
    // logits 3, 2, 1, 0: top-k 3 keeps 3, 2, 1; softmax weights e^0, e^-1, e^-2 (T 1)
    let s = Sampling { temperature: 1.0, top_k: 3, top_p: 0.7 };
    let d = s.dist(&[1.0, 3.0, 0.0, 2.0]);
    let w = [1.0f64, (-1.0f64).exp(), (-2.0f64).exp()];
    let tot = w.iter().sum::<f64>();
    // cumulative 0.665, 0.910: 0.7 is crossed by the second token, which is kept
    assert_eq!(d.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
    let kept = (w[0] + w[1]) / tot;
    assert!((d[0].1 as f64 - w[0] / tot / kept).abs() < 1e-6 && (d[1].1 as f64 - w[1] / tot / kept).abs() < 1e-6);
    assert_eq!(sample(&d, 0.0), 1);
    assert_eq!(sample(&d, 0.9999), 3);
    // top-p 1 keeps all k; T scales the logits
    let d = Sampling { temperature: 2.0, top_k: 4, top_p: 1.0 }.dist(&[0.0, 2.0, 0.0, 0.0]);
    assert_eq!(d.len(), 4);
    let e = 1.0f64.exp();
    assert!((d[0].1 as f64 - e / (e + 3.0)).abs() < 1e-6);
}

#[test]
fn a_certain_draft_is_always_accepted_and_an_impossible_one_never() {
    let mut rng = Rng(3);
    let one: Dist = vec![(4, 1.0)];
    let (n, next) = accept_sampled(&[4, 4], &mut |_| one.clone(), &mut || rng.next());
    assert_eq!((n, next), (2, 4));
    let other: Dist = vec![(2, 0.5), (3, 0.5)];
    for _ in 0..100 {
        let (n, next) = accept_sampled(&[5], &mut |_| other.clone(), &mut || rng.next());
        assert_eq!(n, 0);
        assert!(next == 2 || next == 3);
    }
}

#[test]
fn the_policy_drops_to_plain_steps_while_speculation_loses_and_comes_back() {
    let mut p = SpecPolicy::default();
    // speculative steps of 0.14 s accepting nothing: 1 token per step against 2.2 per plain-step time
    let mut n = 0;
    while p.speculate() {
        p.spec_step(0, 0.14);
        n += 1;
        assert!(n <= 4, "still speculating after {n} losing steps");
    }
    assert_eq!((p.plain_left, p.cooldown), (16, 32));
    for _ in 0..16 {
        assert!(!p.speculate());
        p.plain_step(0.065);
    }
    assert!(p.speculate(), "tries again after the cooldown");
    p.spec_step(0, 0.14); // loses again: waits twice as long
    assert_eq!((p.plain_left, p.cooldown), (32, 64));
    for _ in 0..32 {
        p.plain_step(0.065);
    }
    // a run of good steps (all 7 drafts accepted): speculating pays again, the wait resets
    for _ in 0..4 {
        assert!(p.speculate());
        p.spec_step(7, 0.14);
    }
    assert_eq!((p.plain_left, p.cooldown), (0, 16));
    // the wait doubles up to 256
    let mut q = SpecPolicy { tokens_per_step: 1.0, cooldown: 256, ..SpecPolicy::default() };
    q.spec_step(0, 0.14);
    assert_eq!((q.plain_left, q.cooldown), (256, 256));
    // not adaptive: always speculates, still averaging
    let mut a = SpecPolicy { adaptive: false, ..SpecPolicy::default() };
    for _ in 0..10 {
        a.spec_step(0, 0.14);
        assert!(a.speculate());
    }
    assert!(a.tokens_per_step < 1.2);
}
