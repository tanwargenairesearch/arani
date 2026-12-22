//! The DFlash-2 drafter and speculative decoding on the tiny Muse, against the tiny random drafter
//! the Python engine wrote (tests/fixtures/tiny_int4/drafter, from scripts/make_drafter_fixture.py).
//! The pieces are checked against Python's numbers; speculative decoding against the property it
//! guarantees: whatever the drafter proposes, the output is exactly greedy decoding. Sampled
//! speculation's law is checked on the CPU (tests/spec_sampling.rs); here, that it runs the same
//! rows and leaves the caches as plain decoding does.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use mtl::{Batch, Buffer};
use muse::checkpoint::Checkpoint;
use muse::spec::{decode, decode_each, decode_each_sampled, decode_each_sampled_observed, generate, Sampling, SpecPolicy};
use muse::{argmax, DraftCache, Drafter, KvType, Muse, Tap};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4")
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    diff / b.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

fn load(chunk: usize) -> (Muse, Drafter) {
    let mut m = Muse::load(Arc::new(mtl::Gpu::new().unwrap()), &fixture()).unwrap();
    m.chunk = chunk;
    let d = Drafter::load(&m, &fixture().join("drafter")).unwrap();
    (m, d)
}

struct Reference {
    context: Vec<u32>,
    captured: Vec<f32>,
    /// (anchor, position, the block's hidden states, drafts)
    anchors: Vec<(u32, usize, Vec<f32>, Vec<u32>)>,
    prompt: Vec<u32>,
    greedy: Vec<u32>,
}

fn reference() -> Reference {
    let ck = Checkpoint::open_file(&fixture().join("drafter/reference.safetensors")).unwrap();
    let ints = |ck: &Checkpoint, n: &str| -> Vec<u32> { ck.ints(n).unwrap().iter().map(|&x| x as u32).collect() };
    let anchors = (1..=2)
        .map(|i| {
            let a = ints(&ck, &format!("anchor{i}"));
            (a[0], a[1] as usize, ck.f32s(&format!("hidden{i}")).unwrap(), ints(&ck, &format!("drafts{i}")))
        })
        .collect();
    let muse = Checkpoint::open_file(&fixture().join("reference.safetensors")).unwrap();
    Reference {
        context: ints(&ck, "context"),
        captured: ck.f32s("captured").unwrap(),
        anchors,
        prompt: ints(&muse, "prompt"),
        greedy: ints(&muse, "greedy"),
    }
}

/// A tap that keeps every captured row.
struct KeepAll {
    layers: Vec<usize>,
    buf: Buffer<f32>,
    stride: usize,
    rows: Vec<f32>,
}

impl Tap<Muse> for KeepAll {
    fn layers(&self) -> &[usize] {
        &self.layers
    }
    fn buffer(&self) -> &Buffer<f32> {
        &self.buf
    }
    fn wants(&self, _: usize, _: usize) -> bool {
        true
    }
    fn encode(&mut self, _: &Muse, _: &mut Batch, _: usize, _: usize) {}
    fn ran(&mut self, _: usize, ids: &[u32], _: bool) {
        self.rows.extend_from_slice(&self.buf.as_slice()[..ids.len() * self.stride]);
    }
    fn rewind(&mut self, _: &[u32]) {}
}

#[test]
fn config_matches_the_fixture() {
    let (_, d) = load(512);
    let c = &d.cfg;
    assert_eq!((c.num_layers, c.num_heads, c.num_kv_heads, c.head_dim, c.block_size), (2, 4, 2, 64, 8));
    assert_eq!((c.target_layers.clone(), c.sliding_window, c.selector_top_k, c.selector_rank), (vec![1, 3], 12, 4, 32));
}

#[test]
fn muse_hands_over_the_layer_outputs_python_captures() {
    let r = reference();
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        let stride = 2 * m.cfg.hidden_size;
        let gpu = mtl::Gpu::new().unwrap();
        let mut tap = KeepAll { layers: d.cfg.target_layers.clone(), buf: gpu.zeros(chunk * stride), stride, rows: vec![] };
        let mut cache = m.new_cache(64, KvType::F32);
        m.forward_tap(&r.context, &mut cache, false, Some(&mut tap)).unwrap();
        let e = rel_err(&tap.rows, &r.captured);
        assert!(e < 1e-5, "chunk {chunk}: relative error {e}");
    }
}

#[test]
fn fused_norms_hand_over_the_same_hidden_states() {
    // with fuse_norms a layer's output (what the tap copies) and the next layer's input norm come
    // from one kernel: the tapped rows, the drafter's block and its drafts must be the same bits
    let r = reference();
    let (anchor, n, _, _) = &r.anchors[0];
    for chunk in [512, 4] {
        let run = |fuse: bool| {
            let (mut m, d) = load(chunk);
            m.fuse_norms = fuse;
            let stride = 2 * m.cfg.hidden_size;
            let gpu = mtl::Gpu::new().unwrap();
            let mut tap = KeepAll { layers: d.cfg.target_layers.clone(), buf: gpu.zeros(chunk * stride), stride, rows: vec![] };
            let mut cache = m.new_cache(64, KvType::F32);
            m.forward_tap(&r.context, &mut cache, false, Some(&mut tap)).unwrap();
            let dc = prefill(&m, &d, &r.context[..*n], 0);
            (tap.rows, d.hidden(&m, &dc, *anchor, *n).unwrap(), d.propose(&m, &dc, *anchor, *n, 7).unwrap())
        };
        let ((rows, hidden, drafts), (rows_plain, hidden_plain, drafts_plain)) = (run(true), run(false));
        let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(!rows.is_empty() && same(&rows, &rows_plain), "chunk {chunk}: the tapped rows differ");
        assert!(same(&hidden, &hidden_plain), "chunk {chunk}: the block's hidden states differ");
        assert_eq!(drafts, drafts_plain, "chunk {chunk}");
    }
}

/// Muse's prefill of `context[..n]` with the drafter reading from `from` on.
fn prefill(m: &Muse, d: &Drafter, ids: &[u32], from: usize) -> DraftCache {
    let mut dc = d.new_cache();
    let mut cache = m.new_cache(64, KvType::F32);
    m.prefill_tap(&mut cache, ids, Some(&mut d.context(&mut dc, from))).unwrap();
    dc
}

#[test]
fn the_block_and_drafts_match_python() {
    let r = reference();
    // chunk 4: the drafter's ring (window 12 + 4) wraps; reading only the last window is enough
    for (chunk, last_window_only) in [(512, false), (4, false), (4, true)] {
        let (m, d) = load(chunk);
        for (anchor, n, hidden, drafts) in &r.anchors {
            let from = if last_window_only { n - d.cfg.sliding_window } else { 0 };
            let dc = prefill(&m, &d, &r.context[..*n], from);
            assert_eq!(dc.len(), *n);
            let e = rel_err(&d.hidden(&m, &dc, *anchor, *n).unwrap(), hidden);
            assert!(e < 1e-4, "chunk {chunk}, anchor at {n}: relative error {e}");
            assert_eq!(&d.propose(&m, &dc, *anchor, *n, 7).unwrap(), drafts, "chunk {chunk}, anchor at {n}");
        }
    }
}

#[test]
fn speculative_decoding_is_greedy_decoding() {
    let r = reference();
    for chunk in [512, 4] {
        let (mut m, mut d) = load(chunk);
        for (k, block) in [(1, 8), (3, 8), (7, 8), (3, 4)] {
            d.block = block;
            let mut cache = m.new_cache(64, KvType::F32);
            let mut dc = d.new_cache();
            let (tokens, _, stats) = generate(&m, &d, &mut cache, &mut dc, &r.prompt, r.greedy.len(), k, &|_| false).unwrap();
            assert_eq!(tokens, r.greedy, "chunk {chunk}, k {k}, block {block}");
            // every token but the last went through both caches, once
            assert_eq!(cache.tokens, [&r.prompt[..], &r.greedy[..r.greedy.len() - 1]].concat());
            assert_eq!(dc.tokens(), &cache.tokens[..]);
            assert!(stats.steps() < r.greedy.len(), "k {k}: {:?}", stats.accepted);
        }
        m.chunk = chunk;
    }
}

#[test]
fn it_stops_at_a_stop_token_with_the_caches_as_plain_decoding_leaves_them() {
    let r = reference();
    let (m, d) = load(512);
    let stop_at = r.greedy[5];
    let end = r.greedy.iter().position(|&t| t == stop_at).unwrap();
    let mut cache = m.new_cache(64, KvType::F32);
    let mut dc = d.new_cache();
    let (tokens, _, _) = generate(&m, &d, &mut cache, &mut dc, &r.prompt, 99, 7, &|t| t == stop_at).unwrap();
    assert_eq!(tokens, r.greedy[..=end]);
    assert_eq!(cache.tokens, [&r.prompt[..], &r.greedy[..end]].concat());
}

/// Both caches after a prefill of `prompt` with the drafter reading its last window, and the first
/// token, as generate starts decoding.
fn start(m: &Muse, d: &Drafter, prompt: &[u32]) -> (muse::Cache, DraftCache, u32) {
    let mut cache = m.new_cache(64, KvType::F32);
    let mut dc = d.new_cache();
    let from = prompt.len().saturating_sub(d.cfg.sliding_window);
    let logits = m.prefill_tap(&mut cache, prompt, Some(&mut d.context(&mut dc, from))).unwrap().0;
    (cache, dc, argmax(&logits))
}

#[test]
fn decode_each_hands_out_every_token_once_in_order() {
    // arani-server streams the tokens from this hook: one missing or repeated is a wrong reply
    let r = reference();
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        for k in [1, 3, 7] {
            let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
            let mut seen = vec![];
            let mut hook = |t: u32| {
                seen.push(t);
                true
            };
            let (tokens, _) = decode_each(&m, &d, &mut cache, &mut dc, first, r.greedy.len(), k, &mut hook).unwrap();
            assert_eq!(tokens, r.greedy, "chunk {chunk}, k {k}");
            assert_eq!(seen, tokens, "chunk {chunk}, k {k}: every token once, in order");
        }
    }
}

#[test]
fn decode_each_stops_at_the_token_the_hook_refuses() {
    // a stop token, or a client that left: decoding ends there, the caches as at a stop token
    let r = reference();
    let (m, d) = load(512);
    for j in [0, 2, 5] {
        let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
        let mut calls = 0;
        let mut hook = |_: u32| {
            calls += 1;
            calls <= j
        };
        let (tokens, _) = decode_each(&m, &d, &mut cache, &mut dc, first, 99, 7, &mut hook).unwrap();
        assert_eq!(tokens, r.greedy[..=j], "refused token {j}");
        assert_eq!(calls, j + 1, "no call after the hook said stop");
        assert_eq!(cache.tokens, [&r.prompt[..], &r.greedy[..j]].concat());
        assert_eq!(dc.tokens(), &cache.tokens[..]);
    }
}

/// Plain greedy decoding on a fresh cache: the reference for prompts without a Python one.
fn greedy(m: &Muse, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut cache = m.new_cache(96, KvType::F32);
    let mut next = argmax(&m.forward(prompt, &mut cache, false).unwrap());
    let mut out = vec![next];
    while out.len() < n {
        next = argmax(&m.forward(&[next], &mut cache, false).unwrap());
        out.push(next);
    }
    out
}

#[test]
fn a_continued_conversation_reuses_both_caches_and_stays_greedy() {
    let r = reference();
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        let mut cache = m.new_cache(96, KvType::F32);
        let mut dc = d.new_cache();
        let (first, _, _) = generate(&m, &d, &mut cache, &mut dc, &r.prompt, 16, 7, &|_| false).unwrap();
        // the next turn: the reply so far, then new tokens; then one that branches off earlier
        // (with chunks of 4 the sliding-window rings can't go back that far: Muse starts over)
        let next = [&r.prompt[..], &first[..], &[5, 6, 7]].concat();
        let branch = [&r.prompt[..], &first[..4], &[9, 9]].concat();
        for (prompt, can_reuse) in [(next, true), (branch, chunk == 512)] {
            let (tokens, reused, _) = generate(&m, &d, &mut cache, &mut dc, &prompt, 12, 7, &|_| false).unwrap();
            assert_eq!(tokens, greedy(&m, &prompt, 12), "chunk {chunk}, prompt of {}", prompt.len());
            assert_eq!(reused > r.prompt.len(), can_reuse, "chunk {chunk}: reused {reused}");
            assert_eq!(dc.tokens(), &cache.tokens[..]);
        }
    }
}

#[test]
fn decode_refuses_caches_out_of_step() {
    let r = reference();
    let (m, d) = load(512);
    let mut cache = m.new_cache(64, KvType::F32);
    let logits = m.prefill(&mut cache, &r.prompt).unwrap().0; // without the drafter
    let mut dc = d.new_cache();
    assert!(decode(&m, &d, &mut cache, &mut dc, argmax(&logits), 8, 7, &|_| false).is_err());
}

/// xorshift64*, uniforms in [0, 1)
fn uniforms(mut s: u64) -> impl FnMut() -> f64 {
    move || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn sampled_speculation_with_top_k_1_is_greedy_decoding() {
    // top-k 1 makes every row's distribution Muse's argmax: a draft is accepted exactly when it
    // matches, so any misaligned row or wrong resample shows up as a different token
    let r = reference();
    let s = Sampling { temperature: 1.0, top_k: 1, top_p: 1.0 };
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        for k in [1, 3, 7] {
            let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
            let mut rng = uniforms(11);
            let dist = |row: &[f32]| s.dist(row);
            let mut always = SpecPolicy { adaptive: false, ..SpecPolicy::default() };
            let (tokens, stats) =
                decode_each_sampled(&m, &d, &mut cache, &mut dc, first, r.greedy.len(), k, &dist, &mut rng, &mut always, &mut |_| true)
                    .unwrap();
            assert_eq!(tokens, r.greedy, "chunk {chunk}, k {k}");
            assert_eq!(cache.tokens, [&r.prompt[..], &r.greedy[..r.greedy.len() - 1]].concat());
            assert_eq!(dc.tokens(), &cache.tokens[..]);
            assert!(stats.steps() < r.greedy.len(), "k {k}: {:?}", stats.accepted);
        }
    }
}

#[test]
fn sampled_speculation_leaves_the_caches_as_plain_decoding_does() {
    // at the server's sampling settings: whatever was sampled, both caches hold exactly the
    // returned tokens but the last, so greedy decoding from them matches a fresh cache's
    let r = reference();
    let s = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95 };
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        for seed in [1, 2, 3] {
            let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
            let mut rng = uniforms(seed);
            let dist = |row: &[f32]| s.dist(row);
            let mut seen = vec![];
            let mut policy = SpecPolicy::default();
            let (tokens, _) = decode_each_sampled(&m, &d, &mut cache, &mut dc, first, 20, 7, &dist, &mut rng, &mut policy, &mut |t| {
                seen.push(t);
                true
            })
            .unwrap();
            assert_eq!(seen, tokens, "every token handed out once, in order");
            assert_eq!(cache.tokens, [&r.prompt[..], &tokens[..tokens.len() - 1]].concat());
            assert_eq!(dc.tokens(), &cache.tokens[..]);
            let last = *tokens.last().unwrap();
            let (more, _) = decode(&m, &d, &mut cache, &mut dc, last, 8, 7, &|_| false).unwrap();
            let seq = [&r.prompt[..], &tokens[..]].concat();
            assert_eq!(&more[1..], &greedy(&m, &seq, 7)[..], "chunk {chunk}, seed {seed}");
        }
    }
}

#[test]
fn plain_steps_from_the_policy_give_the_same_tokens_and_caches() {
    // top-k 1 again, so the tokens must be greedy decoding's whichever steps draft: first 5 plain
    // steps, then speculation, with a policy that may drop back to plain steps at any time
    let r = reference();
    let s = Sampling { temperature: 1.0, top_k: 1, top_p: 1.0 };
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
        let mut rng = uniforms(5);
        let dist = |row: &[f32]| s.dist(row);
        let mut policy = SpecPolicy { plain_left: 5, cooldown: 3, ..SpecPolicy::default() };
        let (tokens, stats) =
            decode_each_sampled(&m, &d, &mut cache, &mut dc, first, r.greedy.len(), 7, &dist, &mut rng, &mut policy, &mut |_| true).unwrap();
        assert_eq!(tokens, r.greedy, "chunk {chunk}");
        assert_eq!(cache.tokens, [&r.prompt[..], &r.greedy[..r.greedy.len() - 1]].concat());
        assert_eq!(dc.tokens(), &cache.tokens[..]);
        assert!(stats.proposed[..5].iter().all(|&p| p == 0), "the first 5 steps are plain: {:?}", stats.proposed);
        assert!(stats.drafting_steps() > 0, "then it speculates: {:?}", stats.proposed);
    }
}

#[test]
fn the_block_from_half_scales_and_offsets_is_bit_identical() {
    // the block runs 8 rows and drafts 7 through Muse's lm_head: small-batch matmuls that read the
    // half scales and offsets unless sbmm_f16_params is off
    let r = reference();
    let (mut m, d) = load(512);
    let (anchor, n, _, _) = &r.anchors[0];
    let dc = prefill(&m, &d, &r.context[..*n], 0);
    m.sbmm_f16_params = false;
    let (h32, d32) = (d.hidden(&m, &dc, *anchor, *n).unwrap(), d.propose(&m, &dc, *anchor, *n, 7).unwrap());
    m.sbmm_f16_params = true;
    let (h16, d16) = (d.hidden(&m, &dc, *anchor, *n).unwrap(), d.propose(&m, &dc, *anchor, *n, 7).unwrap());
    assert!(h32.iter().zip(&h16).all(|(a, b)| a.to_bits() == b.to_bits()), "the block's hidden states differ");
    assert_eq!(d32, d16);
}

#[test]
fn profiling_the_drafter_changes_no_bits() {
    // Drafter::profile runs each kind of kernel of the block in a command buffer of its own, and
    // Muse::profile the drafter's context work in Muse's forward: the same kernels in the same
    // order, so the context, the block's hidden states and the drafts must be the same bits
    let r = reference();
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let kinds = [
        "embed", "norms", "conv kernel projection", "conv apply", "matmul q k v", "q/k norm + rope", "attention", "matmul o",
        "matmul gate up", "swiglu", "matmul down", "lm_head", "hidden projection", "topk", "walk",
    ];
    for chunk in [512, 4] {
        let (mut m, mut d) = load(chunk);
        for (anchor, n, _, _) in &r.anchors {
            let run = |m: &Muse, d: &Drafter| {
                let dc = prefill(m, d, &r.context[..*n], 0);
                (d.hidden(m, &dc, *anchor, *n).unwrap(), d.propose(m, &dc, *anchor, *n, 7).unwrap())
            };
            let (hidden, drafts) = run(&m, &d);
            m.profile = Some(Mutex::new(vec![]));
            d.profile = Some(Mutex::new(vec![]));
            let (hidden_p, drafts_p) = run(&m, &d);
            let muse_p = m.profile.take().unwrap().into_inner().unwrap();
            let p = d.profile.take().unwrap().into_inner().unwrap();
            assert!(same(&hidden, &hidden_p), "chunk {chunk}, anchor at {n}: the block's hidden states differ");
            assert_eq!(drafts, drafts_p, "chunk {chunk}, anchor at {n}");
            // every kind cut, in the order the block runs them; one attention per layer per block
            assert_eq!(p.iter().map(|x| x.0).collect::<Vec<_>>(), kinds, "chunk {chunk}");
            assert!(p.iter().all(|x| x.2 > 0), "chunk {chunk}: a kind without dispatches: {p:?}");
            let attention = p.iter().find(|x| x.0 == "attention").unwrap().2;
            assert_eq!(attention, 2 * d.cfg.num_layers, "chunk {chunk}: hidden + propose");
            assert!(muse_p.iter().any(|x| x.0 == "drafter context" && x.2 > 0), "chunk {chunk}: {muse_p:?}");
        }
    }
}

/// Whether `draft` is the first best walk score of a slot's (token, raw logit, walk score), up to
/// a float-order near-tie between the CPU's sum and the GPU's
fn walk_picks(slot: &[(u32, f32, f32)], draft: u32) -> bool {
    let best = slot.iter().map(|c| c.2).fold(f32::NEG_INFINITY, f32::max);
    slot.iter().find(|c| c.0 == draft).is_some_and(|c| c.2 >= best - 1e-4 * (1.0 + best.abs()))
}

#[test]
fn walk_scores_rescore_the_walk_that_drafted() {
    // Drafter::walk_scores re-scores the last propose's selector walk on the CPU (item 1b's probe):
    // each slot's best score must be the draft the GPU walk picked
    let r = reference();
    let (m, d) = load(512);
    for (anchor, n, _, _) in &r.anchors {
        let dc = prefill(&m, &d, &r.context[..*n], 0);
        for k in [1, 3, 7] {
            let drafts = d.propose(&m, &dc, *anchor, *n, k).unwrap();
            let walk = d.walk_scores(*anchor, &drafts).unwrap();
            assert_eq!(walk.len(), k);
            for (e, (slot, &dr)) in walk.iter().zip(&drafts).enumerate() {
                assert!(!slot.is_empty() && slot.len() <= d.cfg.selector_top_k, "anchor at {n}, k {k}, slot {e}: {slot:?}");
                assert!(slot.windows(2).all(|w| w[0].1 >= w[1].1), "the top-K's logits come largest first: {slot:?}");
                assert!(walk_picks(slot, dr), "anchor at {n}, k {k}, slot {e}: draft {dr}, scores {slot:?}");
            }
        }
    }
}

#[test]
fn an_observer_sees_every_sampled_step_and_changes_no_token() {
    // decode_each_sampled_observed is decode_each_sampled with a look at each step: same seed,
    // same tokens and steps; the views line up with the steps, and the drafter's scratch still
    // holds each step's walk when the observer runs
    let r = reference();
    let s = Sampling { temperature: 1.0, top_k: 64, top_p: 0.95 };
    let dist = |row: &[f32]| s.dist(row);
    for chunk in [512, 4] {
        let (m, d) = load(chunk);
        let v = m.cfg.vocab_size;
        for seed in [1, 2, 3] {
            let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
            let mut always = SpecPolicy { adaptive: false, ..SpecPolicy::default() };
            let (unobserved, unobserved_stats) =
                decode_each_sampled(&m, &d, &mut cache, &mut dc, first, 20, 7, &dist, &mut uniforms(seed), &mut always, &mut |_| true).unwrap();
            let (mut cache, mut dc, first) = start(&m, &d, &r.prompt);
            let mut always = SpecPolicy { adaptive: false, ..SpecPolicy::default() };
            // (pos, drafts, accepted)
            let mut views: Vec<(usize, Vec<u32>, usize)> = vec![];
            let (tokens, stats) = decode_each_sampled_observed(
                &m,
                &d,
                &mut cache,
                &mut dc,
                first,
                20,
                7,
                &dist,
                &mut uniforms(seed),
                &mut always,
                &mut |_| true,
                &mut |sv| {
                    assert_eq!(sv.logits.len(), (sv.drafts.len() + 1) * v);
                    let walk = d.walk_scores(sv.anchor, sv.drafts)?;
                    for (slot, &dr) in walk.iter().zip(sv.drafts) {
                        assert!(walk_picks(slot, dr), "draft {dr}, scores {slot:?}");
                    }
                    views.push((sv.pos, sv.drafts.to_vec(), sv.accepted));
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(tokens, unobserved, "chunk {chunk}, seed {seed}");
            assert_eq!(stats.accepted, unobserved_stats.accepted, "chunk {chunk}, seed {seed}");
            assert_eq!(views.len(), stats.steps());
            assert_eq!(views[0].0, r.prompt.len());
            for (i, w) in views.windows(2).enumerate() {
                assert_eq!(w[1].0, w[0].0 + w[0].2 + 1, "step {i}: the next anchor follows the kept drafts");
            }
            assert!(views.iter().zip(&stats.accepted).all(|(x, &n)| x.2 == n));
            assert!(views.iter().zip(&stats.proposed).all(|(x, &k)| x.1.len() == k));
        }
    }
}

#[test]
fn split_attention_drafts_the_same_tokens() {
    // Drafter::attn_split runs the block's attention as dattn_split (tests/dattn.rs), dattn up to
    // float32 rounding: on both reference anchors, with the drafter's ring wrapped (chunk 4) or
    // not, the block's hidden states agree to 1e-5 and the drafts are the same (Python's); then
    // speculative decoding drafts alike at every step, so the same drafts are accepted
    let r = reference();
    for chunk in [512, 4] {
        let (m, mut d) = load(chunk);
        for (anchor, n, _, drafts) in &r.anchors {
            let dc = prefill(&m, &d, &r.context[..*n], 0);
            let mut run = |split: bool| {
                d.attn_split = split;
                (d.hidden(&m, &dc, *anchor, *n).unwrap(), d.propose(&m, &dc, *anchor, *n, 7).unwrap())
            };
            let ((hidden, drafts_plain), (hidden_split, drafts_split)) = (run(false), run(true));
            let e = rel_err(&hidden_split, &hidden);
            assert!(e <= 1e-5, "chunk {chunk}, anchor at {n}: relative error {e}");
            assert_eq!(drafts_split, drafts_plain, "chunk {chunk}, anchor at {n}");
            assert_eq!(&drafts_split, drafts, "chunk {chunk}, anchor at {n}: Python's drafts");
        }
        let decode_with = |d: &Drafter| {
            let mut cache = m.new_cache(64, KvType::F32);
            let mut dc = d.new_cache();
            let (tokens, _, stats) = generate(&m, d, &mut cache, &mut dc, &r.prompt, r.greedy.len(), 7, &|_| false).unwrap();
            (tokens, stats.proposed, stats.accepted)
        };
        d.attn_split = false;
        let plain = decode_with(&d);
        d.attn_split = true;
        assert_eq!(decode_with(&d), plain, "chunk {chunk}: tokens, proposed and accepted drafts per step");
        assert_eq!(plain.0, r.greedy, "chunk {chunk}");
    }
}
