//! The DFlash-2 drafter and speculative decoding on the tiny Muse, against the tiny random drafter
//! the Python engine wrote (tests/fixtures/tiny_int4/drafter, from scripts/make_drafter_fixture.py).
//! The pieces are checked against Python's numbers; speculative decoding against the property it
//! guarantees: whatever the drafter proposes, the output is exactly greedy decoding.

use std::path::PathBuf;
use std::sync::Arc;

use mtl::{Batch, Buffer};
use muse::checkpoint::Checkpoint;
use muse::spec::{decode, decode_each, generate};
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

impl Tap for KeepAll {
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
    // muse-server streams the tokens from this hook: one missing or repeated is a wrong reply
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
