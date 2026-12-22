//! The tiny random Muse in Meta's INT4 layout (tests/fixtures/tiny_int4, written by
//! scripts/make_tiny_fixture.py) against what the Python engine computed on it in float32.

use std::path::PathBuf;
use std::sync::Arc;

use muse::checkpoint::Checkpoint;
use muse::{argmax, Cache, KvType, Matmul, Muse};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4")
}

fn reference() -> (Vec<u32>, Vec<f32>, Vec<u32>) {
    let ck = Checkpoint::open_file(&fixture().join("reference.safetensors")).unwrap();
    let ints = |n: &str| ck.ints(n).unwrap().iter().map(|&x| x as u32).collect();
    (ints("prompt"), ck.f32s("logits").unwrap(), ints("greedy"))
}

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    diff / b.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

fn model() -> Muse {
    Muse::load(Arc::new(mtl::Gpu::new().unwrap()), &fixture()).unwrap()
}

#[test]
fn config_matches_the_python_engine() {
    let m = model();
    let c = &m.cfg;
    assert_eq!((c.num_layers, c.hidden_size, c.head_dim, c.num_heads, c.num_kv_heads), (8, 256, 64, 4, 2));
    assert_eq!(c.global.iter().enumerate().filter(|(_, &g)| g).map(|(i, _)| i).collect::<Vec<_>>(), vec![3, 7]);
    assert_eq!((c.sliding_window, c.quant_group), (8, 256));
}

#[test]
fn prompt_logits_match_python_in_one_forward() {
    let m = model();
    let (prompt, want, _) = reference();
    let mut cache = m.new_cache(64, KvType::F32);
    let got = m.forward(&prompt, &mut cache, true).unwrap();
    let e = rel_err(&got, &want);
    assert!(e < 1e-4, "relative error {e}");
}

#[test]
fn token_by_token_equals_one_forward() {
    let m = model();
    let (prompt, want, _) = reference();
    let mut cache = m.new_cache(64, KvType::F32);
    let v = m.cfg.vocab_size;
    for (i, &id) in prompt.iter().enumerate() {
        let got = m.forward(&[id], &mut cache, false).unwrap();
        let e = rel_err(&got, &want[i * v..(i + 1) * v]);
        assert!(e < 1e-4, "position {i}: relative error {e}");
    }
}

#[test]
fn greedy_tokens_match_python() {
    let m = model();
    let (prompt, _, greedy) = reference();
    let mut cache = m.new_cache(64, KvType::F32);
    m.forward(&prompt[..10], &mut cache, false).unwrap(); // prefill in two chunks
    let mut next = argmax(&m.forward(&prompt[10..], &mut cache, false).unwrap());
    let mut out = vec![next];
    while out.len() < greedy.len() {
        next = argmax(&m.forward(&[next], &mut cache, false).unwrap());
        out.push(next);
    }
    assert_eq!(out, greedy);
}

/// Chunks of 4 make the sliding-window layers' rings 8 + 4 = 12 slots, so a 24-token prompt wraps
/// them twice.
fn small_rings() -> Muse {
    let mut m = model();
    m.chunk = 4;
    m
}

#[test]
fn rings_wrap_around() {
    let m = small_rings();
    let (prompt, want, _) = reference();
    let mut cache = m.new_cache(64, KvType::F32);
    let e = rel_err(&m.forward(&prompt, &mut cache, true).unwrap(), &want);
    assert!(e < 1e-4, "relative error {e}");
    let local = cache.bytes() - 2 * 2 * 64 * 2 * 64 * 4; // two global layers hold 64 positions
    assert_eq!(local, 6 * 2 * 12 * 2 * 64 * 4, "six local layers hold 12 positions each");
}

#[test]
fn bf16_kv_is_close() {
    let m = model();
    let (prompt, want, _) = reference();
    let mut cache = m.new_cache(64, KvType::BF16);
    let e = rel_err(&m.forward(&prompt, &mut cache, true).unwrap(), &want);
    // stored (rounding to bf16 changes the logits), and sane: the tiny model's large random weights
    // amplify rounding (Python's 4-bit KV moves its logits 25%)
    assert!(e > 1e-6 && e < 0.1, "relative error {e}");
}

fn fresh(m: &Muse, ids: &[u32]) -> Vec<f32> {
    let mut c = m.new_cache(64, KvType::F32);
    m.forward(ids, &mut c, false).unwrap()
}

fn extend(prompt: &[u32], n: usize, extra: &[u32]) -> Vec<u32> {
    prompt[..n].iter().chain(extra).copied().collect()
}

#[test]
fn prefill_reuses_the_longest_prefix_the_rings_allow() {
    let m = small_rings();
    let (prompt, want, _) = reference();
    let v = m.cfg.vocab_size;
    let check = |cache: &mut Cache, ids: &[u32], reused: usize, want: &[f32]| {
        let (logits, r) = m.prefill(cache, ids).unwrap();
        assert_eq!(r, reused, "reused tokens for {} ids", ids.len());
        let e = rel_err(&logits, want);
        assert!(e < 1e-4, "relative error {e}");
        assert_eq!(cache.tokens, ids);
    };
    let mut cache = m.new_cache(64, KvType::F32);
    check(&mut cache, &prompt[..20], 0, &want[19 * v..20 * v]);
    check(&mut cache, &prompt, 20, &want[23 * v..]); // extends: reuse all 20
    check(&mut cache, &prompt, 23, &want[23 * v..]); // the same prompt: the last token runs again
    let side = extend(&prompt, 22, &[5, 6]); // rewind 2: the rings still hold positions 12 .. 23
    check(&mut cache, &side, 22, &fresh(&m, &side));
    let deep = extend(&prompt, 9, &[7, 8, 9]); // rewind to 9 needs positions 2 .. 8: gone
    check(&mut cache, &deep, 0, &fresh(&m, &deep));
}

#[test]
fn reusable_predicts_what_prefill_keeps() {
    // arani-server plans its snapshots with Muse::reusable / reusable_from, so they must agree with
    // prefill in every branch: plain reuse, ring reach, checkpoint restore, checkpoint too late,
    // and a cache just restored from a snapshot.
    let m = small_rings(); // window 8, rings of 12 slots
    let (prompt, _, _) = reference();
    let mut cache = m.new_cache(64, KvType::F32);
    let step = |cache: &mut Cache, ids: &[u32], want: usize| {
        let planned = m.reusable(cache, ids);
        let (_, kept) = m.prefill(cache, ids).unwrap();
        assert_eq!((planned, kept), (want, want), "planned vs kept for {} ids", ids.len());
    };
    step(&mut cache, &prompt[..16], 0); // empty cache
    step(&mut cache, &prompt, 16); // extends; checkpoint at 16
    m.forward(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], &mut cache, false).unwrap(); // 36 tokens, rings hold 24 ..
    step(&mut cache, &extend(&prompt, 18, &[9, 9]), 16); // rings can't reach 18: back to the checkpoint
    step(&mut cache, &extend(&prompt, 18, &[9, 9, 4]), 20); // extends what's there now
    let snap = cache.snapshot(); // 21 tokens: rings hold 9 .. 20, no checkpoint once restored
    step(&mut cache, &extend(&prompt, 10, &[3]), 0); // before the checkpoint (now 20) and the rings
    let from_snap = [
        (extend(&prompt, 18, &[9, 9, 4, 5]), 21), // extends
        (extend(&prompt, 17, &[2]), 17),          // the rings still reach 17
        (extend(&prompt, 15, &[2]), 0),           // they don't reach 15, and there's no checkpoint
        (prompt[..4].to_vec(), 0),
    ];
    for (ids, want) in from_snap {
        let planned = m.reusable_from(&snap, &ids);
        let mut b = m.new_cache(64, KvType::F32);
        b.restore(&snap).unwrap();
        let (_, kept) = m.prefill(&mut b, &ids).unwrap();
        assert_eq!((planned, kept), (want, want), "from the snapshot, {} ids", ids.len());
    }
}

#[test]
fn a_snapshot_starts_another_cache() {
    let mut m = small_rings();
    // our kernels compute a token the same whatever the chunk, so restored = computed exactly
    m.matmul = Matmul::Ours;
    let (prompt, want, _) = reference();
    let v = m.cfg.vocab_size;
    let mut a = m.new_cache(64, KvType::BF16);
    m.prefill(&mut a, &prompt[..17]).unwrap(); // past the rings' 12 slots
    let snap = a.snapshot();
    m.prefill(&mut a, &extend(&prompt, 17, &[3, 4, 5, 6])).unwrap(); // a moves on
    let mut b = m.new_cache(64, KvType::BF16);
    b.restore(&snap).unwrap();
    let (logits, reused) = m.prefill(&mut b, &prompt).unwrap();
    assert_eq!(reused, 17);
    let mut fresh = m.new_cache(64, KvType::BF16);
    let (direct, _) = m.prefill(&mut fresh, &prompt).unwrap();
    assert_eq!(logits, direct, "restored = computed, bit for bit");
    assert!(rel_err(&logits, &want[23 * v..]) < 0.1);
    assert!(m.new_cache(32, KvType::BF16).restore(&snap).is_err());
}

#[test]
fn a_checkpoint_where_the_prompt_ends_serves_the_next_prompt_without_the_reply() {
    // arani-server checkpoints each prompt's end: when the client drops the reply (tau2 strips the
    // reasoning), the next prompt branches there, long after the reply left it out of the rings
    let m = small_rings(); // rings of 12 = window 8 + chunk 4
    let (prompt, _, _) = reference();
    for checkpointed in [false, true] {
        let mut cache = m.new_cache(64, KvType::BF16);
        let (logits, _) = m.prefill(&mut cache, &prompt[..20]).unwrap(); // from 0: no checkpoint
        if checkpointed {
            cache.checkpoint();
        }
        let mut next = argmax(&logits);
        for _ in 0..10 {
            next = argmax(&m.forward(&[next], &mut cache, false).unwrap()); // 30 tokens: rings hold 18 ..
        }
        let without_reply = extend(&prompt, 20, &[5, 6]);
        let want = if checkpointed { 20 } else { 0 };
        assert_eq!(m.reusable(&cache, &without_reply), want, "planned, checkpointed {checkpointed}");
        let (logits, reused) = m.prefill(&mut cache, &without_reply).unwrap();
        assert_eq!(reused, want, "kept, checkpointed {checkpointed}");
        let mut c = m.new_cache(64, KvType::BF16);
        let e = rel_err(&logits, &m.forward(&without_reply, &mut c, false).unwrap());
        assert!(e < 1e-5, "relative error {e}");
    }
}

#[test]
fn a_deep_rewind_goes_back_to_the_checkpoint() {
    let m = small_rings(); // rings of 12 = window 8 + chunk 4
    let (prompt, _, _) = reference();
    let mut cache = m.new_cache(64, KvType::BF16);
    m.prefill(&mut cache, &prompt[..20]).unwrap();
    let (logits, _) = m.prefill(&mut cache, &prompt).unwrap(); // checkpoint at 20
    let mut next = argmax(&logits);
    for _ in 0..10 {
        next = argmax(&m.forward(&[next], &mut cache, false).unwrap()); // 34 tokens: 22 is out of the rings
    }
    let branch = extend(&prompt, 22, &[5, 6]);
    let (logits, reused) = m.prefill(&mut cache, &branch).unwrap();
    assert_eq!(reused, 20, "back to the checkpoint, not to 0");
    let mut c = m.new_cache(64, KvType::BF16);
    let want = m.forward(&branch, &mut c, false).unwrap();
    let e = rel_err(&logits, &want);
    assert!(e < 1e-5, "relative error {e}");
    // a branch before the checkpoint starts over
    let early = extend(&prompt, 15, &[9]);
    for _ in 0..12 {
        m.forward(&[1], &mut cache, false).unwrap();
    }
    assert_eq!(m.prefill(&mut cache, &early).unwrap().1, 0);
}

#[test]
fn one_dispatch_for_q_k_v_gate_gives_the_same_bits() {
    // forwards of 5-8 rows (a speculative verify) run q|k|v|gate and gate|up as one dispatch each
    // unless fuse_qkvg is off: every logit must be bit-identical, from a prompt already cached
    let (prompt, _, _) = reference();
    let mut fused = model();
    let mut plain = model();
    fused.fuse_qkvg = true;
    plain.fuse_qkvg = false;
    for rows in 5..=8 {
        let (head, tail) = prompt.split_at(prompt.len() - rows);
        let run = |m: &Muse| {
            let mut cache = m.new_cache(64, KvType::F32);
            m.forward(head, &mut cache, false).unwrap();
            m.forward(tail, &mut cache, true).unwrap()
        };
        let (a, b) = (run(&fused), run(&plain));
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{rows} rows differ");
    }
}

#[test]
fn half_scales_and_offsets_give_the_same_bits() {
    // forwards of 5-8 rows (a speculative verify) read the checkpoint's half scales and offsets in
    // the small-batch kernel unless sbmm_f16_params is off: every logit must be bit-identical, with
    // q|k|v|gate and gate|up as one dispatch each and one per matrix, from a prompt already cached
    let (prompt, _, _) = reference();
    let mut half = model();
    let mut table = model();
    half.sbmm_f16_params = true;
    table.sbmm_f16_params = false;
    for fuse in [true, false] {
        half.fuse_qkvg = fuse;
        table.fuse_qkvg = fuse;
        for rows in 5..=8 {
            let (head, tail) = prompt.split_at(prompt.len() - rows);
            let run = |m: &Muse| {
                let mut cache = m.new_cache(64, KvType::F32);
                m.forward(head, &mut cache, false).unwrap();
                m.forward(tail, &mut cache, true).unwrap()
            };
            let (a, b) = (run(&half), run(&table));
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "fuse_qkvg {fuse}, {rows} rows differ");
        }
    }
}

#[test]
fn fused_norms_give_the_same_bits() {
    // fuse_norms runs each residual add with the norm after it, and q/k norm + RoPE with the KV
    // store, as one dispatch: every logit must be bit-identical to the separate kernels', for a
    // decode row, a speculative verify's 8 rows and a 12-row prefill from a cached prefix, and so
    // must the step after, which reads the K/V they stored; in both KV types, and with chunks of 4
    // (rings of 12 slots, which a 24-token prompt wraps)
    let (prompt, _, _) = reference();
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    for chunk in [512, 4] {
        let (mut fused, mut plain) = (model(), model());
        (fused.chunk, plain.chunk) = (chunk, chunk);
        (fused.fuse_norms, plain.fuse_norms) = (true, false);
        for kv in [KvType::F32, KvType::BF16] {
            for rows in [1, 8, 12] {
                let (head, tail) = prompt.split_at(prompt.len() - rows);
                let run = |m: &Muse| {
                    let mut cache = m.new_cache(64, kv);
                    m.forward(head, &mut cache, false).unwrap();
                    let logits = m.forward(tail, &mut cache, true).unwrap();
                    let next = argmax(&logits[logits.len() - m.cfg.vocab_size..]);
                    (logits, m.forward(&[next], &mut cache, false).unwrap())
                };
                let ((a, a_next), (b, b_next)) = (run(&fused), run(&plain));
                assert!(same(&a, &b), "chunk {chunk}, {kv:?}: {rows} rows differ");
                assert!(same(&a_next, &b_next), "chunk {chunk}, {kv:?}: the step after {rows} rows differs");
            }
        }
    }
}

#[test]
fn qmv_from_half_parameters_gives_the_same_bits() {
    // with qmv16, forwards of 1-4 rows (MLX's qmv: a decode row) read the checkpoint's half scales
    // and offsets, and with fuse_qkvg run q|k|v|gate and gate|up as one dispatch each: every logit
    // must be bit-identical to MLX's qmv from the float32 tables, for 1-4 rows after a cached
    // prompt and for the step after, which reads the K/V they stored; fused and not. The tiny
    // model's K of 256 takes MLX's qmv, its down projection's 512 qmv_fast.
    let (prompt, _, _) = reference();
    let same = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let (mut half, mut table) = (model(), model());
    (half.qmv16, table.qmv16) = (true, false);
    for fuse in [true, false] {
        (half.fuse_qkvg, table.fuse_qkvg) = (fuse, fuse);
        for rows in 1..=4 {
            let (head, tail) = prompt.split_at(prompt.len() - rows);
            let run = |m: &Muse| {
                let mut cache = m.new_cache(64, KvType::F32);
                m.forward(head, &mut cache, false).unwrap();
                let logits = m.forward(tail, &mut cache, true).unwrap();
                let next = argmax(&logits[logits.len() - m.cfg.vocab_size..]);
                (logits, m.forward(&[next], &mut cache, false).unwrap())
            };
            let ((a, a_next), (b, b_next)) = (run(&half), run(&table));
            assert!(same(&a, &b), "fuse_qkvg {fuse}: {rows} rows differ");
            assert!(same(&a_next, &b_next), "fuse_qkvg {fuse}: the step after {rows} rows differs");
        }
    }
    // and the fused path is the one taken: one dispatch per layer for q|k|v|gate and for gate|up
    half.fuse_qkvg = true;
    half.profile = Some(std::sync::Mutex::new(vec![]));
    let mut cache = half.new_cache(64, KvType::F32);
    half.forward(&prompt[..1], &mut cache, false).unwrap();
    let p = half.profile.take().unwrap().into_inner().unwrap();
    let dispatches = |kind: &str| p.iter().find(|e| e.0 == kind).map_or(0, |e| e.2);
    let layers = half.cfg.num_layers;
    assert_eq!(dispatches("matmul q k v gate"), layers, "q|k|v|gate: one dispatch per layer");
    assert_eq!(dispatches("matmul mlp gate up"), layers, "gate|up: one dispatch per layer");
}
