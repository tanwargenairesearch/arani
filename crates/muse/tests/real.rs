//! Real Muse Glimmer 1.5 INT4 against the Python engine in float32
//! (tests/fixtures/muse_reference.safetensors, from scripts/make_muse_reference.py).
//! Needs the checkpoint: MUSE_DIR=/path/to/snapshot cargo test --release -p muse --test real -- --ignored

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use muse::checkpoint::Checkpoint;
use muse::{argmax, KvType, Muse};

fn rel_err(a: &[f32], b: &[f32]) -> f32 {
    let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    diff / b.iter().map(|x| x.abs()).fold(0.0, f32::max)
}

#[test]
#[ignore]
fn real_muse_matches_python() {
    let dir = PathBuf::from(std::env::var("MUSE_DIR").expect("set MUSE_DIR to the checkpoint snapshot"));
    let refs = Checkpoint::open_file(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse_reference.safetensors")).unwrap();
    let ints = |n: &str| -> Vec<u32> { refs.ints(n).unwrap().iter().map(|&x| x as u32).collect() };
    let (prompt, rows, greedy, want) = (ints("prompt"), ints("rows"), ints("greedy"), refs.f32s("logits").unwrap());

    let t0 = Instant::now();
    let m = Muse::load(Arc::new(mtl::Gpu::new().unwrap()), &dir).unwrap();
    eprintln!(
        "loaded {:.1} GB of weights in {:.1}s ({:.1} GB read in place from the files, {:.2} GB of scale tables computed)",
        m.weight_bytes() as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        m.mapped_bytes() as f64 / 1e9,
        m.derived_bytes() as f64 / 1e9
    );
    let v = m.cfg.vocab_size;
    let mut cache = m.new_cache(prompt.len() + greedy.len() + 8, KvType::F32);
    let t0 = Instant::now();
    let all = m.forward(&prompt, &mut cache, true).unwrap();
    eprintln!("prefill {} tokens: {:.2}s", prompt.len(), t0.elapsed().as_secs_f64());
    for (i, &r) in rows.iter().enumerate() {
        let e = rel_err(&all[r as usize * v..(r as usize + 1) * v], &want[i * v..(i + 1) * v]);
        eprintln!("row {r}: relative error {e:.2e}");
        assert!(e < 2e-3, "row {r}: relative error {e}");
    }
    let mut next = argmax(&all[(prompt.len() - 1) * v..]);
    let mut out = vec![next];
    let t0 = Instant::now();
    while out.len() < greedy.len() {
        next = argmax(&m.forward(&[next], &mut cache, false).unwrap());
        out.push(next);
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("decode: {:.1} tok/s", (greedy.len() - 1) as f64 / dt);
    assert_eq!(out, greedy);
}

/// Speculative decoding with Meta's DFlash-2 drafter reproduces greedy decoding on the real model.
/// Needs DFLASH_DIR=/path/to/Muse-Glimmer-1.5-30B-INT4-assistant snapshot too.
#[test]
#[ignore]
fn real_speculative_decoding_is_greedy() {
    let dir = PathBuf::from(std::env::var("MUSE_DIR").expect("set MUSE_DIR to the checkpoint snapshot"));
    let ddir = PathBuf::from(std::env::var("DFLASH_DIR").expect("set DFLASH_DIR to the drafter snapshot"));
    let refs = Checkpoint::open_file(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse_reference.safetensors")).unwrap();
    let ints = |n: &str| -> Vec<u32> { refs.ints(n).unwrap().iter().map(|&x| x as u32).collect() };
    let (prompt, greedy) = (ints("prompt"), ints("greedy"));
    let m = Muse::load(Arc::new(mtl::Gpu::new().unwrap()), &dir).unwrap();
    let t0 = Instant::now();
    let mut d = muse::Drafter::load(&m, &ddir).unwrap();
    eprintln!("drafter: {:.2} GB in {:.1}s", d.weight_bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
    for (k, block) in [(7, 8), (15, 16)] {
        d.block = block;
        let mut cache = m.new_cache(prompt.len() + greedy.len() + 32, KvType::F32);
        let mut dc = d.new_cache();
        let g0 = d.gpu_seconds();
        let (tokens, _, s) = muse::spec::generate(&m, &d, &mut cache, &mut dc, &prompt, greedy.len(), k, &|_| false).unwrap();
        let per = |x: f64| x * 1e3 / s.steps() as f64;
        eprintln!(
            "k {k}, block {block}: accepted {:?}, {:.2} tokens/step, draft {:.1} ms (GPU {:.1}), verify {:.1} ms per step",
            s.accepted, s.tokens_per_step(), per(s.draft_seconds), per(d.gpu_seconds() - g0), per(s.verify_seconds)
        );
        assert_eq!(tokens, greedy, "k {k}");
    }
}

/// Prefill matmuls in 16 bits: how far the logits move from Python's float32, and whether greedy
/// decoding still gives the reference tokens.
#[test]
#[ignore]
fn real_16bit_prefill_stays_close() {
    let dir = PathBuf::from(std::env::var("MUSE_DIR").expect("set MUSE_DIR to the checkpoint snapshot"));
    let refs = Checkpoint::open_file(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse_reference.safetensors")).unwrap();
    let ints = |n: &str| -> Vec<u32> { refs.ints(n).unwrap().iter().map(|&x| x as u32).collect() };
    let (prompt, rows, greedy, want) = (ints("prompt"), ints("rows"), ints("greedy"), refs.f32s("logits").unwrap());
    let mut m = Muse::load(Arc::new(mtl::Gpu::new().unwrap()), &dir).unwrap();
    let v = m.cfg.vocab_size;
    for p in [muse::Prefill::F32, muse::Prefill::F16] {
        m.prefill = p;
        let mut cache = m.new_cache(prompt.len() + greedy.len() + 8, KvType::BF16);
        let all = m.forward(&prompt, &mut cache, true).unwrap();
        let errs: Vec<f32> =
            rows.iter().enumerate().map(|(i, &r)| rel_err(&all[r as usize * v..(r as usize + 1) * v], &want[i * v..(i + 1) * v])).collect();
        let finite = all.iter().all(|x| x.is_finite());
        let mut next = argmax(&all[(prompt.len() - 1) * v..]);
        let mut out = vec![next];
        while out.len() < greedy.len() {
            next = argmax(&m.forward(&[next], &mut cache, false).unwrap());
            out.push(next);
        }
        let same = out.iter().zip(&greedy).take_while(|(a, b)| a == b).count();
        let errs: Vec<String> = errs.iter().map(|e| format!("{e:.2e}")).collect();
        eprintln!("{p:?}: logits relative error {errs:?}, all finite {finite}, greedy tokens matching {same}/{}", greedy.len());
        assert!(finite && same == greedy.len());
    }
}
