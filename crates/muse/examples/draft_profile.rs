//! Where a drafting step's GPU time goes, by kind of kernel (Drafter::profile), on real Muse and
//! its DFlash-2 drafter: k = 7 drafts from a block of 8 rows, bf16 KV cache, at several contexts.
//!
//! Per context, `steps` greedy speculative steps as spec::decode_each takes them (draft; verify
//! the anchor and drafts in one 8-row forward with the drafter reading Muse's states; keep the
//! accepted drafts), unprofiled, then as many again profiled:
//! - unprofiled: the draft's median wall and GPU time per step (Drafter::gpu_seconds), and the
//!   verify's, for scale;
//! - profiled: the draft's GPU time per kind, per step: ms, % of the step, dispatches, and for
//!   the matmuls TFLOPS (multiply-adds x 2) and the weight bytes they read per second (at 7-8 rows
//!   they are bandwidth-bound; the M4 Pro peaks at 273 GB/s);
//! - the drafter's context update, which is not in the draft: it runs inside Muse's verify command
//!   buffer (the tap's copies of 5 layers' outputs, fc, norm, the K/V of its layers for the 8
//!   verified rows), so Muse::profile measures it, as "drafter context";
//! - the gate: the kinds over 6 ms per draft step (and the convolution wrapper's two kinds
//!   together, and the context update).
//! Profiling runs each kind in a command buffer of its own, so each small kernel carries a command
//! buffer's start-up, and the profiled sum runs somewhat over the unprofiled GPU time.
//!
//! Contexts: the drafter attends to its own context through its sliding window (2048 tokens in
//! Meta's checkpoint): row r of the block reads keys max(valid_from, P + r + 1 - window) .. P - 1,
//! then the block's own. So any context of a window or more gives the draft the same work, and
//! only Muse's verify grows past it. Only the last window is real: Muse's cache is faked up to
//! it (zeros as K/V, as in examples/profile.rs), then Muse runs the window's tokens (synthetic
//! ids) with the drafter reading them, as spec::generate's prefill reads a long prompt's last
//! window. A context under the window is prefilled whole.
//! ARANI_FUSE_QKVG=0, ARANI_FUSE_NORMS=0 and ARANI_SBMM_F16=0 as in examples/spec_sampling.rs.
//! ARANI_ATTN_SPLIT=0 runs the drafter's attention as dattn rather than dattn_split
//! (Drafter::attn_split, on by default, which Drafter::load reads from it).
//!
//!     cargo run --release -p muse --example draft_profile -- $MUSE_DIR $DFLASH_DIR [contexts, default 2048,32768] [steps, default 20]

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use muse::{argmax, Cache, DraftCache, Drafter, KvType, Muse, Prefill};

/// drafts per step (spec_sampling's and the server's default), from the drafter's block of 8
const K: usize = 7;
/// a kind of kernel worth a fix costs more than this per draft step
const GATE_MS: f64 = 6.0;

/// One greedy speculative step from `anchor` at the caches' end, as spec::steps takes it. Returns
/// the next anchor and the draft's wall and GPU seconds, then the verify's.
fn step(m: &Muse, d: &Drafter, cache: &mut Cache, dc: &mut DraftCache, anchor: u32) -> anyhow::Result<(u32, [f64; 4])> {
    let l = cache.len();
    let (t0, g0) = (Instant::now(), d.gpu_seconds());
    let drafts = d.propose(m, dc, anchor, l, K)?;
    let (draft_wall, draft_gpu) = (t0.elapsed().as_secs_f64(), d.gpu_seconds() - g0);
    let feed: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
    let (t1, g1) = (Instant::now(), m.gpu_seconds());
    let logits = m.forward_tap(&feed, cache, true, Some(&mut d.context(dc, 0)))?;
    let (verify_wall, verify_gpu) = (t1.elapsed().as_secs_f64(), m.gpu_seconds() - g1);
    let v = m.cfg.vocab_size;
    let y: Vec<u32> = (0..feed.len()).map(|i| argmax(&logits[i * v..(i + 1) * v])).collect();
    let n = drafts.iter().zip(&y).take_while(|(a, b)| a == b).count();
    // keep the anchor and the accepted drafts; Muse's token after them is the next anchor
    cache.truncate(l + n + 1);
    dc.truncate(l + n + 1);
    Ok((y[n], [draft_wall, draft_gpu, verify_wall, verify_gpu]))
}

fn median(mut x: Vec<f64>) -> f64 {
    x.sort_by(|a, b| a.total_cmp(b));
    x[x.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(args.next().expect("usage: draft_profile MUSE_DIR DFLASH_DIR [contexts] [steps]"));
    let ddir = PathBuf::from(args.next().expect("usage: draft_profile MUSE_DIR DFLASH_DIR [contexts] [steps]"));
    let contexts: Vec<usize> =
        args.next().map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![2048, 32768]);
    let steps: usize = args.next().map_or(20, |s| s.parse().unwrap());
    let positive = steps > 0 && contexts.iter().all(|&x| x > 0);
    anyhow::ensure!(positive, "contexts and steps must be positive");

    let t_load = Instant::now();
    let mut m = Muse::load(Arc::new(mtl::Gpu::new()?), &dir)?;
    m.prefill = Prefill::F16;
    m.fuse_qkvg = muse::env::var("ARANI_FUSE_QKVG").map_or(true, |v| v != "0");
    m.fuse_norms = muse::env::var("ARANI_FUSE_NORMS").map_or(true, |v| v != "0");
    m.sbmm_f16_params = muse::env::var("ARANI_SBMM_F16").map_or(true, |v| v != "0");
    let mut d = Drafter::load(&m, &ddir)?;
    anyhow::ensure!(d.block > K, "a block of {} rows drafts fewer than {K}", d.block);
    let c = d.cfg.clone();
    let window = c.sliding_window;
    println!(
        "loaded in {:.1} s; drafter: {} layers, hidden {}, block {}, k {K}, window {window}; fuse_qkvg {}, fuse_norms {}, sbmm_f16_params {}, attn_split {}",
        t_load.elapsed().as_secs_f64(),
        c.num_layers,
        c.hidden_size,
        d.block,
        m.fuse_qkvg,
        m.fuse_norms,
        m.sbmm_f16_params,
        d.attn_split
    );

    // per draft step: (multiply-adds per row = weights read, rows, bytes per weight) by matmul kind
    let (t, hid, inter, layers) = (d.block, c.hidden_size, c.intermediate_size, c.num_layers);
    let (hd, kv) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    // 4-bit codes plus a group's scale and offset: halfs with sbmm_f16_params (5-8 rows), else
    // MLX's float32 scale and bias; the dense weights (conv kernel and hidden projections) bf16
    let params = if m.sbmm_f16_params { 4.0 } else { 8.0 };
    let q4 = 0.5 + params / 256.0;
    let dense = 2.0;
    let conv_n = 4 * hid / c.conv_group_size; // [2 sides, 2 taps, groups]
    let shape = |kind: &str| -> Option<(usize, usize, f64)> {
        Some(match kind {
            "matmul q k v" => (layers * hid * (hd + 2 * kv), t, q4),
            "matmul o" => (layers * hd * hid, t, q4),
            "matmul gate up" => (layers * 2 * hid * inter, t, q4),
            "matmul down" => (layers * inter * hid, t, q4),
            "lm_head" => (hid * c.vocab_size, K, q4),
            "conv kernel projection" => (layers * 2 * conv_n * hid, t, dense),
            "hidden projection" => (c.selector_rank * hid, K, dense),
            _ => return None,
        })
    };

    let mut over: Vec<String> = vec![];
    for &ctx in &contexts {
        let w = ctx.min(window);
        let mut cache = m.new_cache(ctx + 8 * (2 * steps + 2) + 64, KvType::BF16);
        cache.tokens = vec![0; ctx - w]; // faked: zeros as K/V
        let mut dc = d.new_cache();
        let ids: Vec<u32> = (0..w as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let t0 = Instant::now();
        m.profile = None;
        d.profile = None;
        let logits = m.forward_tap(&ids, &mut cache, false, Some(&mut d.context(&mut dc, ctx - w)))?;
        anyhow::ensure!(dc.len() == ctx && cache.len() == ctx, "the caches hold {} and {} tokens, not {ctx}", dc.len(), cache.len());
        println!(
            "\ncontext {ctx}: Muse's cache faked to {}, then {w} tokens run with the drafter reading them ({:.1} s); the drafter holds K/V of {} .. {ctx}",
            ctx - w,
            t0.elapsed().as_secs_f64(),
            dc.valid_from()
        );
        let mut anchor = argmax(&logits);
        anchor = step(&m, &d, &mut cache, &mut dc, anchor)?.0; // warm up

        let mut rows = Vec::with_capacity(steps);
        for _ in 0..steps {
            let (next, r) = step(&m, &d, &mut cache, &mut dc, anchor)?;
            anchor = next;
            rows.push(r);
        }
        let col = |j: usize| median(rows.iter().map(|r| r[j] * 1e3).collect());
        let draft_gpu = col(1);
        println!(
            "  unprofiled, median of {steps} steps: draft {:.2} ms wall, {draft_gpu:.2} ms GPU; verify (8 rows, context update included) {:.2} ms wall, {:.2} ms GPU",
            col(0),
            col(2),
            col(3)
        );

        d.profile = Some(Mutex::new(vec![]));
        m.profile = Some(Mutex::new(vec![]));
        for _ in 0..steps {
            anchor = step(&m, &d, &mut cache, &mut dc, anchor)?.0;
        }
        let p = d.profile.take().unwrap().into_inner().unwrap();
        let mp = m.profile.take().unwrap().into_inner().unwrap();
        let per = |s: f64| s * 1e3 / steps as f64; // ms per step
        let total = per(p.iter().map(|x| x.1).sum::<f64>());
        let dispatches = p.iter().map(|x| x.2).sum::<usize>() as f64 / steps as f64;
        println!(
            "  profiled, {steps} steps: draft {total:.2} ms of GPU time per step in {dispatches:.0} dispatches (unprofiled {draft_gpu:.2} ms)"
        );
        println!("    {:24} {:>8} {:>6} {:>10} {:>7} {:>7}", "kind", "ms/step", "%", "disp/step", "TFLOPS", "GB/s");
        for &(kind, s, n) in &p {
            let ms = per(s);
            let rate = shape(kind).map_or(String::new(), |(madds, r, bytes)| {
                let sec = s / steps as f64;
                format!("{:7.2} {:7.0}", 2.0 * (madds * r) as f64 / sec / 1e12, madds as f64 * bytes / sec / 1e9)
            });
            println!("    {kind:24} {ms:8.2} {:5.1}% {:10.1} {rate}", 100.0 * ms / total, n as f64 / steps as f64);
            if ms > GATE_MS {
                over.push(format!("{kind} ({ms:.2} ms at {ctx})"));
            }
        }
        let conv = per(p.iter().filter(|x| x.0.starts_with("conv ")).map(|x| x.1).sum::<f64>());
        println!("    {:24} {conv:8.2} {:5.1}%  (conv kernel projection + conv apply)", "= convolution wrapper", 100.0 * conv / total);
        if conv > GATE_MS {
            over.push(format!("convolution wrapper ({conv:.2} ms at {ctx})"));
        }

        let verify = per(mp.iter().map(|x| x.1).sum::<f64>());
        match mp.iter().find(|x| x.0 == "drafter context") {
            Some(&(_, s, n)) => {
                let ms = per(s);
                println!(
                    "  drafter context update, in Muse's verify buffer: {ms:.2} ms per step in {:.1} dispatches ({:.1}% of the profiled verify's {verify:.2} ms)",
                    n as f64 / steps as f64,
                    100.0 * ms / verify
                );
                if ms > GATE_MS {
                    over.push(format!("drafter context update ({ms:.2} ms at {ctx})"));
                }
            }
            None => println!("  drafter context update: not seen in Muse's profile"),
        }
    }
    let gate = if over.is_empty() { "none".to_string() } else { over.join(", ") };
    println!("\ngate: groups over {GATE_MS} ms per draft step: {gate}");
    Ok(())
}
