//! muse-server: Muse Glimmer 1.5 on the Rust engine, behind an OpenAI-style chat API.
//!
//!     muse-server --model-dir DIR [--port 8080] [--max-context 65536] [--kv bf16|f32] [--sessions 2]
//!                 [--snapshots 4] [--prefill f16|f32] [--draft DRAFTER_DIR [--draft-k 7] [--draft-block 8]]
//!
//! POST /v1/chat/completions takes OpenAI chat requests, tools included, plus two extensions:
//! "session" (default "default") and "reasoning_effort" (low | medium | high | xhigh; default
//! high). A session keeps its KV cache and its exact token transcript: when the next request sends
//! our reply back followed by tool results or user messages, with the same tools and effort, only
//! those are tokenized and prefilled. Changed tools or effort render the conversation afresh.
//! Responses carry "timings" (prefill and decode seconds and rates, and "prefix_reason": why the
//! prompt did or didn't continue the transcript) next to "usage" (with cached tokens).
//! A session's prompts all carry the date it started. A fresh prompt's system block (system
//! message, tools, effort) is snapshotted where it ends, so later conversations with the same
//! setup start there, in any session; --snapshots sets how many are kept (0: none).
//! One engine thread owns the GPU; requests queue for it. With --draft (Meta's DFlash-2 drafter,
//! Muse-Glimmer-1.5-30B-INT4-assistant), greedy requests (temperature 0) decode speculatively:
//! the same tokens, several per forward; "timings" then counts drafts made and accepted.

mod engine;

use std::path::PathBuf;
use std::sync::mpsc;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::oneshot;

type Job = (Value, oneshot::Sender<Result<Value, String>>);

struct Args {
    model_dir: PathBuf,
    port: u16,
    max_context: usize,
    kv: muse::KvType,
    sessions: usize,
    snapshots: usize,
    prefill: muse::Prefill,
    draft: Option<PathBuf>,
    draft_k: usize,
    draft_block: usize,
}

fn args() -> Result<Args> {
    let mut a = Args {
        model_dir: PathBuf::new(),
        port: 8080,
        max_context: 65536,
        kv: muse::KvType::BF16,
        sessions: 2,
        snapshots: engine::MAX_SNAPSHOTS,
        prefill: muse::Prefill::F16,
        draft: None,
        draft_k: 7,
        draft_block: 8,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model-dir" => a.model_dir = PathBuf::from(val()?),
            "--port" => a.port = val()?.parse()?,
            "--max-context" => a.max_context = val()?.parse()?,
            "--sessions" => a.sessions = val()?.parse()?,
            "--snapshots" => a.snapshots = val()?.parse()?,
            "--draft" => a.draft = Some(PathBuf::from(val()?)),
            "--prefill" => {
                a.prefill = match val()?.as_str() {
                    "f16" => muse::Prefill::F16,
                    "f32" => muse::Prefill::F32,
                    p => bail!("--prefill is f16 or f32, not {p}"),
                }
            }
            "--draft-k" => a.draft_k = val()?.parse()?,
            "--draft-block" => a.draft_block = val()?.parse()?,
            "--kv" => {
                a.kv = match val()?.as_str() {
                    "bf16" => muse::KvType::BF16,
                    "f32" => muse::KvType::F32,
                    k => bail!("--kv is bf16 or f32, not {k}"),
                }
            }
            "-h" | "--help" => {
                println!("muse-server --model-dir DIR [--port 8080] [--max-context 65536] [--kv bf16|f32] [--sessions 2]");
                println!("            [--snapshots 4] [--prefill f16|f32] [--draft DRAFTER_DIR [--draft-k 7] [--draft-block 8]]");
                std::process::exit(0);
            }
            f => bail!("unknown flag {f}"),
        }
    }
    if a.model_dir.as_os_str().is_empty() {
        bail!("--model-dir is required (the Muse-Glimmer-1.5-30B-INT4 snapshot)");
    }
    Ok(a)
}

#[tokio::main]
async fn main() -> Result<()> {
    let a = args()?;
    let gpu = Arc::new(mtl::Gpu::new()?);
    eprintln!("loading {} on {}", a.model_dir.display(), gpu.name());
    let t0 = std::time::Instant::now();
    let mut muse = muse::Muse::load(gpu, &a.model_dir)?;
    muse.prefill = a.prefill; // half-precision prefill matmuls by default: 11% faster prefill
    let chat = chat::Chat::from_dir(&a.model_dir)?;
    eprintln!(
        "loaded {:.1} GB of weights in {:.1}s ({:.1} GB read in place from the files, {:.2} GB of scale tables computed)",
        muse.weight_bytes() as f64 / 1e9,
        t0.elapsed().as_secs_f64(),
        muse.mapped_bytes() as f64 / 1e9,
        muse.derived_bytes() as f64 / 1e9
    );
    let drafter = match &a.draft {
        Some(dir) => {
            let mut d = muse::Drafter::load(&muse, dir)?;
            if !(2..=d.cfg.block_size).contains(&a.draft_block) || a.draft_k == 0 || a.draft_k >= a.draft_block {
                bail!("--draft-block is 2..={}, --draft-k 1..block", d.cfg.block_size);
            }
            d.block = a.draft_block;
            eprintln!("drafter: {:.2} GB, up to {} drafts per step (block {})", d.weight_bytes() as f64 / 1e9, a.draft_k, d.block);
            Some(d)
        }
        None => None,
    };
    let mut eng = engine::Engine::new(muse, chat, a.max_context, a.kv, a.sessions);
    eng.drafter = drafter;
    eng.draft_k = a.draft_k;
    eng.max_snapshots = a.snapshots;
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for (body, reply) in rx {
            let out = eng.complete(&body).map_err(|e| format!("{e:#}"));
            let _ = reply.send(out);
        }
    });
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(complete))
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20)) // long agent histories exceed the 2 MB default
        .with_state(Arc::new(std::sync::Mutex::new(tx)));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", a.port)).await?;
    eprintln!("listening on http://127.0.0.1:{}", a.port);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn complete(
    State(tx): State<Arc<std::sync::Mutex<mpsc::Sender<Job>>>>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        let e = json!({"error": {"message": "streaming isn't supported yet"}});
        return Err((StatusCode::BAD_REQUEST, Json(e)));
    }
    let (reply, wait) = oneshot::channel();
    tx.lock().unwrap().send((body, reply)).map_err(|_| (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "engine stopped"}}))))?;
    match wait.await {
        Ok(Ok(v)) => Ok(Json(v)),
        Ok(Err(e)) => {
            let client_error = ["context_length_exceeded", "invalid_request"].iter().any(|p| e.starts_with(p));
            let code = if client_error { StatusCode::BAD_REQUEST } else { StatusCode::INTERNAL_SERVER_ERROR };
            Err((code, Json(json!({"error": {"message": e}}))))
        }
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": {"message": "engine dropped the request"}})))),
    }
}
