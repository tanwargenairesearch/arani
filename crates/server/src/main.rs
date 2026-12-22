//! arani-server: Muse Glimmer 1.5 on the Arani engine, behind OpenAI's chat API and Anthropic's
//! Messages API.
//!
//!     arani-server --model-dir DIR [--port 8080] [--max-context 65536] [--kv bf16|f32] [--sessions 2]
//!                  [--snapshots 4] [--snapshot-max-gib 2] [--prefill f16|f32]
//!                  [--draft DRAFTER_DIR [--draft-k 7] [--draft-block 8]]
//!                  [--spec-policy adaptive|always] [--transcript own|client] [--prefix-reuse on|off]
//!                  [--check-reuse] [--date YYYY-MM-DD] [--log FILE]
//!
//! POST /v1/chat/completions takes OpenAI chat requests, tools and `stream` included, plus
//! "session". POST /v1/messages takes Anthropic Messages requests (Claude Code's), streamed or not,
//! and /v1/messages/count_tokens counts one's prompt; GET /v1/models lists the model. Both APIs
//! become the same prompt for the same conversation (anthropic.rs says how), so the model sees the
//! same tokens either way.
//!
//! Effort: "reasoning_effort" (low | medium | high | xhigh; none and minimal are low, max is
//! xhigh; default high), or Anthropic's thinking settings (see anthropic.rs). Every response's
//! timings say the effort used and the one asked for.
//!
//! Sessions: a session keeps its KV cache and its exact token transcript. When the next request
//! sends our reply back followed by tool results, user messages or system notices, with the same
//! tools and effort, only those are tokenized and prefilled. Changed tools or effort render the
//! conversation afresh. A request names its session ("session"), or the server picks one: the
//! session it continues, else one that holds its start past the system block, else a new one in
//! place of the least recently used (--sessions sets how many). A session's prompts all carry the
//! date it started; --date pins one date for every session, so runs on either side of midnight send
//! the same prompts. A fresh prompt's system block (system message, tools, effort) is snapshotted
//! where it ends, so later conversations with the same setup start there, in any session;
//! --snapshots sets how many are kept (0: none), --snapshot-max-gib their size in all. Every
//! prompt's end is checkpointed, so a next prompt that leaves the reply out rewinds there.
//!
//! For experiments: --transcript client renders every prompt from the client's messages, as
//! llama.cpp does, instead of continuing the session's own tokens; --prefix-reuse off prefills
//! every prompt from token 0; --check-reuse compares each request's logits with a full prefill's
//! (timings.reuse_check, decode_check; untimed: it doubles the prefill); --log appends every
//! request's timings to FILE as JSON Lines.
//!
//! Responses carry "timings" (prefill and decode seconds and rates, the session and how it was
//! picked, "prefix_reason": why the prompt did or didn't continue the transcript, the prompt's date
//! and "prompt_sha256", the SHA-256 of its token ids, and more) next to "usage" (with cached tokens);
//! streams carry them on the last chunk or message_delta. One engine thread owns the GPU; requests
//! queue for it (timings.queue_ms). With --draft (Meta's DFlash-2 drafter,
//! Muse-Glimmer-1.5-30B-INT4-assistant), requests decode speculatively, several tokens per forward:
//! greedy ones give the same tokens, sampled ones the same distribution as plain sampling
//! (muse::spec::decode_each_sampled, which takes plain steps while drafting loses: --spec-policy
//! adaptive; `always` drafts at every step, so a seeded sampled reply repeats exactly, its choices
//! no longer depending on step times); "timings" then counts drafts made and accepted, and the
//! steps that drafted or didn't.

mod anthropic;
mod engine;
mod openai;
mod reply;

use std::convert::Infallible;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

use engine::{Event, Reply, Request, Transcript};

/// What the engine thread sends back for a request: events while it works (streams only), then
/// the reply or the error.
enum Msg {
    Event(Event),
    Done(Result<Reply, String>),
}

struct Job {
    req: Request,
    stream: bool,
    api: &'static str,
    tx: UnboundedSender<Msg>,
}

struct Args {
    model_dir: PathBuf,
    port: u16,
    max_context: usize,
    kv: muse::KvType,
    sessions: usize,
    snapshots: usize,
    snapshot_bytes: usize,
    prefill: muse::Prefill,
    draft: Option<PathBuf>,
    draft_k: usize,
    draft_block: usize,
    spec_adaptive: bool,
    transcript: Transcript,
    prefix_reuse: bool,
    check_reuse: bool,
    date: Option<String>,
    log: Option<PathBuf>,
}

const USAGE: &str = "arani-server --model-dir DIR [--port 8080] [--max-context 65536] [--kv bf16|f32] [--sessions 2]
             [--snapshots 4] [--snapshot-max-gib 2] [--prefill f16|f32]
             [--draft DRAFTER_DIR [--draft-k 7] [--draft-block 8]]
             [--spec-policy adaptive|always] [--transcript own|client] [--prefix-reuse on|off]
             [--check-reuse] [--date YYYY-MM-DD] [--log FILE]";

fn args() -> Result<Args> {
    let mut a = Args {
        model_dir: PathBuf::new(),
        port: 8080,
        max_context: 65536,
        kv: muse::KvType::BF16,
        sessions: 2,
        snapshots: engine::MAX_SNAPSHOTS,
        snapshot_bytes: engine::MAX_SNAPSHOT_BYTES,
        prefill: muse::Prefill::F16,
        draft: None,
        draft_k: 7,
        draft_block: 8,
        spec_adaptive: true,
        transcript: Transcript::Own,
        prefix_reuse: true,
        check_reuse: false,
        date: None,
        log: None,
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
            "--snapshot-max-gib" => a.snapshot_bytes = (val()?.parse::<f64>()? * (1u64 << 30) as f64) as usize,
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
            "--transcript" => {
                a.transcript = match val()?.as_str() {
                    "own" => Transcript::Own,
                    "client" => Transcript::Client,
                    t => bail!("--transcript is own or client, not {t}"),
                }
            }
            "--prefix-reuse" => {
                a.prefix_reuse = match val()?.as_str() {
                    "on" => true,
                    "off" => false,
                    r => bail!("--prefix-reuse is on or off, not {r}"),
                }
            }
            "--spec-policy" => {
                a.spec_adaptive = match val()?.as_str() {
                    "adaptive" => true,
                    "always" => false,
                    p => bail!("--spec-policy is adaptive or always, not {p}"),
                }
            }
            "--check-reuse" => a.check_reuse = true,
            "--date" => {
                let d = val()?;
                if !engine::is_date(&d) {
                    bail!("--date is YYYY-MM-DD, not {d}");
                }
                a.date = Some(d);
            }
            "--log" => a.log = Some(PathBuf::from(val()?)),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            f => bail!("unknown flag {f}"),
        }
    }
    if a.model_dir.as_os_str().is_empty() {
        bail!("--model-dir is required (the Muse-Glimmer-1.5-30B-INT4 snapshot)");
    }
    if a.check_reuse && !a.prefix_reuse {
        bail!("--check-reuse compares reused prefills with full ones: it needs --prefix-reuse on");
    }
    Ok(a)
}

#[derive(Clone)]
struct App {
    jobs: Arc<Mutex<mpsc::Sender<Job>>>,
    chat: Arc<chat::Chat>,
    today: fn() -> String,
    max_context: usize,
    streams: Arc<AtomicU64>,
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
    eng.spec_adaptive = a.spec_adaptive;
    eng.max_snapshots = a.snapshots;
    eng.max_snapshot_bytes = a.snapshot_bytes;
    eng.transcript = a.transcript;
    eng.prefix_reuse = a.prefix_reuse;
    eng.check_reuse = a.check_reuse;
    eng.date = a.date.clone();
    eprintln!(
        "transcript {}, prefix reuse {}{}{}",
        a.transcript.name(),
        if a.prefix_reuse { "on" } else { "off" },
        if a.check_reuse { ", checking every reuse against a full prefill" } else { "" },
        a.date.as_ref().map_or(String::new(), |d| format!(", every prompt dated {d}"))
    );
    let app = App {
        chat: Arc::clone(&eng.chat),
        jobs: Arc::new(Mutex::new(spawn_engine(eng, a.log.clone())?)),
        today: chat::today,
        max_context: a.max_context,
        streams: Arc::new(AtomicU64::new(0)),
    };
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", a.port)).await?;
    eprintln!("listening on http://127.0.0.1:{}", a.port);
    axum::serve(listener, router(app)).await?;
    Ok(())
}

fn router(app: App) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .layer(axum::extract::DefaultBodyLimit::max(256 << 20)) // long agent histories exceed the 2 MB default
        .with_state(app)
}

/// The engine thread: it owns the GPU and runs the jobs in the order they come. A client that
/// hangs up drops its end of the job's channel (hyper notices the connection close and drops
/// the handler or the stream), which the engine sees between prefill chunks and decoded tokens.
fn spawn_engine(mut eng: engine::Engine, log: Option<PathBuf>) -> Result<mpsc::Sender<Job>> {
    let mut log = match log {
        Some(p) => Some(std::fs::OpenOptions::new().create(true).append(true).open(&p).with_context(|| format!("--log {}", p.display()))?),
        None => None,
    };
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::spawn(move || {
        for job in rx {
            if job.tx.is_closed() {
                eprintln!("a {} request: its client left while it waited", job.api);
                continue;
            }
            let (stream, out) = (job.stream, job.tx.clone());
            let mut sink = |e: Event| if stream { out.send(Msg::Event(e)).is_ok() } else { !out.is_closed() };
            let here = || !out.is_closed();
            let done = eng.run(&job.req, &mut sink, &here).map_err(|e| format!("{e:#}"));
            match &done {
                Ok(r) if r.timings["client_left"] == true => {
                    let t = &r.timings;
                    eprintln!(
                        "request {} ({}, session {}): the client left during {}; the cache holds {} of the prompt's {} tokens ({} reused), {} generated",
                        r.n,
                        job.api,
                        t["session"].as_str().unwrap_or("?"),
                        t["client_left_in"].as_str().unwrap_or("?"),
                        r.cached + t["prompt_n"].as_u64().unwrap_or(0) as usize,
                        r.prompt_tokens,
                        r.cached,
                        r.completion_tokens
                    );
                }
                Err(e) if e.starts_with("client_gone") => eprintln!("a {} request: {e}", job.api),
                _ => {}
            }
            if let (Some(f), Ok(r)) = (log.as_mut(), &done) {
                let line = json!({"time": openai::now(), "api": job.api, "stream": stream, "prompt_tokens": r.prompt_tokens,
                                  "cached_tokens": r.cached, "completion_tokens": r.completion_tokens,
                                  "finish": openai::finish(r.finish), "timings": r.timings});
                let _ = writeln!(f, "{line}");
            }
            let _ = job.tx.send(Msg::Done(done));
        }
    });
    Ok(tx)
}

fn json_response(status: u16, v: Value) -> Response {
    (StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), Json(v)).into_response()
}

impl App {
    fn submit(&self, req: Request, stream: bool, api: &'static str) -> Result<UnboundedReceiver<Msg>, String> {
        let (tx, rx) = unbounded_channel();
        self.jobs.lock().unwrap().send(Job { req, stream, api, tx }).map_err(|_| "the engine stopped".to_string())?;
        Ok(rx)
    }
}

/// The reply, or the error, once the engine is done.
async fn done(rx: &mut UnboundedReceiver<Msg>) -> Result<Reply, String> {
    while let Some(m) = rx.recv().await {
        if let Msg::Done(r) = m {
            return r;
        }
    }
    Err("the engine dropped the request".into())
}

/// A streamed request's first event: the engine has built its prompt, and it fits. Errors found
/// before then come back as plain HTTP errors.
async fn started(rx: &mut UnboundedReceiver<Msg>) -> Result<Event, String> {
    match rx.recv().await {
        Some(Msg::Event(e)) => Ok(e),
        Some(Msg::Done(Err(e))) => Err(e),
        Some(Msg::Done(Ok(_))) | None => Err("the engine dropped the request".into()),
    }
}

/// A server-sent event stream: `head`, then what `render` makes of each message from the engine,
/// with `keepalive` after 10 s without one (a long prefill, a queue).
fn sse(head: Vec<String>, rx: UnboundedReceiver<Msg>, keepalive: &'static str, render: impl FnMut(Msg) -> Vec<String> + Send + 'static) -> Response {
    let state = (rx, render, Some(head.concat()), false);
    let stream = futures_util::stream::unfold(state, move |(mut rx, mut render, head, finished)| async move {
        if let Some(h) = head {
            return Some((Ok::<_, Infallible>(Bytes::from(h)), (rx, render, None, false)));
        }
        if finished {
            return None;
        }
        tokio::select! {
            m = rx.recv() => {
                let m = m?;
                let last = matches!(m, Msg::Done(_));
                Some((Ok(Bytes::from(render(m).concat())), (rx, render, None, last)))
            }
            _ = tokio::time::sleep(Duration::from_secs(10)) => Some((Ok(Bytes::from_static(keepalive.as_bytes())), (rx, render, None, false))),
        }
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn chat_completions(State(app): State<App>, Json(body): Json<Value>) -> Response {
    let fail = |e: &str| {
        let (status, v) = openai::error(e);
        json_response(status, v)
    };
    let req = match openai::request(&body) {
        Ok(r) => r,
        Err(e) => return fail(&format!("{e:#}")),
    };
    let stream = body["stream"].as_bool() == Some(true);
    let mut rx = match app.submit(req, stream, "chat.completions") {
        Ok(rx) => rx,
        Err(e) => return fail(&e),
    };
    if !stream {
        return match done(&mut rx).await {
            Ok(r) => Json(openai::response(&r)).into_response(),
            Err(e) => fail(&e),
        };
    }
    let first = match started(&mut rx).await {
        Ok(e) => e,
        Err(e) => return fail(&e),
    };
    let id = format!("chatcmpl-s{}", app.streams.fetch_add(1, Ordering::Relaxed));
    let mut s = openai::Stream::new(id, body["stream_options"]["include_usage"].as_bool() == Some(true));
    let head = s.event(&first);
    sse(head, rx, openai::KEEPALIVE, move |m| match m {
        Msg::Event(e) => s.event(&e),
        Msg::Done(Ok(r)) => s.done(&r),
        Msg::Done(Err(e)) => s.error(&e),
    })
}

async fn messages(State(app): State<App>, Json(body): Json<Value>) -> Response {
    let fail = |e: &str| {
        let (status, v) = anthropic::error(e);
        json_response(status, v)
    };
    let (req, shape) = match anthropic::request(&body) {
        Ok(r) => r,
        Err(e) => return fail(&format!("{e:#}")),
    };
    let stream = body["stream"].as_bool() == Some(true);
    let mut rx = match app.submit(req, stream, "messages") {
        Ok(rx) => rx,
        Err(e) => return fail(&e),
    };
    if !stream {
        return match done(&mut rx).await {
            Ok(r) => Json(anthropic::response(&r, &shape)).into_response(),
            Err(e) => fail(&e),
        };
    }
    let first = match started(&mut rx).await {
        Ok(e) => e,
        Err(e) => return fail(&e),
    };
    let id = format!("msg_s{}", app.streams.fetch_add(1, Ordering::Relaxed));
    let mut s = anthropic::Stream::new(id, shape);
    let head = s.event(&first);
    sse(head, rx, anthropic::PING, move |m| match m {
        Msg::Event(e) => s.event(&e),
        Msg::Done(Ok(r)) => s.done(&r),
        Msg::Done(Err(e)) => s.error(&e),
    })
}

async fn count_tokens(State(app): State<App>, Json(body): Json<Value>) -> Response {
    match anthropic::count_tokens(&body, &app.chat, &(app.today)()) {
        Ok(v) => Json(v).into_response(),
        Err(e) => {
            let (status, v) = anthropic::error(&format!("{e:#}"));
            json_response(status, v)
        }
    }
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(openai::models(app.max_context))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpStream;
    use std::time::Instant;

    /// The server on a port of its own, with no engine: the test takes the jobs.
    fn serve() -> (std::net::SocketAddr, mpsc::Receiver<Job>) {
        let (tx, rx) = mpsc::channel();
        let app = App {
            jobs: Arc::new(Mutex::new(tx)),
            chat: Arc::new(engine::tests::tiny_chat()),
            today: || "2031-01-01".into(),
            max_context: 512,
            streams: Arc::new(AtomicU64::new(0)),
        };
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || rt.block_on(async move { axum::serve(listener, router(app)).await }));
        (addr, rx)
    }

    #[test]
    fn a_client_that_hangs_up_closes_its_request() {
        // while its request is in the engine: the job's channel closes, which is what the
        // engine's `here` reads. Both APIs, streamed (once its stream has started) or not
        let (addr, jobs) = serve();
        for path in ["/v1/chat/completions", "/v1/messages"] {
            for stream in [false, true] {
                let body = json!({"model": "muse", "max_tokens": 8, "stream": stream,
                                  "messages": [{"role": "user", "content": "hi"}]})
                .to_string();
                let mut sock = TcpStream::connect(addr).unwrap();
                write!(sock, "POST {path} HTTP/1.1\r\nhost: muse\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len()).unwrap();
                let job = jobs.recv_timeout(Duration::from_secs(10)).unwrap();
                if stream {
                    assert!(job.tx.send(Msg::Event(Event::Started { prompt_tokens: 9, cached: 0 })).is_ok());
                    let mut head = [0u8; 12];
                    sock.read_exact(&mut head).unwrap();
                    assert_eq!(&head, b"HTTP/1.1 200");
                }
                std::thread::sleep(Duration::from_millis(200));
                assert!(!job.tx.is_closed(), "{path}, stream {stream}: closed with the client still there");
                drop(sock);
                let t = Instant::now();
                while !job.tx.is_closed() {
                    assert!(t.elapsed() < Duration::from_secs(15), "{path}, stream {stream}: the hang-up went unnoticed");
                    std::thread::sleep(Duration::from_millis(5));
                }
                eprintln!("{path}, stream {stream}: the hang-up was noticed in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
}
