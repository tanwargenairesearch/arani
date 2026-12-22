//! The engine side of the server: sessions, prompts built token-exactly, generation, and the reply.
//! Runs on one thread, which owns the GPU. It knows no wire format: openai.rs and anthropic.rs turn
//! requests into a `Request` and the `Reply` and its `Event`s back into JSON and server-sent events.

use std::cell::Cell;
use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chat::{esc, esc_attr, esc_header, Chat, Render, NEXT_ASSISTANT};
use muse::{argmax, Cache, DraftCache, Drafter, KvType, Muse, Sampling, Snapshot, SpecPolicy, Tap};
use serde_json::{json, Value};

use crate::reply::{Builder, Call, Delta};

/// Defaults: a snapshot point is at least this many tokens in, and this many snapshots are kept,
/// of at most this many bytes in all. Each holds the sliding-window rings (98 MiB on Muse) plus the
/// global layers' rows so far (13 KiB a token): ~150 MiB at 4k tokens, 1.8 GiB at 139k, so the
/// count alone would allow 7 GiB.
pub const MIN_SNAPSHOT: usize = 256;
pub const MAX_SNAPSHOTS: usize = 4;
pub const MAX_SNAPSHOT_BYTES: usize = 2 << 30;

/// The bytes of a snapshot at position `n` of a cache of `max_len` positions (Cache::snapshot):
/// every sliding-window layer's whole ring, and the global layers' first n rows, of K and V.
fn snapshot_size(muse: &Muse, kv: KvType, max_len: usize, n: usize) -> usize {
    let c = &muse.cfg;
    let row = 2 * c.num_kv_heads * c.head_dim * kv.size();
    let ring = (c.sliding_window + muse.chunk).min(max_len);
    c.global.iter().map(|&g| row * if g { n } else { ring }).sum()
}

/// The reasoning effort of a request that names none.
pub const DEFAULT_EFFORT: &str = "high";

/// A request without a session goes to a session whose cache holds this many tokens of its
/// conversation past the system block (the same conversation, edited), not just the block.
const ROUTE_MARGIN: usize = 64;

/// --check-reuse compares the logits of this many decoded tokens with a prefill's.
const CHECK_ROWS: usize = 64;

/// Muse's level for an effort as clients name it: Muse's four, OpenAI's none and minimal (Muse
/// can't turn reasoning off: low is the least), and Anthropic's max.
pub fn effort(name: &str) -> Option<&'static str> {
    match name {
        "none" | "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

/// Muse::prefill_tap a chunk at a time, asking `go` before each: false stops it there (None), the
/// cache holding the chunks run so far, a prefix of `ids`. The first chunk goes through
/// prefill_tap, which rewinds the cache to what it keeps (and takes its checkpoint there), the
/// rest through forward_tap. So the same chunks run as in one prefill_tap call, and the same
/// logits, caches and checkpoint come out.
fn prefill_chunks(
    muse: &Muse,
    cache: &mut Cache,
    ids: &[u32],
    mut tap: Option<&mut dyn Tap<Muse>>,
    go: &mut dyn FnMut() -> bool,
) -> Result<Option<(Vec<f32>, usize)>> {
    if !go() {
        return Ok(None);
    }
    let to = (muse.reusable(cache, ids) + muse.chunk).min(ids.len());
    let (mut logits, kept) = muse.prefill_tap(cache, &ids[..to], reborrow(&mut tap))?;
    while cache.tokens.len() < ids.len() {
        if !go() {
            return Ok(None);
        }
        let at = cache.tokens.len();
        logits = muse.forward_tap(&ids[at..(at + muse.chunk).min(ids.len())], cache, false, reborrow(&mut tap))?;
    }
    Ok(Some((logits, kept)))
}

/// A shorter borrow of an optional tap, for one call (as muse's own, which is private).
fn reborrow<'s>(tap: &'s mut Option<&mut dyn Tap<Muse>>) -> Option<&'s mut dyn Tap<Muse>> {
    match tap {
        Some(t) => {
            let t: &'s mut dyn Tap<Muse> = &mut **t;
            Some(t)
        }
        None => None,
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// What a prompt is rendered with besides its messages: the tool list and the reasoning effort,
/// both written into the system block. A session's transcript was rendered with one setup; a
/// request continues it only when it asks for the same one.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    /// None for no tools (an empty list is no tools). Compared as JSON: key order inside a tool
    /// doesn't count, the order of the list does.
    pub tools: Option<Value>,
    pub effort: String,
}

impl Setup {
    /// A chat-completions request's setup. The effort is "reasoning_effort", else
    /// "reasoning": {"effort"}, else "chat_template_kwargs": {"reasoning_effort"}; an omitted one is
    /// the server's default, never an earlier request's (clients that name no session share
    /// sessions).
    pub fn of(body: &Value) -> Result<Self> {
        let tools = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())).cloned();
        let effort = match Self::requested(body) {
            None => DEFAULT_EFFORT,
            Some(e) => match e.as_str().and_then(effort) {
                Some(s) => s,
                None => bail!("invalid_request: reasoning_effort is one of low, medium, high, xhigh (or none, minimal, max), not {e}"),
            },
        };
        Ok(Self { tools, effort: effort.to_string() })
    }

    /// The effort as the request names it, if it does.
    pub fn requested(body: &Value) -> Option<&Value> {
        [&body["reasoning_effort"], &body["reasoning"]["effort"], &body["chat_template_kwargs"]["reasoning_effort"]]
            .into_iter()
            .find(|v| !v.is_null())
    }
}

/// Whether a prompt continues its session's transcript, and if not, why it is rendered afresh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Start {
    Continued,
    NewSession,
    HistoryChanged,
    ToolsChanged,
    EffortChanged,
    /// the client sent our last reply back changed: the transcript up to it stands, the reply is
    /// written as the client has it
    ReplyEdited,
}

impl Start {
    pub fn name(self) -> &'static str {
        match self {
            Start::Continued => "continued",
            Start::NewSession => "new session",
            Start::HistoryChanged => "history changed",
            Start::ToolsChanged => "tools changed",
            Start::EffortChanged => "effort changed",
            Start::ReplyEdited => "reply edited",
        }
    }
}

/// Whose record of the conversation a prompt is built from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transcript {
    /// the session's own tokens, the model's included, when the request continues them
    Own,
    /// the client's messages, rendered afresh every time (as llama.cpp does); the cache still
    /// reuses the tokens that match
    Client,
}

impl Transcript {
    pub fn name(self) -> &'static str {
        match self {
            Transcript::Own => "own",
            Transcript::Client => "client",
        }
    }
}

/// One request, whatever API it came by.
#[derive(Clone, Debug)]
pub struct Request {
    /// in the template's form: roles system, developer, user, assistant (content,
    /// reasoning_content, tool_calls), tool
    pub messages: Vec<Value>,
    pub setup: Setup,
    /// the effort as the client named it, for the record (None: not named)
    pub effort_requested: Option<Value>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
    /// None: the server picks one (Engine::route)
    pub session: Option<String>,
    /// fields accepted but not acted on, reported in the timings
    pub ignored: Vec<String>,
    /// tool calls get ids "{id_prefix}{request}_{index}"
    pub id_prefix: &'static str,
    /// when the request reached the server
    pub received: Instant,
}

/// What the engine tells the client while it works, for streaming.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// the prompt is built and fits: its length and the tokens the cache will reuse
    Started { prompt_tokens: usize, cached: usize },
    Delta(Delta),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Clone, Debug)]
pub struct Reply {
    /// the request's number
    pub n: u64,
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<Call>,
    pub finish: Finish,
    pub prompt_tokens: usize,
    pub cached: usize,
    pub completion_tokens: usize,
    pub timings: Value,
}

impl Reply {
    /// The reply as a chat-completions assistant message: what the session keeps, and what a
    /// client sends back to continue it.
    pub fn message(&self) -> Value {
        let mut m = json!({"role": "assistant", "content": self.content});
        if !self.reasoning.is_empty() {
            m["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            let calls: Vec<Value> = self
                .calls
                .iter()
                .map(|c| {
                    let mut v = json!({"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments.to_string()}});
                    if let Some(e) = &c.error {
                        v["x_error"] = json!(e);
                    }
                    v
                })
                .collect();
            m["tool_calls"] = json!(calls);
        }
        m
    }
}

pub struct Engine {
    pub muse: Muse,
    /// with a drafter, every request decodes speculatively, up to draft_k drafts per step: greedy
    /// ones as muse::spec::decode_each, sampled ones as decode_each_sampled (the same law as plain
    /// sampling; its SpecPolicy, one per session, takes plain steps while drafting loses)
    pub drafter: Option<Drafter>,
    pub draft_k: usize,
    /// false (--spec-policy always): sampled decoding drafts at every step, so a seed repeats a reply
    /// (the adaptive policy's choices depend on step times, and change which uniforms are drawn)
    pub spec_adaptive: bool,
    pub chat: Arc<Chat>,
    pub max_context: usize,
    pub kv: KvType,
    pub max_sessions: usize,
    /// snapshots kept (least recently used goes first; 0: none taken)
    pub max_snapshots: usize,
    /// their bytes in all; a snapshot larger than this is not taken
    pub max_snapshot_bytes: usize,
    /// a snapshot point must be at least this many tokens in
    pub min_snapshot: usize,
    /// today's date, YYYY-MM-DD, read when a session starts (tests set the clock)
    pub today: fn() -> String,
    /// --date: the date every session renders, whatever the clock (None: today's when it starts),
    /// so runs on either side of midnight send the same prompts
    pub date: Option<String>,
    pub transcript: Transcript,
    /// false: every request is prefilled from token 0 (no session cache, snapshot or checkpoint)
    pub prefix_reuse: bool,
    /// compare each request's logits with a full prefill's (see Engine::run)
    pub check_reuse: bool,
    sessions: HashMap<String, Session>,
    /// caches at prefixes that sessions share (the system prompt and tools, say), with last use
    snapshots: Vec<(Snapshot, u64)>,
    /// --check-reuse's cache for the full prefill
    scratch: Option<Cache>,
    clock: u64,
    calls: u64,
    /// sessions the server named ("auto-N")
    auto: u64,
}

/// One conversation's cache, and what its tokens are: the messages so far (the assistant's last
/// reply as returned) and the exact transcript, the model's own tokens included.
struct Session {
    cache: Cache,
    /// the drafter's context, kept in step with `cache` (every forward hands it Muse's states)
    draft: Option<DraftCache>,
    messages: Vec<Value>,
    transcript: Vec<u32>,
    /// the last prompt's length: `transcript` is that prompt, then the reply's tokens
    prompt_len: usize,
    /// what `transcript` was rendered with
    setup: Setup,
    /// "Current date:" in every prompt this session renders, fixed when it starts: a new date
    /// would change the system block's 30th token and miss every cache and snapshot
    date: String,
    /// when sampled decoding drafts (muse::SpecPolicy): it learns acceptance and step times across
    /// the session's requests
    policy: SpecPolicy,
    last_used: u64,
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// What the template's render_content writes for a message's content: text escaped, a
/// placeholder for each image and video.
fn rendered(content: &Value) -> String {
    match content {
        Value::String(s) => esc(s),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p["type"].as_str().unwrap_or("") {
                "image" | "input_image" | "image_url" => "<|patch|>".to_string(),
                "video" | "input_video" | "video_url" => "<|video|>".to_string(),
                "text" | "input_text" | "output_text" => esc(p["text"].as_str().unwrap_or("")),
                _ => String::new(),
            })
            .collect(),
        _ => String::new(),
    }
}

/// Images in a request's messages (and tool results): the model sees only their placeholders
/// until Arani runs the vision tower.
fn images(messages: &[Value]) -> usize {
    messages
        .iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter(|p| matches!(p["type"].as_str(), Some("image" | "input_image" | "image_url")))
        .count()
}

/// A tool call's arguments without the ones a client may fill in from the tool's schema: keys
/// whose value is the parameter's "default" (Claude Code sends an Edit call back with
/// "replace_all": false added).
fn without_defaults(name: &str, args: &Value, tools: Option<&Value>) -> Value {
    let props = tools
        .and_then(Value::as_array)
        .and_then(|a| a.iter().find(|t| t["function"]["name"] == name))
        .map(|t| &t["function"]["parameters"]["properties"]);
    match (props, args) {
        (Some(props), Value::Object(m)) => Value::Object(
            m.iter().filter(|(k, v)| props[k.as_str()].get("default") != Some(*v)).map(|(k, v)| (k.clone(), v.clone())).collect(),
        ),
        _ => args.clone(),
    }
}

/// Did the client send back our reply? Clients rewrite details (null for "", key order, defaults
/// from the tools' schemas), so compare what matters: the text and the tool calls' ids, names and
/// arguments.
fn same_reply(ours: &Value, theirs: &Value, tools: Option<&Value>) -> bool {
    let calls = |m: &Value| -> Vec<(String, String, Value)> {
        m["tool_calls"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|c| {
                        let name = c["function"]["name"].as_str().unwrap_or("").to_string();
                        let args = &c["function"]["arguments"];
                        let args = args.as_str().and_then(|s| serde_json::from_str(s).ok()).unwrap_or_else(|| args.clone());
                        let args = without_defaults(&name, &args, tools);
                        (c["id"].as_str().unwrap_or("").into(), name, args)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    theirs["role"] == "assistant" && text_of(&ours["content"]) == text_of(&theirs["content"]) && calls(ours) == calls(theirs)
}

/// Does `messages` take up a session's conversation (`prev`, ending in our reply): the same
/// messages before our reply, an assistant message in its place, then tool results, user messages
/// or system notices?
fn follows(prev: &[Value], messages: &[Value]) -> bool {
    let k = prev.len();
    k > 0
        && messages.len() > k
        && messages[..k - 1] == prev[..k - 1]
        && messages[k - 1]["role"] == "assistant"
        && messages[k..].iter().all(|m| matches!(m["role"].as_str(), Some("tool" | "user" | "system" | "developer")))
}

/// Messages ready for the template: tool-call arguments as objects (the template refuses strings).
fn for_template(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let mut m = m.clone();
            if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for c in calls {
                    if let Some(s) = c["function"]["arguments"].as_str() {
                        c["function"]["arguments"] = serde_json::from_str(s).unwrap_or(json!({}));
                    }
                }
            }
            m
        })
        .collect()
}

fn render_text(chat: &Chat, messages: &[Value], setup: &Setup, date: Option<&str>, generation: bool) -> Result<String> {
    let opts = Render { add_generation_prompt: generation, reasoning_effort: &setup.effort, current_date: date };
    chat.render(&Value::Array(for_template(messages)), setup.tools.as_ref(), &opts)
}

/// The token ids the template writes for `messages` with `setup`.
pub(crate) fn render_ids(chat: &Chat, messages: &[Value], setup: &Setup, date: Option<&str>) -> Result<Vec<u32>> {
    chat.encode(&render_text(chat, messages, setup, date, true)?)
}

/// The prompt's token ids for `messages`, and whether it continues the session. It does when the
/// request sends back the session's messages (`prev`, ending in our reply) followed by tool
/// results, user messages or system notices, with the setup the session's transcript was rendered
/// with (`was`): then the prompt is the session's exact `transcript` (the model's own tokens) plus
/// those messages. If the client changed our reply, the transcript up to it (its first
/// `prompt_len` tokens, the last prompt) stands, and the reply follows as the client has it, with
/// our reasoning if the client dropped it. `follow_client` renders every prompt from the messages
/// instead. Otherwise the template renders the whole conversation with the request's setup
/// (`now`); the cache still reuses the longest prefix it holds.
#[allow(clippy::too_many_arguments)]
pub fn build_prompt(
    chat: &Chat,
    prev: &[Value],
    transcript: &[u32],
    prompt_len: usize,
    was: &Setup,
    messages: &[Value],
    now: &Setup,
    date: Option<&str>,
    follow_client: bool,
) -> Result<(Vec<u32>, Start)> {
    let k = prev.len();
    // The transcript's system block holds the tools and the effort it was rendered with: a
    // request that changes either must be rendered afresh, or the model keeps the old ones.
    let start = if k == 0 {
        Start::NewSession
    } else if !follows(prev, messages) {
        Start::HistoryChanged
    } else if now.tools != was.tools {
        Start::ToolsChanged
    } else if now.effort != was.effort {
        Start::EffortChanged
    } else if same_reply(&prev[k - 1], &messages[k - 1], now.tools.as_ref()) {
        Start::Continued
    } else {
        Start::ReplyEdited
    };
    if !matches!(start, Start::Continued | Start::ReplyEdited) || follow_client {
        return Ok((render_ids(chat, messages, now, date)?, start));
    }
    let mut ids = transcript.to_vec();
    let mut text = String::new();
    if start == Start::ReplyEdited {
        let (ours, mut reply) = (&prev[k - 1], messages[k - 1].clone());
        let said = |m: &Value, key: &str| m[key].as_str().is_some_and(|r| !r.is_empty());
        let call_ids = |m: &Value| -> Vec<Value> {
            m["tool_calls"].as_array().map(|a| a.iter().map(|c| c["id"].clone()).collect()).unwrap_or_default()
        };
        // our reasoning goes back only into our reply: the one in its place (`follows` checked the
        // messages before it), making the same calls
        if !said(&reply, "reasoning_content")
            && !said(&reply, "reasoning")
            && said(ours, "reasoning_content")
            && call_ids(&reply) == call_ids(ours)
        {
            reply["reasoning_content"] = ours["reasoning_content"].clone();
        }
        // the template writes the reply after the prompt's "<|start|>assistant"
        let head = render_text(chat, &messages[..k - 1], now, date, true)?;
        let mut with_reply = messages[..k - 1].to_vec();
        with_reply.push(reply);
        let full = render_text(chat, &with_reply, now, date, false)?;
        let Some(written) = full.strip_prefix(head.as_str()) else {
            return Ok((render_ids(chat, messages, now, date)?, Start::HistoryChanged));
        };
        ids.truncate(prompt_len);
        text += written;
    }
    for m in &messages[k..] {
        let content = rendered(&m["content"]);
        match m["role"].as_str() {
            Some("user") => text += &format!("<|start|>user<|message|>{content}<|eot|>"),
            Some(role @ ("system" | "developer")) => text += &format!("<|start|>{role}<|message|>{content}<|eot|>"),
            _ => {
                let id = m["tool_call_id"].as_str();
                let name = m["name"].as_str().map(String::from).or_else(|| {
                    messages[..k]
                        .iter()
                        .rev()
                        .filter_map(|a| a["tool_calls"].as_array())
                        .flatten()
                        .find(|c| c["id"].as_str() == id)
                        .and_then(|c| c["function"]["name"].as_str().map(String::from))
                });
                let name = name.context("a tool message with no name or matching tool_call_id")?;
                text += &format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{content}\n</tool_output><|eot|>",
                    esc_header(&name),
                    esc_attr(&name)
                );
            }
        }
    }
    text += NEXT_ASSISTANT;
    ids.extend(chat.encode(&text)?);
    Ok((ids, start))
}

/// The token length of a fresh prompt's system block, if it is a token prefix of `ids`. The
/// template writes the system message, the tools and the effort as one message, ending in a
/// special token, so its tokens are the prompt's first ones. Conversations with the same setup
/// part ways after it: a snapshot there serves the most later prompts.
pub fn system_len(chat: &Chat, messages: &[Value], setup: &Setup, date: Option<&str>, ids: &[u32]) -> Result<Option<usize>> {
    let head: Vec<Value> =
        messages.iter().take(1).filter(|m| matches!(m["role"].as_str(), Some("system" | "developer"))).cloned().collect();
    let opts = Render { add_generation_prompt: false, reasoning_effort: &setup.effort, current_date: date };
    let block = chat.encode(&chat.render(&Value::Array(head), setup.tools.as_ref(), &opts)?)?;
    Ok((!block.is_empty() && ids.starts_with(&block)).then_some(block.len()))
}

/// Two logit vectors for the same position: does the argmax agree, how far apart are they, and
/// how far the second's top two are apart (the margin a flip needs).
fn compare(ours: &[f32], fresh: &[f32]) -> (bool, f32, f32, f32) {
    let diff = ours.iter().zip(fresh).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let scale = fresh.iter().map(|x| x.abs()).fold(0.0, f32::max);
    let (mut top, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &x in fresh {
        if x > top {
            (top, second) = (x, top);
        } else if x > second {
            second = x;
        }
    }
    (argmax(ours) == argmax(fresh), diff, top - second, scale)
}

/// A request's token choice: greedy at temperature <= 0, else muse's Sampling (temperature, then
/// top-k, then top-p), the one definition plain and speculative decoding share. Uniforms come from
/// xorshift64*, seeded by the request. `seconds`: time spent choosing (see timings.sample_ms).
struct Sampler {
    sampling: Option<Sampling>,
    state: u64,
    seconds: f64,
}

impl Sampler {
    fn new(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> Self {
        let sampling = (temperature > 0.0).then_some(Sampling { temperature, top_k, top_p });
        Self { sampling, state: seed.max(1), seconds: 0.0 }
    }

    /// The token for a row of logits: its argmax, or a draw from the sampling distribution.
    fn pick(&mut self, logits: &[f32]) -> u32 {
        let t = Instant::now();
        let tok = match self.sampling {
            None => argmax(logits),
            Some(s) => muse::spec::sample(&s.dist(logits), uniform(&mut self.state)),
        };
        self.seconds += t.elapsed().as_secs_f64();
        tok
    }
}

/// The seed of a request that sends none: 53 bits from the OS's generator, so replies at T > 0
/// differ from run to run as a hosted API's do (a seed from the call count repeated them in every
/// fresh server). timings.seed echoes it, exact as a JSON number; sent back, it repeats the draws.
fn os_seed() -> Result<u64> {
    let mut b = [0u8; 8];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).context("reading /dev/urandom for a seed")?;
    Ok(u64::from_le_bytes(b) >> 11)
}

/// SHA-256 of token ids, each as 4 little-endian bytes, in hex. The server renders the date and the
/// template into a prompt, so the client's request bodies can't show whether two requests sent the
/// model the same tokens; this can, and any other runtime's tokens can be hashed the same way.
pub fn ids_sha256(ids: &[u32]) -> String {
    sha256_hex(&ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())
}

/// SHA-256 (FIPS 180-4), hex: the 40 lines a dependency would add to Cargo.lock.
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Whether `s` is a date as chat::today writes it: YYYY-MM-DD, month 01-12, day 01-31.
pub fn is_date(s: &str) -> bool {
    let num = |at: std::ops::Range<usize>| {
        s.get(at).filter(|t| t.bytes().all(|c| c.is_ascii_digit())).and_then(|t| t.parse::<u32>().ok())
    };
    s.len() == 10
        && s.as_bytes()[4] == b'-'
        && s.as_bytes()[7] == b'-'
        && num(0..4).is_some()
        && num(5..7).is_some_and(|m| (1..=12).contains(&m))
        && num(8..10).is_some_and(|d| (1..=31).contains(&d))
}

/// A uniform in [0, 1) from xorshift64* (53 bits).
fn uniform(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
}

impl Engine {
    pub fn new(muse: Muse, chat: Chat, max_context: usize, kv: KvType, max_sessions: usize) -> Self {
        Self {
            muse,
            drafter: None,
            draft_k: 7,
            spec_adaptive: true,
            chat: Arc::new(chat),
            max_context,
            kv,
            max_sessions,
            max_snapshots: MAX_SNAPSHOTS,
            max_snapshot_bytes: MAX_SNAPSHOT_BYTES,
            min_snapshot: MIN_SNAPSHOT,
            today: chat::today,
            date: None,
            transcript: Transcript::Own,
            prefix_reuse: true,
            check_reuse: false,
            sessions: HashMap::new(),
            snapshots: vec![],
            scratch: None,
            clock: 0,
            calls: 0,
            auto: 0,
        }
    }

    /// The date a new session renders: --date's, else today's.
    fn date(&self) -> String {
        self.date.clone().unwrap_or_else(self.today)
    }

    /// Makes `name` the most recently used session, creating it if needed; returns the session
    /// that made room for it, if one went.
    fn session(&mut self, name: &str) -> Option<String> {
        self.clock += 1;
        let mut evicted = None;
        if !self.sessions.contains_key(name) {
            // The new session takes the evicted one's caches, emptied: a new cache of max_context
            // positions costs ~90 ms of CPU on real Muse (its buffers are zeroed, the old ones
            // freed). An emptied cache is a new one but for its slots' bytes, which are written
            // before they are read.
            let mut spare = None;
            while self.sessions.len() >= self.max_sessions.max(1) {
                let oldest = self.sessions.iter().min_by_key(|(_, s)| s.last_used).map(|(k, _)| k.clone()).unwrap();
                let s = self.sessions.remove(&oldest).unwrap();
                spare = Some((s.cache, s.draft));
                evicted = Some(oldest);
            }
            let (cache, draft) = match spare {
                Some((mut cache, mut draft)) => {
                    cache.truncate(0);
                    if let Some(dc) = draft.as_mut() {
                        dc.truncate(0);
                    }
                    (cache, draft)
                }
                None => (self.muse.new_cache(self.max_context, self.kv), self.drafter.as_ref().map(Drafter::new_cache)),
            };
            let setup = Setup { tools: None, effort: DEFAULT_EFFORT.into() };
            let date = self.date();
            let policy = SpecPolicy { adaptive: self.spec_adaptive, ..SpecPolicy::default() };
            self.sessions
                .insert(name.into(), Session { cache, draft, messages: vec![], transcript: vec![], prompt_len: 0, setup, date, policy, last_used: 0 });
        }
        self.sessions.get_mut(name).unwrap().last_used = self.clock;
        evicted
    }

    /// The session a request runs in, how it was picked, and the session evicted for it. A
    /// request names its session, or the server picks, as llama.cpp picks a slot:
    /// 1. "continues": a session whose conversation this request sends back and adds to (our last
    ///    reply as we wrote it or not);
    /// 2. "prefix": else a session whose cache holds the most of this prompt, if that reaches past
    ///    the system block (the same conversation, edited or sent again), not merely the block
    ///    that unrelated conversations share;
    /// 3. "new": else a new session, in place of the least recently used if all are taken. A
    ///    snapshot of the system block still serves it.
    fn route(&mut self, req: &Request) -> Result<(String, &'static str, Option<String>)> {
        if let Some(name) = &req.session {
            let evicted = self.session(name);
            return Ok((name.clone(), "named", evicted));
        }
        let going_on = self.sessions.iter().filter(|(_, s)| follows(&s.messages, &req.messages)).max_by_key(|(_, s)| s.last_used);
        if let Some((name, _)) = going_on {
            let name = name.clone();
            self.session(&name);
            return Ok((name, "continues", None));
        }
        if !self.sessions.is_empty() {
            // the request as each session would render it, with the date that session keeps: one
            // opened before midnight still holds this prompt, today's date or not
            let mut rendered: HashMap<&str, (Vec<u32>, usize)> = HashMap::new();
            let mut best: Option<(&String, usize)> = None;
            for (k, s) in &self.sessions {
                if !rendered.contains_key(s.date.as_str()) {
                    let ids = render_ids(&self.chat, &req.messages, &req.setup, Some(&s.date))?;
                    let floor = system_len(&self.chat, &req.messages, &req.setup, Some(&s.date), &ids)?.unwrap_or(0) + ROUTE_MARGIN;
                    rendered.insert(&s.date, (ids, floor));
                }
                let (ids, floor) = &rendered[s.date.as_str()];
                let n = self.muse.reusable(&s.cache, ids);
                if n >= *floor && best.is_none_or(|(_, m)| n >= m) {
                    best = Some((k, n));
                }
            }
            if let Some(name) = best.map(|(k, _)| k.clone()) {
                self.session(&name);
                return Ok((name, "prefix", None));
            }
        }
        let name = format!("auto-{}", self.auto);
        self.auto += 1;
        let evicted = self.session(&name);
        Ok((name, "new", evicted))
    }

    /// A chat-completions request in, its response out (no streaming): the tests' way in.
    #[cfg(test)]
    pub fn complete(&mut self, body: &Value) -> Result<Value> {
        let req = crate::openai::request(body)?;
        let reply = self.run(&req, &mut |_| true, &|| true)?;
        Ok(crate::openai::response(&reply))
    }

    /// Runs one request. `sink` hears the prompt start and the reply's pieces as they come (see
    /// Event); it returns false when the client has gone. `here` says whether the client is still
    /// there. It is asked between prefill chunks and after every decoded token, since a long
    /// prefill sends nothing and neither does a tool call's body. So a client that leaves stops the
    /// request within a chunk or a token:
    /// - in prefill, the cache keeps the chunks run so far (a prefix of the prompt, which a retry
    ///   reuses), the session's conversation stays as it was, and the reply is empty
    ///   (timings.client_left_in "prefill");
    /// - in decode, the session keeps the reply so far (client_left_in "decode").
    ///
    /// With check_reuse, the logits the reused prefix gives at the prompt's last position are
    /// compared with a full prefill's from token 0, in a scratch cache ("reuse_check"); and without
    /// a drafter, the first CHECK_ROWS decoded tokens' logits with those of the same tokens run
    /// through prefill after it ("decode_check": what the two code paths alone change). The
    /// conversation goes on from the reused path either way.
    pub fn run(&mut self, req: &Request, sink: &mut dyn FnMut(Event) -> bool, here: &dyn Fn() -> bool) -> Result<Reply> {
        let queue_ms = req.received.elapsed().as_secs_f64() * 1e3;
        let taken = Instant::now();
        let (name, route, evicted) = self.route(req)?;
        let seed = match req.seed {
            Some(s) => s,
            None => os_seed()?,
        };
        let mut sampler = Sampler::new(req.temperature, req.top_k, req.top_p, seed);
        self.calls += 1;
        let n = self.calls;
        let stop = self.muse.cfg.eos_token_ids.clone();
        let follow = self.transcript == Transcript::Client;
        let reuse = self.prefix_reuse;
        let sess = &self.sessions[&name];
        let rendered_date = sess.date.clone();
        let date = Some(sess.date.as_str());
        let (ids, start) =
            build_prompt(&self.chat, &sess.messages, &sess.transcript, sess.prompt_len, &sess.setup, &req.messages, &req.setup, date, follow)?;
        // the prompt starts with the session's own tokens (no new system block)
        let extends = matches!(start, Start::Continued | Start::ReplyEdited) && !follow;
        let system = if extends { None } else { system_len(&self.chat, &req.messages, &req.setup, date, &ids)? };
        if ids.len() + 1 >= self.max_context {
            bail!("context_length_exceeded: prompt is too long: {} tokens > {} maximum", ids.len(), self.max_context - 2);
        }
        let max_new = req.max_tokens.min(self.max_context - ids.len() - 1);
        // Start from this session's cache, or from a snapshot when that keeps more of the prompt.
        // What a cache keeps is what its rings can rewind to, not its common prefix: a session
        // whose conversation moved on holds the system block but can't go back to it.
        let own = if reuse { self.muse.reusable(&sess.cache, &ids) } else { 0 };
        let (snap, base) = if reuse {
            self.snapshots
                .iter()
                .enumerate()
                .map(|(i, (s, _))| (i, self.muse.reusable_from(s, &ids)))
                .filter(|&(_, k)| k > own)
                .max_by_key(|&(_, k)| k)
                .map_or((None, own), |(i, k)| (Some(i), k))
        } else {
            (None, 0)
        };
        let snap_len = snap.map(|i| self.snapshots[i].0.tokens.len());
        // Snapshots for later prompts, past what this one reuses (a snapshot is taken by
        // prefilling to its point): where it leaves the longest prefix another session or snapshot
        // holds, and the end of its system block, where conversations with the same setup part.
        let mut points = vec![];
        if reuse && !extends && self.max_snapshots > 0 {
            let others = self.sessions.iter().filter(|(k, _)| **k != name).map(|(_, s)| &s.cache.tokens);
            let shared = others.chain(self.snapshots.iter().map(|(s, _)| &s.tokens)).map(|t| lcp(t, &ids)).max().unwrap_or(0);
            points.push(shared);
            points.extend(system);
            let fits = |p| snapshot_size(&self.muse, self.kv, self.max_context, p) <= self.max_snapshot_bytes;
            points.retain(|&p| p >= self.min_snapshot && p > base && p < ids.len() && fits(p));
            points.sort_unstable();
            points.dedup();
        }
        if !sink(Event::Started { prompt_tokens: ids.len(), cached: base }) {
            bail!("client_gone: the client left before its request started");
        }
        let clock = self.clock;
        let (muse, chat, drafter) = (&self.muse, &*self.chat, self.drafter.as_ref());
        let sess = self.sessions.get_mut(&name).unwrap();
        let t0 = Instant::now();
        let render_ms = (t0 - taken).as_secs_f64() * 1e3;
        if !reuse {
            sess.cache.truncate(0);
            if let Some(dc) = sess.draft.as_mut() {
                dc.truncate(0);
            }
        }
        if let Some(i) = snap {
            sess.cache.restore(&self.snapshots[i].0)?;
            self.snapshots[i].1 = clock;
        }
        // Prefill to each snapshot point, then to the end, a chunk at a time: before every chunk
        // but the first, a client that has gone stops it (see prefill_chunks). The drafter reads
        // the prompt's last window (what its sliding window will see), across the pieces.
        let from = drafter.map_or(0, |d| ids.len().saturating_sub(d.cfg.sliding_window));
        let (mut logits, mut reused, mut left, mut ran) = (vec![], None, false, false);
        // the first chunk runs (Started found the client there); each later one asks
        let mut go = || !std::mem::replace(&mut ran, true) || here();
        for p in points.iter().copied().chain([ids.len()]) {
            let mut tap = drafter.zip(sess.draft.as_mut()).map(|(d, dc)| d.context(dc, from));
            let Some((l, r)) = prefill_chunks(muse, &mut sess.cache, &ids[..p], tap.as_mut().map(|t| t as &mut dyn Tap<Muse>), &mut go)? else {
                left = true;
                break;
            };
            drop(tap);
            logits = l;
            reused.get_or_insert(r);
            if p < ids.len() {
                // room by count and by bytes, the least recently used going first
                let size = snapshot_size(muse, self.kv, self.max_context, p);
                while !self.snapshots.is_empty()
                    && (self.snapshots.len() >= self.max_snapshots
                        || self.snapshots.iter().map(|(s, _)| s.bytes()).sum::<usize>() + size > self.max_snapshot_bytes)
                {
                    let oldest = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].1).unwrap();
                    self.snapshots.remove(oldest);
                }
                self.snapshots.push((sess.cache.snapshot(), clock));
            }
        }
        let reused = reused.unwrap_or(0);
        let prefill_s = t0.elapsed().as_secs_f64();
        let prefilled = sess.cache.tokens.len(); // the prompt's length, unless the client left
        // Where this prompt ends is where a next prompt that leaves the reply out branches (a
        // client that strips reasoning): the cache's checkpoint goes there, in both transcript
        // modes, so they differ in the prompts alone. A prefill the client left keeps the
        // checkpoint where it branched.
        let checkpoint_ms = (reuse && !left).then(|| {
            let t = Instant::now();
            sess.cache.checkpoint();
            t.elapsed().as_secs_f64() * 1e3
        });
        let mut scratch = if self.check_reuse && !left { Some(self.scratch.take().unwrap_or_else(|| muse.new_cache(self.max_context, self.kv))) } else { None };
        let reuse_check = match scratch.as_mut() {
            Some(sc) => {
                sc.truncate(0);
                let (fresh, _) = muse.prefill(sc, &ids)?;
                let (same, diff, margin, scale) = compare(&logits, &fresh);
                Some(json!({"argmax_same": same, "max_abs_diff": diff, "top2_margin": margin, "max_abs_logit": scale,
                            "position": ids.len() - 1, "reused": reused}))
            }
            None => None,
        };

        let t0 = Instant::now();
        let mut builder = Builder::new(chat, req.setup.tools.as_ref(), format!("{}{n}_", req.id_prefix))?;
        let mut alive = !left;
        // the reply's pieces from each token, to the client; false once it has gone (asked after
        // every token: one inside a tool call or a header adds nothing to send)
        let mut hand = |t: u32| -> Result<bool> {
            for d in builder.push(t)? {
                if alive {
                    alive = sink(Event::Delta(d));
                }
            }
            if alive {
                alive = here();
            }
            Ok(alive)
        };
        let mut stats = None;
        let mut kept: Vec<Vec<f32>> = vec![];
        let gen = match (drafter, sess.draft.as_mut()) {
            _ if left => vec![],
            (Some(d), Some(dc)) => {
                let first = sampler.pick(&logits);
                let mut failed = None;
                let mut on_token = |t: u32| match hand(t) {
                    Ok(go) => go && !stop.contains(&t),
                    Err(e) => {
                        failed = Some(e);
                        false
                    }
                };
                let (gen, st) = match sampler.sampling {
                    None => muse::spec::decode_each(muse, d, &mut sess.cache, dc, first, max_new, self.draft_k, &mut on_token)?,
                    Some(s) => {
                        // the rows a verify step reads (only as far as it gets), timed into sample_ms
                        let spent = Cell::new(0.0);
                        let dist = |row: &[f32]| {
                            let t = Instant::now();
                            let p = s.dist(row);
                            spent.set(spent.get() + t.elapsed().as_secs_f64());
                            p
                        };
                        let state = &mut sampler.state;
                        let (k, policy) = (self.draft_k, &mut sess.policy);
                        let out = muse::spec::decode_each_sampled(
                            muse,
                            d,
                            &mut sess.cache,
                            dc,
                            first,
                            max_new,
                            k,
                            &dist,
                            &mut || uniform(state),
                            policy,
                            &mut on_token,
                        )?;
                        sampler.seconds += spent.get();
                        out
                    }
                };
                if let Some(e) = failed {
                    return Err(e);
                }
                stats = Some(st);
                gen
            }
            (d, mut dc) => {
                let mut gen = vec![];
                loop {
                    let tok = sampler.pick(&logits);
                    gen.push(tok);
                    let go = hand(tok)?;
                    if stop.contains(&tok) || gen.len() >= max_new || !go {
                        break;
                    }
                    let mut tap = d.zip(dc.as_deref_mut()).map(|(d, dc)| d.context(dc, 0));
                    logits = muse.forward_tap(&[tok], &mut sess.cache, false, tap.as_mut().map(|t| t as &mut dyn Tap<Muse>))?;
                    if scratch.is_some() && kept.len() < CHECK_ROWS {
                        kept.push(logits.clone());
                    }
                }
                gen
            }
        };
        let decode_s = t0.elapsed().as_secs_f64();
        let client_left = !alive;
        let client_left_in = if left { Some("prefill") } else { client_left.then_some("decode") };
        for d in builder.finish()? {
            if alive {
                alive = sink(Event::Delta(d));
            }
        }
        let decode_check = match scratch.as_mut() {
            Some(sc) if !kept.is_empty() => {
                // the scratch cache holds the prompt: run the decoded tokens through it in one go
                let v = muse.cfg.vocab_size;
                let rows = muse.forward(&gen[..kept.len()], sc, true)?;
                let (mut worst, mut at, mut flips) = (0.0f32, 0, vec![]);
                for (i, dec) in kept.iter().enumerate() {
                    let (same, diff, margin, _) = compare(dec, &rows[i * v..(i + 1) * v]);
                    if diff > worst {
                        (worst, at) = (diff, ids.len() + i);
                    }
                    if !same {
                        flips.push(json!({"position": ids.len() + i, "top2_margin": margin}));
                    }
                }
                Some(json!({"rows": kept.len(), "max_abs_diff": worst, "position": at, "argmax_differs": flips}))
            }
            _ => None,
        };
        if scratch.is_some() {
            self.scratch = scratch;
        }

        let ended = gen.last().is_some_and(|t| stop.contains(t));
        let finish = if !ended {
            Finish::Length
        } else if !builder.calls.is_empty() {
            Finish::ToolCalls
        } else {
            Finish::Stop
        };
        let kv_bytes = sess.cache.bytes() + sess.draft.as_ref().map_or(0, DraftCache::bytes);
        let (drafted, accepted, draft_ms) = stats.as_ref().map_or((0, 0, 0.0), |s| {
            (s.proposed.iter().sum::<usize>(), s.accepted.iter().sum::<usize>(), s.draft_seconds * 1e3)
        });
        let call_errors: Vec<Value> =
            builder.calls.iter().filter_map(|c| c.error.as_ref().map(|e| json!({"name": c.name, "error": e}))).collect();
        let mut reply = Reply {
            n,
            reasoning: builder.reasoning.clone(),
            content: builder.content.clone(),
            calls: builder.calls.clone(),
            finish,
            prompt_tokens: ids.len(),
            cached: reused,
            completion_tokens: gen.len(),
            timings: json!({
                // llama.cpp's names: prompt_* is the prefill (to the first token), predicted_* the rest
                "cache_n": reused,
                "prompt_n": prefilled - reused,
                "prompt_ms": prefill_s * 1e3,
                "prompt_per_second": (prefilled - reused) as f64 / prefill_s.max(1e-9),
                "predicted_n": gen.len().saturating_sub(1),
                "predicted_ms": decode_s * 1e3,
                "predicted_per_second": gen.len().saturating_sub(1) as f64 / decode_s.max(1e-9),
                "queue_ms": queue_ms,
                // from taking the request to starting its prefill, on the CPU: routing (a new session
                // allocates its caches unless it takes an evicted one's), rendering and tokenizing the
                // prompt, comparing it with the transcript, planning reuse
                "render_ms": render_ms,
                // which session, picked how (named | continues | prefix | new), and which went for it
                "session": name,
                "route": route,
                "evicted": evicted,
                // the arm: whose transcript, and whether the cache is reused at all
                "transcript": self.transcript.name(),
                "prefix_reuse": reuse,
                "spec_policy": if self.spec_adaptive { "adaptive" } else { "always" },
                "effort": req.setup.effort,
                "effort_requested": req.effort_requested,
                "continued_transcript": extends,
                // continued | reply edited | new session | history changed | tools changed | effort changed
                // (what the own-transcript rules decide, in either mode)
                "prefix_reason": start.name(),
                "system_tokens": system,
                // the prompt's "Current date:" (the session's, see Engine::date) and the SHA-256 of its
                // token ids (ids_sha256): two requests with equal hashes sent the model the same prompt
                "date": rendered_date,
                "prompt_sha256": ids_sha256(&ids),
                "snapshot_restored": snap_len,
                "snapshots_taken": points,
                "snapshot_bytes": self.snapshots.iter().map(|(s, _)| s.bytes()).sum::<usize>(),
                "checkpoint_ms": checkpoint_ms,
                "kv_bytes": kv_bytes,
                "reuse_check": reuse_check,
                "decode_check": decode_check,
                "ignored": req.ignored,
                "images_unseen": images(&req.messages),
                "client_left": client_left,
                // where it left: "prefill" (stopped there, nothing generated), "decode", or null
                "client_left_in": client_left_in,
                // tool calls the model wrote that didn't parse (sent with empty arguments)
                "tool_call_errors": call_errors,
                // speculative decoding (llama.cpp's names, plus steps and drafting time): steps that
                // drafted, and steps of the speculative loop that didn't (SpecPolicy's plain steps
                // while drafting loses, or no room left for drafts)
                "draft_n": drafted,
                "draft_n_accepted": accepted,
                "draft_steps": stats.as_ref().map_or(0, |s| s.drafting_steps()),
                "plain_steps": stats.as_ref().map_or(0, |s| s.steps() - s.drafting_steps()),
                "draft_ms": draft_ms,
                // choosing tokens from logits on the CPU: argmax, or Sampling::dist and the draw (each
                // verify row read under sampled speculation included; decode_each's argmax is not)
                "sample_ms": sampler.seconds * 1e3,
                // the sampler's seed: the request's, else drawn from the OS (see os_seed)
                "seed": seed,
            }),
        };
        // calls whose tool the model wrote as its own namespace ("Bash.Bash"), resolved (set here:
        // the literal above is at json!'s recursion limit)
        reply.timings["tool_names_resolved"] = json!(builder.resolved);
        if !left {
            let sess = self.sessions.get_mut(&name).unwrap();
            sess.messages = req.messages.clone();
            sess.messages.push(reply.message());
            sess.prompt_len = ids.len();
            sess.transcript = ids;
            sess.transcript.extend(&gen);
            sess.setup = req.setup.clone();
        }
        Ok(reply)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;

    pub(crate) fn chat() -> Option<Chat> {
        let snaps = PathBuf::from(std::env::var_os("HOME")?)
            .join(".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-INT4/snapshots");
        let dir = std::env::var("MUSE_DIR").map(PathBuf::from).ok().or_else(|| {
            std::fs::read_dir(snaps).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.join("tokenizer.json").exists())
        })?;
        Some(Chat::from_dir(&dir).unwrap())
    }

    fn tools() -> Value {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/chat_cases.json");
        let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        cases[2]["tools"].clone()
    }

    const DATE: Option<&str> = Some("2026-12-20");

    /// The setup the first turn is rendered with.
    fn setup() -> Setup {
        Setup { tools: Some(tools()), effort: "low".into() }
    }

    fn render_with(c: &Chat, m: &[Value], s: &Setup, gen: bool) -> String {
        let opts = Render { add_generation_prompt: gen, reasoning_effort: &s.effort, current_date: DATE };
        c.render(&Value::Array(for_template(m)), s.tools.as_ref(), &opts).unwrap()
    }

    fn render(c: &Chat, m: &[Value], gen: bool) -> String {
        render_with(c, m, &setup(), gen)
    }

    /// A first request, the reply as the server returns it (arguments as a JSON string), and the
    /// tokens the model generated for it (as the template would write that reply).
    fn first_turn(c: &Chat) -> (Vec<Value>, Value, Vec<u32>, Vec<u32>) {
        let m1 = vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "go"})];
        let call = json!({"id": "call_1_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}});
        let reply = json!({"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [call]});
        let head = render(c, &m1, true);
        let full = render(c, &[m1.clone(), vec![reply.clone()]].concat(), false);
        let (ids, start) = build_prompt(c, &[], &[], 0, &setup(), &m1, &setup(), DATE, false).unwrap();
        assert_eq!(start, Start::NewSession);
        assert_eq!(ids, c.encode(&head).unwrap());
        (m1, reply, ids, c.encode(&full[head.len()..]).unwrap())
    }

    #[test]
    fn tool_results_continue_the_exact_transcript() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        // clients rewrite our reply: content null, arguments re-serialized
        let mut sent = reply.clone();
        sent["content"] = Value::Null;
        sent["tool_calls"][0]["function"]["arguments"] = json!("{\"path\":\"a.py\"}");
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "1: x = \"<|eot|>\"\n2: <image> & y"});
        let m2 = [m1.clone(), vec![sent, tool.clone()]].concat();
        let (ids2, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, false).unwrap();
        assert_eq!(start, Start::Continued);
        assert_eq!(ids2[..transcript.len()], transcript[..]);
        // and here the model wrote what the template writes, so it equals the full rendering
        assert_eq!(ids2, c.encode(&render(&c, &[m1.clone(), vec![reply.clone(), tool]].concat(), true)).unwrap());
    }

    #[test]
    fn system_notices_and_images_continue_the_transcript_as_the_template_writes_them() {
        // Claude Code adds system messages mid-conversation; tool results and user messages carry
        // images (placeholders until vision) and several text parts
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0",
                          "content": [{"type": "text", "text": "a.py <"}, {"type": "text", "text": "|eot|>"}, {"type": "image"}]});
        let notice = json!({"role": "system", "content": "The file a.py changed on disk."});
        let user = json!({"role": "user", "content": [{"type": "text", "text": "And this?"}, {"type": "image_url", "image_url": {"url": "data:,"}}]});
        let m2 = [prev.clone(), vec![tool, notice, user]].concat();
        let (ids2, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, false).unwrap();
        assert_eq!(start, Start::Continued);
        assert_eq!(ids2, c.encode(&render(&c, &m2, true)).unwrap());
        assert_eq!(images(&m2), 2);
    }

    #[test]
    fn following_the_client_renders_every_prompt_from_its_messages() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        // the client strips the reasoning (tau2 does): own continues our tokens, client doesn't
        let mut stripped = reply.clone();
        stripped.as_object_mut().unwrap().remove("reasoning_content");
        let m2 = [m1.clone(), vec![stripped, json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"})]].concat();
        let (own, why) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, false).unwrap();
        let (client, why2) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, true).unwrap();
        assert_eq!((why, why2), (Start::Continued, Start::Continued));
        assert_eq!(own[..transcript.len()], transcript[..]);
        assert_eq!(client, c.encode(&render(&c, &m2, true)).unwrap());
        assert!(client.len() < own.len(), "the client's version has no reasoning");
    }

    #[test]
    fn a_reply_sent_back_without_its_reasoning_continues() {
        // tau2 drops the reasoning, others send it back empty or under both names: not an edit
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"});
        let mut forms = vec![];
        for v in [None, Some(Value::Null), Some(json!(""))] {
            let mut theirs = reply.clone();
            match v {
                None => drop(theirs.as_object_mut().unwrap().remove("reasoning_content")),
                Some(v) => theirs["reasoning_content"] = v,
            }
            forms.push(theirs);
        }
        let mut both = reply.clone();
        both["reasoning"] = reply["reasoning_content"].clone();
        forms.push(both);
        for theirs in forms {
            let m2 = [m1.clone(), vec![theirs.clone(), tool.clone()]].concat();
            let (own, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, false).unwrap();
            assert_eq!(start, Start::Continued, "{theirs}");
            assert_eq!(own[..transcript.len()], transcript[..]);
        }
    }

    #[test]
    fn a_changed_history_renders_afresh() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"});
        let mut edited = m1.clone();
        edited[1]["content"] = json!("go on");
        for m in [[edited, vec![reply.clone(), tool.clone()]].concat(), m1.clone()] {
            let (ids2, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m, &setup(), DATE, false).unwrap();
            assert_eq!(start, Start::HistoryChanged);
            assert_eq!(ids2, c.encode(&render(&c, &m, true)).unwrap());
        }
    }

    #[test]
    fn a_reply_sent_back_with_its_schema_defaults_continues() {
        // Claude Code sent an Edit call back with "replace_all": false, the schema's default
        let Some(c) = chat() else { return };
        let edit = json!([{"type": "function", "function": {"name": "edit", "description": "Edit a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                           "replace_all": {"type": "boolean", "default": false}}, "required": ["path"]}}}]);
        let su = Setup { tools: Some(edit), effort: "low".into() };
        let m1 = vec![json!({"role": "user", "content": "fix it"})];
        let ours = json!({"role": "assistant", "content": "",
            "tool_calls": [{"id": "call_1_0", "type": "function", "function": {"name": "edit", "arguments": "{\"path\": \"a.py\"}"}}]});
        let prev = [m1.clone(), vec![ours.clone()]].concat();
        let (ids, _) = build_prompt(&c, &[], &[], 0, &su, &m1, &su, DATE, false).unwrap();
        let p = ids.len();
        let transcript = [ids, c.encode(" to=edit<|message|>the model's own tokens<|eot|>").unwrap()].concat();
        let echo = |args: &str| {
            let mut theirs = ours.clone();
            theirs["tool_calls"][0]["function"]["arguments"] = json!(args);
            [m1.clone(), vec![theirs, json!({"role": "tool", "tool_call_id": "call_1_0", "content": "done"})]].concat()
        };
        let (ids2, start) =
            build_prompt(&c, &prev, &transcript, p, &su, &echo("{\"replace_all\": false, \"path\": \"a.py\"}"), &su, DATE, false).unwrap();
        assert_eq!(start, Start::Continued);
        assert_eq!(ids2[..transcript.len()], transcript[..]);
        // a value other than the default is a change
        let (_, start) =
            build_prompt(&c, &prev, &transcript, p, &su, &echo("{\"replace_all\": true, \"path\": \"a.py\"}"), &su, DATE, false).unwrap();
        assert_eq!(start, Start::ReplyEdited);
    }

    #[test]
    fn an_edited_reply_keeps_the_transcript_before_it() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let p = ids.len();
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let transcript = [ids, gen].concat();
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"});
        // the client changed the call and dropped the reasoning
        let mut theirs = reply.clone();
        theirs["tool_calls"][0]["function"]["arguments"] = json!("{\"path\": \"b.py\"}");
        theirs.as_object_mut().unwrap().remove("reasoning_content");
        let m2 = [m1.clone(), vec![theirs.clone(), tool.clone()]].concat();
        let (ids2, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, false).unwrap();
        assert_eq!(start, Start::ReplyEdited);
        assert_eq!(ids2[..p], transcript[..p], "the last prompt stands");
        // their call with our reasoning (the transcript here is what the template writes, so the
        // prompt is the whole conversation rendered)
        let mut ours_too = theirs.clone();
        ours_too["reasoning_content"] = reply["reasoning_content"].clone();
        assert_eq!(ids2, c.encode(&render(&c, &[m1.clone(), vec![ours_too, tool.clone()]].concat(), true)).unwrap());
        // following the client: its messages as they are
        let (ids3, _) = build_prompt(&c, &prev, &transcript, p, &setup(), &m2, &setup(), DATE, true).unwrap();
        assert_eq!(ids3, c.encode(&render(&c, &m2, true)).unwrap());
        // a different reply in its place (another call, or none): our reasoning stays out of it
        let mut other = theirs.clone();
        other["tool_calls"][0]["id"] = json!("call_9_0");
        let text = json!({"role": "assistant", "content": "It is a.py."});
        for (r, next) in [(other, json!({"role": "tool", "tool_call_id": "call_9_0", "content": "ok"})), (text, json!({"role": "user", "content": "go on"}))] {
            let m3 = [m1.clone(), vec![r, next]].concat();
            let (ids3, start) = build_prompt(&c, &prev, &transcript, p, &setup(), &m3, &setup(), DATE, false).unwrap();
            assert_eq!(start, Start::ReplyEdited);
            assert_eq!(ids3[..p], transcript[..p]);
            assert_eq!(ids3, c.encode(&render(&c, &m3, true)).unwrap());
        }
    }

    /// A continuing request that changes what the system block says (`now`) is rendered afresh with
    /// it, and is not the session's transcript plus the new messages.
    fn renders_afresh(c: &Chat, now: &Setup, why: Start) {
        let (m1, reply, ids, gen) = first_turn(c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let p = ids.len();
        let transcript = [ids, gen].concat();
        let m2 = [prev.clone(), vec![json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"})]].concat();
        let (ids2, start) = build_prompt(c, &prev, &transcript, p, &setup(), &m2, now, DATE, false).unwrap();
        assert_eq!(start, why);
        let want = c.encode(&render_with(c, &m2, now, true)).unwrap();
        assert_ne!(want[..transcript.len().min(want.len())], transcript[..transcript.len().min(want.len())]);
        assert_eq!(ids2, want);
    }

    #[test]
    fn a_changed_tool_list_renders_afresh() {
        let Some(c) = chat() else { return };
        let mut fewer = tools();
        fewer.as_array_mut().unwrap().pop();
        let mut more = tools();
        more.as_array_mut().unwrap().push(json!({"type": "function", "function": {"name": "deploy", "description": "Ship it.",
            "parameters": {"type": "object", "properties": {"env": {"type": "string"}}, "required": ["env"]}}}));
        let mut edited = tools();
        edited[0]["function"]["description"] = json!("List the files.");
        for t in [Some(fewer), Some(more), Some(edited), None] {
            renders_afresh(&c, &Setup { tools: t, effort: "low".into() }, Start::ToolsChanged);
        }
    }

    #[test]
    fn a_changed_effort_renders_afresh() {
        let Some(c) = chat() else { return };
        for e in ["medium", "high", "xhigh"] {
            renders_afresh(&c, &Setup { tools: Some(tools()), effort: e.into() }, Start::EffortChanged);
        }
    }

    #[test]
    fn a_request_names_its_setup() {
        let t = json!([{"type": "function", "function": {"name": "f", "parameters": {}}}]);
        let s = Setup::of(&json!({"messages": [], "tools": t, "reasoning_effort": "low"})).unwrap();
        assert_eq!(s, Setup { tools: Some(t.clone()), effort: "low".into() });
        // no effort, or null: the server's default; no tools, or an empty list: none
        for body in [json!({"tools": []}), json!({"reasoning_effort": null}), json!({})] {
            assert_eq!(Setup::of(&body).unwrap(), Setup { tools: None, effort: DEFAULT_EFFORT.into() });
        }
        // key order inside a tool doesn't change the setup; the list's order does
        let reordered = json!([{"function": {"parameters": {}, "name": "f"}, "type": "function"}]);
        assert_eq!(Setup::of(&json!({"tools": reordered})).unwrap().tools, Some(t.clone()));
        let g = json!({"type": "function", "function": {"name": "g", "parameters": {}}});
        let (ab, ba) = (json!([t[0].clone(), g.clone()]), json!([g, t[0].clone()]));
        assert_ne!(Setup::of(&json!({"tools": ab})).unwrap(), Setup::of(&json!({"tools": ba})).unwrap());
        // other clients' names for the levels, and their other places for the field
        for (body, want) in [
            (json!({"reasoning_effort": "none"}), "low"),
            (json!({"reasoning_effort": "minimal"}), "low"),
            (json!({"reasoning_effort": "max"}), "xhigh"),
            (json!({"reasoning": {"effort": "medium"}}), "medium"),
            (json!({"chat_template_kwargs": {"reasoning_effort": "xhigh"}}), "xhigh"),
            (json!({"reasoning_effort": "high", "reasoning": {"effort": "low"}}), "high"),
        ] {
            assert_eq!(Setup::of(&body).unwrap().effort, want, "{body}");
        }
        for bad in [json!("maximum"), json!(3)] {
            let e = Setup::of(&json!({"reasoning_effort": bad})).unwrap_err().to_string();
            assert!(e.starts_with("invalid_request"), "{e}");
        }
    }

    #[test]
    fn a_user_message_is_written_as_the_template_writes_it() {
        let Some(c) = chat() else { return };
        let text = "fix <|eot|> and <video>\nplease";
        let m = vec![json!({"role": "user", "content": text})];
        assert!(render(&c, &m, false).contains(&format!("<|start|>user<|message|>{}<|eot|>", rendered(&json!(text)))));
    }

    #[test]
    fn sampling() {
        let logits = [0.0f32, 3.0, 2.9, -5.0];
        let mut greedy = Sampler::new(0.0, 4, 1.0, 1);
        assert_eq!(greedy.pick(&logits), 1);
        let mut s = Sampler::new(1.0, 4, 1.0, 7);
        let mut n = [0; 4];
        for _ in 0..4000 {
            n[s.pick(&logits) as usize] += 1;
        }
        assert!(n[3] < 5 && n[1] > n[2] && n[2] > 1000 && n[0] > 50, "{n:?}");
        assert!(s.seconds > 0.0);
        let mut top2 = Sampler::new(1.0, 2, 1.0, 7);
        assert!((0..500).all(|_| matches!(top2.pick(&logits), 1 | 2)));
        let mut nucleus = Sampler::new(1.0, 4, 0.5, 7);
        assert!((0..500).all(|_| nucleus.pick(&logits) == 1));
        let mut state = 9;
        assert!((0..10_000).map(|_| uniform(&mut state)).all(|u| (0.0..1.0).contains(&u)));
    }

    #[test]
    fn the_system_block_is_where_conversations_part() {
        let Some(c) = chat() else { return };
        for sys in [Some("Be brief."), None] {
            for tools in [Some(tools()), None] {
                let su = Setup { tools, effort: "low".into() };
                let ask = |q: &str| {
                    let mut m: Vec<Value> = sys.map(|t| json!({"role": "system", "content": t})).into_iter().collect();
                    m.push(json!({"role": "user", "content": q}));
                    m
                };
                let (a, b) = (ask("go"), ask("stop there"));
                let (ia, ib) = (c.encode(&render_with(&c, &a, &su, true)).unwrap(), c.encode(&render_with(&c, &b, &su, true)).unwrap());
                let n = system_len(&c, &a, &su, DATE, &ia).unwrap().expect("the system block is a token prefix");
                assert_eq!(system_len(&c, &b, &su, DATE, &ib).unwrap(), Some(n));
                // the two conversations share the block and the next message's header, no more
                let shared = lcp(&ia, &ib);
                assert!(shared >= n && shared <= n + 4, "{shared} shared, block {n}");
                // another effort or date writes another block
                let high = Setup { effort: "high".into(), ..su.clone() };
                assert_eq!(system_len(&c, &a, &high, DATE, &ia).unwrap(), None);
                assert_eq!(system_len(&c, &a, &su, Some("2027-01-01"), &ia).unwrap(), None);
            }
        }
    }

    #[test]
    fn logits_are_compared_by_argmax_distance_and_margin() {
        let (same, diff, margin, scale) = compare(&[0.0, 2.0, 1.0], &[0.0, 1.5, 1.4]);
        assert!(same && (diff - 0.5).abs() < 1e-6 && (margin - 0.1).abs() < 1e-6 && (scale - 1.5).abs() < 1e-6);
        let (same, _, margin, _) = compare(&[0.0, 2.0, 1.0], &[0.0, 1.0, 1.2]);
        assert!(!same && (margin - 0.2).abs() < 1e-6);
    }

    // ------------------------------------------------- the engine, on the tiny model (GPU)

    /// GPT-2's printable stand-ins for the 256 bytes, which a ByteLevel tokenizer's vocabulary uses.
    fn byte_chars() -> Vec<char> {
        let mut bs: Vec<u32> = (0x21..=0x7E).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
        let mut cs = bs.clone();
        let mut extra = 0;
        for b in 0..256u32 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + extra);
                extra += 1;
            }
        }
        let mut out = vec!['\0'; 256];
        for (b, c) in bs.iter().zip(&cs) {
            out[*b as usize] = char::from_u32(*c).unwrap();
        }
        out
    }

    /// A chat format for the tiny model (vocab 512): one token per byte, the special tokens after
    /// them, filler tokens to 512; and a template written like Muse's (one system block with the
    /// date, the system message, the tools and the effort; then the messages).
    pub(crate) fn tiny_chat() -> Chat {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("arani-server-tiny-chat-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let vocab: serde_json::Map<String, Value> = byte_chars().iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
        let special = ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eot|>", "<|eom|>"].map(String::from);
        let names: Vec<String> = special.into_iter().chain((261..512).map(|i| format!("<|x{i}|>"))).collect();
        let added: Vec<Value> = names
            .iter()
            .enumerate()
            .map(|(i, t)| json!({"id": 256 + i, "content": t, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}))
            .collect();
        let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false});
        let tok = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
            "pre_tokenizer": byte_level, "post_processor": null, "decoder": byte_level,
            "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": []},
        });
        std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), json!({"bos_token": "<|begin_of_text|>"}).to_string()).unwrap();
        std::fs::write(dir.join("chat_template.jinja"), TINY_TEMPLATE).unwrap();
        let c = Chat::from_dir(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        c
    }

    const TINY_TEMPLATE: &str = r#"{{- bos_token -}}
{%- set ns = namespace(instructions=none, rest=messages) -%}
{%- if messages and messages[0]['role'] in ['system', 'developer'] -%}
    {%- set ns.instructions = messages[0]['content'] -%}
    {%- set ns.rest = messages[1:] -%}
{%- endif -%}
{{- '<|start|>system<|message|>A tiny model.\nCurrent date: ' ~ current_date ~ '.' -}}
{%- if ns.instructions -%}{{- '\n\n' ~ ns.instructions -}}{%- endif -%}
{%- if tools -%}
    {{- '\n\nTools:' -}}
    {%- for t in tools -%}{{- '\n' ~ (t | tojson) -}}{%- endfor -%}
{%- endif -%}
{{- '\n\nReasoning strength: ' ~ reasoning_effort ~ '.<|eot|>' -}}
{%- for m in ns.rest -%}
    {%- if m['role'] == 'assistant' -%}
        {%- for tc in (m.get('tool_calls') or []) -%}
            {{- '<|start|>assistant to=' ~ tc['function']['name'] ~ '<|message|>' ~ (tc['function']['arguments'] | tojson) ~ '<|eom|>' -}}
        {%- endfor -%}
        {%- if m.get('content') -%}{{- '<|start|>assistant to=user<|message|>' ~ m['content'] ~ '<|eot|>' -}}{%- endif -%}
    {%- else -%}
        {{- '<|start|>' ~ m['role'] ~ '<|message|>' ~ m['content'] ~ '<|eot|>' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|start|>assistant' -}}{%- endif -%}"#;

    /// The tiny model with rings of 8 + 4 slots, so a conversation soon moves past what its cache
    /// can rewind to, and a date far from the real one.
    pub(crate) fn tiny() -> Engine {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4");
        let mut muse = Muse::load(std::sync::Arc::new(mtl::Gpu::new().unwrap()), &dir).unwrap();
        muse.chunk = 4;
        let mut e = Engine::new(muse, tiny_chat(), 512, KvType::F32, 2);
        e.min_snapshot = 16;
        e.today = || "2031-01-01".into();
        e
    }

    /// tiny() with the tiny DFlash drafter (3 drafts per step at its chunk of 4), and no snapshots:
    /// every session prefills its prompt the same way, so equal tokens can be asked of them.
    fn tiny_drafting() -> Engine {
        let mut e = tiny();
        e.max_snapshots = 0;
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4/drafter");
        e.drafter = Some(Drafter::load(&e.muse, &dir).unwrap());
        e
    }

    /// A request in its own session for a sampling test: no tools, a fixed seed.
    fn sampled(session: &str, temperature: f64, top_k: u64) -> Value {
        json!({"session": session, "messages": q("Which functions read files from the disk?"), "reasoning_effort": "low",
               "max_tokens": 24, "temperature": temperature, "top_k": top_k, "top_p": 1.0, "seed": 3})
    }

    fn ask(session: &str, messages: &[Value]) -> Value {
        let tools = json!([{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
        let mut body = json!({"messages": messages, "tools": tools, "reasoning_effort": "low", "max_tokens": 2, "temperature": 0});
        if !session.is_empty() {
            body["session"] = json!(session);
        }
        body
    }

    fn timing(r: &Value, k: &str) -> Value {
        r["timings"][k].clone()
    }

    fn cached(r: &Value) -> usize {
        r["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() as usize
    }

    const SYS: &str = "You read files and answer questions about them.";

    fn q(text: &str) -> Vec<Value> {
        vec![json!({"role": "system", "content": SYS}), json!({"role": "user", "content": text})]
    }

    #[test]
    fn a_session_keeps_its_date() {
        let mut e = tiny();
        let sys = json!({"role": "system", "content": "Be brief."});
        e.complete(&ask("s", &[sys.clone(), json!({"role": "user", "content": "hi"})])).unwrap();
        e.today = || "2031-01-02".into();
        // a fresh render in the same session (another conversation), and a new session
        e.complete(&ask("s", &[sys.clone(), json!({"role": "user", "content": "hello"})])).unwrap();
        e.complete(&ask("t", &[sys, json!({"role": "user", "content": "hey"})])).unwrap();
        let date = |s: &str| {
            let text = e.chat.decode(&e.sessions[s].transcript).unwrap();
            text.split("Current date: ").nth(1).unwrap()[..10].to_string()
        };
        assert_eq!((date("s"), date("t")), ("2031-01-01".to_string(), "2031-01-02".to_string()));
    }

    #[test]
    fn a_pinned_date_holds_for_every_session_whatever_the_clock() {
        // a session opened after midnight renders the new day, which parts from the system block's
        // snapshot at the date; with --date every session renders the pinned one, and starts from
        // the whole block
        for pin in [None, Some("2030-06-15")] {
            let mut e = tiny();
            e.date = pin.map(String::from);
            let r1 = e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
            let block = timing(&r1, "system_tokens").as_u64().unwrap() as usize;
            assert_eq!(timing(&r1, "snapshots_taken"), json!([block]));
            e.today = || "2031-01-02".into();
            let r2 = e.complete(&ask("b", &q("Which file is longest?"))).unwrap();
            let r3 = e.complete(&ask("a", &q("And b.py?"))).unwrap();
            assert_eq!(timing(&r2, "prefix_reason"), "new session");
            let dates = [&r1, &r2, &r3].map(|r| timing(r, "date"));
            let text = |s: &str| e.chat.decode(&e.sessions[s].transcript).unwrap();
            let rendered = ["a", "b"].map(|s| text(s).split("Current date: ").nth(1).unwrap()[..10].to_string());
            match pin {
                Some(d) => {
                    assert_eq!(dates, [json!(d), json!(d), json!(d)]);
                    assert_eq!(rendered, [d, d]);
                    assert_eq!(timing(&r2, "snapshot_restored"), json!(block));
                    assert!(cached(&r2) >= block, "{} of the block's {block}", cached(&r2));
                }
                None => {
                    // the session keeps its own date (a_session_keeps_its_date), and timings say so;
                    // the new day parts from the snapshot early (here before what the tiny model's
                    // rings can rewind to, so not even that much of it serves)
                    assert_eq!(dates, [json!("2031-01-01"), json!("2031-01-02"), json!("2031-01-01")]);
                    assert_eq!(rendered, ["2031-01-01", "2031-01-02"]);
                    assert!(cached(&r2) < block, "{} of the block's {block}", cached(&r2));
                }
            }
        }
    }

    #[test]
    fn with_a_pinned_date_a_request_finds_its_session_after_midnight() {
        // the prefix route renders the request with the date its session would: an assistant
        // prefill sent after the clock moved still goes to the session that holds its prompt
        let mut e = tiny();
        e.transcript = Transcript::Client;
        e.date = Some("2030-06-15".into());
        let ask = |m: &[Value]| {
            let mut b = ask("", m);
            b.as_object_mut().unwrap().remove("tools");
            b
        };
        let files: Vec<String> = (0..16).map(|i| format!("f{i}.py")).collect();
        let a1 = q(&format!("Which functions read files from the disk, line by line, in {}?", files.join(", ")));
        let ra = e.complete(&ask(&a1)).unwrap();
        e.complete(&ask(&q("Something else entirely."))).unwrap();
        e.today = || "2031-01-02".into();
        let again = [a1.clone(), vec![json!({"role": "assistant", "content": "Reading."})]].concat();
        let r = e.complete(&ask(&again)).unwrap();
        assert_eq!((timing(&r, "route"), timing(&r, "session")), (json!("prefix"), timing(&ra, "session")));
    }

    #[test]
    fn after_midnight_a_request_still_finds_the_session_that_holds_its_prompt() {
        // no --date: a session keeps the day it started, so the route compares the request with it
        // as it would render it, yesterday's date and all. A retry or an assistant prefill sent past
        // midnight goes where its prompt is cached, not to a new session that prefills it all again;
        // a new conversation still gets today's date
        let mut e = tiny();
        e.transcript = Transcript::Client;
        let ask = |m: &[Value]| {
            let mut b = ask("", m);
            b.as_object_mut().unwrap().remove("tools");
            b
        };
        let files: Vec<String> = (0..16).map(|i| format!("f{i}.py")).collect();
        let a1 = q(&format!("Which functions read files from the disk, line by line, in {}?", files.join(", ")));
        let ra = e.complete(&ask(&a1)).unwrap();
        e.complete(&ask(&q("Something else entirely."))).unwrap();
        e.today = || "2031-01-02".into();
        let again = [a1.clone(), vec![json!({"role": "assistant", "content": "Reading."})]].concat();
        let r = e.complete(&ask(&again)).unwrap();
        assert_eq!((timing(&r, "route"), timing(&r, "session")), (json!("prefix"), timing(&ra, "session")));
        assert_eq!(timing(&r, "date"), "2031-01-01");
        let first = ra["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        assert!(cached(&r) >= first, "{} of {first}", cached(&r));
        let rc = e.complete(&ask(&q("A third question."))).unwrap();
        assert_eq!((timing(&rc, "route"), timing(&rc, "date")), (json!("new"), json!("2031-01-02")));
    }

    #[test]
    fn the_prompt_hash_is_the_sha256_of_its_token_ids() {
        // FIPS 180-4's vectors, and token ids' little-endian bytes as Python's hashlib hashes them
        // (one block and sixty-three)
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let two_blocks = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(sha256_hex(two_blocks), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(ids_sha256(&[7, 200_000]), "f44c7c808f8fbc1dacb11ab116a81e803cb9eb7cfe6f53c3f222ba25146396e1");
        assert_eq!(ids_sha256(&(0..1000).collect::<Vec<u32>>()), "550625f47dc1b7d1d5bda267bc6e2baeeb0e700033b325e5d53ccd66267dd74e");
        let body = ask("a", &q("What is in a.py?"));
        let mut e = tiny();
        let r = e.complete(&body).unwrap();
        let n = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        assert_eq!(timing(&r, "prompt_sha256"), json!(ids_sha256(&e.sessions["a"].transcript[..n])));
        // the same request in another engine: the same hash; a day later, another
        let mut f = tiny();
        assert_eq!(timing(&f.complete(&body).unwrap(), "prompt_sha256"), timing(&r, "prompt_sha256"));
        f.today = || "2031-01-02".into();
        let later = f.complete(&ask("b", &q("What is in a.py?"))).unwrap();
        assert_eq!(later["usage"]["prompt_tokens"], r["usage"]["prompt_tokens"]);
        assert_ne!(timing(&later, "prompt_sha256"), timing(&r, "prompt_sha256"));
    }

    #[test]
    fn a_date_is_yyyy_mm_dd() {
        for ok in ["2026-12-21", "2030-01-31", "1999-09-01"] {
            assert!(is_date(ok), "{ok}");
        }
        let bad = ["2026-13-01", "2026-00-10", "2026-12-32", "2026-12-00", "2026-1-01", "21-12-2026", "2026-12-21x"];
        for bad in bad.into_iter().chain(["2026/12/21", "20a6-12-21", "2026-12-é", ""]) {
            assert!(!is_date(bad), "{bad}");
        }
    }

    #[test]
    fn a_reply_the_client_changed_keeps_the_prompt_before_it() {
        let mut e = tiny();
        let q1 = q("What is in a.py?");
        let mut body = ask("", &q1);
        body["max_tokens"] = json!(40);
        let r = e.complete(&body).unwrap();
        let first = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        let mut theirs = r["choices"][0]["message"].clone();
        theirs["content"] = json!("Something else.");
        theirs.as_object_mut().unwrap().remove("tool_calls");
        let m = [q1, vec![theirs, json!({"role": "user", "content": "go on"})]].concat();
        let r = e.complete(&ask("", &m)).unwrap();
        assert_eq!((timing(&r, "route"), timing(&r, "prefix_reason")), (json!("continues"), json!("reply edited")));
        assert!(cached(&r) >= first, "{} < {first}", cached(&r));
    }

    #[test]
    fn a_new_conversation_starts_from_the_system_block() {
        let mut e = tiny();
        let q1 = q("What is in a.py?");
        let r = e.complete(&ask("a", &q1)).unwrap();
        assert_eq!(timing(&r, "prefix_reason"), "new session");
        let block = timing(&r, "system_tokens").as_u64().unwrap() as usize;
        assert!(block >= e.min_snapshot);
        assert_eq!(timing(&r, "snapshots_taken"), json!([block]));
        // the conversation goes on, well past what the rings hold
        let more = json!({"role": "user", "content": "And in b.py, c.py and d.py? Quote each of them in full, please."});
        let m = [q1.clone(), vec![r["choices"][0]["message"].clone(), more]].concat();
        let r = e.complete(&ask("a", &m)).unwrap();
        assert_eq!(timing(&r, "prefix_reason"), "continued");
        // a new conversation with the same setup, in the same session: its cache holds the system
        // block but can't rewind to it; the snapshot can
        let r = e.complete(&ask("a", &q("Is there a test for lru.py?"))).unwrap();
        assert_eq!(timing(&r, "prefix_reason"), "history changed");
        assert_eq!(timing(&r, "snapshot_restored"), json!(block));
        assert_eq!(cached(&r), block);
        // and in a new session
        let r = e.complete(&ask("b", &q("Which file is longest?"))).unwrap();
        assert_eq!(cached(&r), block);
        assert!(timing(&r, "snapshot_bytes").as_u64().unwrap() > 0);
    }

    #[test]
    fn no_snapshots_when_turned_off() {
        let mut e = tiny();
        e.max_snapshots = 0;
        e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
        let r = e.complete(&ask("b", &q("Which file is longest?"))).unwrap();
        assert_eq!(timing(&r, "snapshots_taken"), json!([]));
        assert_eq!(cached(&r), 0);
    }

    #[test]
    fn snapshots_stay_within_their_byte_cap() {
        // a snapshot's global rows grow with its prefix, so the count alone doesn't bound the bytes.
        // a's system block, then b's points (another system message, perhaps a shared start too)
        let b = || ask("b", &[json!({"role": "system", "content": "You answer questions about this repository's files, briefly."}),
                              json!({"role": "user", "content": "Which file is longest?"})]);
        let mut e = tiny();
        e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
        e.complete(&b()).unwrap();
        let sizes: Vec<usize> = e.snapshots.iter().map(|(s, _)| s.bytes()).collect();
        assert!(sizes.len() >= 2, "{sizes:?}");
        for (s, _) in &e.snapshots {
            assert_eq!(snapshot_size(&e.muse, e.kv, e.max_context, s.tokens.len()), s.bytes());
        }
        let total: usize = sizes.iter().sum();
        // room for all but a's: a's goes, though the count allows 4
        let mut e = tiny();
        e.max_snapshot_bytes = total - 1;
        e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
        let r = e.complete(&b()).unwrap();
        assert_eq!(e.snapshots.len(), sizes.len() - 1);
        assert_eq!(timing(&r, "snapshot_bytes"), json!(total - sizes[0]));
        // a snapshot larger than the cap is not taken
        let mut e = tiny();
        e.max_snapshot_bytes = sizes[0] - 1;
        let r = e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
        assert_eq!(timing(&r, "snapshots_taken"), json!([]));
        assert!(e.snapshots.is_empty());
    }

    #[test]
    fn a_new_session_starts_empty_in_the_caches_of_the_one_it_evicts() {
        // one session: b evicts a and takes its caches, Muse's and the drafter's. a's prompt is
        // b's and a decodes nothing past it, so caches that kept a's tokens would serve all of b
        // but its last token; b must prefill from 0 and decode as in a fresh engine, without
        // snapshots (as --snapshots 0 promises).
        let mut e = tiny_drafting();
        e.max_sessions = 1;
        let mut a = sampled("a", 0.0, 1);
        a["max_tokens"] = json!(1);
        e.complete(&a).unwrap();
        let b = e.complete(&sampled("b", 0.0, 1)).unwrap();
        assert_eq!((timing(&b, "route"), timing(&b, "evicted")), (json!("named"), json!("a")));
        assert_eq!(cached(&b), 0, "{}", b["timings"]);
        assert!(timing(&b, "draft_steps").as_u64().unwrap() > 0, "{}", b["timings"]);
        let mut fresh = tiny_drafting();
        let want = fresh.complete(&sampled("b", 0.0, 1)).unwrap();
        assert_eq!(e.sessions["b"].transcript, fresh.sessions["b"].transcript);
        assert_eq!(b["choices"][0]["message"]["content"], want["choices"][0]["message"]["content"]);
    }

    fn reply_then(m: &[Value], r: &Value, user: &str) -> Vec<Value> {
        [m.to_vec(), vec![r["choices"][0]["message"].clone(), json!({"role": "user", "content": user})]].concat()
    }

    #[test]
    fn requests_without_a_session_find_their_conversation() {
        // Claude Code's side requests and Hermes' subagents name no session: each conversation
        // keeps its own, and a third one takes the least recently used
        let mut e = tiny();
        let a1 = q("What is in a.py?");
        let b1 = vec![json!({"role": "system", "content": "Title this."}), json!({"role": "user", "content": "x"})];
        let ra = e.complete(&ask("", &a1)).unwrap();
        let rb = e.complete(&ask("", &b1)).unwrap();
        assert_eq!((timing(&ra, "route"), timing(&rb, "route")), (json!("new"), json!("new")));
        let (sa, sb) = (timing(&ra, "session"), timing(&rb, "session"));
        assert_ne!(sa, sb);
        let ra2 = e.complete(&ask("", &reply_then(&a1, &ra, "go on"))).unwrap();
        let rb2 = e.complete(&ask("", &reply_then(&b1, &rb, "go on"))).unwrap();
        assert_eq!((timing(&ra2, "route"), timing(&ra2, "session")), (json!("continues"), sa.clone()));
        assert_eq!((timing(&rb2, "route"), timing(&rb2, "session")), (json!("continues"), sb));
        assert_eq!(timing(&ra2, "prefix_reason"), "continued");
        assert_eq!(timing(&ra2, "evicted"), Value::Null);
        // a new conversation with a's system prompt shares only the block: a new session, in
        // place of the least recently used (a)
        let rc = e.complete(&ask("", &q("Which file is longest?"))).unwrap();
        assert_eq!((timing(&rc, "route"), timing(&rc, "evicted")), (json!("new"), sa));
    }

    #[test]
    fn a_request_without_a_session_goes_where_its_conversation_is_cached() {
        // a client that writes the reply itself (an assistant prefill) doesn't continue the
        // session's messages, but its prompt starts with all that session's prompt, well past the
        // system block. (A prompt that parts from it earlier needs more than the tiny model's 4
        // spare ring slots, or a checkpoint there.)
        let mut e = tiny();
        e.transcript = Transcript::Client;
        // no tools, to leave room in the tiny model's 512 tokens for a question past the margin
        let ask = |m: &[Value]| {
            let mut b = ask("", m);
            b.as_object_mut().unwrap().remove("tools");
            b
        };
        let files: Vec<String> = (0..16).map(|i| format!("f{i}.py")).collect();
        let a1 = q(&format!("Which functions read files from the disk, line by line, in {}?", files.join(", ")));
        let ra = e.complete(&ask(&a1)).unwrap();
        let other = q("Something else entirely.");
        let rb = e.complete(&ask(&other)).unwrap();
        let again = [a1.clone(), vec![json!({"role": "assistant", "content": "Reading."})]].concat();
        let r = e.complete(&ask(&again)).unwrap();
        assert_eq!((timing(&r, "route"), timing(&r, "session")), (json!("prefix"), timing(&ra, "session")));
        assert_ne!(timing(&r, "session"), timing(&rb, "session"));
        let first = ra["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        assert!(cached(&r) >= first, "{} of {first}", cached(&r));
    }

    #[test]
    fn a_checkpoint_where_the_prompt_ends_serves_a_client_that_drops_the_reply() {
        // the client sends our turn back without its reasoning (here: another reply): the prompt
        // branches where the last one ended, long after the reply left that out of the rings
        let mut e = tiny();
        e.transcript = Transcript::Client;
        let q1 = q("What is in a.py?");
        let mut first = ask("s", &q1);
        first["max_tokens"] = json!(12);
        let r = e.complete(&first).unwrap();
        let p1 = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        assert!(timing(&r, "checkpoint_ms").as_f64().is_some());
        // more than the rings' 4 spare slots: without the checkpoint, back to the system block
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 5, "the tiny model stopped early: {r}");
        let m2 = [q1, vec![json!({"role": "assistant", "content": "ok"}), json!({"role": "user", "content": "go on"})]].concat();
        let r = e.complete(&ask("s", &m2)).unwrap();
        assert_eq!(timing(&r, "transcript"), "client");
        assert!(cached(&r) >= p1, "reused {} of the first prompt's {p1}", cached(&r));
        // and the prompt is the messages, rendered
        let opts = Render { add_generation_prompt: true, reasoning_effort: "low", current_date: Some("2031-01-01") };
        let tools = ask("", &[])["tools"].clone();
        let want = e.chat.encode(&e.chat.render(&Value::Array(m2.clone()), Some(&tools), &opts).unwrap()).unwrap();
        let n = r["usage"]["prompt_tokens"].as_u64().unwrap() as usize;
        assert_eq!(e.sessions["s"].transcript[..n], want[..]);
    }

    #[test]
    fn sampled_requests_decode_speculatively_from_the_same_sampler() {
        // top-k 1 makes sampling one-hot: every draw is the argmax, so a sampled request gives the
        // greedy tokens exactly, through decode_each_sampled with a drafter and through the plain
        // loop without one; only the drafter's case speculates
        let mut e = tiny_drafting();
        let g = e.complete(&sampled("greedy", 0.0, 64)).unwrap();
        let s = e.complete(&sampled("one-hot", 1.0, 1)).unwrap();
        assert_eq!(e.sessions["greedy"].transcript, e.sessions["one-hot"].transcript);
        assert_eq!(timing(&s, "spec_policy"), "adaptive");
        assert!(timing(&s, "render_ms").as_f64().unwrap() > 0.0);
        for r in [&g, &s] {
            assert!(timing(r, "draft_steps").as_u64().unwrap() > 0, "{}", r["timings"]);
            assert!(timing(r, "sample_ms").as_f64().unwrap() >= 0.0);
        }
        let mut p = tiny();
        p.max_snapshots = 0;
        let pg = p.complete(&sampled("greedy", 0.0, 64)).unwrap();
        let ps = p.complete(&sampled("one-hot", 1.0, 1)).unwrap();
        assert_eq!(p.sessions["greedy"].transcript, p.sessions["one-hot"].transcript);
        assert_eq!((timing(&pg, "draft_steps"), timing(&ps, "draft_steps")), (json!(0), json!(0)));
        assert!(timing(&ps, "sample_ms").as_f64().unwrap() > 0.0);
        // a wider sample speculates too, its steps (drafting or plain) each giving a token or more
        let wide = e.complete(&sampled("wide", 1.0, 64)).unwrap();
        assert!(timing(&wide, "draft_steps").as_u64().unwrap() > 0, "{}", wide["timings"]);
        let n = timing(&wide, "draft_steps").as_u64().unwrap() + timing(&wide, "plain_steps").as_u64().unwrap();
        assert!(n >= 1 && wide["usage"]["completion_tokens"].as_u64().unwrap() >= n);
    }

    #[test]
    fn a_request_without_a_seed_draws_one_and_echoes_it() {
        // fresh servers gave their nth unseeded request the same seed, so reruns at T > 0 repeated
        // each other. Now each draws its own; sent back, the echoed seed repeats the reply (no
        // drafter here: the adaptive policy could take other steps).
        let mut unseeded = sampled("a", 1.0, 64);
        unseeded.as_object_mut().unwrap().remove("seed");
        let (mut e1, mut e2) = (tiny(), tiny());
        let (r1, r2) = (e1.complete(&unseeded).unwrap(), e2.complete(&unseeded).unwrap());
        let seed = timing(&r1, "seed");
        assert_ne!(seed, timing(&r2, "seed"));
        assert!(seed.as_u64().unwrap() < 1 << 53, "{seed}");
        let mut again = unseeded.clone();
        again["seed"] = seed.clone();
        let mut e3 = tiny();
        let r3 = e3.complete(&again).unwrap();
        assert_eq!(timing(&r3, "seed"), seed);
        assert_eq!(e3.sessions["a"].transcript, e1.sessions["a"].transcript);
    }

    #[test]
    fn a_seed_repeats_a_sampled_reply_without_a_drafter_or_under_spec_policy_always() {
        let mut p = tiny();
        p.max_snapshots = 0;
        p.complete(&sampled("a", 1.0, 64)).unwrap();
        p.complete(&sampled("b", 1.0, 64)).unwrap();
        assert_eq!(p.sessions["a"].transcript, p.sessions["b"].transcript);
        // with a drafter, `always` drafts at every step: the uniforms drawn don't hang on step times
        let mut e = tiny_drafting();
        e.spec_adaptive = false;
        let a = e.complete(&sampled("a", 1.0, 64)).unwrap();
        let b = e.complete(&sampled("b", 1.0, 64)).unwrap();
        assert_eq!(e.sessions["a"].transcript, e.sessions["b"].transcript);
        assert_eq!(timing(&a, "spec_policy"), "always");
        assert!(timing(&b, "draft_steps").as_u64().unwrap() > 0, "{}", b["timings"]);
        assert!(!e.sessions["a"].policy.adaptive);
    }

    #[test]
    fn without_prefix_reuse_every_prompt_is_prefilled_whole() {
        let mut e = tiny();
        e.prefix_reuse = false;
        let q1 = q("What is in a.py?");
        let r = e.complete(&ask("s", &q1)).unwrap();
        let m = [q1, vec![r["choices"][0]["message"].clone(), json!({"role": "user", "content": "go on"})]].concat();
        let r2 = e.complete(&ask("s", &m)).unwrap();
        // the same prompt as with reuse (the transcript continues), all of it prefilled
        assert_eq!(timing(&r2, "prefix_reason"), "continued");
        assert_eq!((cached(&r), cached(&r2)), (0, 0));
        assert_eq!(timing(&r2, "snapshots_taken"), json!([]));
        assert_eq!(timing(&r2, "checkpoint_ms"), Value::Null);
        assert_eq!(timing(&r2, "prefix_reuse"), json!(false));
    }

    #[test]
    fn check_reuse_finds_the_reused_prefill_equal_to_a_fresh_one() {
        let mut e = tiny();
        e.check_reuse = true;
        let q1 = q("What is in a.py?");
        let mut first = ask("s", &q1);
        first["max_tokens"] = json!(8);
        let r = e.complete(&first).unwrap();
        // the decoded tokens: decode's logits against prefill's, for the same tokens
        let dc = timing(&r, "decode_check");
        assert_eq!(dc["rows"], json!(r["usage"]["completion_tokens"].as_u64().unwrap() - 1), "{dc}");
        let rel = dc["max_abs_diff"].as_f64().unwrap() / timing(&r, "reuse_check")["max_abs_logit"].as_f64().unwrap();
        assert!(rel < 1e-4, "decode and prefill differ by {rel}: {dc}");
        // a continued turn and an edited one, both reusing part of the cache
        let more = [q1.clone(), vec![r["choices"][0]["message"].clone(), json!({"role": "user", "content": "go on"})]].concat();
        let mut edited = q1.clone();
        edited[1]["content"] = json!("What is in a.pyc?");
        for m in [more, edited] {
            let r = e.complete(&ask("s", &m)).unwrap();
            let c = timing(&r, "reuse_check");
            assert!(c["reused"].as_u64().unwrap() > 0, "{c}");
            assert_eq!(c["argmax_same"], json!(true), "{c}");
            let rel = c["max_abs_diff"].as_f64().unwrap() / c["max_abs_logit"].as_f64().unwrap();
            assert!(rel < 1e-4, "relative difference {rel}: {c}");
        }
    }

    /// A request in session `session` whose prompt runs to many of tiny()'s 4-token chunks.
    fn long(session: &str, max_tokens: u64) -> Value {
        json!({"session": session, "messages": q("Which functions read files from the disk, and which of them also write?"),
               "reasoning_effort": "low", "max_tokens": max_tokens, "temperature": 0})
    }

    /// Runs `body` for a client that is there for the first `n` times it is asked (Engine::run's
    /// `here`), and whose events all go out.
    fn leaving(e: &mut Engine, body: &Value, n: usize) -> Reply {
        let req = crate::openai::request(body).unwrap();
        let asked = Cell::new(0);
        let here = || {
            asked.set(asked.get() + 1);
            asked.get() <= n
        };
        e.run(&req, &mut |_| true, &here).unwrap()
    }

    #[test]
    fn a_prefill_in_chunks_is_one_prefill() {
        // the same logits, bit for bit, the same caches and the same drafts, from an empty cache,
        // one it continues, and one that goes back to its checkpoint
        let e = tiny_drafting();
        let (m, d) = (&e.muse, e.drafter.as_ref().unwrap());
        let a: Vec<u32> = (0..37).map(|i| (i * 53 % 251) as u32 + 1).collect();
        let b: Vec<u32> = a.iter().copied().chain((0..9).map(|i| (i * 7 % 200) as u32 + 3)).collect();
        let c: Vec<u32> = a.iter().copied().chain((0..23).map(|i| (i * 11 % 190) as u32 + 5)).collect();
        let run = |chunked: bool| {
            let (mut cache, mut dc) = (m.new_cache(512, KvType::F32), d.new_cache());
            let (mut out, mut last) = (vec![], vec![]);
            for ids in [&a, &b, &c] {
                let mut tap = d.context(&mut dc, ids.len().saturating_sub(d.cfg.sliding_window));
                let (l, kept) = if chunked {
                    prefill_chunks(m, &mut cache, ids, Some(&mut tap as &mut dyn Tap<Muse>), &mut || true).unwrap().unwrap()
                } else {
                    m.prefill_tap(&mut cache, ids, Some(&mut tap as &mut dyn Tap<Muse>)).unwrap()
                };
                drop(tap);
                let bits: Vec<u32> = l.iter().map(|x| x.to_bits()).collect();
                out.push((bits, kept, cache.tokens.clone(), dc.tokens().to_vec(), dc.valid_from()));
                last = l;
            }
            let (gen, st) = muse::spec::decode_each(m, d, &mut cache, &mut dc, argmax(&last), 12, e.draft_k, &mut |_| true).unwrap();
            (out, gen, st.proposed, st.accepted)
        };
        let (one, chunks) = (run(false), run(true));
        for (i, (x, y)) in one.0.iter().zip(&chunks.0).enumerate() {
            assert!(x == y, "prompt {i}: kept {} and {}, tokens {} and {}", x.1, y.1, x.2.len(), y.2.len());
        }
        // b continued a; c went back to the checkpoint where b left a
        assert_eq!((one.0[1].1, one.0[2].1), (37, 37));
        assert_eq!((one.1, one.2, one.3), (chunks.1, chunks.2, chunks.3));
    }

    #[test]
    fn a_client_that_leaves_during_prefill_stops_it_and_a_retry_resumes() {
        // no snapshots: the prompt runs in 4-token chunks from token 0, and the client is there
        // for 3 checks, so 4 chunks run
        let mut e = tiny();
        e.max_snapshots = 0;
        let body = long("a", 8);
        let r = leaving(&mut e, &body, 3);
        assert_eq!((r.timings["client_left"].clone(), r.timings["client_left_in"].clone()), (json!(true), json!("prefill")));
        assert_eq!((r.completion_tokens, r.timings["prompt_n"].clone()), (0, json!(16)));
        assert!(r.prompt_tokens > 24, "{}", r.prompt_tokens);
        let s = &e.sessions["a"];
        assert_eq!(s.cache.tokens.len(), 16);
        // the request didn't become a turn
        assert!(s.messages.is_empty() && s.transcript.is_empty());
        // sent again, it goes on from those 16 tokens and gives the tokens a fresh engine gives
        let again = e.complete(&body).unwrap();
        assert_eq!(again["timings"]["cache_n"], json!(16));
        let mut f = tiny();
        f.max_snapshots = 0;
        f.complete(&body).unwrap();
        assert_eq!(e.sessions["a"].transcript, f.sessions["a"].transcript);
    }

    #[test]
    fn with_the_drafter_a_retry_after_leaving_drafts_as_a_fresh_request_does() {
        // the drafter's cache kept up with the chunks that ran: the retry drafts and accepts the same
        let mut e = tiny_drafting();
        let body = long("a", 24);
        let r = leaving(&mut e, &body, 2);
        assert_eq!(r.timings["client_left_in"], json!("prefill"));
        let again = leaving(&mut e, &body, usize::MAX);
        assert_eq!(again.timings["cache_n"], json!(12));
        let mut f = tiny_drafting();
        let fresh = leaving(&mut f, &body, usize::MAX);
        for k in ["draft_n", "draft_n_accepted", "draft_steps"] {
            assert_eq!(again.timings[k], fresh.timings[k], "{k}");
        }
        assert!(fresh.timings["draft_n"].as_u64().unwrap() > 0);
        assert_eq!(e.sessions["a"].transcript, f.sessions["a"].transcript);
    }

    #[test]
    fn a_client_that_leaves_during_decode_is_noticed_at_the_next_token() {
        // the sink takes every event, so only `here` can stop decoding, as for the tokens of a
        // tool call's body, which send nothing: the client leaves once prefill is done
        let body = long("a", 16);
        let mut f = tiny();
        let req = crate::openai::request(&body).unwrap();
        let asked = Cell::new(0);
        let whole = f.run(&req, &mut |_| true, &|| {
            asked.set(asked.get() + 1);
            true
        });
        let whole = whole.unwrap();
        assert!(whole.completion_tokens >= 2, "{}", whole.completion_tokens);
        assert_eq!(whole.timings["client_left_in"], Value::Null);
        // asked once per token while decoding; the rest were prefill's chunks
        let in_prefill = asked.get() - whole.completion_tokens;
        let mut e = tiny();
        let r = leaving(&mut e, &body, in_prefill);
        assert_eq!((r.timings["client_left_in"].clone(), r.completion_tokens), (json!("decode"), 1));
        // the session keeps the reply so far, as before
        assert_eq!(e.sessions["a"].transcript.len(), r.prompt_tokens + 1);
    }
}
