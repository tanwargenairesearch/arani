//! The engine side of the server: sessions, prompts built token-exactly, generation, and the
//! OpenAI-style response. Runs on one thread, which owns the GPU.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chat::{parse_tool_call, tool_result_text, user_text, Chat, Render, NEXT_ASSISTANT};
use muse::{argmax, Cache, DraftCache, Drafter, KvType, Muse, Snapshot, Tap};
use serde_json::{json, Value};

/// Defaults: a snapshot point is at least this many tokens in, and this many snapshots are kept
/// (each holds the sliding-window rings plus the global layers' rows so far, ~155 MB at 4k tokens
/// on Muse).
pub const MIN_SNAPSHOT: usize = 256;
pub const MAX_SNAPSHOTS: usize = 4;

/// The reasoning effort of a request that names none.
pub const DEFAULT_EFFORT: &str = "high";
const EFFORTS: [&str; 4] = ["low", "medium", "high", "xhigh"];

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
    /// The request's setup. An omitted effort is the server's default, never an earlier
    /// request's: the "default" session is shared by clients that send no session.
    pub fn of(body: &Value) -> Result<Self> {
        let tools = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())).cloned();
        let effort = match body.get("reasoning_effort") {
            None | Some(Value::Null) => DEFAULT_EFFORT,
            Some(e) => match e.as_str() {
                Some(s) if EFFORTS.contains(&s) => s,
                _ => bail!("invalid_request: reasoning_effort is one of low, medium, high, xhigh, not {e}"),
            },
        };
        Ok(Self { tools, effort: effort.to_string() })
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
}

impl Start {
    pub fn name(self) -> &'static str {
        match self {
            Start::Continued => "continued",
            Start::NewSession => "new session",
            Start::HistoryChanged => "history changed",
            Start::ToolsChanged => "tools changed",
            Start::EffortChanged => "effort changed",
        }
    }
}

pub struct Engine {
    pub muse: Muse,
    /// with a drafter, greedy requests decode speculatively, up to draft_k drafts per step
    pub drafter: Option<Drafter>,
    pub draft_k: usize,
    pub chat: Chat,
    pub max_context: usize,
    pub kv: KvType,
    pub max_sessions: usize,
    /// snapshots kept (least recently used goes first; 0: none taken)
    pub max_snapshots: usize,
    /// a snapshot point must be at least this many tokens in
    pub min_snapshot: usize,
    /// today's date, YYYY-MM-DD, read when a session starts (tests set the clock)
    pub today: fn() -> String,
    sessions: HashMap<String, Session>,
    /// caches at prefixes that sessions share (the system prompt and tools, say), with last use
    snapshots: Vec<(Snapshot, u64)>,
    clock: u64,
    calls: u64,
}

/// One conversation's cache, and what its tokens are: the messages so far (the assistant's last
/// reply as returned) and the exact transcript, the model's own tokens included.
struct Session {
    cache: Cache,
    /// the drafter's context, kept in step with `cache` (every forward hands it Muse's states)
    draft: Option<DraftCache>,
    messages: Vec<Value>,
    transcript: Vec<u32>,
    /// what `transcript` was rendered with
    setup: Setup,
    /// "Current date:" in every prompt this session renders, fixed when it starts: a new date
    /// would change the system block's 30th token and miss every cache and snapshot
    date: String,
    last_used: u64,
}

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// Did the client send back our reply? Clients rewrite details (null for "", key order), so
/// compare what matters: the text and the tool calls' ids, names and arguments.
fn same_reply(ours: &Value, theirs: &Value) -> bool {
    let calls = |m: &Value| -> Vec<(String, String, Value)> {
        m["tool_calls"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|c| {
                        let args = &c["function"]["arguments"];
                        let args = args.as_str().and_then(|s| serde_json::from_str(s).ok()).unwrap_or_else(|| args.clone());
                        (c["id"].as_str().unwrap_or("").into(), c["function"]["name"].as_str().unwrap_or("").into(), args)
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    theirs["role"] == "assistant" && text_of(&ours["content"]) == text_of(&theirs["content"]) && calls(ours) == calls(theirs)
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

/// The prompt's token ids for `messages`, and whether it continues the session. It does when the
/// request sends back the session's messages (`prev`, ending in our reply) followed by tool results
/// or user messages, with the setup the session's transcript was rendered with (`was`): then the
/// prompt is the session's exact `transcript` (the model's own tokens) plus those messages.
/// Otherwise the template renders the whole conversation with the request's setup (`now`); the
/// cache still reuses the longest prefix it holds.
pub fn build_prompt(
    chat: &Chat,
    prev: &[Value],
    transcript: &[u32],
    was: &Setup,
    messages: &[Value],
    now: &Setup,
    date: Option<&str>,
) -> Result<(Vec<u32>, Start)> {
    let k = prev.len();
    let continues = k > 0
        && messages.len() > k
        && messages[..k - 1] == prev[..k - 1]
        && same_reply(&prev[k - 1], &messages[k - 1])
        && messages[k..].iter().all(|m| matches!(m["role"].as_str(), Some("tool" | "user")));
    // The transcript's system block holds the tools and the effort it was rendered with: a
    // request that changes either must be rendered afresh, or the model keeps the old ones.
    let start = if k == 0 {
        Start::NewSession
    } else if !continues {
        Start::HistoryChanged
    } else if now.tools != was.tools {
        Start::ToolsChanged
    } else if now.effort != was.effort {
        Start::EffortChanged
    } else {
        Start::Continued
    };
    if start == Start::Continued {
        let mut text = String::new();
        for m in &messages[k..] {
            let content = text_of(&m["content"]);
            if m["role"] == "user" {
                text += &user_text(&content);
                continue;
            }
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
            text += &tool_result_text(&name.context("a tool message with no name or matching tool_call_id")?, &content);
        }
        text += NEXT_ASSISTANT;
        let mut ids = transcript.to_vec();
        ids.extend(chat.encode(&text)?);
        return Ok((ids, start));
    }
    let opts = Render { add_generation_prompt: true, reasoning_effort: &now.effort, current_date: date };
    let text = chat.render(&Value::Array(for_template(messages)), now.tools.as_ref(), &opts)?;
    Ok((chat.encode(&text)?, start))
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

struct Sampler {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    state: u64,
}

impl Sampler {
    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        ((self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        let k = self.top_k.clamp(1, logits.len());
        idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        idx.truncate(k);
        idx.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        let m = logits[idx[0] as usize];
        let p: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - m) / self.temperature).exp()).collect();
        let total: f32 = p.iter().sum();
        let (mut keep, mut acc) = (0, 0.0);
        while keep < p.len() {
            acc += p[keep] / total;
            keep += 1;
            if acc >= self.top_p {
                break;
            }
        }
        let mass: f32 = p[..keep].iter().sum();
        let mut r = self.next_f32() * mass;
        for i in 0..keep {
            r -= p[i];
            if r <= 0.0 {
                return idx[i];
            }
        }
        idx[keep - 1]
    }
}

impl Engine {
    pub fn new(muse: Muse, chat: Chat, max_context: usize, kv: KvType, max_sessions: usize) -> Self {
        Self {
            muse,
            drafter: None,
            draft_k: 7,
            chat,
            max_context,
            kv,
            max_sessions,
            max_snapshots: MAX_SNAPSHOTS,
            min_snapshot: MIN_SNAPSHOT,
            today: chat::today,
            sessions: HashMap::new(),
            snapshots: vec![],
            clock: 0,
            calls: 0,
        }
    }

    fn session(&mut self, name: &str) -> &mut Session {
        self.clock += 1;
        if !self.sessions.contains_key(name) {
            while self.sessions.len() >= self.max_sessions {
                let oldest = self.sessions.iter().min_by_key(|(_, s)| s.last_used).map(|(k, _)| k.clone()).unwrap();
                self.sessions.remove(&oldest);
            }
            let cache = self.muse.new_cache(self.max_context, self.kv);
            let draft = self.drafter.as_ref().map(Drafter::new_cache);
            let setup = Setup { tools: None, effort: DEFAULT_EFFORT.into() };
            let date = (self.today)();
            self.sessions
                .insert(name.into(), Session { cache, draft, messages: vec![], transcript: vec![], setup, date, last_used: 0 });
        }
        let s = self.sessions.get_mut(name).unwrap();
        s.last_used = self.clock;
        s
    }

    pub fn complete(&mut self, body: &Value) -> Result<Value> {
        let messages = body["messages"].as_array().context("messages must be an array")?.clone();
        let setup = Setup::of(body)?;
        let tools = setup.tools.clone();
        let max_tokens = body["max_tokens"].as_u64().or(body["max_completion_tokens"].as_u64()).unwrap_or(4096) as usize;
        let name = body["session"].as_str().unwrap_or("default").to_string();
        let mut sampler = Sampler {
            temperature: body["temperature"].as_f64().unwrap_or(1.0) as f32,
            top_p: body["top_p"].as_f64().unwrap_or(0.95) as f32,
            top_k: body["top_k"].as_u64().unwrap_or(64) as usize,
            state: body["seed"].as_u64().unwrap_or(self.calls.wrapping_mul(0x9E37_79B9) ^ 0x5DEE_CE66D).max(1),
        };
        self.calls += 1;
        let stop = self.muse.cfg.eos_token_ids.clone();
        self.session(&name);
        let sess = &self.sessions[&name];
        let date = Some(sess.date.as_str());
        let (ids, start) = build_prompt(&self.chat, &sess.messages, &sess.transcript, &sess.setup, &messages, &setup, date)?;
        let continued = start == Start::Continued;
        let system = if continued { None } else { system_len(&self.chat, &messages, &setup, date, &ids)? };
        if ids.len() + 1 >= self.max_context {
            bail!("context_length_exceeded: the prompt has {} tokens; the server holds {}", ids.len(), self.max_context);
        }
        let max_new = max_tokens.min(self.max_context - ids.len() - 1);
        // Start from this session's cache, or from a snapshot when that keeps more of the prompt.
        // What a cache keeps is what its rings can rewind to, not its common prefix: a session
        // whose conversation moved on holds the system block but can't go back to it.
        let own = self.muse.reusable(&self.sessions[&name].cache, &ids);
        let (snap, base) = self
            .snapshots
            .iter()
            .enumerate()
            .map(|(i, (s, _))| (i, self.muse.reusable_from(s, &ids)))
            .filter(|&(_, n)| n > own)
            .max_by_key(|&(_, n)| n)
            .map_or((None, own), |(i, n)| (Some(i), n));
        let snap_len = snap.map(|i| self.snapshots[i].0.tokens.len());
        // Snapshots for later prompts, past what this one reuses (a snapshot is taken by
        // prefilling to its point): where it leaves the longest prefix another session or snapshot
        // holds, and the end of its system block, where conversations with the same setup part.
        let mut points = vec![];
        if !continued && self.max_snapshots > 0 {
            let others = self.sessions.iter().filter(|(k, _)| **k != name).map(|(_, s)| &s.cache.tokens);
            let shared = others.chain(self.snapshots.iter().map(|(s, _)| &s.tokens)).map(|t| lcp(t, &ids)).max().unwrap_or(0);
            points.push(shared);
            points.extend(system);
            points.retain(|&p| p >= self.min_snapshot && p > base && p < ids.len());
            points.sort_unstable();
            points.dedup();
        }
        let clock = self.clock;
        let muse = &self.muse;
        let drafter = self.drafter.as_ref();
        let sess = self.sessions.get_mut(&name).unwrap();
        let t0 = Instant::now();
        if let Some(i) = snap {
            sess.cache.restore(&self.snapshots[i].0)?;
            self.snapshots[i].1 = clock;
        }
        // Prefill to each snapshot point, then to the end. The drafter reads the prompt's last
        // window (what its sliding window will see), across the pieces.
        let from = drafter.map_or(0, |d| ids.len().saturating_sub(d.cfg.sliding_window));
        let (mut logits, mut reused) = (vec![], None);
        for p in points.iter().copied().chain([ids.len()]) {
            let mut tap = drafter.zip(sess.draft.as_mut()).map(|(d, dc)| d.context(dc, from));
            let (l, r) = muse.prefill_tap(&mut sess.cache, &ids[..p], tap.as_mut().map(|t| t as &mut dyn Tap))?;
            drop(tap);
            logits = l;
            reused.get_or_insert(r);
            if p < ids.len() {
                if self.snapshots.len() >= self.max_snapshots {
                    let oldest = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].1).unwrap();
                    self.snapshots.remove(oldest);
                }
                self.snapshots.push((sess.cache.snapshot(), clock));
            }
        }
        let reused = reused.unwrap_or(0);
        let prefill_s = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let mut stats = None;
        let gen = match (drafter, sess.draft.as_mut()) {
            (Some(d), Some(dc)) if sampler.temperature <= 0.0 => {
                let first = argmax(&logits);
                let (gen, st) = muse::spec::decode(muse, d, &mut sess.cache, dc, first, max_new, self.draft_k, &|t| stop.contains(&t))?;
                stats = Some(st);
                gen
            }
            (d, mut dc) => {
                let mut gen = vec![];
                loop {
                    let tok = sampler.sample(&logits);
                    gen.push(tok);
                    if stop.contains(&tok) || gen.len() >= max_new {
                        break;
                    }
                    let mut tap = d.zip(dc.as_deref_mut()).map(|(d, dc)| d.context(dc, 0));
                    logits = muse.forward_tap(&[tok], &mut sess.cache, false, tap.as_mut().map(|t| t as &mut dyn Tap))?;
                }
                gen
            }
        };
        let decode_s = t0.elapsed().as_secs_f64();

        let msgs = self.chat.parse_messages(&gen)?;
        let join = |who: &str| msgs.iter().filter(|m| m.recipient == who).map(|m| m.body.as_str()).collect::<Vec<_>>().join("\n");
        let (reasoning, mut content) = (join("self"), join("user"));
        if content.is_empty() {
            content = join("commentary");
        }
        let mut calls = vec![];
        for m in msgs.iter().filter(|m| !matches!(m.recipient.as_str(), "self" | "commentary" | "user")) {
            let id = format!("call_{}_{}", self.calls, calls.len());
            calls.push(match parse_tool_call(&m.body, tools.as_ref()) {
                Ok((fname, args)) => json!({"id": id, "type": "function", "function": {"name": fname, "arguments": args.to_string()}}),
                Err(e) => json!({"id": id, "type": "function", "function": {"name": m.recipient, "arguments": "{}"}, "x_error": e}),
            });
        }
        let ended = gen.last().is_some_and(|t| stop.contains(t));
        let finish = if !ended { "length" } else if !calls.is_empty() { "tool_calls" } else { "stop" };
        let mut reply = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            reply["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            reply["tool_calls"] = json!(calls);
        }
        let sess = self.sessions.get_mut(&name).unwrap();
        sess.messages = messages;
        sess.messages.push(reply.clone());
        sess.transcript = ids.clone();
        sess.transcript.extend(&gen);
        sess.setup = setup;
        let kv_bytes = sess.cache.bytes() + sess.draft.as_ref().map_or(0, DraftCache::bytes);
        let (drafted, accepted, draft_ms) = stats.as_ref().map_or((0, 0, 0.0), |s| {
            (s.proposed.iter().sum::<usize>(), s.accepted.iter().sum::<usize>(), s.draft_seconds * 1e3)
        });
        Ok(json!({
            "id": format!("chatcmpl-{}", self.calls),
            "object": "chat.completion",
            "model": "muse-glimmer-1.5",
            "choices": [{"index": 0, "message": reply, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": ids.len(),
                "completion_tokens": gen.len(),
                "total_tokens": ids.len() + gen.len(),
                "prompt_tokens_details": {"cached_tokens": reused},
            },
            // llama.cpp's names: prompt_* is the prefill (to the first token), predicted_* the rest
            "timings": {
                "cache_n": reused,
                "prompt_n": ids.len() - reused,
                "prompt_ms": prefill_s * 1e3,
                "prompt_per_second": (ids.len() - reused) as f64 / prefill_s.max(1e-9),
                "predicted_n": gen.len().saturating_sub(1),
                "predicted_ms": decode_s * 1e3,
                "predicted_per_second": gen.len().saturating_sub(1) as f64 / decode_s.max(1e-9),
                "continued_transcript": continued,
                // continued | new session | history changed | tools changed | effort changed
                "prefix_reason": start.name(),
                "system_tokens": system,
                "snapshot_restored": snap_len,
                "snapshots_taken": points,
                "snapshot_bytes": self.snapshots.iter().map(|(s, _)| s.bytes()).sum::<usize>(),
                "kv_bytes": kv_bytes,
                // speculative decoding (llama.cpp's names, plus steps and drafting time)
                "draft_n": drafted,
                "draft_n_accepted": accepted,
                "draft_steps": stats.as_ref().map_or(0, |s| s.steps()),
                "draft_ms": draft_ms,
            },
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn chat() -> Option<Chat> {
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
        let (ids, start) = build_prompt(c, &[], &[], &setup(), &m1, &setup(), DATE).unwrap();
        assert_eq!(start, Start::NewSession);
        assert_eq!(ids, c.encode(&head).unwrap());
        (m1, reply, ids, c.encode(&full[head.len()..]).unwrap())
    }

    #[test]
    fn tool_results_continue_the_exact_transcript() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let transcript = [ids, gen].concat();
        // clients rewrite our reply: content null, arguments re-serialized
        let mut sent = reply.clone();
        sent["content"] = Value::Null;
        sent["tool_calls"][0]["function"]["arguments"] = json!("{\"path\":\"a.py\"}");
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "1: x = \"<|eot|>\"\n2: <image> & y"});
        let m2 = [m1.clone(), vec![sent, tool.clone()]].concat();
        let (ids2, start) = build_prompt(&c, &prev, &transcript, &setup(), &m2, &setup(), DATE).unwrap();
        assert_eq!(start, Start::Continued);
        assert_eq!(ids2[..transcript.len()], transcript[..]);
        // and here the model wrote what the template writes, so it equals the full rendering
        assert_eq!(ids2, c.encode(&render(&c, &[m1.clone(), vec![reply.clone(), tool]].concat(), true)).unwrap());
    }

    #[test]
    fn a_changed_history_renders_afresh() {
        let Some(c) = chat() else { return };
        let (m1, reply, ids, gen) = first_turn(&c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let transcript = [ids, gen].concat();
        let tool = json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"});
        let mut other = reply.clone();
        other["tool_calls"][0]["function"]["arguments"] = json!("{\"path\": \"b.py\"}");
        let mut edited = m1.clone();
        edited[1]["content"] = json!("go on");
        for m in [[m1.clone(), vec![other, tool.clone()]].concat(), [edited, vec![reply.clone(), tool.clone()]].concat(), m1.clone()] {
            let (ids2, start) = build_prompt(&c, &prev, &transcript, &setup(), &m, &setup(), DATE).unwrap();
            assert_eq!(start, Start::HistoryChanged);
            assert_eq!(ids2, c.encode(&render(&c, &m, true)).unwrap());
        }
    }

    /// A continuing request that changes what the system block says (`now`) is rendered afresh with
    /// it, and is not the session's transcript plus the new messages.
    fn renders_afresh(c: &Chat, now: &Setup, why: Start) {
        let (m1, reply, ids, gen) = first_turn(c);
        let prev = [m1.clone(), vec![reply.clone()]].concat();
        let transcript = [ids, gen].concat();
        let m2 = [prev.clone(), vec![json!({"role": "tool", "tool_call_id": "call_1_0", "content": "ok"})]].concat();
        let (ids2, start) = build_prompt(c, &prev, &transcript, &setup(), &m2, now, DATE).unwrap();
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
        for bad in [json!("max"), json!(3)] {
            let e = Setup::of(&json!({"reasoning_effort": bad})).unwrap_err().to_string();
            assert!(e.starts_with("invalid_request"), "{e}");
        }
    }

    #[test]
    fn a_user_message_is_written_as_the_template_writes_it() {
        let Some(c) = chat() else { return };
        let text = "fix <|eot|> and <video>\nplease";
        let m = vec![json!({"role": "user", "content": text})];
        assert!(render(&c, &m, false).contains(&user_text(text)));
    }

    #[test]
    fn sampling() {
        let logits = [0.0f32, 3.0, 2.9, -5.0];
        let mut greedy = Sampler { temperature: 0.0, top_p: 1.0, top_k: 4, state: 1 };
        assert_eq!(greedy.sample(&logits), 1);
        let mut s = Sampler { temperature: 1.0, top_p: 1.0, top_k: 4, state: 7 };
        let mut n = [0; 4];
        for _ in 0..4000 {
            n[s.sample(&logits) as usize] += 1;
        }
        assert!(n[3] < 5 && n[1] > n[2] && n[2] > 1000 && n[0] > 50, "{n:?}");
        let mut top2 = Sampler { temperature: 1.0, top_p: 1.0, top_k: 2, state: 7 };
        assert!((0..500).all(|_| matches!(top2.sample(&logits), 1 | 2)));
        let mut nucleus = Sampler { temperature: 1.0, top_p: 0.5, top_k: 4, state: 7 };
        assert!((0..500).all(|_| nucleus.sample(&logits) == 1));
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
    fn tiny_chat() -> Chat {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("muse-server-tiny-chat-{}-{n}", std::process::id()));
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
    fn tiny() -> Engine {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny_int4");
        let mut muse = Muse::load(std::sync::Arc::new(mtl::Gpu::new().unwrap()), &dir).unwrap();
        muse.chunk = 4;
        let mut e = Engine::new(muse, tiny_chat(), 512, KvType::F32, 2);
        e.min_snapshot = 16;
        e.today = || "2031-01-01".into();
        e
    }

    fn ask(session: &str, messages: &[Value]) -> Value {
        let tools = json!([{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
        json!({"session": session, "messages": messages, "tools": tools, "reasoning_effort": "low",
               "max_tokens": 2, "temperature": 0})
    }

    fn timing(r: &Value, k: &str) -> Value {
        r["timings"][k].clone()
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
    fn a_new_conversation_starts_from_the_system_block() {
        let mut e = tiny();
        let sys = json!({"role": "system", "content": "You read files and answer questions about them."});
        let q1 = vec![sys.clone(), json!({"role": "user", "content": "What is in a.py?"})];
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
        let q2 = vec![sys.clone(), json!({"role": "user", "content": "Is there a test for lru.py?"})];
        let r = e.complete(&ask("a", &q2)).unwrap();
        assert_eq!(timing(&r, "prefix_reason"), "history changed");
        assert_eq!(timing(&r, "snapshot_restored"), json!(block));
        assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], json!(block));
        // and in a new session
        let q3 = vec![sys, json!({"role": "user", "content": "Which file is longest?"})];
        let r = e.complete(&ask("b", &q3)).unwrap();
        assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], json!(block));
        assert!(timing(&r, "snapshot_bytes").as_u64().unwrap() > 0);
    }

    #[test]
    fn no_snapshots_when_turned_off() {
        let mut e = tiny();
        e.max_snapshots = 0;
        let q = |t: &str| vec![json!({"role": "system", "content": "You read files and answer questions about them."}), json!({"role": "user", "content": t})];
        e.complete(&ask("a", &q("What is in a.py?"))).unwrap();
        let r = e.complete(&ask("b", &q("Which file is longest?"))).unwrap();
        assert_eq!(timing(&r, "snapshots_taken"), json!([]));
        assert_eq!(r["usage"]["prompt_tokens_details"]["cached_tokens"], json!(0));
    }
}
