//! The Anthropic Messages format (/v1/messages, /v1/messages/count_tokens), for Claude Code.
//! Requests become the same messages a chat-completions client would send for the conversation, so
//! the model sees the same tokens whichever API carried them:
//! - system text blocks, joined with "\n\n", are the system message;
//! - a user turn's tool_result blocks are tool messages (before the turn's text, as Anthropic
//!   orders them), its text blocks one user message (consecutive ones joined with "\n\n"), its
//!   images the template's image parts;
//! - an assistant turn's thinking blocks are its reasoning_content (joined with "\n"; signatures
//!   are taken and never checked), its text its content, its tool_use blocks its tool_calls;
//! - a system message inside `messages` (Claude Code's notices) stays a system message;
//! - cache_control, anywhere, is dropped.
//!
//! Effort: thinking {type: enabled | adaptive} takes output_config.effort (low, medium, high; max
//! or xhigh is xhigh), else the server's default (high). No thinking, or {type: disabled}, is low:
//! Muse always reasons, low (strength 8) is the least; that reasoning stays in the server's
//! transcript but isn't returned, as the client didn't ask for it.

use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::engine::{effort, Event, Finish, Reply, Request, Setup, DEFAULT_EFFORT};
use crate::reply::Delta;

/// The signature on our thinking blocks. Clients send it back; it is never checked.
pub const SIGNATURE: &str = "muse-rs-unsigned";

pub const PING: &str = "event: ping\ndata: {\"type\": \"ping\"}\n\n";

/// How a response is written for this request.
#[derive(Clone, Debug)]
pub struct Shape {
    /// return the reasoning as thinking blocks
    pub thinking: bool,
    /// the model name the client asked for, echoed back
    pub model: String,
}

fn texts(blocks: &[&Value]) -> Option<String> {
    let t: Vec<&str> = blocks.iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect();
    (!t.is_empty()).then(|| t.join("\n\n"))
}

/// A content value as the template's parts: text blocks (consecutive ones joined with "\n\n"),
/// image blocks as image parts. A lone text is a plain string.
fn parts(content: &Value) -> Value {
    let blocks: Vec<&Value> = match content {
        Value::String(s) => return json!(s),
        Value::Array(a) => a.iter().collect(),
        _ => return json!(""),
    };
    let mut out: Vec<Value> = vec![];
    for b in blocks {
        match b["type"].as_str() {
            Some("text") => {
                let t = b["text"].as_str().unwrap_or("");
                match out.last_mut() {
                    Some(last) if last["type"] == "text" => {
                        let joined = format!("{}\n\n{t}", last["text"].as_str().unwrap_or(""));
                        last["text"] = json!(joined);
                    }
                    _ => out.push(json!({"type": "text", "text": t})),
                }
            }
            Some("image") => out.push(json!({"type": "image", "source": b["source"]})),
            _ => {}
        }
    }
    match out.as_slice() {
        [] => json!(""),
        [one] if one["type"] == "text" => one["text"].clone(),
        _ => Value::Array(out),
    }
}

/// The request in the template's messages, how to write its response, and what it asked for that
/// the server doesn't do.
pub fn request(body: &Value) -> Result<(Request, Shape)> {
    let mut ignored: Vec<String> = vec![];
    let mut messages = vec![];
    let system = match &body["system"] {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => texts(&a.iter().collect::<Vec<_>>()),
        _ => None,
    };
    if let Some(s) = system.filter(|s| !s.is_empty()) {
        messages.push(json!({"role": "system", "content": s}));
    }
    for m in body["messages"].as_array().context("invalid_request: messages must be an array")? {
        let content = &m["content"];
        let blocks: Vec<&Value> = content.as_array().map(|a| a.iter().collect()).unwrap_or_default();
        match m["role"].as_str() {
            Some("user") => {
                for b in blocks.iter().filter(|b| b["type"] == "tool_result") {
                    let mut c = parts(&b["content"]);
                    if b["is_error"] == true {
                        c = match c {
                            Value::String(s) => json!(format!("Error: {s}")),
                            Value::Array(mut a) => {
                                a.insert(0, json!({"type": "text", "text": "Error: "}));
                                Value::Array(a)
                            }
                            other => other,
                        };
                    }
                    messages.push(json!({"role": "tool", "tool_call_id": b["tool_use_id"], "content": c}));
                }
                let rest: Vec<Value> = blocks.iter().filter(|b| b["type"] != "tool_result").map(|b| (*b).clone()).collect();
                if content.is_string() || !rest.is_empty() {
                    let c = if content.is_string() { content.clone() } else { parts(&Value::Array(rest)) };
                    messages.push(json!({"role": "user", "content": c}));
                }
            }
            Some("assistant") => {
                let reasoning: Vec<&str> =
                    blocks.iter().filter(|b| b["type"] == "thinking").filter_map(|b| b["thinking"].as_str()).collect();
                let text = match content {
                    Value::String(s) => s.clone(),
                    _ => blocks
                        .iter()
                        .filter(|b| b["type"] == "text")
                        .filter_map(|b| b["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n"),
                };
                let calls: Vec<Value> = blocks
                    .iter()
                    .filter(|b| b["type"] == "tool_use")
                    .map(|b| json!({"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["input"]}}))
                    .collect();
                let mut a = json!({"role": "assistant", "content": text});
                if !reasoning.is_empty() {
                    a["reasoning_content"] = json!(reasoning.join("\n"));
                }
                if !calls.is_empty() {
                    a["tool_calls"] = json!(calls);
                }
                messages.push(a);
            }
            Some("system") => {
                let c = if content.is_string() { content.clone() } else { json!(texts(&blocks).unwrap_or_default()) };
                messages.push(json!({"role": "system", "content": c}));
            }
            r => bail!("invalid_request: a message's role is user, assistant or system, not {r:?}"),
        }
    }
    let mut tools = vec![];
    for t in body["tools"].as_array().into_iter().flatten() {
        if !matches!(t["type"].as_str(), None | Some("custom")) {
            ignored.push(format!("tools: {}", t["name"].as_str().unwrap_or("?")));
            continue;
        }
        let mut f = Map::new();
        f.insert("name".into(), t["name"].clone());
        if let Some(d) = t.get("description") {
            f.insert("description".into(), d.clone());
        }
        f.insert("parameters".into(), t["input_schema"].clone());
        tools.push(json!({"type": "function", "function": f}));
    }
    let thinking = matches!(body["thinking"]["type"].as_str(), Some("enabled" | "adaptive"));
    let level = match (thinking, &body["output_config"]["effort"]) {
        (false, _) => "low",
        (true, Value::Null) => DEFAULT_EFFORT,
        (true, e) => e
            .as_str()
            .and_then(effort)
            .with_context(|| format!("invalid_request: output_config.effort is low, medium, high or max, not {e}"))?,
    };
    let asked = json!({"thinking": body["thinking"]["type"], "effort": body["output_config"]["effort"]});
    let effort_requested = (!asked["thinking"].is_null() || !asked["effort"].is_null()).then_some(asked);
    if !body["thinking"]["budget_tokens"].is_null() {
        ignored.push("thinking.budget_tokens".into());
    }
    for k in ["tool_choice", "stop_sequences"] {
        if !body[k].is_null() {
            ignored.push(k.into());
        }
    }
    let req = Request {
        messages,
        setup: Setup { tools: (!tools.is_empty()).then(|| json!(tools)), effort: level.to_string() },
        effort_requested,
        max_tokens: body["max_tokens"].as_u64().unwrap_or(4096) as usize,
        temperature: body["temperature"].as_f64().unwrap_or(1.0) as f32,
        top_p: body["top_p"].as_f64().unwrap_or(0.95) as f32,
        top_k: body["top_k"].as_u64().unwrap_or(64) as usize,
        // not in Anthropic's API: an extension, so timings.seed can be sent back here too
        seed: body["seed"].as_u64(),
        session: None,
        ignored,
        id_prefix: "toolu_",
        received: Instant::now(),
    };
    let model = body["model"].as_str().unwrap_or(crate::openai::MODEL).to_string();
    Ok((req, Shape { thinking, model }))
}

fn stop_reason(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "end_turn",
        Finish::Length => "max_tokens",
        Finish::ToolCalls => "tool_use",
    }
}

/// Anthropic's split: input_tokens leaves out what came from the cache.
fn usage(prompt: usize, cached: usize, output: usize) -> Value {
    json!({"input_tokens": prompt - cached, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached, "output_tokens": output})
}

pub fn response(r: &Reply, shape: &Shape) -> Value {
    let mut content = vec![];
    if shape.thinking && !r.reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": r.reasoning, "signature": SIGNATURE}));
    }
    if !r.content.is_empty() {
        content.push(json!({"type": "text", "text": r.content}));
    }
    for c in &r.calls {
        content.push(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}));
    }
    json!({
        "id": format!("msg_{}", r.n),
        "type": "message",
        "role": "assistant",
        "model": shape.model,
        "content": content,
        "stop_reason": stop_reason(r.finish),
        "stop_sequence": null,
        "usage": usage(r.prompt_tokens, r.cached, r.completion_tokens),
        "timings": r.timings,
    })
}

/// The status and body of an error. A prompt over the context gets Anthropic's own wording, which
/// Claude Code answers by compacting.
pub fn error(e: &str) -> (u16, Value) {
    let (status, kind, message) = if let Some(m) = e.strip_prefix("context_length_exceeded: ") {
        (400, "invalid_request_error", m)
    } else if let Some(m) = e.strip_prefix("invalid_request: ") {
        (400, "invalid_request_error", m)
    } else {
        (500, "api_error", e)
    };
    (status, json!({"type": "error", "error": {"type": kind, "message": message}}))
}

/// POST /v1/messages/count_tokens: the request's prompt as rendered afresh with today's date.
pub fn count_tokens(body: &Value, chat: &chat::Chat, today: &str) -> Result<Value> {
    let (req, _) = request(body)?;
    let ids = crate::engine::render_ids(chat, &req.messages, &req.setup, Some(today))?;
    Ok(json!({"input_tokens": ids.len()}))
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Block {
    Thinking,
    Text,
}

/// One streamed response's events: message_start, then content blocks as the reply's pieces come,
/// then message_delta and message_stop.
pub struct Stream {
    id: String,
    shape: Shape,
    open: Option<Block>,
    /// the next block's index
    next: usize,
    /// a block of this kind was closed: the reply builder starts the next one's text with the
    /// "\n" that joins them, which the client's own join (of the blocks it sends back) adds again
    seen_thinking: bool,
    seen_text: bool,
}

fn event(name: &str, data: Value) -> String {
    format!("event: {name}\ndata: {data}\n\n")
}

impl Stream {
    pub fn new(id: String, shape: Shape) -> Self {
        Self { id, shape, open: None, next: 0, seen_thinking: false, seen_text: false }
    }

    fn close(&mut self, out: &mut Vec<String>) {
        if let Some(b) = self.open.take() {
            let i = self.next - 1;
            if b == Block::Thinking {
                self.seen_thinking = true;
                out.push(event(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i,
                    "delta": {"type": "signature_delta", "signature": SIGNATURE}}),
                ));
            } else {
                self.seen_text = true;
            }
            out.push(event("content_block_stop", json!({"type": "content_block_stop", "index": i})));
        }
    }

    fn start(&mut self, block: Value, out: &mut Vec<String>) -> usize {
        self.close(out);
        let i = self.next;
        self.next += 1;
        out.push(event("content_block_start", json!({"type": "content_block_start", "index": i, "content_block": block})));
        i
    }

    /// Text for a thinking or text block: into the open one, or a new one (without the joining
    /// "\n" when it follows a closed block of its kind).
    fn text(&mut self, kind: Block, s: &str, out: &mut Vec<String>) {
        let mut s = s;
        if self.open != Some(kind) {
            let seen = if kind == Block::Thinking { &mut self.seen_thinking } else { &mut self.seen_text };
            if *seen {
                s = s.strip_prefix('\n').unwrap_or(s);
                *seen = false;
            }
            if s.is_empty() {
                return;
            }
            let block = match kind {
                Block::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
                Block::Text => json!({"type": "text", "text": ""}),
            };
            self.start(block, out);
            self.open = Some(kind);
        }
        let delta = match kind {
            Block::Thinking => json!({"type": "thinking_delta", "thinking": s}),
            Block::Text => json!({"type": "text_delta", "text": s}),
        };
        out.push(event("content_block_delta", json!({"type": "content_block_delta", "index": self.next - 1, "delta": delta})));
    }

    pub fn event(&mut self, e: &Event) -> Vec<String> {
        let mut out = vec![];
        match e {
            Event::Started { prompt_tokens, cached } => {
                let message = json!({"id": self.id, "type": "message", "role": "assistant", "model": self.shape.model,
                    "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage(*prompt_tokens, *cached, 0)});
                out.push(event("message_start", json!({"type": "message_start", "message": message})));
                out.push(PING.to_string());
            }
            Event::Delta(Delta::Reasoning(s)) => {
                if self.shape.thinking {
                    self.text(Block::Thinking, s, &mut out);
                }
            }
            Event::Delta(Delta::Content(s)) => self.text(Block::Text, s, &mut out),
            Event::Delta(Delta::ToolCall(c)) => {
                let i = self.start(json!({"type": "tool_use", "id": c.id, "name": c.name, "input": {}}), &mut out);
                out.push(event(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i,
                    "delta": {"type": "input_json_delta", "partial_json": c.arguments.to_string()}}),
                ));
                out.push(event("content_block_stop", json!({"type": "content_block_stop", "index": i})));
            }
        }
        out
    }

    pub fn done(&mut self, r: &Reply) -> Vec<String> {
        let mut out = vec![];
        self.close(&mut out);
        out.push(event(
            "message_delta",
            json!({"type": "message_delta",
            "delta": {"stop_reason": stop_reason(r.finish), "stop_sequence": null},
            "usage": {"output_tokens": r.completion_tokens}, "timings": r.timings}),
        ));
        out.push(event("message_stop", json!({"type": "message_stop"})));
        out
    }

    pub fn error(&mut self, e: &str) -> Vec<String> {
        vec![event("error", error(e).1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::{chat, tiny};
    use crate::engine::{build_prompt, Engine};
    use crate::reply::Call;

    fn tool() -> Value {
        json!({"name": "read_file", "description": "Read a file.",
               "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
               "cache_control": {"type": "ephemeral"}})
    }

    /// A Claude Code-shaped conversation: system blocks, a thinking block with its signature,
    /// tool_use and tool_result, a notice mid-conversation, cache_control on everything.
    fn claude_code() -> Value {
        let cc = json!({"type": "ephemeral"});
        json!({
            "model": "claude-haiku-4-5", "max_tokens": 32000, "stream": true,
            "thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"},
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1"},
                       {"type": "text", "text": "You are a coding agent.", "cache_control": cc}],
            "tools": [tool(), {"type": "web_search_20250305", "name": "web_search"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "<system-reminder>Be careful.</system-reminder>"},
                                             {"type": "text", "text": "Fix a.py", "cache_control": cc}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "Read it first.", "signature": "EqQBCkYIBhgCKkB..."},
                    {"type": "text", "text": "Reading."},
                    {"type": "tool_use", "id": "toolu_1_0", "name": "read_file", "input": {"path": "a.py"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1_0", "content": [{"type": "text", "text": "x = 1"}], "cache_control": cc},
                    {"type": "text", "text": "Also check b.py"}]},
                {"role": "system", "content": "a.py changed on disk."},
            ],
        })
    }

    /// The same conversation as a chat-completions client sends it.
    fn twin() -> Value {
        json!({
            "reasoning_effort": "medium",
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
            "messages": [
                {"role": "system", "content": "x-anthropic-billing-header: cc_version=2.1\n\nYou are a coding agent."},
                {"role": "user", "content": "<system-reminder>Be careful.</system-reminder>\n\nFix a.py"},
                {"role": "assistant", "content": "Reading.", "reasoning_content": "Read it first.",
                 "tool_calls": [{"id": "toolu_1_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}]},
                {"role": "tool", "tool_call_id": "toolu_1_0", "content": "x = 1"},
                {"role": "user", "content": "Also check b.py"},
                {"role": "system", "content": "a.py changed on disk."},
            ],
        })
    }

    #[test]
    fn a_messages_request_is_its_chat_completions_twin() {
        let (req, shape) = request(&claude_code()).unwrap();
        let other = crate::openai::request(&twin()).unwrap();
        assert_eq!(req.setup, other.setup);
        assert_eq!((shape.thinking, shape.model.as_str()), (true, "claude-haiku-4-5"));
        assert_eq!(req.ignored, ["tools: web_search"]);
        assert_eq!(req.effort_requested, Some(json!({"thinking": "adaptive", "effort": "medium"})));
        let Some(c) = chat() else { return };
        let date = Some("2026-12-20");
        let ids = |r: &Request| build_prompt(&c, &[], &[], 0, &r.setup, &r.messages, &r.setup, date, false).unwrap().0;
        assert_eq!(ids(&req), ids(&other), "the same tokens either way");
        assert!(!c.decode(&ids(&req)).unwrap().contains("ephemeral"));
    }

    #[test]
    fn thinking_settings_name_the_effort() {
        let effort_of = |extra: Value| {
            let mut b = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9});
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            request(&b).map(|(r, s)| (r.setup.effort, s.thinking))
        };
        let cases = [
            (json!({}), ("low", false)),
            (json!({"thinking": {"type": "disabled"}}), ("low", false)),
            (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), (DEFAULT_EFFORT, true)),
            (json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "medium"}}), ("medium", true)),
            (json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}}), ("xhigh", true)),
            (json!({"output_config": {"effort": "high"}}), ("low", false)),
        ];
        for (extra, (want, thinking)) in cases {
            let (got, t) = effort_of(extra.clone()).unwrap();
            assert_eq!((got.as_str(), t), (want, thinking), "{extra}");
        }
        let e = format!(
            "{:#}",
            effort_of(json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "huge"}})).unwrap_err()
        );
        assert_eq!(error(&e).0, 400, "{e}");
    }

    #[test]
    fn tool_results_with_errors_and_images() {
        let body = json!({"max_tokens": 9, "messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "boom", "is_error": true},
            {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": "shot:"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]}]}]});
        let (req, _) = request(&body).unwrap();
        assert_eq!(req.messages.len(), 2, "no empty user message after the results");
        assert_eq!(req.messages[0]["content"], "Error: boom");
        assert_eq!(req.messages[1]["content"][1]["type"], "image");
    }

    #[test]
    fn an_overlong_prompt_reads_as_anthropic_writes_it() {
        let (status, v) = error("context_length_exceeded: prompt is too long: 70000 tokens > 65536 maximum");
        assert_eq!((status, v["error"]["type"].as_str()), (400, Some("invalid_request_error")));
        assert!(v["error"]["message"].as_str().unwrap().starts_with("prompt is too long"));
    }

    /// The events' blocks put together and sent back, as Claude Code does.
    fn replay(events: &[String]) -> (Value, Vec<&'static str>) {
        let mut blocks: Vec<Value> = vec![];
        let mut names = vec![];
        for e in events {
            let (name, data) = e.trim_end().split_once('\n').unwrap();
            let name = name.strip_prefix("event: ").unwrap();
            let v: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            names.push(match name {
                "message_start" => "message_start",
                "ping" => "ping",
                "content_block_start" => "start",
                "content_block_delta" => "delta",
                "content_block_stop" => "stop",
                "message_delta" => "message_delta",
                "message_stop" => "message_stop",
                _ => "other",
            });
            match name {
                "content_block_start" => {
                    assert_eq!(v["index"], json!(blocks.len()));
                    blocks.push(v["content_block"].clone());
                }
                "content_block_delta" => {
                    let b = &mut blocks[v["index"].as_u64().unwrap() as usize];
                    let d = &v["delta"];
                    match d["type"].as_str().unwrap() {
                        "thinking_delta" => {
                            b["thinking"] =
                                json!(format!("{}{}", b["thinking"].as_str().unwrap(), d["thinking"].as_str().unwrap()))
                        }
                        "text_delta" => {
                            b["text"] = json!(format!("{}{}", b["text"].as_str().unwrap(), d["text"].as_str().unwrap()))
                        }
                        "signature_delta" => b["signature"] = d["signature"].clone(),
                        "input_json_delta" => b["input"] = serde_json::from_str(d["partial_json"].as_str().unwrap()).unwrap(),
                        t => panic!("delta {t}"),
                    }
                }
                _ => {}
            }
        }
        (json!({"role": "assistant", "content": blocks}), names)
    }

    #[test]
    fn interleaved_blocks_come_back_as_the_reply() {
        // reasoning, a call, more reasoning, a call, then text: the blocks a client sends back
        // turn into the same reply the session keeps
        let shape = Shape { thinking: true, model: "m".into() };
        let mut s = Stream::new("msg_1".into(), shape.clone());
        let call = |i: usize, p: &str| Call {
            index: i,
            id: format!("toolu_1_{i}"),
            name: "read_file".into(),
            arguments: json!({"path": p}),
            error: None,
        };
        let deltas = [
            Delta::Reasoning("Two files.".into()),
            Delta::Content("Reading.".into()),
            Delta::ToolCall(call(0, "a.py")),
            Delta::Reasoning("\n".into()),
            Delta::Reasoning("\nAnd b.".into()),
            Delta::ToolCall(call(1, "b.py")),
            Delta::Content("\n".into()),
            Delta::Content("Done.".into()),
        ];
        let mut events = s.event(&Event::Started { prompt_tokens: 10, cached: 4 });
        for d in &deltas {
            events.extend(s.event(&Event::Delta(d.clone())));
        }
        let reply = Reply {
            n: 1,
            reasoning: "Two files.\n\nAnd b.".into(),
            content: "Reading.\nDone.".into(),
            calls: vec![call(0, "a.py"), call(1, "b.py")],
            finish: Finish::ToolCalls,
            prompt_tokens: 10,
            cached: 4,
            completion_tokens: 30,
            timings: json!({}),
        };
        events.extend(s.done(&reply));
        let (sent_back, names) = replay(&events);
        assert_eq!(names[..2], ["message_start", "ping"]);
        assert_eq!(names[names.len() - 2..], ["message_delta", "message_stop"]);
        let body = json!({"max_tokens": 9, "messages": [{"role": "user", "content": "go"}, sent_back]});
        let (req, _) = request(&body).unwrap();
        let mut ours = reply.message();
        for c in ours["tool_calls"].as_array_mut().unwrap() {
            c["function"]["arguments"] = serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap();
        }
        assert_eq!(req.messages[1], ours);
        // and the non-streamed response's blocks come back the same
        let (req2, _) = request(&json!({"max_tokens": 9, "messages": [{"role": "user", "content": "go"},
            {"role": "assistant", "content": response(&reply, &shape)["content"]}]}))
        .unwrap();
        assert_eq!(req2.messages[1], ours);
    }

    #[test]
    fn a_streamed_messages_reply_continues_the_session() {
        let mut e: Engine = tiny();
        let body = json!({"max_tokens": 6, "temperature": 0, "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
                          "system": "You read files.", "tools": [tool()],
                          "messages": [{"role": "user", "content": "What is in a.py?"}]});
        let (req, shape) = request(&body).unwrap();
        let mut s = Stream::new("msg_s0".into(), shape);
        let mut events = vec![];
        let reply = e.run(&req, &mut |ev| {
            events.extend(s.event(&ev));
            true
        }, &|| true);
        events.extend(s.done(&reply.unwrap()));
        let (sent_back, _) = replay(&events);
        let mut next = body.clone();
        next["messages"].as_array_mut().unwrap().extend([sent_back, json!({"role": "user", "content": "go on"})]);
        let (req2, _) = request(&next).unwrap();
        let r = e.run(&req2, &mut |_| true, &|| true).unwrap();
        assert_eq!(r.timings["route"], "continues");
        assert_eq!(r.timings["prefix_reason"], "continued");
    }

    #[test]
    fn the_commentary_edge_case_renders_as_its_twin() {
        // commentary, a call, then an answer: the content keeps both. Streamed as two text blocks
        // around the tool_use, sent back, it renders the tokens its chat-completions twin does
        let call =
            Call { index: 0, id: "toolu_2_0".into(), name: "read_file".into(), arguments: json!({"path": "a.py"}), error: None };
        let reply = Reply {
            n: 2,
            reasoning: String::new(),
            content: "Reading.\nDone.".into(),
            calls: vec![call.clone()],
            finish: Finish::ToolCalls,
            prompt_tokens: 10,
            cached: 0,
            completion_tokens: 20,
            timings: json!({}),
        };
        let mut s = Stream::new("msg_2".into(), Shape { thinking: true, model: "m".into() });
        let mut events = s.event(&Event::Started { prompt_tokens: 10, cached: 0 });
        for d in [
            Delta::Content("Reading.".into()),
            Delta::ToolCall(call),
            Delta::Content("\n".into()),
            Delta::Content("Done.".into()),
        ] {
            events.extend(s.event(&Event::Delta(d)));
        }
        events.extend(s.done(&reply));
        let (sent_back, _) = replay(&events);
        assert_eq!(sent_back["content"].as_array().unwrap().len(), 3, "text, tool_use, text");
        let tools = json!([{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]);
        let body = json!({"max_tokens": 9, "tools": [tool()], "thinking": {"type": "adaptive"}, "output_config": {"effort": "low"},
            "messages": [{"role": "user", "content": "go"}, sent_back,
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2_0", "content": "x = 1"}]}]});
        let twin = json!({"reasoning_effort": "low", "tools": tools,
            "messages": [{"role": "user", "content": "go"}, reply.message(),
                         {"role": "tool", "tool_call_id": "toolu_2_0", "content": "x = 1"}]});
        let (req, _) = request(&body).unwrap();
        let other = crate::openai::request(&twin).unwrap();
        assert_eq!(req.messages[1]["content"], "Reading.\nDone.");
        let Some(c) = chat() else { return };
        let date = Some("2026-12-20");
        let ids = |r: &Request| build_prompt(&c, &[], &[], 0, &r.setup, &r.messages, &r.setup, date, false).unwrap().0;
        assert_eq!(ids(&req), ids(&other));
    }
}
