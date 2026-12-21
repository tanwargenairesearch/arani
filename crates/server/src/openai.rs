//! The OpenAI chat-completions format: a request body in, a response or its server-sent events
//! out. Streams carry what non-streaming responses carry: reasoning_content and content deltas,
//! each tool call whole in one delta, and the timings on the last chunk (as llama.cpp puts them).

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::engine::{Event, Finish, Reply, Request, Setup};
use crate::reply::Delta;

pub const MODEL: &str = "muse-glimmer-1.5";

/// A comment line: clients ignore it, and it keeps an idle connection open during a long prefill.
pub const KEEPALIVE: &str = ": keepalive\n\n";

/// Request fields that would change the reply if the server acted on them; it doesn't, and says
/// so in timings.ignored.
const IGNORED: [&str; 8] = [
    "tool_choice",
    "parallel_tool_calls",
    "stop",
    "response_format",
    "logit_bias",
    "presence_penalty",
    "frequency_penalty",
    "logprobs",
];

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub fn request(body: &Value) -> Result<Request> {
    let messages = body["messages"].as_array().context("invalid_request: messages must be an array")?.clone();
    if body["n"].as_u64().is_some_and(|n| n > 1) {
        bail!("invalid_request: one choice per request (n = 1)");
    }
    Ok(Request {
        messages,
        setup: Setup::of(body)?,
        effort_requested: Setup::requested(body).cloned(),
        max_tokens: body["max_tokens"].as_u64().or(body["max_completion_tokens"].as_u64()).unwrap_or(4096) as usize,
        temperature: body["temperature"].as_f64().unwrap_or(1.0) as f32,
        top_p: body["top_p"].as_f64().unwrap_or(0.95) as f32,
        top_k: body["top_k"].as_u64().unwrap_or(64) as usize,
        seed: body["seed"].as_u64(),
        session: body["session"].as_str().map(String::from),
        ignored: IGNORED.iter().filter(|k| !body[**k].is_null()).map(|k| k.to_string()).collect(),
        id_prefix: "call_",
        received: Instant::now(),
    })
}

pub fn finish(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
        Finish::ToolCalls => "tool_calls",
    }
}

fn usage(r: &Reply) -> Value {
    json!({
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "total_tokens": r.prompt_tokens + r.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": r.cached},
    })
}

pub fn response(r: &Reply) -> Value {
    json!({
        "id": format!("chatcmpl-{}", r.n),
        "object": "chat.completion",
        "created": now(),
        "model": MODEL,
        "choices": [{"index": 0, "message": r.message(), "finish_reason": finish(r.finish)}],
        "usage": usage(r),
        "timings": r.timings,
    })
}

/// The status and body of an error: 400 for what the client can fix, 500 otherwise.
pub fn error(e: &str) -> (u16, Value) {
    let client = ["invalid_request", "context_length_exceeded"].iter().any(|p| e.starts_with(p));
    let kind = if client { "invalid_request_error" } else { "server_error" };
    (if client { 400 } else { 500 }, json!({"error": {"message": e, "type": kind}}))
}

/// One streamed response's chunks.
pub struct Stream {
    id: String,
    created: u64,
    include_usage: bool,
}

impl Stream {
    pub fn new(id: String, include_usage: bool) -> Self {
        Self { id, created: now(), include_usage }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": MODEL,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    }

    fn data(v: &Value) -> String {
        format!("data: {v}\n\n")
    }

    pub fn event(&mut self, e: &Event) -> Vec<String> {
        let delta = match e {
            Event::Started { .. } => json!({"role": "assistant", "content": ""}),
            Event::Delta(Delta::Reasoning(s)) => json!({"reasoning_content": s}),
            Event::Delta(Delta::Content(s)) => json!({"content": s}),
            Event::Delta(Delta::ToolCall(c)) => {
                let mut call = json!({"index": c.index, "id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": c.arguments.to_string()}});
                if let Some(err) = &c.error {
                    call["x_error"] = json!(err);
                }
                json!({"tool_calls": [call]})
            }
        };
        vec![Self::data(&self.chunk(delta, None))]
    }

    /// The last chunk, with the finish reason and the timings; the usage chunk if asked for.
    pub fn done(&mut self, r: &Reply) -> Vec<String> {
        let mut last = self.chunk(json!({}), Some(finish(r.finish)));
        last["timings"] = r.timings.clone();
        let mut out = vec![Self::data(&last)];
        if self.include_usage {
            let u = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": MODEL,
                           "choices": [], "usage": usage(r)});
            out.push(Self::data(&u));
        }
        out.push("data: [DONE]\n\n".into());
        out
    }

    pub fn error(&mut self, e: &str) -> Vec<String> {
        vec![Self::data(&error(e).1), "data: [DONE]\n\n".into()]
    }
}

/// GET /v1/models, in OpenAI's shape and Anthropic's at once (one entry, both sets of fields).
pub fn models(max_context: usize) -> Value {
    let m = json!({"id": MODEL, "object": "model", "created": 0, "owned_by": "muse-rs",
                   "type": "model", "display_name": "Muse Glimmer 1.5 30B (INT4, muse-rs)", "created_at": "2026-01-01T00:00:00Z",
                   "context_length": max_context});
    json!({"object": "list", "data": [m], "has_more": false, "first_id": MODEL, "last_id": MODEL})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::tiny;
    use crate::reply::Call;

    fn body(stream: bool) -> Value {
        json!({"messages": [{"role": "system", "content": "You read files."}, {"role": "user", "content": "What is in a.py?"}],
               "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
               "session": "s", "reasoning_effort": "low", "max_tokens": 6, "temperature": 0, "stream": stream})
    }

    #[test]
    fn a_request_reads_the_fields_clients_send() {
        let r = request(&json!({"messages": [], "max_completion_tokens": 9, "tool_choice": "auto", "stop": ["x"],
                                "reasoning": {"effort": "none"}}))
        .unwrap();
        assert_eq!((r.max_tokens, r.setup.effort.as_str(), r.session), (9, "low", None));
        assert_eq!(r.effort_requested, Some(json!("none")));
        assert_eq!(r.ignored, ["tool_choice", "stop"]);
        for bad in [json!({"messages": "hi"}), json!({"messages": [], "n": 2})] {
            let e = format!("{:#}", request(&bad).unwrap_err());
            assert_eq!(error(&e).0, 400, "{e}");
        }
    }

    #[test]
    fn a_tool_call_streams_whole() {
        let mut s = Stream::new("chatcmpl-x".into(), true);
        let c =
            Call { index: 0, id: "call_1_0".into(), name: "read_file".into(), arguments: json!({"path": "a.py"}), error: None };
        let out = s.event(&Event::Delta(Delta::ToolCall(c)));
        let v: Value = serde_json::from_str(out[0].strip_prefix("data: ").unwrap().trim()).unwrap();
        assert_eq!(v["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"], "{\"path\":\"a.py\"}");
        assert_eq!(v["choices"][0]["delta"]["tool_calls"][0]["id"], "call_1_0");
    }

    /// The chunks' deltas, put together as a client does.
    fn assemble(chunks: &[String]) -> (Value, Value, Option<Value>) {
        let (mut reasoning, mut content, mut calls, mut finish, mut usage) =
            (String::new(), String::new(), vec![], Value::Null, None);
        assert_eq!(chunks.last().unwrap(), "data: [DONE]\n\n");
        for c in &chunks[..chunks.len() - 1] {
            let v: Value = serde_json::from_str(c.strip_prefix("data: ").unwrap().trim()).unwrap();
            if v["usage"].is_object() {
                usage = Some(v["usage"].clone());
                continue;
            }
            let ch = &v["choices"][0];
            reasoning += ch["delta"]["reasoning_content"].as_str().unwrap_or("");
            content += ch["delta"]["content"].as_str().unwrap_or("");
            for t in ch["delta"]["tool_calls"].as_array().into_iter().flatten() {
                calls.push(json!({"id": t["id"], "type": "function", "function": t["function"]}));
            }
            if !ch["finish_reason"].is_null() {
                finish = ch["finish_reason"].clone();
            }
        }
        let mut m = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            m["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            m["tool_calls"] = json!(calls);
        }
        (m, finish, usage)
    }

    #[test]
    fn a_streamed_reply_is_the_reply() {
        // the same request, streamed and not, in two engines: the same message, and the next
        // turn continues the transcript either way
        let mut plain = tiny();
        let whole = plain.complete(&body(false)).unwrap();
        let mut e = tiny();
        let req = request(&body(true)).unwrap();
        let mut s = Stream::new("chatcmpl-s0".into(), true);
        let mut chunks = vec![];
        let reply = e.run(&req, &mut |ev| {
            chunks.extend(s.event(&ev));
            true
        }, &|| true);
        let reply = reply.unwrap();
        chunks.extend(s.done(&reply));
        let (m, finish, usage) = assemble(&chunks);
        let mut want = whole["choices"][0]["message"].clone();
        if let Some(calls) = want.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for c in calls {
                c.as_object_mut().unwrap().remove("x_error");
            }
        }
        assert_eq!(m, want);
        assert_eq!(finish, whole["choices"][0]["finish_reason"]);
        assert_eq!(usage.unwrap(), whole["usage"]);
        let mut next = body(false);
        next["messages"].as_array_mut().unwrap().extend([m, json!({"role": "user", "content": "go on"})]);
        let r = e.complete(&next).unwrap();
        assert_eq!(r["timings"]["prefix_reason"], "continued");
    }

    #[test]
    fn the_chunks_add_up_to_the_reply() {
        // reasoning in two messages (the builder sends the "\n" between them), a call, text
        let c =
            Call { index: 0, id: "call_3_0".into(), name: "read_file".into(), arguments: json!({"path": "a.py"}), error: None };
        let reply = Reply {
            n: 3,
            reasoning: "One.\nTwo.".into(),
            content: "Done.".into(),
            calls: vec![c.clone()],
            finish: Finish::ToolCalls,
            prompt_tokens: 10,
            cached: 4,
            completion_tokens: 20,
            timings: json!({}),
        };
        let deltas = [
            Delta::Reasoning("One.".into()),
            Delta::Reasoning("\n".into()),
            Delta::Reasoning("Two.".into()),
            Delta::ToolCall(c),
            Delta::Content("Done.".into()),
        ];
        let mut s = Stream::new("chatcmpl-s1".into(), false);
        let mut chunks = s.event(&Event::Started { prompt_tokens: 10, cached: 4 });
        for d in deltas {
            chunks.extend(s.event(&Event::Delta(d)));
        }
        chunks.extend(s.done(&reply));
        let (m, finish, usage) = assemble(&chunks);
        assert_eq!(m, reply.message());
        assert_eq!((finish, usage), (json!("tool_calls"), None));
    }
}
