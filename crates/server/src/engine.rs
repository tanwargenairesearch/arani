//! The engine side of the server: sessions, prompts built token-exactly, generation, and the
//! OpenAI-style response. Runs on one thread, which owns the GPU.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chat::{parse_tool_call, tool_result_text, user_text, Chat, Render, NEXT_ASSISTANT};
use muse::{argmax, Cache, DraftCache, Drafter, KvType, Muse, Snapshot, Tap};

/// A prompt that shares at least this many tokens with another session's gets a snapshot there.
const MIN_SNAPSHOT: usize = 256;
const MAX_SNAPSHOTS: usize = 4;

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}
use serde_json::{json, Value};

pub struct Engine {
    pub muse: Muse,
    /// with a drafter, greedy requests decode speculatively, up to draft_k drafts per step
    pub drafter: Option<Drafter>,
    pub draft_k: usize,
    pub chat: Chat,
    pub max_context: usize,
    pub kv: KvType,
    pub max_sessions: usize,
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
/// or user messages: then the prompt is the session's exact `transcript` (the model's own tokens)
/// plus those messages. Otherwise the template renders the whole conversation; the cache still
/// reuses the longest prefix it holds.
pub fn build_prompt(
    chat: &Chat,
    prev: &[Value],
    transcript: &[u32],
    messages: &[Value],
    tools: Option<&Value>,
    effort: &str,
    date: Option<&str>,
) -> Result<(Vec<u32>, bool)> {
    let k = prev.len();
    let continues = k > 0
        && messages.len() > k
        && messages[..k - 1] == prev[..k - 1]
        && same_reply(&prev[k - 1], &messages[k - 1])
        && messages[k..].iter().all(|m| matches!(m["role"].as_str(), Some("tool" | "user")));
    if continues {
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
        return Ok((ids, true));
    }
    let opts = Render { add_generation_prompt: true, reasoning_effort: effort, current_date: date };
    let text = chat.render(&Value::Array(for_template(messages)), tools, &opts)?;
    Ok((chat.encode(&text)?, false))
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
            self.sessions.insert(name.into(), Session { cache, draft, messages: vec![], transcript: vec![], last_used: 0 });
        }
        let s = self.sessions.get_mut(name).unwrap();
        s.last_used = self.clock;
        s
    }

    pub fn complete(&mut self, body: &Value) -> Result<Value> {
        let messages = body["messages"].as_array().context("messages must be an array")?.clone();
        let tools = body.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())).cloned();
        let effort = body["reasoning_effort"].as_str().unwrap_or("high").to_string();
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
        let (ids, continued) = build_prompt(&self.chat, &sess.messages, &sess.transcript, &messages, tools.as_ref(), &effort, None)?;
        if ids.len() + 1 >= self.max_context {
            bail!("context_length_exceeded: the prompt has {} tokens; the server holds {}", ids.len(), self.max_context);
        }
        let max_new = max_tokens.min(self.max_context - ids.len() - 1);
        // Reuse across sessions: start from a snapshot that covers more of the prompt than this
        // session's cache, or, when the prompt shares a long prefix with another session, prefill
        // to its end and snapshot there for the next sessions.
        let own = lcp(&self.sessions[&name].cache.tokens, &ids);
        let snap = self
            .snapshots
            .iter()
            .enumerate()
            .filter(|(_, (s, _))| s.tokens.len() > own && s.tokens.len() < ids.len() && ids.starts_with(&s.tokens))
            .max_by_key(|(_, (s, _))| s.tokens.len())
            .map(|(i, _)| i);
        let shared = self.sessions.iter().filter(|(k, _)| **k != name).map(|(_, s)| lcp(&s.cache.tokens, &ids)).max().unwrap_or(0);
        let snap_at = (snap.is_none() && !continued && shared >= MIN_SNAPSHOT && shared > own).then_some(shared.min(ids.len() - 1));
        let clock = self.clock;
        let muse = &self.muse;
        let drafter = self.drafter.as_ref();
        let sess = self.sessions.get_mut(&name).unwrap();
        let t0 = Instant::now();
        if let Some(i) = snap {
            sess.cache.restore(&self.snapshots[i].0)?;
            self.snapshots[i].1 = clock;
        }
        let mut reused = 0;
        if let Some(p) = snap_at {
            reused = muse.prefill(&mut sess.cache, &ids[..p])?.1;
            if self.snapshots.len() >= MAX_SNAPSHOTS {
                let oldest = (0..self.snapshots.len()).min_by_key(|&i| self.snapshots[i].1).unwrap();
                self.snapshots.remove(oldest);
            }
            self.snapshots.push((sess.cache.snapshot(), clock));
        }
        // the drafter reads the prompt's last window (what its sliding window will see)
        let from = drafter.map_or(0, |d| ids.len().saturating_sub(d.cfg.sliding_window));
        let mut tap = drafter.zip(sess.draft.as_mut()).map(|(d, dc)| d.context(dc, from));
        let (mut logits, r) = muse.prefill_tap(&mut sess.cache, &ids, tap.as_mut().map(|t| t as &mut dyn Tap))?;
        drop(tap);
        if snap_at.is_none() {
            reused = r;
        }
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

    fn render(c: &Chat, m: &[Value], gen: bool) -> String {
        let opts = Render { add_generation_prompt: gen, reasoning_effort: "low", current_date: DATE };
        c.render(&Value::Array(for_template(m)), Some(&tools()), &opts).unwrap()
    }

    /// A first request, the reply as the server returns it (arguments as a JSON string), and the
    /// tokens the model generated for it (as the template would write that reply).
    fn first_turn(c: &Chat) -> (Vec<Value>, Value, Vec<u32>, Vec<u32>) {
        let m1 = vec![json!({"role": "system", "content": "Be brief."}), json!({"role": "user", "content": "go"})];
        let call = json!({"id": "call_1_0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}});
        let reply = json!({"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [call]});
        let head = render(c, &m1, true);
        let full = render(c, &[m1.clone(), vec![reply.clone()]].concat(), false);
        let (ids, cont) = build_prompt(c, &[], &[], &m1, Some(&tools()), "low", DATE).unwrap();
        assert!(!cont);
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
        let (ids2, cont) = build_prompt(&c, &prev, &transcript, &m2, Some(&tools()), "low", DATE).unwrap();
        assert!(cont);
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
            let (ids2, cont) = build_prompt(&c, &prev, &transcript, &m, Some(&tools()), "low", DATE).unwrap();
            assert!(!cont);
            assert_eq!(ids2, c.encode(&render(&c, &m, true)).unwrap());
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
}
