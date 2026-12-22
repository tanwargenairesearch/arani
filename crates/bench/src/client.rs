//! A blocking client for OpenAI-style chat servers: arani-server, llama.cpp, vLLM, SGLang, LM Studio.

use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde_json::{json, Map, Value};

pub struct Client {
    /// e.g. http://127.0.0.1:8080/v1
    pub url: String,
    pub model: String,
    key: Option<String>,
    http: ureq::Agent,
    /// fields added to every request: temperature, reasoning_effort, ...
    pub extra: Map<String, Value>,
    /// send arani-server's "session" field, so each run keeps its own cache and transcript
    pub sessions: bool,
}

/// One response, with what the server says about its work.
#[derive(Clone, Debug)]
pub struct Reply {
    pub message: Value,
    pub finish: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// prompt tokens taken from the server's cache, when it says
    pub cached_tokens: Option<usize>,
    pub wall_s: f64,
    /// time to the first token, and decoding the rest, when the server reports them
    /// (arani-server and llama.cpp: "timings")
    pub prefill_s: Option<f64>,
    pub decode_s: Option<f64>,
    pub kv_bytes: Option<u64>,
    /// the server's "timings" as sent (arani-server: prefix_reason, snapshots, ...), or null
    pub timings: Value,
}

impl Reply {
    /// time to the first token: the server's figure, else the whole request
    pub fn first_token_s(&self) -> f64 {
        self.prefill_s.unwrap_or(self.wall_s)
    }
    pub fn prefilled(&self) -> usize {
        self.prompt_tokens - self.cached_tokens.unwrap_or(0).min(self.prompt_tokens)
    }
    pub fn decode_tok_s(&self) -> Option<f64> {
        self.decode_s.filter(|&s| s > 0.0).map(|s| self.completion_tokens.saturating_sub(1) as f64 / s)
    }
}

pub enum Outcome {
    Reply(Reply),
    /// the server refused the prompt as too long
    ContextFull(String),
}

impl Client {
    pub fn new(url: &str, model: &str, key: Option<String>) -> Self {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(4 * 3600)))
            .build();
        Self {
            url: url.trim_end_matches('/').to_string(),
            model: model.into(),
            key,
            http: ureq::Agent::new_with_config(config),
            extra: Map::new(),
            sessions: true,
        }
    }

    pub fn chat(&self, messages: &[Value], tools: &[Value], max_tokens: usize, session: &str) -> Result<Outcome> {
        let mut body = json!({"model": self.model, "messages": messages, "max_tokens": max_tokens});
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        if self.sessions {
            body["session"] = json!(session);
        }
        for (k, v) in &self.extra {
            body[k] = v.clone();
        }
        self.post(&body)
    }

    /// Sends a request body as it is (a recorded one, say).
    pub fn post(&self, body: &Value) -> Result<Outcome> {
        let t0 = Instant::now();
        let mut req = self.http.post(format!("{}/chat/completions", self.url)).header("Content-Type", "application/json");
        if let Some(k) = &self.key {
            req = req.header("Authorization", format!("Bearer {k}"));
        }
        let mut resp = req.send_json(body)?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().with_config().limit(256 << 20).read_to_string()?;
        let wall_s = t0.elapsed().as_secs_f64();
        if status != 200 {
            let low = text.to_lowercase();
            if (400..500).contains(&status) && low.contains("context") && ["length", "exceed", "too long", "maximum"].iter().any(|w| low.contains(w)) {
                return Ok(Outcome::ContextFull(text));
            }
            bail!("HTTP {status}: {}", text.chars().take(600).collect::<String>());
        }
        let v: Value = serde_json::from_str(&text)?;
        let usage = &v["usage"];
        let timings = &v["timings"];
        let n = |x: &Value| x.as_u64().map(|x| x as usize);
        Ok(Outcome::Reply(Reply {
            message: v["choices"][0]["message"].clone(),
            finish: v["choices"][0]["finish_reason"].as_str().unwrap_or("").to_string(),
            prompt_tokens: n(&usage["prompt_tokens"]).unwrap_or(0),
            completion_tokens: n(&usage["completion_tokens"]).unwrap_or(0),
            cached_tokens: n(&usage["prompt_tokens_details"]["cached_tokens"]).or(n(&timings["cache_n"])),
            wall_s,
            prefill_s: timings["prompt_ms"].as_f64().map(|ms| ms / 1e3),
            decode_s: timings["predicted_ms"].as_f64().map(|ms| ms / 1e3),
            kv_bytes: timings["kv_bytes"].as_u64(),
            timings: timings.clone(),
        }))
    }
}

/// A message's text: a string, or the text parts of a list.
pub fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}
