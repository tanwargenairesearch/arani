//! The agent loop over HTTP: ask the server, run the tool calls it returns, send the results back,
//! until it answers the user. Messages go back exactly as the server returned them, so a server that
//! keeps transcripts (arani-server) only prefills what is new.

use anyhow::Result;
use serde_json::{json, Value};

use crate::client::{text_of, Client, Outcome, Reply};
use crate::workspace::Workspace;

pub const DEFAULT_SYSTEM: &str = "You are a coding agent working in a repository through the tools below. Look at the \
files before you answer, and quote what you find. When you are done, answer the user.";

pub struct Step {
    pub reply: Reply,
    pub tool_calls: Vec<String>,
    pub errors: usize,
}

pub struct Run {
    pub answer: Option<String>,
    /// answer | max_steps | max_tokens | context_full
    pub stop: &'static str,
    pub steps: Vec<Step>,
    pub messages: Vec<Value>,
}

impl Run {
    pub fn final_context(&self) -> usize {
        self.steps.last().map_or(0, |s| s.reply.prompt_tokens + s.reply.completion_tokens)
    }
    pub fn errors(&self) -> usize {
        self.steps.iter().map(|s| s.errors).sum()
    }
    /// share of all prompt tokens the server took from its cache
    pub fn cached_fraction(&self) -> Option<f64> {
        let prompt: usize = self.steps.iter().map(|s| s.reply.prompt_tokens).sum();
        let cached: Option<usize> = self.steps.iter().map(|s| s.reply.cached_tokens).sum();
        cached.map(|c| c as f64 / prompt.max(1) as f64)
    }
    pub fn mean_first_token_s(&self) -> f64 {
        self.steps.iter().map(|s| s.reply.first_token_s()).sum::<f64>() / self.steps.len().max(1) as f64
    }
    pub fn decode_tok_s(&self) -> Option<f64> {
        let secs: Option<f64> = self.steps.iter().map(|s| s.reply.decode_s).sum();
        let toks: usize = self.steps.iter().map(|s| s.reply.completion_tokens.saturating_sub(1)).sum();
        secs.filter(|&s| s > 0.0).map(|s| toks as f64 / s)
    }
}

pub struct Agent<'a> {
    pub client: &'a Client,
    pub ws: &'a Workspace,
    pub system: String,
    pub max_tokens: usize,
    pub max_steps: usize,
    pub session: String,
    pub verbose: bool,
}

impl Agent<'_> {
    pub fn run(&self, task: &str) -> Result<Run> {
        let tools = self.ws.schemas();
        let mut messages = vec![json!({"role": "system", "content": self.system}), json!({"role": "user", "content": task})];
        let mut steps: Vec<Step> = vec![];
        let done = |answer, stop, steps, messages| Ok(Run { answer, stop, steps, messages });
        for _ in 0..self.max_steps {
            let reply = match self.client.chat(&messages, &tools, self.max_tokens, &self.session)? {
                Outcome::ContextFull(_) => return done(None, "context_full", steps, messages),
                Outcome::Reply(r) => r,
            };
            let msg = reply.message.clone();
            messages.push(msg.clone());
            let calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
            let mut step = Step { reply, tool_calls: vec![], errors: 0 };
            if step.reply.finish == "length" {
                self.report(&step, &[]);
                steps.push(step);
                return done(None, "max_tokens", steps, messages);
            }
            if calls.is_empty() {
                self.report(&step, &[]);
                steps.push(step);
                return done(Some(text_of(&msg["content"]).trim().to_string()), "answer", steps, messages);
            }
            let mut results = vec![];
            for c in &calls {
                let name = c["function"]["name"].as_str().unwrap_or("").to_string();
                let out = match c["x_error"].as_str() {
                    Some(e) => Err(e.to_string()), // arani-server couldn't parse the call
                    None => {
                        let args = &c["function"]["arguments"];
                        let args = match args {
                            Value::String(s) => serde_json::from_str(s).map_err(|_| format!("{name}: the arguments aren't JSON: {s}")),
                            v => Ok(v.clone()),
                        };
                        args.and_then(|a| self.ws.call(&name, &a))
                    }
                };
                let content = match out {
                    Ok(s) => {
                        step.tool_calls.push(name.clone());
                        s
                    }
                    Err(e) => {
                        step.errors += 1;
                        format!("error: {e}")
                    }
                };
                results.push((name, content.clone()));
                messages.push(json!({"role": "tool", "tool_call_id": c["id"], "content": content}));
            }
            self.report(&step, &results);
            steps.push(step);
        }
        done(None, "max_steps", steps, messages)
    }

    fn report(&self, step: &Step, results: &[(String, String)]) {
        if !self.verbose {
            return;
        }
        let r = &step.reply;
        let rate = r.decode_tok_s().map_or(String::new(), |x| format!(", decode {x:.1} t/s"));
        eprintln!(
            "  · {} prompt tokens ({} new), first token {:.1}s, {} generated{rate}",
            r.prompt_tokens,
            r.prefilled(),
            r.first_token_s(),
            r.completion_tokens
        );
        for (name, out) in results {
            let first = out.lines().next().unwrap_or("").chars().take(90).collect::<String>();
            eprintln!("    {name} → {first}");
        }
    }
}
