//! Muse's chat format in Rust: the tokenizer, Meta's Jinja chat template rendered as transformers
//! renders it, and the pieces an agent loop appends (tool results, the next generation prompt).
//!
//! transformers renders chat templates with Jinja2 set up as `trim_blocks`, `lstrip_blocks`, a
//! `tojson` that is Python's `json.dumps` (", " and ": " separators, non-ASCII kept), and a
//! `{% generation %}` tag that only marks spans for training. MiniJinja is set up the same way, so
//! the text, and so the token ids, are identical (tests/template.rs checks them against Python's).

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, Serde, Value as JValue};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::Value;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

pub struct Chat {
    tok: Tokenizer,
    env: Environment<'static>,
    bos: String,
}

/// Options of one rendering.
pub struct Render<'a> {
    pub add_generation_prompt: bool,
    pub reasoning_effort: &'a str,
    /// "YYYY-MM-DD"; None: today's date (the template's own default)
    pub current_date: Option<&'a str>,
}

impl Default for Render<'_> {
    fn default() -> Self {
        Self { add_generation_prompt: true, reasoning_effort: "xhigh", current_date: None }
    }
}

/// Python's json.dumps(x, ensure_ascii=False): ", " and ": " separators, insertion order.
pub fn py_json(v: &Value) -> String {
    let mut out = String::new();
    write_json(v, &mut out);
    out
}

fn write_json(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(k, out);
                out.push_str(": ");
                write_json(x, out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(x, out);
            }
            out.push(']');
        }
        Value::String(s) => write_str(s, out),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Null => out.push_str("null"),
        Value::Number(n) => out.push_str(&n.to_string()),
    }
}

fn write_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Today's date as YYYY-MM-DD (UTC), from days since the epoch (Howard Hinnant's civil_from_days).
/// arani-server fixes it per session, so a session's prompts keep their prefix past midnight.
pub fn today() -> String {
    let days = (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() / 86_400) as i64;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

impl Chat {
    /// tokenizer.json, chat_template.jinja and tokenizer_config.json from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let tok = tokenizers::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("tokenizer_config.json"))?)?;
        let template = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(t) => t,
            Err(_) => config["chat_template"].as_str().context("no chat template")?.to_string(),
        };
        let bos = config["bos_token"].as_str().unwrap_or("").to_string();
        Self::new(tok, &template, bos)
    }

    pub fn new(tok: Tokenizer, template: &str, bos: String) -> Result<Self> {
        // {% generation %} only marks the assistant's spans for training masks
        let mut t = template.to_string();
        for tag in ["generation", "endgeneration"] {
            for open in ["{%-", "{%"] {
                for close in ["-%}", "%}"] {
                    for space in [" ", ""] {
                        t = t.replace(&format!("{open} {tag}{space}{close}"), "");
                    }
                }
            }
        }
        let mut env = Environment::new();
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        minijinja_contrib::add_to_environment(&mut env);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", |v: JValue, _kw: Kwargs| -> Result<String, Error> {
            let j: Value = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(py_json(&j))
        });
        env.add_function("raise_exception", |msg: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |_fmt: String| today());
        env.add_template_owned("chat", t)?;
        Ok(Self { tok, env, bos })
    }

    /// The template's text for `messages` (OpenAI-style JSON) and optional `tools`.
    pub fn render(&self, messages: &Value, tools: Option<&Value>, opts: &Render) -> Result<String> {
        let date = opts.current_date.map(String::from).unwrap_or_else(today);
        let ctx = minijinja::context! {
            messages => JValue::from(Serde(messages)),
            tools => tools.map(|t| JValue::from(Serde(t))),
            add_generation_prompt => opts.add_generation_prompt,
            reasoning_effort => opts.reasoning_effort,
            current_date => date,
            bos_token => self.bos.clone(),
        };
        Ok(self.env.get_template("chat")?.render(ctx)?)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self.tok.encode(text, &EncodeOptions::no_specials()).wait().map_err(|e| anyhow!("{e}"))?;
        Ok(enc[0].ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tok.decode(ids, &DecodeOptions::keep_specials()).map_err(|e| anyhow!("{e}"))
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tok.token_to_id(token)
    }
}

// ------------------------------------------------------------------ the agent loop's pieces

/// What the template does to text so it can't spell a special token (all are <|...|>) or a
/// media placeholder.
pub fn esc(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

pub fn esc_header(text: &str) -> String {
    esc(text).replace(['\r', '\n'], " ")
}

pub fn esc_attr(text: &str) -> String {
    esc_header(text).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;")
}

/// A tool's result, as the template writes a `tool` message.
pub fn tool_result_text(name: &str, content: &str) -> String {
    format!(
        "<|start|>tool {}<|message|><tool_output name=\"{}\">\n{}\n</tool_output><|eot|>",
        esc_header(name),
        esc_attr(name),
        esc(content)
    )
}

pub fn user_text(content: &str) -> String {
    format!("<|start|>user<|message|>{}<|eot|>", esc(content))
}

pub fn system_text(role: &str, content: &str) -> String {
    format!("<|start|>{role}<|message|>{}<|eot|>", esc(content))
}

/// The generation prompt: the model writes the rest of the header (" to=...").
pub const NEXT_ASSISTANT: &str = "<|start|>assistant";

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    /// self (reasoning), commentary, user, or a tool's name
    pub recipient: String,
    pub body: String,
    /// false when generation stopped inside it
    pub complete: bool,
}

impl Chat {
    /// The messages of one generated turn. The prompt ends with '<|start|>assistant', so the turn
    /// opens with the rest of the first header (' to=self<|message|>...').
    pub fn parse_messages(&self, ids: &[u32]) -> Result<Vec<Message>> {
        let id = |t: &str| self.token_id(t).with_context(|| format!("no token {t}"));
        let (start, message, eom, eot) = (id("<|start|>")?, id("<|message|>")?, id("<|eom|>")?, id("<|eot|>")?);
        let (mut out, mut header, mut body, mut in_header) = (vec![], vec![], vec![], true);
        let close = |header: &[u32], body: &[u32], complete: bool| -> Result<Message> {
            let head = self.decode(header)?;
            let head = head.trim();
            let recipient = match head.rfind("to=") {
                Some(i) => head[i + 3..].split_whitespace().next().unwrap_or("").to_string(),
                None => head.to_string(),
            };
            Ok(Message { recipient, body: self.decode(body)?, complete })
        };
        for &t in ids {
            if t == start {
                in_header = true;
                header.clear();
            } else if in_header {
                if t == message {
                    in_header = false;
                    body.clear();
                } else {
                    header.push(t);
                }
            } else if t == eom || t == eot {
                out.push(close(&header, &body, true)?);
                in_header = true;
                header.clear();
            } else {
                body.push(t);
            }
        }
        if !in_header {
            out.push(close(&header, &body, false)?);
        }
        Ok(out)
    }
}

/// One <atem:function_calls> block -> (tool name, arguments). With the tool's JSON schema, a
/// parameter whose type isn't string is parsed as JSON (the template writes true, null, 12, [..]).
pub fn parse_tool_call(body: &str, tools: Option<&Value>) -> std::result::Result<(String, Value), String> {
    parse_tool_call_to(body, tools, None).map(|(name, args, _)| (name, args))
}

/// The tool a call names, among `tools`: the name as written, else the one tool the model wrote
/// as a namespace. The template's examples call namespaced tools as `namespace.function`, and with
/// plain function tools the model sometimes writes `Bash.Bash` (or `functions.Bash`) for Bash, or
/// a cut `ToolSearch.T`. The part after the last dot is taken when it names a tool; the part
/// before the first dot only when the message's recipient (`to`, its header, read the same way)
/// names that tool. A name whose parts name two tools, or that disagrees with its recipient, names
/// none.
pub fn resolve_tool<'t>(name: &str, tools: &'t Value, to: Option<&str>) -> Option<&'t str> {
    let known = |n: &str| tools.as_array()?.iter().filter_map(|t| t["function"]["name"].as_str()).find(|k| *k == n);
    if let Some(k) = known(name) {
        return Some(k);
    }
    let ((namespace, _), (_, function)) = (name.split_once('.')?, name.rsplit_once('.')?);
    let (by_function, by_namespace) = (known(function), known(namespace));
    if by_function.is_some() && by_namespace.is_some() && by_function != by_namespace {
        return None;
    }
    match (by_function, to.and_then(|t| resolve_tool(t, tools, None))) {
        (Some(f), Some(header)) => (f == header).then_some(f),
        (Some(f), None) => Some(f),
        (None, Some(header)) => by_namespace.filter(|n| *n == header),
        (None, None) => None,
    }
}

/// parse_tool_call for a message addressed to `to`, the tool resolved as resolve_tool does; with
/// the name the model wrote when it named the tool another way.
pub fn parse_tool_call_to(body: &str, tools: Option<&Value>, to: Option<&str>) -> std::result::Result<(String, Value, Option<String>), String> {
    let inv = body.find("<atem:invoke name=\"").ok_or("no <atem:invoke> block: call a tool as the examples in the system prompt show")?;
    let rest = &body[inv + 19..];
    let q = rest.find('"').ok_or("unterminated tool name")?;
    let written = unescape_attr(&rest[..q]);
    let end = rest.find("</atem:invoke>").ok_or("no </atem:invoke>")?;
    let inner = &rest[q..end];
    let (name, written) = match tools {
        None => (written, None),
        Some(t) => match resolve_tool(&written, t, to) {
            Some(k) if k == written => (written, None),
            Some(k) => (k.to_string(), Some(written)),
            None => return Err(format!("unknown tool {written:?}")),
        },
    };
    let schema = tools.and_then(|t| {
        t.as_array()?.iter().find(|x| x["function"]["name"].as_str() == Some(name.as_str())).map(|x| &x["function"]["parameters"])
    });
    let mut args = serde_json::Map::new();
    let mut at = 0;
    while let Some(p) = inner[at..].find("<atem:parameter name=\"") {
        let s = at + p + 22;
        let q = inner[s..].find('"').ok_or("unterminated parameter name")? + s;
        let key = unescape_attr(&inner[s..q]);
        let vstart = inner[q..].find('>').ok_or("bad parameter tag")? + q + 1;
        let vend = inner[vstart..].find("</atem:parameter>").ok_or("no </atem:parameter>")? + vstart;
        let raw = &inner[vstart..vend];
        let ty = schema.and_then(|s| s["properties"][&key]["type"].as_str()).unwrap_or("string");
        if let Some(s) = schema {
            if s["properties"].get(&key).is_none() {
                return Err(format!("{name} has no parameter {key:?}"));
            }
        }
        let v = if ty == "string" {
            Value::String(raw.to_string())
        } else {
            serde_json::from_str(raw).map_err(|_| format!("{name}: parameter {key:?} must be JSON of type {ty}, got {raw:?}"))?
        };
        args.insert(key, v);
        at = vend + 17;
    }
    if let Some(req) = schema.and_then(|s| s["required"].as_array()) {
        let missing: Vec<&str> = req.iter().filter_map(Value::as_str).filter(|k| !args.contains_key(*k)).collect();
        if !missing.is_empty() {
            return Err(format!("{name}: missing required parameter(s) {}", missing.join(", ")));
        }
    }
    Ok((name, Value::Object(args), written))
}

fn unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"").replace("&#39;", "'").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}
