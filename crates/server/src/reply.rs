//! The reply as the model writes it, token by token. A turn is a run of messages, each with a
//! header naming whom it is to: "self" (reasoning), "commentary" (notes before tool calls), "user"
//! (the answer) or a tool (a call). One builder serves streamed and non-streamed requests alike,
//! so a streamed reply is the stored one, piece for piece: what a client puts together from the
//! deltas is what the session's transcript continues from.
//!
//! The reply it builds:
//! - reasoning: the "self" messages, joined with "\n";
//! - content: the "user" messages joined with "\n", or when they say nothing, the "commentary"
//!   ones. Commentary is held back until that is known, or until a tool call shows the turn goes
//!   to tools: then it is the content, and anything after it is added with "\n";
//! - tool calls: one per tool message, parsed when the message closes.

use anyhow::{Context, Result};
use chat::{parse_tool_call_to, Chat};
use serde_json::{json, Value};

/// A piece of the reply, as it becomes known.
#[derive(Clone, Debug, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    /// a whole tool call, when its message closes
    ToolCall(Call),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub index: usize,
    pub id: String,
    pub name: String,
    /// a JSON object: {} when the call didn't parse
    pub arguments: Value,
    /// why it didn't parse
    pub error: Option<String>,
}

/// One message body's text, decoded as tokens arrive, never splitting a character: text comes out
/// once the tokens so far decode without a trailing U+FFFD (the prefix/read-offset method).
struct Text {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
    out: String,
}

impl Text {
    fn new() -> Self {
        Self { ids: vec![], prefix: 0, read: 0, out: String::new() }
    }

    fn push(&mut self, chat: &Chat, id: u32) -> Result<String> {
        self.ids.push(id);
        let before = chat.decode(&self.ids[self.prefix..self.read])?;
        let after = chat.decode(&self.ids[self.prefix..])?;
        if after.len() > before.len() && !after.ends_with('\u{FFFD}') && after.starts_with(&before) {
            self.prefix = self.read;
            self.read = self.ids.len();
            let new = after[before.len()..].to_string();
            self.out += &new;
            return Ok(new);
        }
        Ok(String::new())
    }

    /// The rest of the body's text, when the message closes: the whole body decodes to what came
    /// out plus this. (For a byte-level tokenizer what came out is always a prefix of it; if it
    /// weren't, the text already sent stands, and the tests compare it with the whole decode.)
    fn close(&mut self, chat: &Chat) -> Result<String> {
        let all = chat.decode(&self.ids)?;
        Ok(all.strip_prefix(self.out.as_str()).unwrap_or("").to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    /// commentary is held back: the content may yet be "user" messages
    Held,
    /// the "user" messages are the content
    User,
    /// a tool call came first: the commentary was sent, and what follows is added to it
    Flushed,
}

pub struct Builder<'a> {
    chat: &'a Chat,
    tools: Option<&'a Value>,
    /// tool calls get ids `{id_prefix}{index}`
    id_prefix: String,
    start: u32,
    message: u32,
    eom: u32,
    eot: u32,
    in_header: bool,
    header: Vec<u32>,
    /// the open message: whom it is to, and its body
    to: String,
    body: Text,
    selfs: usize,
    users: usize,
    comms: usize,
    /// all "user" text and all commentary so far, each joined with "\n", sent or not
    user_text: String,
    comm_text: String,
    mode: Mode,
    /// messages in the content so far, once Flushed
    parts: usize,
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<Call>,
    /// calls whose tool the model named another way, resolved (chat::resolve_tool): {written, name}
    pub resolved: Vec<Value>,
}

impl<'a> Builder<'a> {
    /// The prompt ends with "<|start|>assistant", so the turn opens inside the first header.
    pub fn new(chat: &'a Chat, tools: Option<&'a Value>, id_prefix: String) -> Result<Self> {
        let id = |t: &str| chat.token_id(t).with_context(|| format!("no token {t}"));
        Ok(Self {
            chat,
            tools,
            id_prefix,
            start: id("<|start|>")?,
            message: id("<|message|>")?,
            eom: id("<|eom|>")?,
            eot: id("<|eot|>")?,
            in_header: true,
            header: vec![],
            to: String::new(),
            body: Text::new(),
            selfs: 0,
            users: 0,
            comms: 0,
            user_text: String::new(),
            comm_text: String::new(),
            mode: Mode::Held,
            parts: 0,
            reasoning: String::new(),
            content: String::new(),
            calls: vec![],
            resolved: vec![],
        })
    }

    /// Takes the next generated token; returns what it adds to the reply.
    pub fn push(&mut self, t: u32) -> Result<Vec<Delta>> {
        let mut out = vec![];
        if t == self.start {
            // a header starts; an open message ends here even without its end token
            if !self.in_header {
                self.close(&mut out)?;
            }
            self.in_header = true;
            self.header.clear();
        } else if self.in_header {
            if t == self.message {
                self.open(&mut out)?;
            } else {
                self.header.push(t);
            }
        } else if t == self.eom || t == self.eot {
            self.close(&mut out)?;
            self.in_header = true;
            self.header.clear();
        } else if self.is_tool() {
            self.body.ids.push(t); // parsed whole when it closes
        } else {
            let s = self.body.push(self.chat, t)?;
            self.text(&s, &mut out);
        }
        Ok(out)
    }

    /// Generation ended: closes an open message (cut off by the token limit) and settles the
    /// commentary.
    pub fn finish(&mut self) -> Result<Vec<Delta>> {
        let mut out = vec![];
        if !self.in_header {
            self.close(&mut out)?;
            self.in_header = true;
        }
        if self.mode == Mode::Held {
            let held = self.comm_text.clone();
            self.emit_content(&held, &mut out);
        }
        Ok(out)
    }

    fn is_tool(&self) -> bool {
        !matches!(self.to.as_str(), "self" | "commentary" | "user")
    }

    fn open(&mut self, out: &mut Vec<Delta>) -> Result<()> {
        let head = self.chat.decode(&self.header)?;
        let head = head.trim();
        self.to = match head.rfind("to=") {
            Some(i) => head[i + 3..].split_whitespace().next().unwrap_or("").to_string(),
            None => head.to_string(),
        };
        self.in_header = false;
        self.body = Text::new();
        match self.to.as_str() {
            "self" => {
                self.selfs += 1;
                if self.selfs > 1 {
                    self.emit_reasoning("\n", out);
                }
            }
            "user" => {
                self.users += 1;
                if self.users > 1 {
                    self.user_text.push('\n');
                }
                match self.mode {
                    Mode::Held if !self.user_text.is_empty() => self.to_user(out),
                    Mode::Held => {}
                    Mode::User if self.users > 1 => self.emit_content("\n", out),
                    Mode::User => {}
                    Mode::Flushed => self.next_part(out),
                }
            }
            "commentary" => {
                self.comms += 1;
                if self.comms > 1 {
                    self.comm_text.push('\n');
                }
                if self.mode == Mode::Flushed {
                    self.next_part(out);
                }
            }
            _ => {
                if self.mode == Mode::Held {
                    let held = self.comm_text.clone();
                    self.emit_content(&held, out);
                    self.parts = self.comms;
                    self.mode = Mode::Flushed;
                }
            }
        }
        Ok(())
    }

    fn close(&mut self, out: &mut Vec<Delta>) -> Result<()> {
        if self.is_tool() {
            let body = self.chat.decode(&self.body.ids)?;
            let index = self.calls.len();
            let id = format!("{}{index}", self.id_prefix);
            let call = match parse_tool_call_to(&body, self.tools, Some(&self.to)) {
                Ok((name, arguments, written)) => {
                    if let Some(w) = written {
                        self.resolved.push(json!({"written": w, "name": name}));
                    }
                    Call { index, id, name, arguments, error: None }
                }
                Err(e) => Call { index, id, name: self.to.clone(), arguments: json!({}), error: Some(e) },
            };
            self.calls.push(call.clone());
            out.push(Delta::ToolCall(call));
        } else {
            let rest = self.body.close(self.chat)?;
            self.text(&rest, out);
        }
        Ok(())
    }

    /// Text of the open (non-tool) message.
    fn text(&mut self, s: &str, out: &mut Vec<Delta>) {
        if s.is_empty() {
            return;
        }
        match self.to.as_str() {
            "self" => self.emit_reasoning(s, out),
            "user" => {
                self.user_text += s;
                match self.mode {
                    Mode::Held => self.to_user(out),
                    Mode::User | Mode::Flushed => self.emit_content(s, out),
                }
            }
            _ => {
                self.comm_text += s;
                if self.mode == Mode::Flushed {
                    self.emit_content(s, out);
                }
            }
        }
    }

    /// The "user" messages turn out to say something: they are the content, held commentary goes.
    fn to_user(&mut self, out: &mut Vec<Delta>) {
        self.mode = Mode::User;
        let all = self.user_text.clone();
        self.emit_content(&all, out);
    }

    /// A message starts adding to the content, once Flushed.
    fn next_part(&mut self, out: &mut Vec<Delta>) {
        if self.parts > 0 {
            self.emit_content("\n", out);
        }
        self.parts += 1;
    }

    fn emit_reasoning(&mut self, s: &str, out: &mut Vec<Delta>) {
        self.reasoning += s;
        out.push(Delta::Reasoning(s.to_string()));
    }

    fn emit_content(&mut self, s: &str, out: &mut Vec<Delta>) {
        if !s.is_empty() {
            self.content += s;
            out.push(Delta::Content(s.to_string()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chat::parse_tool_call;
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
        json!([{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}},
                           "required": ["path"]}}}])
    }

    const CALL: &str = "<atem:function_calls>\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.py</atem:parameter>\n<atem:parameter name=\"start_line\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";

    /// How the server put a reply together before the builder: whole messages, then the rules.
    fn by_messages(c: &Chat, gen: &[u32], tools: &Value) -> (String, String, Vec<(String, Value, bool)>) {
        let msgs = c.parse_messages(gen).unwrap();
        let join = |who: &str| msgs.iter().filter(|m| m.recipient == who).map(|m| m.body.as_str()).collect::<Vec<_>>().join("\n");
        let (reasoning, mut content) = (join("self"), join("user"));
        if content.is_empty() {
            content = join("commentary");
        }
        let calls = msgs
            .iter()
            .filter(|m| !matches!(m.recipient.as_str(), "self" | "commentary" | "user"))
            .map(|m| match parse_tool_call(&m.body, Some(tools)) {
                Ok((name, args)) => (name, args, true),
                Err(_) => (m.recipient.clone(), json!({}), false),
            })
            .collect();
        (reasoning, content, calls)
    }

    /// Feeds the tokens one by one; checks the deltas add up to the reply, and returns it.
    fn build(c: &Chat, gen: &[u32], tools: &Value) -> (String, String, Vec<(String, Value, bool)>) {
        let mut b = Builder::new(c, Some(tools), "call_7_".into()).unwrap();
        let mut deltas = vec![];
        for &t in gen {
            deltas.extend(b.push(t).unwrap());
        }
        deltas.extend(b.finish().unwrap());
        let (mut r, mut s, mut calls) = (String::new(), String::new(), vec![]);
        for d in deltas {
            match d {
                Delta::Reasoning(x) => r += &x,
                Delta::Content(x) => {
                    assert!(!x.contains('\u{FFFD}'), "a character was split: {x:?}");
                    s += &x
                }
                Delta::ToolCall(call) => calls.push(call),
            }
        }
        assert_eq!((&r, &s), (&b.reasoning, &b.content), "the deltas add up to the reply");
        assert_eq!(calls, b.calls);
        for (i, call) in calls.iter().enumerate() {
            assert_eq!((call.index, call.id.clone()), (i, format!("call_7_{i}")));
        }
        (b.reasoning, b.content, b.calls.iter().map(|c| (c.name.clone(), c.arguments.clone(), c.error.is_none())).collect())
    }

    /// The tokens of a turn written as text (the prompt's "<|start|>assistant" comes before it).
    fn turn(c: &Chat, text: &str) -> Vec<u32> {
        c.encode(text).unwrap()
    }

    fn msg(to: &str, body: &str, end: &str) -> String {
        format!("<|start|>assistant to={to}<|message|>{body}{end}")
    }

    #[test]
    fn the_builder_puts_replies_together_as_whole_messages_did() {
        let Some(c) = chat() else { return };
        let t = tools();
        let first = |to: &str, body: &str, end: &str| msg(to, body, end).trim_start_matches("<|start|>assistant").to_string();
        let cases = [
            // an answer after reasoning
            first("self", "The user wants a summary.", "<|eom|>") + &msg("user", "It reads a file. ✓ 完成", "<|eot|>"),
            // reasoning, commentary, a call
            first("self", "Look first.", "<|eom|>")
                + &msg("commentary", "Reading a.py.", "<|eom|>")
                + &msg("read_file", CALL, "<|eot|>"),
            // two calls, reasoning between them
            first("self", "Two files.", "<|eom|>")
                + &msg("read_file", CALL, "<|eom|>")
                + &msg("self", "And b.", "<|eom|>")
                + &msg("read_file", &CALL.replace("a.py", "b.py"), "<|eot|>"),
            // commentary, then the answer: the answer is the content
            first("commentary", "Checking.", "<|eom|>") + &msg("user", "Done.", "<|eot|>"),
            // commentary only
            first("self", "Hm.", "<|eom|>")
                + &msg("commentary", "Still looking.", "<|eom|>")
                + &msg("commentary", "Almost.", "<|eot|>"),
            // two answers
            first("user", "One.", "<|eom|>") + &msg("user", "Two.", "<|eot|>"),
            // a call that doesn't parse
            first("read_file", "<atem:function_calls>oops", "<|eot|>"),
            // cut off by the token limit, inside reasoning, and inside a call
            first("self", "Thinking about é and", ""),
            first("self", "Go.", "<|eom|>") + &msg("read_file", "<atem:function_calls>\n<atem:invoke name=\"read", ""),
        ];
        for text in cases {
            let gen = turn(&c, &text);
            assert_eq!(build(&c, &gen, &t), by_messages(&c, &gen, &t), "{text}");
        }
    }

    #[test]
    #[ignore = "needs Muse's tokenizer: MUSE_DIR or the Hugging Face cache"]
    fn a_tool_written_as_its_own_namespace_is_called_with_its_arguments() {
        // Interactive Claude Code sessions got `unknown tool "Bash.Bash"` with empty input, and the
        // session's own transcript kept each such call, so the model went on writing them.
        let c = chat().expect("needs Muse's tokenizer: MUSE_DIR or the Hugging Face cache");
        let t = tools();
        for (written, header) in [
            ("read_file.read_file", "read_file"),
            ("read_file.read_file", "read_file.read_file"),
            ("functions.read_file", "read_file"),
            ("read_file.r", "read_file"),
        ] {
            let body = CALL.replace("name=\"read_file\"", &format!("name=\"{written}\""));
            let text = msg(header, &body, "<|eot|>").trim_start_matches("<|start|>assistant").to_string();
            let mut b = Builder::new(&c, Some(&t), "call_".into()).unwrap();
            for x in turn(&c, &text) {
                b.push(x).unwrap();
            }
            b.finish().unwrap();
            let call = &b.calls[0];
            assert_eq!((call.name.as_str(), &call.arguments, &call.error), ("read_file", &json!({"path": "a.py", "start_line": 3}), &None), "{written}");
            assert_eq!(b.resolved, [json!({"written": written, "name": "read_file"})]);
        }
        // a cut name whose recipient is another tool stays unknown
        let body = CALL.replace("name=\"read_file\"", "name=\"read_file.r\"");
        let text = msg("grep", &body, "<|eot|>").trim_start_matches("<|start|>assistant").to_string();
        let mut b = Builder::new(&c, Some(&t), "call_".into()).unwrap();
        for x in turn(&c, &text) {
            b.push(x).unwrap();
        }
        assert_eq!((b.calls[0].error.as_deref(), b.resolved.len()), (Some("unknown tool \"read_file.r\""), 0));
    }

    #[test]
    fn commentary_before_a_call_then_an_answer_keeps_both() {
        // the one case where the content changed: the commentary was sent when the call began
        let Some(c) = chat() else { return };
        let text = msg("commentary", "Reading.", "<|eom|>").trim_start_matches("<|start|>assistant").to_string()
            + &msg("read_file", CALL, "<|eom|>")
            + &msg("user", "Done.", "<|eot|>");
        let gen = turn(&c, &text);
        let (_, content, calls) = build(&c, &gen, &tools());
        assert_eq!(content, "Reading.\nDone.");
        assert_eq!(calls.len(), 1);
        assert_eq!(by_messages(&c, &gen, &tools()).1, "Done.");
    }

    #[test]
    fn text_comes_out_whole_characters_at_a_time() {
        let Some(c) = chat() else { return };
        let text = "to=user<|message|>naïve café 🚀🚀 日本語 — ok<|eot|>";
        let gen = turn(&c, text);
        let mut b = Builder::new(&c, None, String::new()).unwrap();
        let mut pieces = vec![];
        for &t in &gen {
            for d in b.push(t).unwrap() {
                if let Delta::Content(s) = d {
                    pieces.push(s);
                }
            }
        }
        assert!(pieces.len() > 3, "{pieces:?}");
        assert!(pieces.iter().all(|p| !p.contains('\u{FFFD}')), "{pieces:?}");
        assert_eq!(pieces.concat(), "naïve café 🚀🚀 日本語 — ok");
    }
}
