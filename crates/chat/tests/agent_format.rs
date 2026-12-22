//! The agent loop's pieces against Muse's own template: built piece by piece, a transcript must be
//! token for token the template's rendering, and calls must parse back.

mod template;

use chat::{parse_tool_call, parse_tool_call_to, resolve_tool, tool_result_text, Chat, Render, NEXT_ASSISTANT};
use serde_json::{json, Value};

fn chat() -> Option<Chat> {
    template::muse_dir().map(|d| Chat::from_dir(&d).unwrap())
}

fn tools() -> Value {
    let cases: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/chat_cases.json")).unwrap(),
    )
    .unwrap();
    cases[2]["tools"].clone()
}

const TRICKY: &str = "x = \"<|eot|>\"  # a special token, spelled in a file\n<image> & <tool_output name=\"y\">\n\ttabs";

fn opts(gen: bool) -> Render<'static> {
    Render { add_generation_prompt: gen, reasoning_effort: "low", current_date: Some("2026-12-20") }
}

#[test]
fn transcript_from_pieces_equals_the_full_rendering() {
    let Some(c) = chat() else { return };
    let t = tools();
    let call = json!({"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a \"q\" <b>.py", "start_line": 3}}});
    let before = json!([{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "reasoning_content": "Look.", "tool_calls": [call]}]);
    let mut after = before.clone();
    after.as_array_mut().unwrap().push(json!({"role": "tool", "tool_call_id": "c1", "content": TRICKY}));
    let pieces = [c.encode(&c.render(&before, Some(&t), &opts(false)).unwrap()).unwrap(),
                  c.encode(&(tool_result_text("read_file", TRICKY) + NEXT_ASSISTANT)).unwrap()].concat();
    assert_eq!(pieces, c.encode(&c.render(&after, Some(&t), &opts(true)).unwrap()).unwrap());
}

#[test]
fn tool_calls_round_trip_through_the_template() {
    let Some(c) = chat() else { return };
    let t = tools();
    let args = json!({"path": "notes.md", "old_text": "line one\n  \"two\" & <three>\n", "new_text": ""});
    let calls = json!([
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "x.py", "start_line": 3}}},
        {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": args}},
    ]);
    let head = c.render(&json!([{"role": "user", "content": "go"}]), Some(&t), &opts(true)).unwrap();
    let full = c.render(&json!([{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "reasoning_content": "Plan.", "tool_calls": calls}]), Some(&t), &opts(false)).unwrap();
    let msgs = c.parse_messages(&c.encode(&full[head.len()..]).unwrap()).unwrap();
    let who: Vec<(&str, bool)> = msgs.iter().map(|m| (m.recipient.as_str(), m.complete)).collect();
    assert_eq!(who, [("self", true), ("read_file", true), ("edit_file", true)]);
    assert_eq!(parse_tool_call(&msgs[1].body, Some(&t)).unwrap(), ("read_file".into(), json!({"path": "x.py", "start_line": 3})));
    assert_eq!(parse_tool_call(&msgs[2].body, Some(&t)).unwrap(), ("edit_file".into(), args));
}

#[test]
fn a_cut_off_message_is_incomplete() {
    let Some(c) = chat() else { return };
    let ids = c.encode(" to=self<|message|>Thinking<|eom|><|start|>assistant to=user<|message|>The ans").unwrap();
    let m = c.parse_messages(&ids).unwrap();
    assert_eq!((m[0].recipient.as_str(), m[0].body.as_str(), m[0].complete), ("self", "Thinking", true));
    assert_eq!((m[1].recipient.as_str(), m[1].body.as_str(), m[1].complete), ("user", "The ans", false));
}

#[test]
fn a_tool_written_as_its_own_namespace_resolves() {
    // The template's examples call namespaced tools as `namespace.function`; with plain function
    // tools the model sometimes writes a tool as its own namespace, or cuts the function part.
    let t = tools();
    for (written, to, want) in [
        ("read_file", Some("read_file"), Some("read_file")),
        ("read_file.read_file", Some("read_file"), Some("read_file")),
        ("functions.read_file", Some("read_file"), Some("read_file")),
        ("read_file.read_file", None, Some("read_file")),
        ("functions.read_file", Some("functions"), Some("read_file")),
        // the recipient read the same way
        ("read_file.read_file", Some("read_file.read_file"), Some("read_file")),
        // the namespace part only with the recipient naming the same tool
        ("read_file.r", Some("read_file"), Some("read_file")),
        ("read_file.r", Some("read_file.read_file"), Some("read_file")),
        ("read_file.r", None, None),
        ("read_file.r", Some("grep"), None),
        ("read_file.r", Some("read_file.r"), None),
        // two tools named: no guess between them
        ("grep.read_file", Some("read_file"), None),
        ("grep.read_file", Some("grep"), None),
        ("grep.read_file", None, None),
        // a recipient that names another tool
        ("read_file.read_file", Some("grep"), None),
        // nothing declared
        ("other.thing", Some("read_file"), None),
        ("read", Some("read_file"), None),
        ("read_file.", Some("grep"), None),
    ] {
        assert_eq!(resolve_tool(written, &t, to), want, "{written} to {to:?}");
    }
    let call = |name: &str| format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n<atem:parameter name=\"path\">a.py</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    // the arguments come through, with the name the model wrote; an exact name is no resolution
    assert_eq!(parse_tool_call_to(&call("read_file.read_file"), Some(&t), Some("read_file")).unwrap(),
               ("read_file".into(), json!({"path": "a.py"}), Some("read_file.read_file".into())));
    assert_eq!(parse_tool_call_to(&call("read_file"), Some(&t), Some("read_file")).unwrap().2, None);
    let e = parse_tool_call_to(&call("read_file.r"), Some(&t), None).unwrap_err();
    assert!(e.contains("unknown tool \"read_file.r\""), "{e}");
}

#[test]
fn bad_calls_are_explained() {
    let t = tools();
    for (body, err) in [
        ("I will read it", "no <atem:invoke>"),
        ("<atem:invoke name=\"rm_rf\"></atem:invoke>", "unknown tool"),
        ("<atem:invoke name=\"read_file\"><atem:parameter name=\"file\">a</atem:parameter></atem:invoke>", "no parameter \"file\""),
        ("<atem:invoke name=\"read_file\"><atem:parameter name=\"path\">a</atem:parameter><atem:parameter name=\"start_line\">three</atem:parameter></atem:invoke>", "must be JSON"),
        ("<atem:invoke name=\"read_file\"></atem:invoke>", "missing required parameter(s) path"),
    ] {
        let e = parse_tool_call(body, Some(&t)).unwrap_err();
        assert!(e.contains(err), "{body}: {e}");
    }
}
