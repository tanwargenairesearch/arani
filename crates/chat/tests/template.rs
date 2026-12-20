//! Rendering and tokenizing against Python (tests/fixtures/chat_cases.json, written by
//! scripts/make_chat_fixture.py). Needs the checkpoint's tokenizer: MUSE_DIR, or the Hugging Face cache.

use std::path::PathBuf;

use chat::{Chat, Render};
use serde_json::Value;

pub fn muse_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("MUSE_DIR") {
        return Some(PathBuf::from(d));
    }
    let snaps = dirs_home()?.join(".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-INT4/snapshots");
    std::fs::read_dir(snaps).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.join("tokenizer.json").exists())
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

#[test]
fn renders_and_tokenizes_like_python() {
    let Some(dir) = muse_dir() else {
        eprintln!("skipped: Muse's tokenizer isn't downloaded");
        return;
    };
    let chat = Chat::from_dir(&dir).unwrap();
    let cases: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/chat_cases.json")).unwrap())
            .unwrap();
    for (i, c) in cases.iter().enumerate() {
        let tools = (!c["tools"].is_null()).then_some(&c["tools"]);
        let opts = Render { add_generation_prompt: c["gen"].as_bool().unwrap(), reasoning_effort: c["effort"].as_str().unwrap(), current_date: Some("2026-12-20") };
        let text = chat.render(&c["messages"], tools, &opts).unwrap();
        let want = c["text"].as_str().unwrap();
        if text != want {
            let at = text.chars().zip(want.chars()).position(|(a, b)| a != b).unwrap_or(text.len().min(want.len()));
            let ctx = |s: &str| s.chars().skip(at.saturating_sub(60)).take(140).collect::<String>();
            panic!("case {i}: text differs at char {at}\n  rust:   {:?}\n  python: {:?}", ctx(&text), ctx(want));
        }
        let ids: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        assert_eq!(chat.encode(&text).unwrap(), ids, "case {i}: token ids");
        assert_eq!(chat.decode(&ids).unwrap(), text, "case {i}: decode");
    }
}

#[test]
fn python_json_dumps() {
    let v: Value = serde_json::from_str(r#"{"b": [1, 2.5, null, true], "a": "x\n\"y\" é\u0001"}"#).unwrap();
    assert_eq!(chat::py_json(&v), r#"{"b": [1, 2.5, null, true], "a": "x\n\"y\" é\u0001"}"#);
}
