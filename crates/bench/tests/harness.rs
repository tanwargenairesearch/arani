//! The tools and the agent loop, against a scripted HTTP server (no model needed).

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use arani_bench::agent::Agent;
use arani_bench::client::Client;
use arani_bench::modes::{requests, scratch_dir};
use arani_bench::workspace::{Workspace, READ_CAP};
use serde_json::{json, Value};

fn workspace() -> (PathBuf, Workspace) {
    let d = scratch_dir("test").unwrap();
    fs::create_dir_all(d.join("ws/src/deep/deeper")).unwrap();
    fs::create_dir_all(d.join("ws/.hidden")).unwrap();
    fs::create_dir_all(d.join("ws/__pycache__")).unwrap();
    fs::write(d.join("ws/a.py"), "x = 1\ny = 2\nz = x + y\n").unwrap();
    fs::write(d.join("ws/src/b.py"), "def f():\n    return 'needle'\n").unwrap();
    fs::write(d.join("ws/src/deep/deeper/c.py"), "needle\n").unwrap();
    fs::write(d.join("ws/.hidden/h.py"), "needle\n").unwrap();
    fs::write(d.join("ws/__pycache__/p.py"), "needle\n").unwrap();
    fs::write(d.join("ws/bin.dat"), [0xffu8, 0xfe, 0x00]).unwrap();
    fs::write(d.join("secret.txt"), "needle outside\n").unwrap();
    std::os::unix::fs::symlink(d.join("secret.txt"), d.join("ws/link.txt")).unwrap();
    std::os::unix::fs::symlink(&d, d.join("ws/escape")).unwrap();
    let ws = Workspace::new(&d.join("ws")).unwrap();
    (d, ws)
}

#[test]
fn paths_stay_inside_the_workspace() {
    let (d, ws) = workspace();
    for (path, err) in [
        ("../secret.txt", "outside"),
        ("/etc/hosts", "outside"),
        ("link.txt", "outside"),
        ("escape/secret.txt", "outside"),
        ("src/../../secret.txt", "outside"),
        ("nope.py", "does not exist"),
    ] {
        let e = ws.read_file(path, 1, None).unwrap_err();
        assert!(e.contains(err), "{path}: {e}");
    }
    assert!(ws.read_file("src/../a.py", 1, None).is_ok());
    let listed = ws.list_files(".", 9).unwrap();
    let grep = ws.grep("needle", ".").unwrap();
    for out in [&listed, &grep] {
        assert!(!out.contains("secret") && !out.contains("link.txt") && !out.contains("h.py") && !out.contains("p.py"), "{out}");
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn tools() {
    let (d, mut ws) = workspace();
    assert_eq!(ws.list_files(".", 1).unwrap(), "a.py  (3 lines)\nbin.dat  (binary)\nsrc/b.py  (2 lines)");
    assert!(ws.list_files("src", 2).unwrap().ends_with("src/deep/deeper/c.py  (1 lines)"));
    assert_eq!(ws.read_file("a.py", 2, None).unwrap(), "2: y = 2\n3: z = x + y");
    assert_eq!(ws.read_file("a.py", 1, Some(1)).unwrap(), "1: x = 1");
    assert_eq!(ws.read_file("a.py", 7, None).unwrap(), "(no lines 7-3; the file has 3)");
    ws.max_chars = 14;
    assert_eq!(ws.read_file("a.py", 1, None).unwrap(), "1: x = 1\n[... cut at line 1 of 3; read on with start_line=2]");
    assert!(ws.read_file("bin.dat", 1, None).unwrap_err().contains("not a text file"));
    assert_eq!(ws.grep(r"ne+dle'", ".").unwrap(), "src/b.py:2: return 'needle'");
    assert!(ws.grep("(", ".").unwrap_err().starts_with("grep:"));
    // edits and tests only when enabled
    let names = |ws: &Workspace| ws.schemas().iter().map(|s| s["function"]["name"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    assert_eq!(names(&ws), ["list_files", "read_file", "grep"]);
    assert!(ws.call("edit_file", &json!({"path": "a.py", "old_text": "x", "new_text": "w"})).unwrap_err().contains("unknown tool"));
    (ws.edits, ws.tests) = (true, true);
    assert_eq!(names(&ws), ["list_files", "read_file", "grep", "edit_file", "run_tests"]);
    let e = ws.call("edit_file", &json!({"path": "a.py", "old_text": "x", "new_text": "w"})).unwrap_err();
    assert_eq!(e, "old_text occurs 2 times in a.py; it must occur exactly once");
    assert_eq!(ws.call("edit_file", &json!({"path": "a.py", "old_text": "x = 1", "new_text": "x = 5"})).unwrap(), "edited a.py");
    assert_eq!(fs::read_to_string(ws.root.join("a.py")).unwrap(), "x = 5\ny = 2\nz = x + y\n");
    // arguments are checked against the schema
    for (args, err) in [
        (json!({"file": "a.py"}), "no parameter \"file\""),
        (json!({}), "missing required parameter(s) path"),
        (json!({"path": "a.py", "start_line": "two"}), "must be an integer"),
        (json!([1]), "must be an object"),
    ] {
        let e = ws.call("read_file", &args).unwrap_err();
        assert!(e.contains(err), "{args}: {e}");
    }
    assert_eq!(ws.call("read_file", &json!({"path": "a.py", "start_line": "3"})).unwrap(), "3: z = x + y");
    fs::remove_dir_all(d).unwrap();
}

/// Needs pytest in the python3 the workspace runs (Workspace::python, found from a scratch
/// directory), which a clean checkout doesn't provide: ignored, and failing when pytest is missing.
/// `cargo test -p arani-bench --test harness -- --ignored` runs it.
#[test]
#[ignore = "needs pytest in the python3 a scratch directory runs"]
fn run_tests_reports_pytest_and_times_out() {
    let (d, mut ws) = workspace();
    let pytest = std::process::Command::new(&ws.python).args(["-c", "import pytest"]).current_dir(&ws.root).output();
    assert!(
        pytest.as_ref().is_ok_and(|o| o.status.success()),
        "this test needs pytest in {}, the python3 run from {}: install it there (python3 -m pip install pytest) \
         or point a version manager at a Python that has it",
        ws.python,
        ws.root.display()
    );
    ws.tests = true;
    fs::write(ws.root.join("test_t.py"), "def test_ok():\n    assert 1\n\ndef test_bad():\n    assert 0\n").unwrap();
    let out = ws.call("run_tests", &json!({"path": "test_t.py"})).unwrap();
    assert!(out.starts_with("exit code 1\n") && out.contains("1 failed, 1 passed"), "{out}");
    fs::write(ws.root.join("test_slow.py"), "import time\ndef test_slow():\n    time.sleep(30)\n").unwrap();
    ws.test_timeout = std::time::Duration::from_secs(2);
    let t0 = std::time::Instant::now();
    assert_eq!(ws.call("run_tests", &json!({"path": "test_slow.py"})).unwrap_err(), "the tests took longer than 2 s");
    assert!(t0.elapsed().as_secs() < 10);
    fs::remove_dir_all(d).unwrap();
}

/// An HTTP server that answers each request with the next scripted (status, body), and keeps the
/// requests it got.
fn scripted_server(replies: Vec<(u16, Value)>) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(vec![]));
    let log = seen.clone();
    std::thread::spawn(move || {
        for (status, body) in replies {
            let (mut s, _) = listener.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut len = 0;
            loop {
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                    len = v.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut buf = vec![0; len];
            r.read_exact(&mut buf).unwrap();
            log.lock().unwrap().push(serde_json::from_slice(&buf).unwrap());
            let text = body.to_string();
            write!(s, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len())
                .unwrap();
        }
    });
    (url, seen)
}

fn reply(message: Value, finish: &str, prompt: usize, cached: usize) -> (u16, Value) {
    (
        200,
        json!({"choices": [{"index": 0, "message": message, "finish_reason": finish}],
               "usage": {"prompt_tokens": prompt, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": cached}},
               "timings": {"prompt_ms": 500.0, "predicted_ms": 900.0}}),
    )
}

fn call(id: &str, name: &str, args: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": name, "arguments": args}})
}

#[test]
fn the_loop_runs_tools_and_reports_errors() {
    let (d, ws) = workspace();
    let calls = vec![
        call("c1", "read_file", r#"{"path": "a.py", "end_line": 1}"#),
        call("c2", "read_file", r#"{"path": "../secret.txt"}"#),
        call("c3", "delete_everything", "{}"),
        call("c4", "grep", "not json"),
        json!({"id": "c5", "type": "function", "function": {"name": "grep", "arguments": "{}"}, "x_error": "no </atem:invoke>"}),
    ];
    let (url, seen) = scripted_server(vec![
        reply(json!({"role": "assistant", "content": "", "reasoning_content": "Look.", "tool_calls": calls}), "tool_calls", 1000, 0),
        reply(json!({"role": "assistant", "content": "  x is 1.  "}), "stop", 1400, 1000),
    ]);
    let client = Client::new(&url, "m", None);
    let agent = Agent { client: &client, ws: &ws, system: "sys".into(), max_tokens: 64, max_steps: 5, session: "s1".into(), verbose: false };
    let run = agent.run("what is x?").unwrap();
    assert_eq!((run.stop, run.answer.as_deref()), ("answer", Some("x is 1.")));
    assert_eq!((run.steps.len(), run.errors(), run.steps[0].tool_calls.clone()), (2, 4, vec!["read_file".to_string()]));
    assert_eq!(run.final_context(), 1410);
    assert!((run.cached_fraction().unwrap() - 1000.0 / 2400.0).abs() < 1e-9);
    assert!((run.decode_tok_s().unwrap() - 18.0 / 1.8).abs() < 1e-9);
    let reqs = seen.lock().unwrap();
    assert_eq!(reqs[0]["session"], "s1");
    assert_eq!(reqs[0]["messages"], json!([{"role": "system", "content": "sys"}, {"role": "user", "content": "what is x?"}]));
    let m = reqs[1]["messages"].as_array().unwrap();
    assert_eq!(m[2]["reasoning_content"], "Look."); // our reply goes back as the server sent it
    let results: Vec<(&str, &str)> = m[3..].iter().map(|t| (t["tool_call_id"].as_str().unwrap(), t["content"].as_str().unwrap())).collect();
    assert_eq!(results[0], ("c1", "1: x = 1"));
    assert!(results[1].1.starts_with("error: '../secret.txt' is outside"));
    assert!(results[2].1.starts_with("error: unknown tool"));
    assert!(results[3].1.starts_with("error: grep: the arguments aren't JSON"));
    assert_eq!(results[4].1, "error: no </atem:invoke>");
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn stop_reasons() {
    let (d, ws) = workspace();
    let looping = || reply(json!({"role": "assistant", "content": "", "tool_calls": [call("c", "list_files", "{}")]}), "tool_calls", 10, 0);
    let cut = reply(json!({"role": "assistant", "content": "The ans"}), "length", 10, 0);
    let full = (400, json!({"error": {"message": "context_length_exceeded: the prompt has 70000 tokens; the server holds 65536"}}));
    let other = (500, json!({"error": {"message": "boom"}}));
    for (replies, want) in [
        (vec![looping(), looping()], Ok("max_steps")),
        (vec![looping(), cut], Ok("max_tokens")),
        (vec![looping(), full], Ok("context_full")),
        (vec![other], Err("HTTP 500")),
    ] {
        let (url, _) = scripted_server(replies);
        let client = Client::new(&url, "m", None);
        let agent = Agent { client: &client, ws: &ws, system: "s".into(), max_tokens: 8, max_steps: 2, session: "s".into(), verbose: false };
        match (agent.run("t"), want) {
            (Ok(run), Ok(stop)) => assert_eq!(run.stop, stop),
            (Err(e), Err(msg)) => assert!(e.to_string().contains(msg), "{e}"),
            (r, w) => panic!("got {:?}, want {w:?}", r.map(|r| r.stop)),
        }
    }
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn recorded_requests_go_as_they_are() {
    let d = scratch_dir("requests").unwrap();
    let file = d.join("bodies.jsonl");
    let a = json!({"messages": [{"role": "user", "content": "a"}], "max_tokens": 1, "session": "x", "reasoning_effort": "low"});
    let b = json!({"model": "other", "messages": [{"role": "user", "content": "b"}], "x_id": "case_2"});
    fs::write(&file, format!("{a}\n\n{b}\n")).unwrap();
    let (mut r1, mut r2) = (reply(json!({"role": "assistant", "content": ""}), "length", 1000, 0), reply(json!({"role": "assistant", "content": ""}), "length", 1200, 900));
    r1.1["timings"]["prefix_reason"] = json!("new session");
    r2.1["timings"]["prefix_reason"] = json!("history changed");
    r2.1["timings"]["snapshot_restored"] = json!(900);
    let (url, seen) = scripted_server(vec![r1, r2]);
    let mut client = Client::new(&url, "m", None);
    client.extra.insert("temperature".into(), json!(0.7)); // not added: the bodies carry their own settings
    let out = requests(&client, &file).unwrap();
    let seen = seen.lock().unwrap();
    let mut a_sent = a.clone();
    a_sent["model"] = json!("m");
    assert_eq!(seen[..], [a_sent, b]);
    assert_eq!((out["prompt_tokens"].as_u64(), out["cached_tokens"].as_u64()), (Some(2200), Some(900)));
    let rows = out["requests"].as_array().unwrap();
    assert_eq!(rows[0]["prefix_reason"], "new session");
    assert_eq!((rows[1]["id"].as_str(), rows[1]["prefilled"].as_u64(), rows[1]["snapshot_restored"].as_u64()), (Some("case_2"), Some(300), Some(900)));
    fs::remove_dir_all(d).unwrap();
}

#[test]
fn read_file_cuts_long_files_and_lines() {
    let (d, mut ws) = workspace();
    assert_eq!(ws.max_chars, READ_CAP);
    assert_eq!(READ_CAP, 16_000);
    // 1,000 lines of 40 characters: cut near 16,000, with where to read on
    let body: String = (0..1000).map(|i| format!("{i:<39}\n")).collect();
    fs::write(ws.root.join("long.py"), &body).unwrap();
    let out = ws.read_file("long.py", 1, None).unwrap();
    let last = out.lines().last().unwrap();
    assert!(out.chars().count() <= READ_CAP + 100, "{} characters", out.chars().count());
    let next: i64 = last.rsplit('=').next().unwrap().trim_end_matches(']').parse().unwrap();
    assert!(last.starts_with("[... cut at line ") && (350..=400).contains(&next), "{last}");
    assert!(ws.read_file("long.py", next, None).unwrap().starts_with(&format!("{next}: ")));
    // a line longer than the cap: its start, and the next line to read
    ws.max_chars = 50;
    fs::write(ws.root.join("min.js"), format!("{}\nok\n", "x".repeat(200))).unwrap();
    let out = ws.read_file("min.js", 1, None).unwrap();
    assert_eq!(out, format!("1: {} [... line 1 cut at 50 of 203 characters]\n[... cut at line 1 of 2; read on with start_line=2]", "x".repeat(47)));
    assert_eq!(ws.read_file("min.js", 2, None).unwrap(), "2: ok");
    fs::remove_dir_all(d).unwrap();
}
