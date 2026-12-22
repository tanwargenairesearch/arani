//! The two benchmarks, as in the Python engine's scripts/bench_agent.py.
//!
//! replay: a scripted session that reads a repository file by file, as an agent exploring it
//! would, until the context reaches a target. The assistant turns are fixed tool calls, so every
//! run sends the same messages; each step the server also decodes a few tokens, which measures
//! decode speed at that context. With recall, three facts ("release codename for the billing
//! service: ...") are planted in tool outputs at 10%, 50% and 90% of the final context, then asked
//! for at the end, from memory.
//!
//! tasks: the agent loop for real, greedy, on tasks with checkable outcomes: five questions about
//! a snapshot of the repository (answers read from it), and two small projects with a planted bug
//! and failing tests (passes if the tests pass afterwards and the test file is untouched).
//!
//! requests: recorded request bodies (JSON Lines), sent as they are, in order: how much of each
//! prompt the server reused, and how long the rest took to prefill.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Value};

use crate::agent::{Agent, DEFAULT_SYSTEM};
use crate::client::{text_of, Client, Outcome};
use crate::workspace::Workspace;

/// A frozen copy of a repository's files, so every run reads the same tokens.
pub fn snapshot(src: &Path, dst: &Path) -> Result<PathBuf> {
    fn skip(name: &str) -> bool {
        matches!(name, "__pycache__" | ".pytest_cache") || [".mp4", ".png", ".safetensors"].iter().any(|s| name.ends_with(s))
    }
    fn copy(src: &Path, dst: &Path) -> Result<()> {
        fs::create_dir_all(dst)?;
        for e in fs::read_dir(src)?.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if skip(&name) {
                continue;
            }
            let (from, to) = (e.path(), dst.join(&name));
            if from.is_dir() {
                copy(&from, &to)?;
            } else if from.is_file() {
                fs::copy(&from, &to)?;
            }
        }
        Ok(())
    }
    copy(src, dst).with_context(|| format!("copying {}", src.display()))?;
    Ok(dst.canonicalize()?)
}

pub fn scratch_dir(tag: &str) -> Result<PathBuf> {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos();
    let d = std::env::temp_dir().join(format!("arani-bench-{tag}-{}-{n}-{nanos}", std::process::id()));
    fs::create_dir_all(&d)?;
    Ok(d)
}

// ------------------------------------------------------------------------- replay

pub struct ReplayOpts {
    pub context: usize,
    pub decode_tokens: usize,
    pub file_chars: usize,
    pub recall: bool,
}

/// A small deterministic generator for the needles' codenames.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

pub fn replay(client: &Client, repo: &Path, o: &ReplayOpts) -> Result<Value> {
    let tmp = scratch_dir("replay")?;
    let root = snapshot(repo, &tmp.join("repo"))?;
    let mut ws = Workspace::new(&root)?;
    ws.max_chars = o.file_chars;
    let mut files: Vec<String> = ws
        .files(&root)
        .iter()
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("py" | "md")))
        .map(|p| p.strip_prefix(&root).unwrap().to_string_lossy().to_string())
        .collect();
    files.sort();
    anyhow::ensure!(!files.is_empty(), "no .py or .md files in {}", repo.display());

    let mut rng = Lcg(0);
    let mut needles: Vec<Value> = vec![];
    if o.recall {
        for (at, service) in [(0.1, "billing"), (0.5, "search"), (0.9, "ingest")] {
            let a = ["amber", "cobalt", "violet", "saffron"][rng.next(4) as usize];
            let b = ["falcon", "otter", "heron", "lynx"][rng.next(4) as usize];
            let key = format!("{a}-{b}-{}", 100 + rng.next(900));
            needles.push(json!({"at": at, "service": service, "key": key, "placed": null}));
        }
    }
    let tools = ws.schemas();
    let mut messages = vec![
        json!({"role": "system", "content": DEFAULT_SYSTEM}),
        json!({"role": "user", "content": "Read through this repository and explain how its paged attention kernels evolved."}),
    ];
    println!("replay to {} tokens · {} · {} decoded per step", o.context, client.url, o.decode_tokens);
    println!(
        "{:>4} {:>8} {:>9} {:>11} {:>15} {:>9} {:>9} {:>8}",
        "step", "context", "prefilled", "first token", "if re-prefilled", "prefill", "decode", "KV"
    );
    let (mut rows, mut i) = (Vec::<Value>::new(), 0usize);
    let (mut last_context, mut last_chars, mut per_char) = (0usize, 0usize, 0.3f64);
    let t_start = Instant::now();
    loop {
        let r = match client.chat(&messages, &tools, o.decode_tokens, "replay")? {
            Outcome::Reply(r) => r,
            Outcome::ContextFull(e) => {
                println!("the server's context is full: {}", e.chars().take(200).collect::<String>());
                break;
            }
        };
        if last_chars > 0 && r.prompt_tokens > last_context {
            per_char = (r.prompt_tokens - last_context) as f64 / last_chars as f64;
        }
        let first = r.first_token_s();
        let reprefill = rows.iter().map(|x| x["first_token_s"].as_f64().unwrap()).sum::<f64>() + first;
        let row = json!({
            "step": i, "context": r.prompt_tokens, "prefilled": r.prefilled(), "cached": r.cached_tokens,
            "first_token_s": first, "wall_s": r.wall_s, "if_reprefilled_s": reprefill,
            "prefill_tok_s": r.prefilled() as f64 / first.max(1e-9), "decode_tok_s": r.decode_tok_s(),
            "kv_mib": r.kv_bytes.map(|b| b as f64 / (1u64 << 20) as f64),
        });
        println!(
            "{:>4} {:>8} {:>9} {:>10.1}s {:>14.0}s {:>5.0} t/s {:>9} {:>8}",
            i,
            r.prompt_tokens,
            r.prefilled(),
            first,
            reprefill,
            row["prefill_tok_s"].as_f64().unwrap(),
            r.decode_tok_s().map_or("-".into(), |x| format!("{x:.1} t/s")),
            row["kv_mib"].as_f64().map_or("-".into(), |x| format!("{x:.0}MiB")),
        );
        rows.push(row);
        if r.prompt_tokens >= o.context {
            break;
        }
        let path = &files[i % files.len()];
        let mut out = ws.read_file(path, 1, None).map_err(anyhow::Error::msg)?;
        let span = out.chars().count() as f64 * per_char;
        for n in needles.iter_mut() {
            let target = n["at"].as_f64().unwrap() * o.context as f64;
            if n["placed"].is_null() && r.prompt_tokens as f64 + span >= target {
                let mut lines: Vec<String> = out.lines().map(String::from).collect();
                let at = (((target - r.prompt_tokens as f64) / span) * lines.len() as f64).round().clamp(0.0, lines.len() as f64) as usize;
                lines.insert(at, format!("{}: # release codename for the {} service: {}", at + 1, n["service"].as_str().unwrap(), n["key"].as_str().unwrap()));
                let tokens = r.prompt_tokens as f64 + at as f64 / lines.len().max(1) as f64 * span;
                out = lines.join("\n");
                n["placed"] = json!({"tokens": tokens.round(), "file": path});
            }
        }
        last_context = r.prompt_tokens;
        last_chars = out.chars().count() + path.len() + 40;
        let id = format!("replay_{i}");
        let args = json!({"path": path}).to_string();
        messages.push(json!({"role": "assistant", "content": "", "tool_calls": [{"id": id, "type": "function", "function": {"name": "read_file", "arguments": args}}]}));
        messages.push(json!({"role": "tool", "tool_call_id": id, "content": out}));
        i += 1;
    }
    let mut recall = vec![];
    for n in &needles {
        let q = format!(
            "Without calling any tool, from memory: one of the files you read had a comment giving the release codename for the {} service. What is that codename? Answer with the codename only.",
            n["service"].as_str().unwrap()
        );
        let mut m = messages.clone();
        m.push(json!({"role": "user", "content": q}));
        let Outcome::Reply(r) = client.chat(&m, &tools, 1024, "replay")? else {
            println!("recall {}: the context is full", n["service"]);
            continue;
        };
        let said = text_of(&r.message["content"]);
        let used_tool = r.message["tool_calls"].as_array().is_some_and(|a| !a.is_empty());
        let ok = said.contains(n["key"].as_str().unwrap());
        let depth = n["placed"]["tokens"].as_f64().map(|t| t / r.prompt_tokens as f64);
        println!(
            "recall {:8} ({}): {}{} · answer {:?} · first token after {:.1}s",
            n["service"].as_str().unwrap(),
            depth.map_or("never placed".into(), |d| format!("{:.0}% deep", d * 100.0)),
            if ok { "correct" } else { "WRONG" },
            if used_tool { " (called a tool)" } else { "" },
            said.trim().chars().take(60).collect::<String>(),
            r.first_token_s()
        );
        let mut v = n.clone();
        v["answer"] = json!(said.trim().chars().take(200).collect::<String>());
        v["correct"] = json!(ok);
        v["used_tool"] = json!(used_tool);
        v["depth"] = json!(depth);
        v["first_token_s"] = json!(r.first_token_s());
        recall.push(v);
    }
    let _ = fs::remove_dir_all(&tmp);
    Ok(json!({"mode": "replay", "server": client.url, "context": o.context, "steps": rows, "recall": recall,
              "wall_s": t_start.elapsed().as_secs_f64()}))
}

// ------------------------------------------------------------------------- tasks

const STATS: &str = "def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return s[n // 2]


def spread(xs):
    return max(xs) - min(xs)
";
const STATS_TEST: &str = "from stats import mean, median, spread


def test_mean():
    assert mean([1, 2, 3, 6]) == 3


def test_median_odd():
    assert median([5, 1, 3]) == 3


def test_median_even():
    assert median([4, 1, 3, 2]) == 2.5


def test_spread():
    assert spread([3, 9, 4]) == 6
";
const LRU: &str = "from collections import OrderedDict


class LRUCache:
    \"\"\"Keeps the `capacity` most recently used keys.\"\"\"

    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key, default=None):
        if key not in self.data:
            return default
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
";
const LRU_TEST: &str = "from lru import LRUCache


def test_put_get():
    c = LRUCache(2)
    c.put(\"a\", 1)
    assert c.get(\"a\") == 1 and c.get(\"b\") is None


def test_evicts_least_recently_used():
    c = LRUCache(2)
    c.put(\"a\", 1)
    c.put(\"b\", 2)
    c.get(\"a\")      # a is now the most recently used
    c.put(\"c\", 3)   # so b goes
    assert c.get(\"b\") is None and c.get(\"a\") == 1 and c.get(\"c\") == 3
";

/// Questions about the Python engine's repository; answers are read from the snapshot, so the
/// checks follow the code.
fn repo_questions(root: &Path) -> Result<Vec<(String, Regex)>> {
    let tests = fs::read_to_string(root.join("tests/test_prefix_cache.py"))?;
    let n_tests = Regex::new(r"(?m)^def test_")?.find_iter(&tests).count();
    let quant = fs::read_to_string(root.join("tinyengine/muse/quant.py"))?;
    let group = Regex::new(r"(?m)^KV_GROUP = (\d+)")?.captures(&quant).context("no KV_GROUP in quant.py")?[1].to_string();
    let q = |task: &str, check: &str| -> Result<(String, Regex)> { Ok((task.to_string(), Regex::new(check)?)) };
    Ok(vec![
        q("How many test functions does tests/test_prefix_cache.py define? Answer with the number.", &format!(r"\b{n_tests}\b"))?,
        q("Which exception class does HybridPagedKV raise when one of its block pools runs out? Answer with the class name.", r"\bOutOfBlocks\b")?,
        q("What group size does the 4-bit KV cache format in tinyengine/muse/quant.py use? Answer with the number.", &format!(r"\b{group}\b"))?,
        q("Which function chooses paged_decode_v3's number of splits when the caller doesn't give one? Answer with its name.", r"\bdefault_num_splits\b")?,
        q("From which Hugging Face repository does load_dflash load the drafter? Answer with the repository id.", r"meta-models/Muse-Glimmer-1\.5-30B-INT4-assistant")?,
    ])
}

pub struct TaskOpts {
    pub max_steps: usize,
    pub max_tokens: usize,
    pub python: String,
    pub verbose: bool,
    /// run only the tasks whose suite name is listed (repo, stats, lru); empty: all
    pub only: Vec<String>,
}

enum Check {
    Answer(Regex),
    Tests { file: &'static str, original: &'static str },
}

pub fn tasks(client: &Client, repo: &Path, o: &TaskOpts) -> Result<Value> {
    let tmp = scratch_dir("tasks")?;
    let root = snapshot(repo, &tmp.join("repo"))?;
    let mut suites: Vec<(&str, Workspace, Vec<(String, Check)>)> = vec![];
    let ws = Workspace::new(&root)?;
    suites.push(("repo", ws, repo_questions(&root)?.into_iter().map(|(t, c)| (t, Check::Answer(c))).collect()));
    for (name, code_file, code, test_file, test) in
        [("stats", "stats.py", STATS, "test_stats.py", STATS_TEST), ("lru", "lru.py", LRU, "test_lru.py", LRU_TEST)]
    {
        let dir = tmp.join(name);
        fs::create_dir_all(&dir)?;
        fs::write(dir.join(code_file), code)?;
        fs::write(dir.join(test_file), test)?;
        let mut ws = Workspace::new(&dir)?;
        (ws.edits, ws.tests, ws.python) = (true, true, o.python.clone());
        let task = format!(
            "The tests in {test_file} fail. Find the bug in the code they test and fix it, without changing {test_file}. Run the tests to check, then tell me what the bug was."
        );
        suites.push((name, ws, vec![(task, Check::Tests { file: test_file, original: test })]));
    }
    println!("tasks · {} · model {}", client.url, client.model);
    let mut rows = vec![];
    for (name, ws, tasks) in &suites {
        if !o.only.is_empty() && !o.only.iter().any(|x| x == name) {
            continue;
        }
        for (k, (task, check)) in tasks.iter().enumerate() {
            let agent = Agent {
                client,
                ws,
                system: DEFAULT_SYSTEM.into(),
                max_tokens: o.max_tokens,
                max_steps: o.max_steps,
                session: format!("task-{name}-{k}"),
                verbose: o.verbose,
            };
            let t0 = Instant::now();
            let run = agent.run(task)?;
            let wall = t0.elapsed().as_secs_f64();
            let passed = match check {
                Check::Answer(rx) => run.answer.as_deref().is_some_and(|a| rx.is_match(a)),
                Check::Tests { file, original } => {
                    let out = std::process::Command::new(&o.python)
                        .args(["-m", "pytest", "-q", "-p", "no:cacheprovider", file])
                        .current_dir(&ws.root)
                        .output()?;
                    out.status.success() && fs::read_to_string(ws.root.join(file))? == *original
                }
            };
            let cached = run.cached_fraction();
            let rate = run.decode_tok_s();
            println!(
                "{} {name:6} {:>2} steps, {} failed calls, {wall:5.0}s, context {:>6}, {} of prompt tokens cached, first token {:.1}s avg, decode {} · {}",
                if passed { "PASS" } else { "FAIL" },
                run.steps.len(),
                run.errors(),
                run.final_context(),
                cached.map_or("?".into(), |c| format!("{:.0}%", c * 100.0)),
                run.mean_first_token_s(),
                rate.map_or("?".into(), |r| format!("{r:.1} t/s")),
                task.chars().take(60).collect::<String>()
            );
            rows.push(json!({
                "suite": name, "task": task, "passed": passed, "stop": run.stop, "steps": run.steps.len(),
                "failed_calls": run.errors(), "tool_calls": run.steps.iter().flat_map(|s| s.tool_calls.clone()).collect::<Vec<_>>(),
                "final_context": run.final_context(), "wall_s": wall, "mean_first_token_s": run.mean_first_token_s(),
                "cached_fraction": cached, "decode_tok_s": rate,
                "answer": run.answer.as_deref().unwrap_or("").chars().take(300).collect::<String>(),
                "per_step": run.steps.iter().map(|s| json!({
                    "prompt_tokens": s.reply.prompt_tokens, "cached": s.reply.cached_tokens, "completion_tokens": s.reply.completion_tokens,
                    "first_token_s": s.reply.first_token_s(), "decode_s": s.reply.decode_s, "wall_s": s.reply.wall_s,
                    "prefix_reason": s.reply.timings["prefix_reason"],
                    "tool_calls": s.tool_calls, "errors": s.errors})).collect::<Vec<_>>(),
            }));
        }
    }
    let passed = rows.iter().filter(|r| r["passed"] == true).count();
    let minutes = rows.iter().map(|r| r["wall_s"].as_f64().unwrap()).sum::<f64>() / 60.0;
    println!("{passed}/{} passed · {minutes:.1} min", rows.len());
    let _ = fs::remove_dir_all(&tmp);
    Ok(json!({"mode": "tasks", "server": client.url, "model": client.model, "tasks": rows}))
}

// ------------------------------------------------------------------------- requests

/// Sends each request body of a JSON Lines file as it is (only "model" is added when missing), in
/// order. Reports what the server reused of each prompt and how long the rest took to prefill,
/// with arani-server's reasons and snapshots when it sends them.
pub fn requests(client: &Client, file: &Path) -> Result<Value> {
    let text = fs::read_to_string(file).with_context(|| format!("--file {}", file.display()))?;
    let bodies = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(n, l)| serde_json::from_str::<Value>(l).with_context(|| format!("{}:{}", file.display(), n + 1)))
        .collect::<Result<Vec<_>>>()?;
    println!("requests · {} · {} bodies from {}", client.url, bodies.len(), file.display());
    println!("{:>4} {:>8} {:>8} {:>7} {:>9} {:>9}  {}", "#", "prompt", "cached", "reused", "prefill", "wall", "prefix");
    let t_start = Instant::now();
    let (mut rows, mut prompt, mut cached, mut prefill) = (vec![], 0usize, 0usize, 0f64);
    for (i, body) in bodies.iter().enumerate() {
        let mut body = body.clone();
        if body.get("model").is_none() {
            body["model"] = json!(client.model);
        }
        let r = match client.post(&body)? {
            Outcome::Reply(r) => r,
            Outcome::ContextFull(e) => bail!("request {i}: the context is full: {}", e.chars().take(200).collect::<String>()),
        };
        let c = r.cached_tokens.unwrap_or(0);
        (prompt, cached, prefill) = (prompt + r.prompt_tokens, cached + c, prefill + r.first_token_s());
        println!(
            "{:>4} {:>8} {:>8} {:>6.1}% {:>8.1}s {:>8.1}s  {}",
            i,
            r.prompt_tokens,
            c,
            100.0 * c as f64 / r.prompt_tokens.max(1) as f64,
            r.first_token_s(),
            r.wall_s,
            r.timings["prefix_reason"].as_str().unwrap_or("-")
        );
        let t = &r.timings;
        rows.push(json!({
            "i": i, "id": body["x_id"], "prompt_tokens": r.prompt_tokens, "cached": r.cached_tokens,
            "prefilled": r.prefilled(), "first_token_s": r.first_token_s(), "wall_s": r.wall_s,
            "prefix_reason": t["prefix_reason"], "system_tokens": t["system_tokens"],
            "snapshot_restored": t["snapshot_restored"], "snapshots_taken": t["snapshots_taken"],
            "snapshot_bytes": t["snapshot_bytes"],
        }));
    }
    let wall = t_start.elapsed().as_secs_f64();
    println!(
        "{cached} of {prompt} prompt tokens reused ({:.1}%) · first tokens {prefill:.0} s in all · wall {wall:.0} s",
        100.0 * cached as f64 / prompt.max(1) as f64
    );
    Ok(json!({"mode": "requests", "server": client.url, "file": file, "requests": rows,
              "prompt_tokens": prompt, "cached_tokens": cached, "first_token_s": prefill, "wall_s": wall}))
}
