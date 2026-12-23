//! arani-bench: long-running coding-agent sessions against an OpenAI-style chat server.
//!
//!     arani-bench tasks  [options]            live agent tasks with checked outcomes
//!     arani-bench replay [options] [--recall] a scripted session growing to --context tokens
//!     arani-bench requests --file F.jsonl     recorded request bodies, sent as they are
//!
//! options: --url http://127.0.0.1:8080/v1   --model muse   --api-key-env VAR   --repo DIR (e.g. ., default ../engine)
//!          --context N (replay, default 32768)   --decode-tokens 16   --file-chars 12000
//!          --max-steps 15   --max-tokens 3072   --reasoning-effort medium   --temperature 0
//!          --only repo,stats,lru   --python PATH (default: python3's)   --no-session   --quiet   --json FILE

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use arani_bench::client::Client;
use arani_bench::modes::{replay, tasks, ReplayOpts, TaskOpts};
use serde_json::json;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or_default();
    if !matches!(mode.as_str(), "tasks" | "replay" | "requests") {
        eprintln!("{}", include_str!("main.rs").lines().take(10).map(|l| l.trim_start_matches("//!").trim_start_matches(' ')).collect::<Vec<_>>().join("\n"));
        std::process::exit(2);
    }
    let (mut url, mut model, mut key_env) = ("http://127.0.0.1:8080/v1".to_string(), "muse".to_string(), None::<String>);
    // the default: the Python engine's repository, beside this checkout (the built-in tasks are about it)
    let mut repo = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(3).unwrap().join("engine");
    let mut repo_given = false;
    let mut ro = ReplayOpts { context: 32768, decode_tokens: 16, file_chars: 12000, recall: false };
    let mut to = TaskOpts { max_steps: 15, max_tokens: 3072, python: arani_bench::workspace::find_python(), verbose: true, only: vec![] };
    let (mut effort, mut temperature, mut sessions, mut out) = ("medium".to_string(), 0.0f64, true, None::<PathBuf>);
    let mut file = None::<PathBuf>;
    while let Some(flag) = args.next() {
        let mut val = || args.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--url" => url = val()?,
            "--model" => model = val()?,
            "--api-key-env" => key_env = Some(val()?),
            "--repo" => {
                repo = PathBuf::from(val()?);
                repo_given = true;
            }
            "--context" => ro.context = val()?.parse()?,
            "--decode-tokens" => ro.decode_tokens = val()?.parse()?,
            "--file-chars" => ro.file_chars = val()?.parse()?,
            "--recall" => ro.recall = true,
            "--max-steps" => to.max_steps = val()?.parse()?,
            "--max-tokens" => to.max_tokens = val()?.parse()?,
            "--reasoning-effort" => effort = val()?,
            "--temperature" => temperature = val()?.parse()?,
            "--only" => to.only = val()?.split(',').map(String::from).collect(),
            "--python" => to.python = val()?,
            "--no-session" => sessions = false,
            "--quiet" => to.verbose = false,
            "--json" => out = Some(PathBuf::from(val()?)),
            "--file" => file = Some(PathBuf::from(val()?)),
            f => bail!("unknown option {f}"),
        }
    }
    let key = match key_env {
        Some(v) => Some(std::env::var(&v).with_context(|| format!("${v} is not set"))?),
        None => None,
    };
    let mut client = Client::new(&url, &model, key);
    if mode == "requests" {
        // the bodies carry their own settings
        let result = arani_bench::modes::requests(&client, &file.context("requests needs --file")?)?;
        if let Some(p) = out {
            std::fs::write(&p, serde_json::to_string_pretty(&result)?)?;
            println!("wrote {}", p.display());
        }
        return Ok(());
    }
    client.sessions = sessions;
    client.extra.insert("temperature".into(), json!(temperature));
    client.extra.insert("reasoning_effort".into(), json!(effort));
    let repo = match repo.canonicalize() {
        Ok(r) => r,
        Err(e) if !repo_given => bail!(
            "{mode} reads a repository, and the default, the Python engine's beside this checkout ({}), isn't there ({e}): \
             give one with --repo DIR, e.g. --repo . for this checkout",
            repo.display()
        ),
        Err(e) => bail!("--repo {}: {e}", repo.display()),
    };
    let mut result = if mode == "replay" { replay(&client, &repo, &ro)? } else { tasks(&client, &repo, &to)? };
    result["reasoning_effort"] = json!(effort);
    result["temperature"] = json!(temperature);
    if let Some(p) = out {
        std::fs::write(&p, serde_json::to_string_pretty(&result)?)?;
        println!("wrote {}", p.display());
    }
    Ok(())
}
