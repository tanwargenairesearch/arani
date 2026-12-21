//! The agent's tools, confined to one directory: list_files, read_file, grep, and optionally
//! edit_file and run_tests. The same tools, outputs and limits as the Python engine's Workspace, so
//! the two harnesses give a model the same task, except read_file's cap: 16,000 characters (~4k
//! tokens) here against Python's 60,000, so one read can't append ~15k tokens to the context.
//!
//! Paths that resolve outside the root, symlinks included, are refused. This is not an OS sandbox:
//! run_tests runs the workspace's code (which the model may have edited) as this user, so point it
//! at a scratch copy.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

const SKIP: [&str; 5] = [".git", "__pycache__", ".pytest_cache", ".venv", "node_modules"];
const BIG: u64 = 2_000_000;
/// read_file's default cap, in characters; the model reads on with start_line
pub const READ_CAP: usize = 16_000;

pub struct Workspace {
    pub root: PathBuf,
    pub edits: bool,
    pub tests: bool,
    /// read_file cuts its output at this many characters (default READ_CAP)
    pub max_chars: usize,
    pub test_timeout: Duration,
    pub python: String,
}

type ToolResult = Result<String, String>;

fn function(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}})
}

/// The python3 this directory would run, by its full path. A version manager's shim (pyenv) picks
/// the interpreter by the working directory, and the tests run in scratch directories.
pub fn find_python() -> String {
    Command::new("python3")
        .args(["-c", "import sys; print(sys.executable)"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|p| !p.is_empty())
        .unwrap_or_else(|| "python3".into())
}

impl Workspace {
    pub fn new(root: &Path) -> std::io::Result<Self> {
        Ok(Self {
            root: root.canonicalize()?,
            edits: false,
            tests: false,
            max_chars: READ_CAP,
            test_timeout: Duration::from_secs(180),
            python: find_python(),
        })
    }

    pub fn schemas(&self) -> Vec<Value> {
        let mut s = vec![
            function(
                "list_files",
                "List files under a directory of the workspace (default: its root), with line counts.",
                json!({"path": {"type": "string", "description": "directory, relative to the workspace root"},
                       "depth": {"type": "integer", "description": "levels of subdirectories to show (default 2)"}}),
                &[],
            ),
            function(
                "read_file",
                "Read a text file, with line numbers. Long files are cut; read on with start_line.",
                json!({"path": {"type": "string"},
                       "start_line": {"type": "integer", "description": "first line to show, from 1 (default 1)"},
                       "end_line": {"type": "integer", "description": "last line to show (default: the end)"}}),
                &["path"],
            ),
            function(
                "grep",
                "Search files for a Python regular expression; prints path:line: text for each match.",
                json!({"pattern": {"type": "string"},
                       "path": {"type": "string", "description": "file or directory to search (default: the workspace root)"}}),
                &["pattern"],
            ),
        ];
        if self.edits {
            s.push(function(
                "edit_file",
                "Replace old_text, which must occur exactly once in the file, with new_text.",
                json!({"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}),
                &["path", "old_text", "new_text"],
            ));
        }
        if self.tests {
            s.push(function(
                "run_tests",
                "Run pytest on a test file or directory of the workspace; prints its output.",
                json!({"path": {"type": "string", "description": "default: tests"}}),
                &[],
            ));
        }
        s
    }

    /// Runs a call; Err is the message the model gets back.
    pub fn call(&self, name: &str, args: &Value) -> ToolResult {
        let schemas = self.schemas();
        let schema = schemas
            .iter()
            .find(|s| s["function"]["name"] == name)
            .map(|s| &s["function"]["parameters"])
            .ok_or_else(|| format!("unknown tool {name:?}"))?;
        let args = args.as_object().ok_or_else(|| format!("{name}: the arguments must be an object"))?;
        for k in args.keys() {
            if schema["properties"].get(k).is_none() {
                return Err(format!("{name} has no parameter {k:?}"));
            }
        }
        let missing: Vec<&str> =
            schema["required"].as_array().unwrap().iter().filter_map(Value::as_str).filter(|k| !args.contains_key(*k)).collect();
        if !missing.is_empty() {
            return Err(format!("{name}: missing required parameter(s) {}", missing.join(", ")));
        }
        let s = |k: &str, default: &str| -> Result<String, String> {
            match args.get(k) {
                None | Some(Value::Null) => Ok(default.to_string()),
                Some(Value::String(v)) => Ok(v.clone()),
                Some(v) => Err(format!("{name}: {k} must be a string, not {v}")),
            }
        };
        let int = |k: &str| -> Result<Option<i64>, String> {
            match args.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Number(n)) if n.is_i64() => Ok(n.as_i64()),
                Some(Value::String(v)) if v.trim().parse::<i64>().is_ok() => Ok(v.trim().parse().ok()),
                Some(v) => Err(format!("{name}: {k} must be an integer, not {v}")),
            }
        };
        match name {
            "list_files" => self.list_files(&s("path", ".")?, int("depth")?.unwrap_or(2)),
            "read_file" => self.read_file(&s("path", "")?, int("start_line")?.unwrap_or(1), int("end_line")?),
            "grep" => self.grep(&s("pattern", "")?, &s("path", ".")?),
            "edit_file" => self.edit_file(&s("path", "")?, &s("old_text", "")?, &s("new_text", "")?),
            "run_tests" => self.run_tests(&s("path", "tests")?),
            _ => unreachable!(),
        }
    }

    fn inside(&self, p: &Path) -> bool {
        p.canonicalize().is_ok_and(|c| c.starts_with(&self.root))
    }

    /// A workspace path: inside the root (by its text, then with symlinks resolved), and existing.
    fn path(&self, path: &str) -> Result<PathBuf, String> {
        let mut p = PathBuf::new();
        for c in self.root.join(path).components() {
            match c {
                Component::ParentDir => {
                    p.pop();
                }
                Component::CurDir => {}
                c => p.push(c),
            }
        }
        if !p.starts_with(&self.root) {
            return Err(format!("'{path}' is outside the workspace"));
        }
        if !p.exists() {
            return Err(format!("'{path}' does not exist"));
        }
        let real = p.canonicalize().map_err(|e| format!("'{path}': {e}"))?;
        if !real.starts_with(&self.root) {
            return Err(format!("'{path}' is outside the workspace"));
        }
        Ok(real)
    }

    fn rel(&self, p: &Path) -> String {
        let r = p.strip_prefix(&self.root).unwrap_or(p).to_string_lossy().to_string();
        if r.is_empty() {
            ".".into()
        } else {
            r
        }
    }

    /// Files under p, as Python's os.walk lists them: a directory's files (sorted), then its
    /// subdirectories; hidden and SKIP directories and symlinked directories are left out, and so
    /// are symlinks that point outside the workspace.
    pub fn files(&self, p: &Path) -> Vec<PathBuf> {
        let mut out = vec![];
        if p.is_file() {
            out.push(p.to_path_buf());
        } else {
            self.walk(p, &mut out);
        }
        out
    }

    fn walk(&self, dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else { return };
        let (mut files, mut dirs) = (vec![], vec![]);
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if !SKIP.contains(&name.as_str()) && !name.starts_with('.') {
                    dirs.push((name, e.path()));
                }
            } else if ft.is_symlink() {
                if e.path().is_file() && self.inside(&e.path()) {
                    files.push((name, e.path()));
                }
            } else if ft.is_file() {
                files.push((name, e.path()));
            }
        }
        files.sort();
        dirs.sort();
        out.extend(files.into_iter().map(|(_, p)| p));
        for (_, d) in dirs {
            self.walk(&d, out);
        }
    }

    fn text(p: &Path) -> Option<String> {
        if fs::metadata(p).ok()?.len() >= BIG {
            return None;
        }
        fs::read_to_string(p).ok()
    }

    pub fn list_files(&self, path: &str, depth: i64) -> ToolResult {
        let top = self.path(path)?;
        let mut lines = vec![];
        for f in self.files(&top) {
            let parts = f.strip_prefix(&top).map(|r| r.components().count()).unwrap_or(0) as i64;
            if parts > depth + 1 {
                continue;
            }
            lines.push(match Self::text(&f) {
                Some(t) => format!("{}  ({} lines)", self.rel(&f), t.matches('\n').count()),
                None => format!("{}  (binary)", self.rel(&f)),
            });
            if lines.len() >= 400 {
                lines.push("[... more files; list a subdirectory]".into());
                break;
            }
        }
        Ok(if lines.is_empty() { "(empty)".into() } else { lines.join("\n") })
    }

    pub fn read_file(&self, path: &str, start_line: i64, end_line: Option<i64>) -> ToolResult {
        let p = self.path(path)?;
        let text = fs::read_to_string(&p).map_err(|_| format!("'{path}' is not a text file"))?;
        let lines: Vec<&str> = text.lines().collect();
        let n = lines.len() as i64;
        let start = start_line.max(1);
        let end = match end_line {
            None | Some(0) => n,
            Some(e) => e.min(n),
        };
        let (mut out, mut size) = (vec![], 0usize);
        for i in start..=end {
            let row = format!("{i}: {}", lines[(i - 1) as usize]);
            let len = row.chars().count();
            if size + len > self.max_chars {
                if out.is_empty() {
                    // one line longer than the cap: show its start, so that start_line moves on
                    out.push(format!("{} [... line {i} cut at {} of {len} characters]", row.chars().take(self.max_chars).collect::<String>(), self.max_chars));
                    if i < end {
                        out.push(format!("[... cut at line {i} of {n}; read on with start_line={}]", i + 1));
                    }
                    break;
                }
                out.push(format!("[... cut at line {} of {n}; read on with start_line={i}]", i - 1));
                break;
            }
            out.push(row);
            size += len + 1;
        }
        Ok(if out.is_empty() { format!("(no lines {start}-{end}; the file has {n})") } else { out.join("\n") })
    }

    pub fn grep(&self, pattern: &str, path: &str) -> ToolResult {
        let rx = regex::Regex::new(pattern).map_err(|e| format!("grep: {e}"))?;
        let mut hits = vec![];
        for f in self.files(&self.path(path)?) {
            let Some(text) = Self::text(&f) else { continue };
            for (i, line) in text.lines().enumerate() {
                if rx.is_match(line) {
                    hits.push(format!("{}:{}: {}", self.rel(&f), i + 1, line.trim().chars().take(200).collect::<String>()));
                    if hits.len() >= 100 {
                        hits.push("[... more than 100 matches; narrow the pattern or path]".into());
                        return Ok(hits.join("\n"));
                    }
                }
            }
        }
        Ok(if hits.is_empty() { "(no matches)".into() } else { hits.join("\n") })
    }

    pub fn edit_file(&self, path: &str, old_text: &str, new_text: &str) -> ToolResult {
        let p = self.path(path)?;
        let text = fs::read_to_string(&p).map_err(|_| format!("'{path}' is not a text file"))?;
        let n = if old_text.is_empty() { text.chars().count() + 1 } else { text.matches(old_text).count() };
        if n != 1 {
            return Err(format!("old_text occurs {n} times in {path}; it must occur exactly once"));
        }
        fs::write(&p, text.replacen(old_text, new_text, 1)).map_err(|e| format!("edit_file: {e}"))?;
        Ok(format!("edited {path}"))
    }

    pub fn run_tests(&self, path: &str) -> ToolResult {
        self.path(path)?;
        let mut child = Command::new(&self.python)
            .args(["-m", "pytest", "-q", "-p", "no:cacheprovider", path])
            .current_dir(&self.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("run_tests: {e}"))?;
        let drain = |mut r: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut b = vec![];
                let _ = r.read_to_end(&mut b);
                String::from_utf8_lossy(&b).to_string()
            })
        };
        let (out, err) = (drain(Box::new(child.stdout.take().unwrap())), drain(Box::new(child.stderr.take().unwrap())));
        let deadline = Instant::now() + self.test_timeout;
        let status = loop {
            if let Some(s) = child.try_wait().map_err(|e| format!("run_tests: {e}"))? {
                break s;
            }
            if Instant::now() > deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("the tests took longer than {} s", self.test_timeout.as_secs()));
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let text = (out.join().unwrap_or_default() + &err.join().unwrap_or_default()).trim().to_string();
        let n = text.chars().count();
        let text = if n < 6000 { text } else { format!("[...]\n{}", text.chars().skip(n - 6000).collect::<String>()) };
        Ok(format!("exit code {}\n{text}", status.code().unwrap_or(-1)))
    }
}
