# Arani: notes for coding agents

Arani is a Rust inference engine for Apple Silicon. It runs one model today, Meta's Muse Glimmer 1.5 30B
(INT4), by driving Metal directly with no ML framework underneath. It comes with `arani-server`, an HTTP
server that speaks the OpenAI chat and Anthropic Messages APIs, and `arani-bench`, a harness that
benchmarks agent sessions against any OpenAI-style server. `README.md` has the design, the measurements
and the details of both programs; read it before a change that is more than a small fix.

## What you need

- A Mac with Apple Silicon. The tests, examples and benchmarks use the GPU, so Linux, Intel Macs and
  machines without a GPU can't run them. It was developed and measured on an M4 Pro with 48 GB; other
  chips are untested.
- Memory: the weights are 14.4 GB (the optional drafter adds 1.75 GB), and serving takes about 17-20 GiB.
  Under 32 GB is untested.
- macOS with the Xcode Command Line Tools (`xcode-select --install`) for the linker, and stable Rust from
  [rustup](https://rustup.rs). Xcode itself isn't needed: the Metal kernels are compiled from source when
  the engine starts.

## The model

The weights are not in this repository. Meta publishes them on Hugging Face under Apache 2.0, with the
Muse Glimmer Usage Policy (linked from the README). Download them with the `hf` CLI
(`pip install -U huggingface_hub`) and point the engine at the directory:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4
# optional, for speculative decoding:
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4-assistant

export MUSE_DIR=~/models/Muse-Glimmer-1.5-30B-INT4
export DFLASH_DIR=~/models/Muse-Glimmer-1.5-30B-INT4-assistant
```

Tests and examples read `MUSE_DIR` and `DFLASH_DIR`; the server takes `--model-dir` and `--draft`. Never
commit weights, access tokens or API keys.

## Layout

Every directory under `crates/` is a workspace member; its `Cargo.toml` has a one-line description.

- `crates/mtl`: a thin Metal runtime. Device, shared buffers, kernels compiled from source at run time,
  batched dispatch.
- `crates/core`: what more than one model's engine uses: the model and drafter traits, the speculative
  decoding loop, and shared kernels (MLX's 4-bit matmuls, vendored; attention over a ring-buffer KV cache;
  safetensors read through mmap).
- `crates/muse`: Muse Glimmer 1.5's decoder on Meta's packed INT4 checkpoint, its Metal kernels, the DFlash-2
  drafter, and many `examples/` that time and profile single kernels.
- `crates/chat`: the tokenizer, Meta's chat template, and parsing of messages and tool calls.
- `crates/server`: `arani-server`.
- `crates/bench`: `arani-bench`.
- `crates/vision`: the vision encoder, a CPU float32 reference.
- `tests/fixtures/`: small test models, conversations and reference outputs from an independent Python
  implementation. `scripts/` holds the scripts that regenerate them; those need that Python implementation,
  which is not in this repository.
- `LICENSE` is Apache-2.0. `NOTICE` lists the third-party code and data used.

## Build, test, run

Use `--release` for building, testing and running; that is how everything here is checked and measured.

```bash
cargo build --release
cargo test --release
```

- `cargo test --release` needs no weights. Tests that want Muse's tokenizer look in `MUSE_DIR`, then in the
  Hugging Face cache, and skip if neither has it.
- Tests that use the real model are ignored by default:
  `cargo test --release -p muse --test real -- --ignored --nocapture` (set `MUSE_DIR` and `DFLASH_DIR`).
- `arani-bench`'s pytest test is ignored too, because it needs pytest in the `python3` it finds:
  `cargo test --release -p arani-bench --test harness -- --ignored`.

Serve the model on `http://127.0.0.1:8080` (local connections only):

```bash
cargo run --release -p arani-server -- --model-dir $MUSE_DIR --max-context 65536
cargo run --release -p arani-server -- --model-dir $MUSE_DIR --draft $DFLASH_DIR   # speculative decoding

curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "muse", "messages": [{"role": "user", "content": "Hello"}]}'
```

Benchmarks against a running server (this one, or llama.cpp, vLLM or LM Studio with `--url` and `--model`).
`arani-bench` with no arguments prints its usage. `replay` reads a repository file by file, so give it one with
`--repo`; raise `--context` for long-context runs:

```bash
cargo run --release -p arani-bench
cargo run --release -p arani-bench -- replay --repo . --context 4096 --json replay.json
```

Single-kernel timings are examples, for instance `cargo run --release -p muse --example matmul`
and `cargo run --release -p muse --example speed -- $MUSE_DIR`.

## Working rules

- **Correctness first.** The engine is checked against reference outputs: logits, greedy tokens, chat
  template text and token ids. A failing check means the change is wrong. Don't loosen a tolerance,
  regenerate a fixture or skip a test to get a green run. If you think a reference is wrong, show the
  evidence in the commit message.
- **Measure speed on an idle machine.** Close other GPU work and other builds, run each measurement several
  times, compare medians, and say which chip, memory size, context length and weights revision you used.
  Keep a number out of the README unless it was measured that way.
- **Keep changes behind tests.** A new kernel or code path gets a test that fails without it. A speed change
  needs a correctness test next to it, since a faster wrong answer is not a gain.
- **Small commits, added by path.** One change per commit, staged with `git add -- <paths>` rather than
  `git add -A`, and a message of the form `area: what changed`, in plain words.
- **Don't edit generated files by hand.** The fixtures under `tests/fixtures/` come from the scripts in
  `scripts/`. If a change needs different fixtures, say so in the commit.
- **Third-party code keeps its licence.** Vendored code keeps its header and gets an entry in `NOTICE`.
- **Behaviour users see is documented.** A change to a flag, an API field or a number the README quotes
  updates the README in the same commit.
