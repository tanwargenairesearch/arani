# Arani

A Rust inference engine for Meta's Muse Glimmer 1.5 30B (INT4) on Apple GPUs, driving Metal
directly. It comes with arani-server, which serves OpenAI chat and Anthropic Messages APIs, and
arani-bench, an agent harness that benchmarks long-running agent sessions against any
OpenAI-style server over HTTP.

A Python engine on MLX came first and was the reference: every Rust stage was checked against
what it computes. That engine is not part of this repository. Labels such as A8 or A12 below
name its stages; R0-R8 are this engine's (see Status). The scripts that regenerate the test
fixtures need it (see Layout); the committed fixtures don't.

The name is Sanskrit: *araṇi* (अरणि), the pair of fire-sticks that kindle the Vedic fire.

Arani is an independent project. It is not affiliated with or endorsed by Meta.

## Requirements

- **A Mac with Apple Silicon.** Developed and measured on an M4 Pro with 48 GB. Other chips are
  untested.
- **Memory.** The model's weights are 14.4 GB, and the optional drafter adds 1.75 GB. Serving
  with the default two sessions takes about 17-20 GiB in all, depending on how much KV cache
  they've written (see "Weights read in place"). Under 32 GB is untested.
- **macOS with Xcode's Command Line Tools** (`xcode-select --install`) for the linker. The Metal
  kernels compile from source when the engine starts, so Xcode itself isn't needed.
- **Rust**, stable, from [rustup](https://rustup.rs).
- **The Hugging Face CLI** (`hf`) to download the weights: `pip install -U huggingface_hub`.

## Get the weights

The weights are not in this repository. Meta publishes them on Hugging Face under the Apache 2.0
License, and using them is also subject to the
[Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4
# optional: the DFlash-2 drafter, for speculative decoding
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir ~/models/Muse-Glimmer-1.5-30B-INT4-assistant

export MUSE_DIR=~/models/Muse-Glimmer-1.5-30B-INT4
export DFLASH_DIR=~/models/Muse-Glimmer-1.5-30B-INT4-assistant
```

The tests and examples below read `MUSE_DIR` and `DFLASH_DIR`. Without `MUSE_DIR`, the tests that
need Muse's tokenizer look for it in the Hugging Face cache, and skip if it isn't there.

## Why raw Metal

- **No framework underneath.** Rust owns the buffers, the kernels and the order they run in.
  Nothing builds a lazy graph each step, and the engine's memory is just its buffers.
- **Our kernels carry over.** The paged decode kernel v5 and the 4-bit small-batch matmuls were
  written in Metal Shading Language already. They need a kernel signature, nothing else.
- **Meta's checkpoint is read as stored.** The kernels decode Meta's packed INT4 directly: two codes
  per byte, fp16 scale and offset per 256-wide group, `w = (q + offset) * scale`. There's no
  conversion to another 4-bit layout.

## Layout

```
crates/
  mtl/     a thin Metal runtime: device, shared buffers, MSL compiled at run time with #define
           specialization and a pipeline cache, one command buffer per batch of kernels
  muse/    config, safetensors over mmap, the decoder's kernels (kernels.metal), attention
           (attention.metal: the reference kernel and v5), the ring-buffer KV cache, the forward pass;
           MLX's 4-bit matmul kernels (mlx/, vendored) and the small-batch ones (smallbatch.metal);
           the DFlash-2 drafter (drafter.rs, drafter.metal) and speculative decoding (spec.rs)
  chat/    the tokenizer and Meta's chat template (MiniJinja set up as transformers sets up Jinja2),
           and the agent's pieces: tool results, parsing turns and tool calls
  server/  arani-server: OpenAI chat and Anthropic Messages APIs; sessions keep their cache and exact
           token transcript
  bench/   arani-bench: the coding-agent harness and its benchmarks, against any OpenAI-style server
  vision/  Muse's vision encoder as a CPU float32 reference, checked against transformers
tests/fixtures/
  tiny_int4/         a tiny random Muse in Meta's INT4 layout + the Python engine's float32 outputs
  tiny_int4/drafter/ a tiny random DFlash-2 drafter for it + what the Python drafter computes
  chat_cases.json    conversations (tools, reasoning, tool results) with Python's text and token ids
  muse_reference.safetensors  the Python engine's float32 logits and greedy tokens on real Muse
  vision/            a synthetic image and the vision encoder's activations for it (transformers, CPU)
scripts/
  make_tiny_fixture.py     writes tiny_int4 (needs the Python engine, not included)
  make_chat_fixture.py     writes chat_cases.json (needs the Python engine)
  make_muse_reference.py   writes muse_reference.safetensors (needs the Python engine)
  make_drafter_fixture.py  writes tiny_int4/drafter (needs the Python engine)
  make_vision_fixture.py   writes vision/ (needs torch and transformers)
  vendor_mlx.py            flattens MLX's 4-bit matmul kernels (from the installed wheel) into core/src/mlx
```

The fixtures derived from the model (`muse_reference.safetensors`, `chat_cases.json`, `vision/`)
are computed values, not weights; NOTICE says where they come from.

## Build and run

```bash
cargo build --release
cargo test --release            # tiny-model and kernel tests; no weights needed beyond the tokenizer
cargo test --release -p muse --test real -- --ignored --nocapture   # the real model (MUSE_DIR, DFLASH_DIR)
cargo run --release -p muse --example speed -- $MUSE_DIR      # our matmul kernels against MLX's
cargo run --release -p muse --example profile -- $MUSE_DIR    # a prefill chunk's GPU time by kernel
cargo run --release -p muse --example matmul                  # 4-bit matmul TFLOPS, float32 vs 16-bit
cargo run --release -p muse --example attention               # prefill attention: v5 vs the blocked kernel
```

Serve Muse on `http://127.0.0.1:8080` (local connections only), and send it a request:

```bash
cargo run --release -p arani-server -- --model-dir $MUSE_DIR --max-context 65536
cargo run --release -p arani-server -- --model-dir $MUSE_DIR --draft $DFLASH_DIR   # speculative decoding

curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "muse", "messages": [{"role": "user", "content": "Hello"}]}'
```

Then run the agent benchmarks against it, or against any OpenAI-style server (llama.cpp, vLLM,
LM Studio, with `--url` and `--model`). `tasks` and `replay` work on a repository given with
`--repo`; the built-in task questions are about the Python engine's repository, which isn't
published, so on another repository use `replay` or `requests`:

```bash
cargo run --release -p arani-bench -- replay --repo . --context 131072 --recall --json replay.json
cargo run --release -p arani-bench -- tasks --repo ../engine --json tasks.json   # the Python engine's repository
```

There's no offline Metal compiler without Xcode, so kernels are compiled from source when the
engine starts, a few hundred milliseconds, then cached.

## Status

| | Stage | Done when | Status |
|---|---|---|---|
| R0 | Metal runtime | Kernels compile at run time and run in batches; buffer offsets; compile errors reported | done |
| R1 | Muse decoder on Meta's INT4 codes | Tiny model: logits = Python's float32 within 1e-4, prompt at once or token by token; greedy tokens identical. Real model: same against `make_muse_reference.py` | done: real logits within 6e-6, 24 greedy tokens identical |
| R2 | Tokenizer and chat template in Rust (`tokenizers`, `minijinja`) | Text and token ids identical to Python's for the same conversation, tools included | done |
| R3 | Decode speed: matvec near memory bandwidth, fused small kernels | tok/s against the Python engine (15 tok/s at batch 1) | done with MLX's kernels, vendored: 15.5 tok/s at 1k context, 14.0 at 128k |
| R4 | KV cache: ring buffers for sliding-window layers, bf16, prefix reuse; kernel v5 | Same logits as the reference kernel; reuse as long as the rings allow | done (tiny); radix tree across sessions: later |
| R5 | Prefill on the matrix units: 4-bit GEMM, chunks | Prefill tok/s against Python (~125 tok/s) | 120 tok/s from empty, 74 at 128k (Python: 119, 76), with half-precision matmuls |
| R6 | HTTP server: OpenAI-style chat with tool calls; sessions keep exact token transcripts | A continued session prefills only what's new | done, on real Muse |
| R7 | Agent harness in Rust: loop, confined tools, replay/recall/task benchmarks, any server | Python A12's tasks and replays, on both engines | done: 7/7 tasks; 128k replay, recall 3/3 |
| R8 | Speculative decoding (DFlash-2), 4-bit KV | Same tokens as greedy; tokens per step | speculative: done, 2.2–2.7× decode in the agent tasks; 4-bit KV: later |

## R1: the decoder

One forward pass, any number of tokens at consecutive positions, is encoded into one command
buffer: an embedding lookup, then per layer 15 kernels, then the final norm, lm_head and softcap.
Kernels (`crates/muse/src/kernels.metal`), all float32 activations:

- `embed`: dequantizes one row of the 4-bit embedding table, then RMS-normalizes it (Muse's
  embedding norm has no weight).
- `rms_norm`: three weight modes (none, Muse's centered `1 + w`, plain `w`). The residual add is
  fused into the post-sublayer norms.
- `qmv`: the 4-bit matrix-vector product. A 256-wide group is 32 code words, one per lane of a SIMD
  group. So each lane reads one word per row, x is read once for 4 rows, and the group's scale and
  offset are the same for the whole SIMD group: `acc += scale * (Σ q·x + offset * Σ x)`.
- `qk_norm_rope`: the weightless QK norm, q's 3.87 scale, then RoPE on local layers. A lane holds
  elements `l + 32j`, so the rotate-half partners (i, i + D/2) are in the same lane.
- `attn`: one SIMD group per (token, head), online softmax, sliding window. Now the reference
  that v5 is tested against (R4).
- `gate_mul`, `swiglu`, `softcap`: elementwise.

**Checked against Python.** On the tiny model, prompt logits match the Python engine's float32
forward to within 1e-4, and greedy decoding after a 2-chunk prefill gives its 16 tokens exactly.
Of 10 planted bugs, 9 failed the tests:
- an offset subtracted, nibbles in the wrong order;
- the RoPE sign, the window off by one;
- a norm weight not centered, no attention gate, no q scale;
- the embedding not normed, K/V stored one slot late.

The survivor, the post-sublayer norms using ε = 1e-5 instead of 1e-8, can't show on the tiny model:
its activations are too large for ε to matter.

## R2: chat format

`crates/chat` renders Meta's `chat_template.jinja` with MiniJinja configured the way transformers
configures Jinja2:
- `trim_blocks` and `lstrip_blocks`;
- Python string methods (`minijinja-contrib`'s pycompat);
- a `tojson` that writes what Python's `json.dumps` writes (`", "` and `": "` separators, non-ASCII
  kept, insertion order);
- `raise_exception`, `strftime_now`, and the `{% generation %}` tags removed (they only mark training
  spans).

The test renders 4 conversations (tools, reasoning, tool calls and results, every effort level).
Text and token ids equal Python's. Two planted bugs fail it: compact JSON separators, and
`lstrip_blocks` off.

The same crate has the agent's pieces:
- `tool_result_text`, `user_text` and the generation prompt, escaped as the template escapes;
- `parse_messages` (a generated turn → its messages, a cut-off one marked incomplete);
- `parse_tool_call` (`<atem:invoke>` → name and JSON arguments, checked against the tool's schema).

A transcript built from these pieces is token for token the template's rendering of the same
conversation.

## R4: KV cache and attention

`Cache` holds one sequence's K/V in every layer. Position p lives in slot `p % ring`:
- a global layer has a slot per position;
- a sliding-window layer has window + chunk slots (2048 + 512 for Muse), so its memory is fixed
  however long the context grows.

A position takes 1 KiB per layer in bf16 (K and V, 2 heads of 128). At 128k tokens the 13 global
layers hold 1.6 GiB and the 39 local layers 98 MiB.

**Prefix reuse.** `prefill` keeps the longest common prefix of the cached tokens and the new
prompt, and runs the rest. A sliding-window layer can rewind only while its ring still holds the
window before the rewind point. That covers an agent's next step (the prompt only grows) and a
replayed step (a few tokens back), but not three questions asked one after another after a long
transcript: each answer pushes the branch point out of the rings.

**Checkpoints.** So each prefill first copies the sliding-window rings (98 MiB in bf16) at the
point where it starts running tokens. Global layers need no copy: their rows before that point
aren't overwritten while the cache stays at or past it. A rewind the rings can't serve goes back
to the checkpoint, if that is at or before the rewind point, and recomputes from there. The second
recall question then recomputes about 25 tokens instead of 128k.

**Snapshots** (`Cache::snapshot`, `restore`) copy a whole cache at its current length. arani-server
uses them for prefixes that sessions share. When a new conversation shares at least 256 tokens
with another session (the system prompt and tools, say), it prefills to the end of that prefix,
snapshots there, and later sessions start from the snapshot. Restored logits equal recomputed ones
bit for bit (tiny model, our matmul kernels).

**Attention: kernel v5.** It is the Python engine's matrix-unit decode kernel, ported to the rings:
- 8 query heads × 8 keys per 8×8 MMA tile, so a key is read once for the 16 query heads sharing it;
- the keys split across threadgroups for decode, then merged by a second kernel;
- every token of a prefill chunk as its own row.

Tested on random data at Muse's shapes and the tiny model's against the reference kernel and a
float64 CPU softmax: decode, prefill chunks, wrapped rings, windows, forced splits (some empty),
float32 and bf16 caches. All agree within 2e-5. Of 5 planted bugs, 4 fail the test. The survivor
takes the tile max from one score of two. That gives the same results by design (softmax doesn't
depend on its shift), so it isn't a missed bug.

## R5: prefill matmul

`qmm` multiplies tiles of 32 tokens × 64 weight rows. Each step:
1. the threadgroup copies a 32-wide slice of x and the dequantized weights into threadgroup memory;
2. 4 SIMD groups multiply them as 8×8 MMAs.

A weight is read once per 32 tokens (qmv: once per 8). Forwards of 16 tokens or more use it.
Checked against a CPU matmul, with the row count not a multiple of the tile and token counts on
either side of 32. On real Muse it prefills 96 tok/s; MLX's kernels (below) 109, now the default.

## R6: arani-server

Two APIs over one engine:
- `POST /v1/chat/completions`: OpenAI chat requests with tools, streamed or not, plus a `session`
  extension.
- `POST /v1/messages`, plus `/v1/messages/count_tokens`: Anthropic Messages requests, as Claude Code
  sends them, streamed or not.
- `GET /v1/models` answers in both shapes.

The same conversation becomes the same prompt tokens through either API. Thinking blocks become
reasoning; tool_use and tool_result become tool calls and tool messages. `cache_control` and the
server tools are ignored, and `timings.ignored` lists what a request asked for that was ignored.
Effort is `reasoning_effort` (low, medium, high, xhigh; none and minimal map to low, max to xhigh),
or Anthropic's thinking settings: enabled or adaptive thinking takes `output_config.effort`, and no
thinking is low. Every response gives the effort it used and the one requested.

Streams send reasoning and text as they decode, each tool call whole once it parses, a keepalive
every 10 s of silence (a long prefill, a queue), and the timings at the end. A stream assembles into
the same message as the non-streamed reply.

With the drafter (`--draft`), every request speculates, and each accepted token is handed out once:
- greedy requests (temperature 0) go through `spec::decode_each`, which drafts every step;
- sampled requests go through `spec::decode_each_sampled`. A draft is kept with the probability the
  model gives it, after temperature, top-k and top-p; otherwise the token is sampled from the rest
  of that distribution. A sampled reply therefore has the distribution plain sampling gives.
  `--spec-policy adaptive` (the default) takes plain steps while drafting is slower than not
  drafting; `always` drafts every step.

The sampler draws from a generator seeded by the request's `seed` (an extension on
`/v1/messages`). A request without one gets 53 bits from the OS, echoed as `timings.seed`;
sending that back repeats the draws. Before this was so, the seed came from the server's request
count. Runs at T > 0 that started a fresh server each time therefore repeated each other: the nth
request of every process drew the same seed. Runs at T 0 never used it. Without the drafter, or
under `--spec-policy always`, a seed repeats a sampled reply. The adaptive policy decides from
measured step times, so under it the same seed can take other steps and give another reply.

At temperature 1 (top-k 64, top-p 0.95, effort low, 512 tokens, seeds 1 to 3, medians; M4 Pro), a
story decodes at 19.5 tok/s and a Python module at 25.2, against 15.4 for both without the
drafter. `--spec-policy always` gives 19.4 and 25.6. Drafting steps keep 2.1 to 4.8 tokens, and
choosing tokens takes 0.3 to 0.5% of decoding.

Sessions keep a conversation's KV cache and exact token transcript. A request that names no
`session` is routed: to the session whose conversation it continues; else to one whose cache holds
its prompt well past the system block; else to a new session, in place of the least recently used.
`--sessions N` sets how many (default 2). `timings.route` says which, and `timings.evicted` which
session gave way. A new session takes the evicted one's caches, emptied (`truncate(0)`), instead
of allocating new ones: at `--max-context 139264` a new cache's 2 GB (13 global layers × 139,264
positions × 1 KiB, plus the rings) are zeroed on the CPU.

When a request sends back the session's messages and our last reply, followed by tool results, user
messages or system notices, only those are tokenized and appended. The model's own tokens are never
re-rendered, so the cache always matches. Clients rewrite replies (`null` content, re-serialized
arguments, dropped reasoning, arguments filled in with the schema's default), so the reply is
compared by its text and its calls' ids, names and arguments, without those defaults. If the client
changed our reply, the transcript up to it stands, and the reply is written as the client has it.
Our reasoning is put back in if the client dropped it and the calls are ours. The transcript's
system block holds the tools and the reasoning strength, so a continuing request that changes
either is rendered whole; otherwise the model would keep the old ones. An effort the server doesn't
know is a 400. Any other request is rendered whole, and the cache still reuses its longest prefix.
`timings.prefix_reason` says which case applied: continued, reply edited, new session, history
changed, tools changed or effort changed.

Prefix hygiene:
- A session's prompts all carry the date it started, so its system block stays the same past
  midnight. A session opened after midnight renders the new day, which parts from snapshots taken
  the day before at the day (token 39 of Muse's system block), and from another run's prompts.
  `--date YYYY-MM-DD` pins one date for every session, for runs that must send the same prompts
  whatever the clock; `timings.date` gives each prompt's. Routing compares a request with each
  session as that session renders it, so a retry or an assistant prefill sent after midnight still
  finds the session that holds its prompt.
- A fresh prompt's system block (system message, tools, effort) is snapshotted where it ends, so
  later conversations with the same setup start from there, in any session. `--snapshots N` sets
  how many are kept (default 4; 0 turns them off), and `--snapshot-max-gib G` their size in all
  (default 2): the least recently used go first, and one larger than that is not taken.
- Every prompt's end is checkpointed (`Cache::checkpoint`), so a next prompt that leaves the reply
  out rewinds there. `timings.checkpoint_ms` gives the copy's time.

Measured on M4 Pro with `arani-bench requests` on the 30 BFCL first prompts (130,518 tokens,
`--sessions 2`, the two builds alternating, 3 runs each, medians). Against the phase B baseline
(commit "server: a continuing request with changed tools or effort renders afresh"), the date pin
and snapshots (the next commit, "server: prefix hygiene, a pinned date per session and a
system-block snapshot"):
- reuse 69,207 prompt tokens instead of 34,188;
- cut the time to first token from 838.7 s to 536.9 s over all prompts, and from 37.1 s to 7.8 s
  per prompt (median).

In `arani-bench tasks` with the drafter, `checkpoint_ms` has a median of 1.6 ms and a maximum of
9.8 ms: 0.04% of prefill and decode.

Snapshots live in CPU memory. Each holds the sliding-window rings (98 MiB) and the global layers'
rows up to its point (13 KiB a token): 131 MiB at 2.6k tokens, 150 MiB at 4k, 1.8 GiB at 139k, so
four could take 7 GiB without the byte cap. `timings.snapshot_bytes` gives what all held snapshots
take. In the runs above they came to at most 0.63 GiB (BFCL first prompts) and 0.43 GiB
(`arani-bench tasks`). In phase C's block E (drafted `arani-bench tasks` at T 0, 3 runs, the build
at commit "Server: a new session takes the evicted one's caches, emptied"), the server's peak
footprint was 6.63 GiB against 6.43 in phase B, with `kv_bytes` unchanged at 1.82 GiB. What the
snapshots bought: 16,511 prompt tokens prefilled instead of 18,550, and a drafted time to first
token of 5.13 s instead of 5.63.

Switches for experiments:
- `--transcript client` renders every prompt from the client's messages, as llama.cpp does.
- `--prefix-reuse off` prefills every prompt from token 0.
- `--check-reuse` prefills each prompt again in a scratch cache and compares logits: the argmax,
  the largest difference, and the top-2 margin, after prefill (`reuse_check`) and for the first 64
  decoded tokens (`decode_check`, decode path against prefill path). It is untimed: it doubles the
  prefill.
- `--log FILE` appends every request's timings as JSON Lines.

Responses carry `usage` (with `cached_tokens`; Anthropic's `cache_read_input_tokens`) and
llama.cpp-style `timings`: prefill and decode milliseconds and rates, queue time, KV bytes, and
`tool_call_errors`. Tool calls the model wrote badly come back with an `x_error` explaining why.
A call whose tool the model wrote as a namespace (`Bash.Bash`, `functions.Bash`, or a cut
`ToolSearch.T` addressed to ToolSearch) is made to that one tool, and `tool_names_resolved` lists
what it wrote: the template's examples show namespaced tools as `namespace.function`. A name whose
parts name two tools, or that disagrees with the message's recipient, stays an error.
`prompt_sha256` is the SHA-256 of the prompt's token ids, each as 4 little-endian bytes: equal
hashes mean the model got the same prompt, which the clients' request bodies can't show (the server
renders the template and the date into it), and another runtime's tokens hash the same way.
`render_ms` is the CPU time from taking a request to starting its prefill: routing (and opening a
session, if the request needs a new one), rendering and tokenizing the prompt, comparing it with
the transcript, planning reuse. A `sample` profile put nearly all of it in allocating and zeroing
a new session's cache and freeing the evicted one's. Measured on M4 Pro (158-token prompts, each in
a new session, `--sessions 2`, the two builds alternating, 2 runs each, medians), before and after
the commit "Server: a new session takes the evicted one's caches, emptied":

| request | before | taking the evicted caches |
|---|---|---|
| evicts a session (36) | 100.4 ms | 0.1 ms |
| opens one in a free place (4) | 90.2 ms | 89.0 ms (still allocates) |

Render plus prefill of an evicting request went from 1444 to 1359 ms.

With the drafter, `draft_steps` counts the steps that drafted and `plain_steps` those the policy ran
plain. `sample_ms` is the time spent choosing tokens (building the distribution and drawing), and
`spec_policy` gives the server's policy.

A client that hangs up stops its request. The server asks whether the client is still there
between prefill chunks (512 tokens on Muse: 4 to 7 s each at R5's rates, from empty to 128k) and
after every decoded token. Before, it asked only when it had something to send, so a long prefill
ran to its end with no one waiting, and so did a tool call's body. A prefill the client left keeps
the chunks it ran in the session's cache, and a retry of the same prompt starts from there. The
session's conversation stays as it was, and the reply is empty, with `timings.client_left_in`
"prefill". A client that leaves during decode leaves the reply so far in the session
(`client_left_in` "decode"), as before. The server logs each one on stderr. A proxy between
client and server has to close its own connection to the server when its client leaves, or the
server never sees it.

Tests (52, on the real tokenizer and a tiny model; each change has a planted bug that fails them):
- a continued transcript equals the template's rendering when the model wrote what the template
  writes, system notices and images included;
- a changed history renders afresh; a changed tool list or effort renders afresh, with the new
  tools or effort in the system block;
- a reply sent back without its reasoning, or with schema defaults filled in, continues;
- an edited reply keeps the transcript before it, and our reasoning goes back only into our own
  calls;
- user messages are written as the template writes them;
- a session keeps its date; a new conversation starts from the system block's snapshot;
- a new session starts empty in the caches of the one it evicts, and decodes as in a fresh engine;
- snapshots stay within their byte cap, the least recently used going first, and the size the
  server counts before taking one is what it holds;
- routing finds a conversation's session, and a prompt-end checkpoint serves a client that drops
  the reply;
- with reuse off every prompt is prefilled whole, and `--check-reuse` finds reuse equal to a
  fresh prefill;
- the reply builder streams what whole messages gave, commentary held until a call;
- both APIs: streamed chunks and events add up to the reply, a Messages request is its chat
  twin, and an overlong prompt fails as Anthropic's API does;
- greedy, top-k and top-p sampling;
- a sampled request speculates, and at top-k 1 gives greedy's transcript with the drafter and
  without; a seed repeats a sampled reply without the drafter and under `--spec-policy always`.
  Of 3 planted bugs, all 3 fail: sampled requests decoded plain, a distribution without its top-k,
  and `--spec-policy` ignored;
- a request without a seed draws one from the OS and echoes it, and the echoed seed repeats the
  reply. Of 2 planted bugs, both fail: the seed from the request count, and echoing only a seed
  the request sent;
- a client that leaves during prefill stops it before the next chunk, the request doesn't become
  a turn, and a retry resumes from the chunks that ran and gives a fresh engine's tokens (with
  the drafter, its drafts too); one that leaves during decode is noticed at the next token, even
  one that sends nothing; a hang-up closes its request on both APIs, streamed or not; a prefill
  in chunks gives one prefill's logits bit for bit, and its caches. Of 5 planted bugs, all 5 fail:
  no check between chunks, the left request recorded as a turn, no check per token, the
  drafter's tap dropped after the first chunk, and a handler that waits for the engine in a
  detached task;
- with `--date`, every session renders the pinned date whatever the clock, a new session starts
  from the whole system block's snapshot, and the prefix route finds a conversation's session
  after midnight; without it, a session keeps its own date and timings say so; the prompt hash is
  SHA-256 as FIPS 180-4 and Python's hashlib give it, and changes with the date; `--date` takes
  only YYYY-MM-DD. Of 5 planted bugs, all 5 fail: a new session's date from the clock, the route's
  render from the clock, the hash without the prompt's last token, any month taken, and timings
  giving the engine's date rather than the session's;
- without `--date`, a request sent after midnight still finds the session that holds its prompt,
  opened the day before, and a new conversation gets today's date. The planted bug, the route
  rendering every session with today's date, fails it.

## R7: arani-bench

The Python engine's agent loop and benchmarks (A12), as a client of any OpenAI-style server:
- **tools:** `list_files`, `read_file`, `grep`, `edit_file`, `run_tests`, with the same outputs and
  limits as Python's `Workspace`, except `read_file`'s cap: 16,000 characters (about 4k tokens)
  against Python's 60,000, so one read can't add ~15k tokens to the context. A cut says which
  `start_line` reads on, and a line longer than the cap shows its start. Paths are confined to the
  workspace, symlinks included. Arguments are checked against the schemas. pytest runs with a
  timeout.
- **the loop:** replies go back exactly as the server sent them; bad calls are reported to the model
  as errors. It stops on an answer, max steps, max tokens or a full context.
- **replay:** reads the repository file by file to a target context, measuring the first token and
  decode speed each step. `--recall` plants three facts at 10/50/90% depth and asks for them at the
  end.
- **tasks:** five questions about the Python engine's repository, and two bug-fix projects checked by
  pytest.
- **requests:** recorded request bodies (JSON Lines), sent as they are and in order, reporting how
  much of each prompt the server reused and how long the rest took. `traces/bfcl_first_prompts.jsonl`
  holds the first request of each of the 30 BFCL multi-turn conversations from the engine
  comparison, one session each.

Tested against a scripted HTTP server, so no model is needed:
- tool calls, the errors the model sees, and what goes back;
- every stop reason;
- path confinement;
- pytest output and its timeout (an ignored test, as it needs pytest:
  `cargo test -p arani-bench --test harness -- --ignored`).

## R3 and R5: MLX's matmul kernels, vendored

Our own 4-bit kernels left a gap to the Python engine. Our `qmv` reached about 165 GB/s of weight
reads against MLX's ~210, and our fp32 `qmm` about 5.2 TFLOPS against ~7. MLX's kernels are MIT-
licensed Metal source, so the engine now runs them directly:

- `scripts/vendor_mlx.py` flattens the 17 headers of MLX 0.32.3's `quantized.h` (from the installed
  wheel) into `crates/core/src/mlx/quantized.metal`, next to MLX's license. The runtime compiler
  can't follow `#include`s, so the file is one piece.
- `mlx.rs` instantiates `affine_qmv`, `affine_qmv_fast` and `affine_qmm_t` for float32 activations
  and Meta's group of 256 (MLX's templates take 256 as they are).
- **The codes are used as stored.** MLX's 4-bit packing is Meta's byte for byte. Only the group
  parameters change form: Meta's `(q + offset) · scale` is MLX's `q · scale + bias` with
  `bias = offset · scale`, computed once at load in float32. That's exact (a product of two fp16
  values fits in float32), and costs 0.9 GB more memory.
- `Muse::matmul` picks MLX's (the default) or ours, so the two can be timed against each other.

Measured on real Muse (`examples/speed.rs`, bf16 KV cache, M4 Pro). GPU time is within ~1 ms of
wall time throughout, so CPU overhead isn't where the difference comes from.

| | ours | MLX's |
|---|---|---|
| decode at 1k context | 86.2 ms/token (11.6 tok/s) | **64.6 ms (15.5 tok/s)** |
| decode at 128k | 93.5 ms (10.7 tok/s) | **71.7 ms (14.0 tok/s)** |
| prefill 2048 tokens from empty | 95.9 tok/s | **109.2 tok/s** |
| 512-token chunk after 128k | 60.3 tok/s | **66.2 tok/s** |

## Small batches: 5–16 rows

A speculative verify step runs 8 rows; the drafter's block 8 or 16. Neither regime suits the
kernels above. MLX's matrix-vector kernel reads the weights once per row, and its 32-row tiles do 4×
the arithmetic at 8 rows. Our `qmv` with 8 tokens per weight read was worse still: an 8-row
forward of real Muse took **364 ms**, 5.6× a 1-row one.

`smallbatch.metal` ports the Python engine's A9 kernels. They run on the matrix units, each lane
dequantizing two nibbles of one weight word straight into its 8×8 fragment, with no threadgroup
memory and no barriers. The K-permuted variant serves 5–8 rows, the plain one 9–16, and MLX handles
the rest. An 8-row forward now takes **109 ms**, 1.7× a 1-row one, the same as Python's 110 ms.
Both variants are checked against a CPU matmul for every row count from 5 to 16, with and without
padding rows.

## R8: speculative decoding with DFlash-2

The Python engine's A8, in Rust. The drafter (`drafter.rs`) fills a whole block of guesses in one
forward:
- **context:** Muse's layers 1, 13, 25, 37 and 49, through `fc`;
- **block:** 5 bidirectional layers wrapped in dynamic convolutions;
- **drafts:** Muse's `lm_head` with raw logits, rescored by the bigram selector.

Muse checks the drafts in one forward (`spec.rs`). What the engine needed:

- **A tap on the forward pass** (`model::Tap`). Muse copies the five layers' outputs side by side
  as each chunk runs. The drafter encodes its context work (`fc`, norm, K/V for its 5 layers) into
  the same command buffer. A long prompt hands over only the chunks in its last 2048-token window,
  which is all the drafter attends to.
- **The drafter's own ring.** Its context K/V lives in a ring of window + chunk slots, like Muse's
  sliding-window layers. It records which tokens it holds, so after a rewind or a snapshot restore
  it keeps exactly the context that still matches. Positions it never saw are left out of
  attention.
- **Rollback is truncation.** A verify step writes k+1 positions and keeps the anchor plus the
  accepted drafts. Rejected slots lie past the new length and are rewritten before anything reads
  them, in Muse's rings and the drafter's, as long as a step writes fewer than CHUNK positions.
  Both caches end up holding what plain decoding would leave.
- **The selector on the GPU.** Two kernels end the drafting forward (`drafter.metal`):
  - `topk` gives each of the k rows of 202,048 logits a threadgroup. Each thread keeps the best 16
    of its share in registers; each SIMD group merges its 32 lists in 16 rounds of `simd_max`,
    and one SIMD group merges those.
  - `walk` picks slot by slot, one SIMD group per candidate: logit + ⟨predecessor[prev] ⊙ hp,
    successor[candidate]⟩, from the codebooks on the GPU (2 × 103 MB of bf16).

  A drafting step reads back k token ids, not k × 202,048 logits, and its buffers are allocated
  once rather than per step.

**Exactness.**
- *Tiny model* (`tests/drafter.rs`, against the Python drafter):
  - Muse's captured states match Python's within 1e-5;
  - the drafter's block hidden states match within 1e-4, with drafts identical, at two anchors and
    with the ring wrapping;
  - speculative output equals greedy decoding at k = 1, 3 and 7 (blocks of 4 and 8), with 4-token
    chunks, after a stop token, and across a continued and a branched conversation.

  Of 4 planted bugs, all 4 fail the tests: a convolution without its previous row, an attention
  window one key too wide, the selector switched off, and a rejected token kept.
- *The selector's kernels* (unit tests in `drafter.rs`):
  - `topk` matches a stable sort, ties included (to the lower index), at 37 to 202,048 values;
  - `walk` matches a CPU walk with float32 and bfloat16 codebooks.

  Of 5 planted bugs, all 5 fail: ties to the higher index, evicting the wrong one of a thread's
  tied entries (which only a case built for it reaches), no tie rule at all, a walk that ignores
  the previous pick, and one without the hidden projection.
- *Real Muse, float32 KV:* the 24 reference tokens come out identical at k = 7 and k = 15.
- *bf16 KV:* an 8-row and a 1-row forward round differently, so at a near-tie speculative decoding
  can pick the other token, as Python's A8 found. In the agent tasks below, one transcript of seven
  differed (by 12 tokens).

**Measured** (real Muse, M4 Pro, k = 7 with a block of 8, the Python engine's best configuration). Rust figures are per
full step on the path the server uses (`examples/specstep` on the phase B baseline: bf16 KV, f16 prefill, 256 tokens,
6 repeats over 2 runs, median):

| | Rust | Python (A8) |
|---|---|---|
| verify, 8 rows | 119.7 ms (117.7 ms GPU) | 110 ms |
| draft | 18.1 ms (17.4 ms GPU) | 17.2 ms |
| whole step | 140.2 ms, 5.1 ms of it off the GPU | |
| tokens per step, reference prompt | 4.55 | 3.85 (3 other prompts) |

An earlier version of this table gave 109 ms to verify and 14.7 ms to draft. Those were averages over the 5 steps of
`tests/real.rs`'s 24-token run, whose last step drafts nothing and verifies 1 row. On that same test path, picking the
top 16 on the CPU instead of with `topk` on the GPU took 18.8 ms against 14.7, about 5 ms of it reading the
7 × 202,048 logits. k = 15 with a block of 16 accepts more (5.75 tokens per step) but costs 193 ms to verify, so
k = 7 stays the default (`--draft-k`, `--draft-block`).

## Measured on real Muse

**Agent tasks** (`arani-bench tasks`: 5 repository questions and 2 bug fixes; greedy, reasoning
effort medium, bf16 KV):

| engine | passed | wall time | decode |
|---|---|---|---|
| Python (A12) | 7/7 | 6.3 min | 14.6–15.0 tok/s |
| Rust, our kernels | 7/7 | 7.5 min | 11.5 tok/s |
| Rust, MLX's kernels | 7/7 | 6.1 min | 15.3 tok/s |
| **Rust, MLX's kernels + DFlash-2** | **7/7** | **4.3 min** | **33.5–40.9 tok/s** |

Prefill is the same with and without the drafter (the first token of a step: 2.4–15.7 s). What's
left of the 4.3 minutes is mostly prefill.

**128k replay with recall** (`arani-bench replay --context 131072 --recall`): reading the Python
engine's repository file by file to 133.6k tokens, then asking for three facts planted at 10%, 49%
and 88% depth.

| | Rust (MLX's kernels) | Python (A12, bf16) |
|---|---|---|
| prefilled | 131,680 tokens in 1699 s (77.5 tok/s) | 133,273 in 1462 s (91.2 tok/s) |
| prefill at 2k / 68k / 133k | 103 / 78 / 65 tok/s | 119 / 80 / 76 tok/s |
| decode at 2k / 68k / 133k | 15.2 / 14.5 / 13.8 tok/s | 14.0 / 8.6 / 13.2 tok/s |
| KV cache at 133k | 1.87 GB | 2.95 GB |
| recall | 3/3 | 3/3 |

Rust decodes faster at every length. Its KV cache is a third smaller, because sliding-window layers
keep rings of 2560 slots, not every position. Prefill is behind. Python runs MLX's matmuls on bf16
activations, against Rust's float32, and at long contexts the chunks' attention costs more.

## Prefill: where the time goes, and half precision

`examples/profile.rs` runs each kind of kernel in its own command buffer (`Muse::profile`) and adds
up the GPU time. For one 512-token chunk with float32 matmuls:

| | after 0 tokens | after 16k | after 128k |
|---|---|---|---|
| total | 4.60 s (111 tok/s) | 5.06 s (101 tok/s) | 7.53 s (68 tok/s) |
| matmuls | 4.51 s, 98% (5.4–6.0 TFLOPS) | 4.56 s, 90% | 4.54 s, 60% |
| attention, 13 global layers | 6 ms | 321 ms | 2.81 s, 37% |
| attention, 39 sliding-window layers | 17 ms | 118 ms | 117 ms |
| norms, RoPE, KV stores, element-wise | 65 ms | 66 ms | 66 ms |

So prefill is the 4-bit matmuls, plus the global layers' attention at long contexts. That
attention is 14.3 TFLOP at 128k, done at 5.1 TFLOPS, and the matmuls are where Python was ahead.
Python runs MLX's kernels on bf16 activations. `examples/matmul.rs` times MLX's 32-row-tile kernel
on Muse's 6656 → 19968 projection, 512 rows:

| activations, scales, biases | time | TFLOPS |
|---|---|---|
| float32 | 22.8 ms | 5.97 |
| half | 20.0 ms | **6.79** |
| bfloat16 | 20.0 ms | 6.79 |

The 16-bit types move half the bytes through threadgroup memory. The matrix units run no faster in
16 bits (A9 found the same), but the kernel spends less time feeding them.

**`Prefill::F16`** runs a prefill's tile matmuls (past 16 tokens) in half precision. x is converted
on the way in, y on the way out, and the scales and biases (`offset · scale`) are kept as half too
(0.45 GB). Everything else stays float32: norms, attention, decode, and speculative verify (8 rows,
the small-batch kernels). On real Muse with a bf16 KV cache, against Python's float32 logits
(`tests/real.rs`):

| prefill matmuls | logits relative error, rows 0 / 82 / 163 | greedy tokens |
|---|---|---|
| float32 | 2.2e-4 / 4.4e-3 / 1.9e-3 | 24/24 |
| **half** | 6.4e-4 / 5.5e-3 / 4.6e-3 | 24/24 |
| bfloat16 | 8.0e-3 / 3.8e-2 / 3.2e-2 | 24/24 |

Half moves the logits by about as much as the bf16 KV cache already does. bfloat16 is as fast and
seven times further off, so it isn't offered. Nothing overflowed, though half's range (±65504) is
what to watch. `arani-server` prefills in half by default (`--prefill f32` to turn it off). The
library defaults to float32, so the exactness tests are unchanged.

| prefill (`examples/speed.rs`, bf16 KV) | float32 | half | Python (A12) |
|---|---|---|---|
| 2048 tokens from empty | 109.1 tok/s | **119.7 tok/s** | ~119–125 tok/s |
| a 512-token chunk after 1k | 106.9 | **119.5** | |
| a 512-token chunk after 128k | 69.2 | **74.4** | 76 |

What's left at long contexts is global attention: 2.7 s of a chunk's 6.9 s at 128k. The next
section tries the obvious fix and finds it isn't one.

## Prefill attention: a negative result

v5 runs one threadgroup per token, so every token reads the layer's 134 MB of keys and values
(at 128k). That's more than the system cache holds, so v5 looked bound by those reads.
`attn_prefill` (attention.metal) tests that:
- a threadgroup takes a block of TQ tokens of one KV head, with (token, head) pairs as rows, one
  8-row tile per SIMD group;
- it stages each tile of keys and values in threadgroup memory once for all of them;
- each row keeps its own causal and window mask.

It passes the same tests as v5 (`tests/attention.rs`: three block sizes, float32 and bf16 caches,
wrapped rings, per-row window starts, blocks whose rows span tokens). Of 3 planted bugs, 2 fail
them. The survivor removes a guard against `exp2(-inf - -inf)`, which this GPU's fast math happens
to absorb.

`examples/attention.rs`, one 512-token chunk on Muse's shapes, bf16 cache, fastest of 7 on a quiet
GPU:

| one layer's attention | v5 | blocked, 2 / 4 / 8 tokens |
|---|---|---|
| global, after 16k | 27.2 ms | 31.9 / **25.9** / 29.7 ms |
| global, after 128k | 245.8 ms | 252.3 / **241.5** / 243.6 ms |
| window 2048, after 128k | **3.0 ms** | 3.2 / 4.6 / 3.5 ms |

At best that's 2–5% on global layers, about the noise level, and sliding-window layers get slower.
Two variants did no better. Scoring a whole 32-key tile before one softmax update (one rescale of
the output per 32 keys, not per 8) was level. Staging keys as float, so each is converted once
rather than once per SIMD group, was 10–30% slower: twice the threadgroup-memory traffic, half the
tile.

So v5 isn't bound by key reads: tokens running side by side share them through the cache. It runs
at 4.5–5.2 TFLOPS against 6.8 for MLX's half-precision matmul. What limits it is the work per key:
- the multiplies on the matrix units;
- the online softmax (a max, exp2 and rescale per row);
- converting bf16 keys and values to float.

Sharing reads can't fix that. v5 stays the default; `AttnKind::Blocked` keeps the blocked kernel
for measuring on other chips.

## Weights read in place from the files

Arani used to copy every tensor from the mapped safetensors files into Metal buffers it
allocated. That made the weights process memory: they counted in the process's footprint (19.1 GiB
in the llama.cpp comparison, against llama.cpp's 5.8 GiB), and under memory pressure macOS could
only compress them or swap them out. llama.cpp maps its model file and lets Metal read the mapped
pages: file-backed pages that macOS can drop when they aren't wired and read again when needed, and
that aren't counted as the process's own.

Now `Checkpoint::buffer` does the same:
- `Gpu::map` wraps a shard's whole mapping in one Metal buffer without copying
  (`newBufferWithBytesNoCopy`, page-aligned, length rounded up to the page);
- a tensor is a read-only `Buffer` view at its offset, which keeps the mapping alive;
- a tensor that isn't aligned is copied, as before.

Alignment decided how far this goes. Two of the real files have all their data 8 bytes off a
16-byte boundary: Muse's shard 3 (3.7 GB) and the drafter's file (1.75 GB). A mapping can't shift
that, so the question was what the kernels need. Every kernel reads the 4-bit codes 4 bytes at a
time (`uint`) and the scales as scalar halfs; the drafter's bf16 dense weights go 8 bytes at a time
(`bfloat4`). So a view needs 8-byte alignment, which every tensor in these files has. Float32 dense
weights, read as `float4`, ask for 16.

What stays a copy: MLX's forms of the group parameters, computed at load (float32 scale and bias
0.87 GB, their half versions 0.44 GB), and the norm weights, converted to float32.

**Checks.**
- `tests/mapped.rs` loads the tiny model and drafter from copies of their files shifted by 8 bytes
  (still all views) and by 4 (all copies). Logits, with both matmul paths, and the drafter's hidden
  states come out identical to the aligned load, bit for bit.
- `mtl`'s unit tests read a view through `arg`, `arg_at` and `as_slice`, and check that writing to
  a view panics.
- Of 4 planted bugs (kernel arguments, CPU reads or `arg_at` ignoring a view's offset), all 4 fail
  the tests. `arg_at` is caught only by the `mtl` test, since no view goes through it yet.

**On the real model.** A full benchmark run against llama.cpp used a build with the mapped
weights:
- the full run started 2026-12-20 14:34, binary sha256 `d9e378db…`, built 14:07;
- since that build, only the load message and the `mtl` unit tests have changed.

It ran with the same server settings as the earlier copying build (`muse_smoke`, `006ab2aa…`): a
139,264-token context, 2 sessions.

| | Copying (smoke run) | Read in place (full run) |
|---|---|---|
| Peak process footprint (Activity Monitor's "Memory"; see below) | 19.1 GiB | 6.2 GiB |
| Load time | 6.6 s | 1.6 s |
| Decode | 65.5-66.7 ms/token | 15.3-15.5 tok/s (64.5-65.4 ms) |

llama.cpp's footprint on the same benchmark is 5.8 GiB.

**What the footprint does and doesn't show.** A process's footprint counts only memory charged to
that process. With the weights read in place, the mapped file pages are wired while the GPU works,
and the system is charged for wired file pages, not the process. That Metal is what wires them is
an inference (see "Idle against busy" below). Measured during the full run:
- `vmmap` showed the 13.9 GB weight mapping as only 0.4 GB resident in the process;
- the footprint was 5.6 GB.

So the drop from 19.1 to 6.2 GiB is mostly the weights moving from the process's account to the
system's. While the server runs, they still take about 14 GB of RAM either way.

llama.cpp maps its file too, so 6.2 against 5.8 GiB compares the memory other than the weights. For
Arani that is:
- the two sessions' KV caches, reserved for the full context (about 3.9 GB) but resident only as
  positions get written;
- the 1.3 GB of scale tables;
- the norms and the work buffers.

What reading in place does buy:
- no second copy at load (page cache plus an anonymous copy), and a 1.6 s load instead of 6.6 s;
- weights that macOS can drop and read again from the SSD, instead of swapping them out, once
  they're no longer wired: by the measurements below, within seconds of the GPU going idle, even
  between requests;
- the same accounting as llama.cpp, so per-process numbers compare like for like.

**System-wide.** The comparison also measured what a footprint leaves out. `vm_stat` gives wired +
compressed + anonymous memory for the whole system; the harness samples it through a run, just
before the server is stopped, and 5 s after it's gone. One run sent one 8k-token request to the
same binary, with the same settings:

| | GiB |
|---|---|
| Freed when the idle server exited | 3.59 (25.21 → 21.62) |
| Process footprint just before (`vmmap`) | 3.5 |
| Peak during the request, above the level before start | 15.6 (23.39 → 38.95) |
| The weights (14.36 GB of safetensors) | 13.4 |

What it shows:
- **Idle, the weights aren't wired.** Exiting freed what the footprint shows and no more. The weight
  pages stayed in the file cache after the process was gone, so no measure taken at exit sees them,
  and between requests macOS can drop them like any file cache.
- **While the GPU works, they are.** During the request, system-wide use rose by about the weights
  plus the footprint (17.3 GiB above the level after exit), while the footprint stayed under
  3.8 GiB. That points to the weight pages being wired while the GPU reads them and unwired when
  it's idle. That Metal does it is an inference.
- **The KV cache fills as it's used.** After one 8k request the process's Metal buffers held
  3.1 GiB; over the full benchmark the footprint peaked at 6.2 GiB. So 3.59 GiB is the memory at
  that moment, not the KV reservation.
- Serving, Arani uses the 13.4 GiB of weights plus 3.6-6.2 GiB of everything else, depending on
  how much KV cache the sessions have written: about 17-20 GiB.

These are differences of system-wide counters, so other processes move them too: the level after
exit was 1.8 GiB below the level before start. Over the 5 s around exit the noise looks small,
since the drop matches the footprint to 0.1 GiB.

**Idle against busy.** A later run sampled `vm_stat` on a server with the drafter (build
`e22a311d…`, `--draft`) for 5 minutes after its last request, every 10 s, and then every 3 s during
the next task's requests:

| | wired GiB | file-backed GiB | server footprint GiB |
|---|---|---|---|
| idle, 19 s to 5 min after the last request (31 samples) | 4.00-4.01 | 19.12-19.19 | 6.40 |
| busy, BFCL requests in flight (6 samples) | 21.61-22.25 | 3.85-3.86 | 6.40-6.65 |

- About 15 GiB of file pages count as wired only while GPU work is in flight. By size that is the
  model's and the drafter's files together (14.4 + 1.75 GB, 15.0 GiB); that they are those pages
  is inferred from the size, not traced page by page.
- They switch within one 5 s sample of the GPU going idle or starting, even between requests inside
  a task. Nothing is freed or written out: idle, they stay resident as clean file cache.
- The server's footprint doesn't move with them, so the footprint never shows them.
- The mechanism is an inference, not traced in the kernel or in Metal: most likely Metal making the
  no-copy buffers resident while command buffers run.
- So a system-wide reading taken while the server is idle, even seconds after a request, leaves the
  weights out, and a peak taken while it's busy includes them. With the drafter, serving takes
  about 15 GiB of weights plus the footprint.

llama.cpp maps its file too, so its figure also needs its file added (14.6 GiB of Q4_K GGUF).
ollama loads without mapping, so its figure includes the weights.

The same run passed `arani-bench tasks` 7/7 (5.9 min, without drafting) and 25 of 30 BFCL
multi_turn_base tasks.

Not yet repeated on the real model with this build: the logit check against Python
(`real_muse_matches_python`). The task results say the weights read correctly, but that check is
exact.

## License

Apache License 2.0 (LICENSE). The vendored MLX kernels are MIT-licensed, Copyright © 2023 Apple
Inc. (`crates/core/src/mlx/LICENSE`). NOTICE lists the third-party work this repository includes
or derives from.
