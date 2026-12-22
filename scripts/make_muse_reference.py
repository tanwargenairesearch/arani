"""What the Python engine (../engine) computes for real Muse Glimmer 1.5 INT4 in float32, for the
Rust engine's real-model test (crates/muse/tests/real.rs). Needs ~16 GB of GPU memory.

    cd ../engine && HF_HUB_OFFLINE=1 python3 <this repository>/scripts/make_muse_reference.py
"""

import pathlib
import sys

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file
from transformers import AutoTokenizer

sys.path.insert(0, ".")
from tinyengine.muse import ContiguousKV, generate_contiguous, load_muse  # noqa: E402
from tinyengine.muse.__main__ import DEFAULT_MODEL, resolve  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/muse_reference.safetensors"
path = resolve(DEFAULT_MODEL)
tok = AutoTokenizer.from_pretrained(path)
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": "Why does an LLM need a KV cache? One sentence."}],
                                         add_generation_prompt=True, tokenize=False, reasoning_effort="low",
                                         current_date="2026-12-20"), add_special_tokens=False)
model, cfg = load_muse(path, dtype=mx.float32, small_batch_kernel=False)
cache = ContiguousKV(cfg, len(ids) + 8, mx.float32)
pos = cache.begin(len(ids))
logits = np.array(model(mx.array(ids, dtype=mx.int32), pos, cache, select=mx.array([0, len(ids) // 2, len(ids) - 1])))
greedy = generate_contiguous(model, ids, 24, dtype=mx.float32)
save_file({"prompt": np.array(ids, dtype=np.int32), "rows": np.array([0, len(ids) // 2, len(ids) - 1], dtype=np.int32),
           "logits": logits.astype(np.float32), "greedy": np.array(greedy, dtype=np.int32)}, str(OUT))
print(f"wrote {OUT}: prompt {len(ids)} tokens, greedy {tok.decode(greedy)!r}")
