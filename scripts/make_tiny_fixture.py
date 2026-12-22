"""Write tests/fixtures/tiny_int4: a tiny random Muse in Meta's packed INT4 layout, plus what the
Python engine (../engine, float32) computes on it. The Rust tests check themselves against this.

    cd ../engine && HF_HUB_OFFLINE=1 python3 <this repository>/scripts/make_tiny_fixture.py
"""

import json
import pathlib
import shutil
import sys
import tempfile

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

sys.path.insert(0, ".")
import tests.test_muse_mlx as T  # noqa: E402
from tinyengine.muse import generate_contiguous, load_muse  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/tiny_int4"


class Factory:
    def mktemp(self, name):
        return pathlib.Path(tempfile.mkdtemp(prefix=name))


tiny = T.tiny.__wrapped__(Factory())
_, path = T.tiny_int4.__wrapped__(tiny, Factory())
model, cfg = load_muse(path, dtype=mx.float32, small_batch_kernel=False)
prompt = T.prompt(24, 11)  # longer than the window (8), so local layers drop keys
logits = T.full_forward(model, cfg, prompt)
greedy = generate_contiguous(model, prompt, 16, dtype=mx.float32)

shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
shutil.copy(path / "model.safetensors", OUT / "model.safetensors")
shutil.copy(path / "config.json", OUT / "config.json")
save_file({"prompt": np.array(prompt, dtype=np.int32), "logits": logits.astype(np.float32),
           "greedy": np.array(greedy, dtype=np.int32)}, str(OUT / "reference.safetensors"))
print(f"wrote {OUT}: layers {cfg.layer_types}, logits {logits.shape}, greedy {greedy}")
