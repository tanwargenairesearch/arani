"""Write tests/fixtures/tiny_int4/drafter: a tiny random DFlash-2 drafter for the tiny Muse, in Meta's
packed INT4 layout, plus what the Python engine (../engine, float32) computes with it. Run after
make_tiny_fixture.py; the Rust drafter tests check themselves against this.

    cd ../engine && HF_HUB_OFFLINE=1 python3 <this repository>/scripts/make_drafter_fixture.py
"""

import json
import pathlib
import shutil
import sys

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from safetensors.numpy import load_file, save_file

sys.path.insert(0, ".")
import tests.test_dflash as TD  # noqa: E402
from tinyengine.muse import ContiguousKV, load_muse  # noqa: E402
from tinyengine.muse.dflash import DFlashConfig, DFlashModel, load_dflash  # noqa: E402
from tinyengine.muse.quant import encode_meta_int4  # noqa: E402

F32 = mx.float32
MUSE = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/tiny_int4"
OUT = MUSE / "drafter"
QUANTIZED = ("fc", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# the drafter's weights in Meta's layout: the projections packed INT4, the rest as they are
model = TD.random_drafter_weights(DFlashModel(DFlashConfig.from_dict(TD.CONFIG)), 4)
tensors = {}
for name, w in tree_flatten(model.parameters()):
    w = np.array(w)
    if name.endswith(".weight") and w.ndim == 2 and name.split(".")[-2] in QUANTIZED:
        packed, scale, offset = encode_meta_int4(w)
        stem = name[: -len(".weight")]
        tensors |= {f"{stem}.weight_packed": packed, f"{stem}.weight_scale": scale, f"{stem}.weight_offset": offset}
    else:
        tensors[name] = w.astype(np.float32)
shutil.rmtree(OUT, ignore_errors=True)
OUT.mkdir(parents=True)
save_file(tensors, str(OUT / "model.safetensors"))
conf = TD.CONFIG | {"quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}
(OUT / "config.json").write_text(json.dumps(conf, indent=2))

# what the Python drafter computes on it, at two anchors: after the prompt, and 15 tokens later
target, cfg = load_muse(MUSE, dtype=F32, small_batch_kernel=False)
drafter = load_dflash(target, OUT, dtype=F32)
ref = load_file(str(MUSE / "reference.safetensors"))
prompt, greedy = ref["prompt"].tolist(), ref["greedy"].tolist()
context = prompt + greedy[:15]
cache = ContiguousKV(cfg, len(context), F32)
_, captured = target(mx.array(context, dtype=mx.int32), cache.begin(len(context)), cache,
                     capture=drafter.target_layers)
out = {"context": np.array(context, dtype=np.int32), "captured": np.array(captured).astype(np.float32)}
for i, (n, anchor) in enumerate([(len(prompt), greedy[0]), (len(context), greedy[15])], start=1):
    drafter.reset()
    drafter.add_context(captured[:n], mx.arange(n))
    out[f"anchor{i}"] = np.array([anchor, n], dtype=np.int32)  # the anchor and its position
    out[f"hidden{i}"] = np.array(drafter.hidden(anchor, n)).astype(np.float32)
    out[f"drafts{i}"] = np.array(drafter.propose(anchor, n, 7), dtype=np.int32)
save_file(out, str(OUT / "reference.safetensors"))
print(f"wrote {OUT}: captured {out['captured'].shape}, drafts {out['drafts1'].tolist()} {out['drafts2'].tolist()}")
