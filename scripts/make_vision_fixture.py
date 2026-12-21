"""Reference tensors for Muse Glimmer 1.5's vision encoder, computed by Hugging Face transformers on the CPU in
float32, for the Rust vision crate's tests (research/vision-plan.md step 2; the architecture is in
research/vision-spec.md).

    nice -n 19 ~/.pyenv/versions/lmdev01/bin/python scripts/make_vision_fixture.py      # from muse-rs/

Writes, from nothing but the checkpoint's shard 4 and three images it draws itself:
    tests/fixtures/vision/a_square.{png,safetensors}           committed (126 x 126 -> 112 x 112, 16 tokens)
    tests/fixtures/vision/manifest.json                        committed
    tests/fixtures/vision/large/b_square448.{png,safetensors}       gitignored (256 tokens)
    tests/fixtures/vision/large/c_screen1280x720.{png,safetensors}  gitignored (1196 tokens)
    tests/fixtures/vision/large/a_square_variants.safetensors       gitignored (A's final rows, other precisions)

How the reference is built: transformers 5.19.0 has no loader for the checkpoint's packed layout (its
quantization_config names `fractional_q4`, which transformers rejects), so every packed vision weight is
dequantized here with the exact formulas in packed_quant_config.json (which end in a bfloat16 cast) and loaded
with load_state_dict(strict=True) into transformers' own muse_glimmer modules. MuseGlimmerModel is built on the
meta device, so the 30B language model is never materialized, and only the vision submodules get real tensors.
The forward is transformers' own (MuseGlimmerModel.get_image_features); this script only records what it
computes, through module hooks and by wrapping the vision_utils helpers it calls. The independent checks of
vision-spec.md at the end are checks, not the reference.

Needs about 9 GB of RAM (the float32 vision path is 7.7 GB) and no GPU. No network: the checkpoint must be in the
Hugging Face cache.
"""

import argparse
import hashlib
import itertools
import json
import logging
import math
import os
import platform
import random
import resource
import struct
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import safetensors  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
import transformers  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers.models.muse_glimmer import modeling_muse_glimmer as M  # noqa: E402
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig  # noqa: E402
from transformers.models.muse_glimmer.image_processing_muse_glimmer import (  # noqa: E402
    MuseGlimmerImageProcessor,
    smart_resize,
)
from transformers.utils.import_utils import is_torchvision_greater_or_equal  # noqa: E402

REPO = "meta-models/Muse-Glimmer-1.5-30B-INT4"
REVISION = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf"
DEFAULT_CKPT = (Path.home() / ".cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-INT4/snapshots"
                / REVISION)
SHARD = "model-00004-of-00004.safetensors"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests/fixtures/vision"
SAVED_LAYERS = (0, 3, 49)  # first window layer, first full-attention layer, last layer
THREADS = 6


# ----------------------------------------------------------------------------------------------- images


def jitter(rng, v, k=4):
    return v + rng.randint(-k, k)


def draw_a():
    """126 x 126: a square whose smart_resize is a tie (see manifest), downscaled to 112 x 112."""
    rng = random.Random(1)
    im = Image.new("RGB", (126, 126), (236, 240, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([jitter(rng, 10), jitter(rng, 14), jitter(rng, 70), jitter(rng, 52)], fill=(40, 90, 200))
    d.ellipse([jitter(rng, 60), jitter(rng, 50), jitter(rng, 114), jitter(rng, 104)], fill=(220, 60, 50),
              outline=(20, 20, 20), width=2)
    d.polygon([(jitter(rng, 14), jitter(rng, 112)), (jitter(rng, 46), jitter(rng, 64)),
               (jitter(rng, 82), jitter(rng, 112))], fill=(50, 170, 90))
    d.line([(0, jitter(rng, 120)), (125, jitter(rng, 86))], fill=(30, 30, 30), width=3)
    d.text((78, 6), "A1", fill=(0, 0, 0), font=ImageFont.load_default(size=14))
    return im


def draw_b():
    """448 x 448: a smooth gradient with shapes, lines and text (resize is a no-op at 448)."""
    rng = random.Random(2)
    y, x = np.mgrid[0:448, 0:448].astype(np.float32)
    grad = np.stack([180 + 60 * x / 447, 200 - 40 * y / 447, 230 - 50 * (x + y) / 894], -1)
    im = Image.fromarray(np.round(grad).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    for i in range(0, 448, 56):
        d.line([(i, 0), (i, 447)], fill=(150, 150, 160), width=1)
        d.line([(0, i), (447, i)], fill=(150, 150, 160), width=1)
    palette = [(220, 50, 47), (38, 139, 210), (133, 153, 0), (181, 137, 0), (108, 113, 196), (42, 161, 152)]
    for _ in range(7):
        x0, y0 = rng.randint(0, 360), rng.randint(0, 360)
        w, h = rng.randint(30, 110), rng.randint(30, 110)
        c = rng.choice(palette)
        if rng.random() < 0.5:
            d.ellipse([x0, y0, x0 + w, y0 + h], fill=c, outline=(0, 0, 0), width=2)
        else:
            d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=rng.randint(0, 14), fill=c)
    star = [(224 + (90 if k % 2 == 0 else 38) * math.cos(math.pi * k / 5 - math.pi / 2),
             224 + (90 if k % 2 == 0 else 38) * math.sin(math.pi * k / 5 - math.pi / 2)) for k in range(10)]
    d.polygon(star, fill=(250, 200, 40), outline=(90, 60, 0), width=3)
    font = ImageFont.load_default(size=22)
    d.text((16, 404), "Muse Glimmer 448", fill=(20, 20, 20), font=font)
    d.text((300, 12), "B-0123", fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def draw_c():
    """1280 x 720: a screenshot-like desktop (menu bar, sidebar, two windows, buttons, a table, text)."""
    rng = random.Random(3)
    im = Image.new("RGB", (1280, 720), (246, 247, 249))
    d = ImageDraw.Draw(im)
    small, body, title = (ImageFont.load_default(size=s) for s in (12, 14, 16))
    d.rectangle([0, 0, 1279, 27], fill=(32, 33, 36))
    x = 14
    for item in ("Finder", "File", "Edit", "View", "Go", "Window", "Help"):
        d.text((x, 6), item, fill=(235, 235, 235), font=body)
        x += int(d.textlength(item, font=body)) + 22
    d.text((1150, 6), "Mon 10:42", fill=(235, 235, 235), font=body)
    d.rectangle([0, 28, 219, 719], fill=(230, 233, 238))
    d.line([(219, 28), (219, 719)], fill=(205, 208, 214))
    for i, item in enumerate(("Inbox", "Drafts", "Sent", "Archive", "Projects", "Receipts", "Travel", "Trash")):
        top = 48 + 34 * i
        if i == 1:
            d.rounded_rectangle([8, top - 6, 211, top + 22], radius=6, fill=(0, 110, 230))
        d.ellipse([18, top + 2, 30, top + 14], fill=(0, 110, 230) if i != 1 else (255, 255, 255))
        d.text((40, top), item, fill=(255, 255, 255) if i == 1 else (40, 40, 45), font=body)
        d.text((180, top), str(rng.randint(1, 99)), fill=(255, 255, 255) if i == 1 else (120, 120, 130), font=small)

    def window(box, name):
        x0, y0, x1, y1 = box
        d.rectangle([x0 + 4, y0 + 6, x1 + 4, y1 + 6], fill=(214, 216, 220))  # shadow
        d.rectangle(box, fill=(255, 255, 255), outline=(190, 192, 198))
        d.rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + 30], fill=(238, 239, 242))
        d.line([(x0, y0 + 31), (x1, y0 + 31)], fill=(200, 202, 207))
        for j, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse([x0 + 12 + 20 * j, y0 + 9, x0 + 24 + 20 * j, y0 + 21], fill=c)
        d.text((x0 + (x1 - x0) // 2 - int(d.textlength(name, font=title)) // 2, y0 + 7), name, fill=(50, 50, 55),
               font=title)

    window((262, 64, 900, 520), "New message")
    words = "the quick brown fox jumps over a lazy dog while muse reads every pixel of this screen".split()
    for i, label in enumerate(("To:", "Cc:", "Subject:")):
        d.text((282, 110 + 32 * i), label, fill=(110, 110, 120), font=body)
        d.text((360, 110 + 32 * i), " ".join(rng.sample(words, 3)), fill=(30, 30, 35), font=body)
        d.line([(282, 132 + 32 * i), (880, 132 + 32 * i)], fill=(225, 226, 230))
    for i in range(7):
        d.text((282, 220 + 24 * i), " ".join(rng.choice(words) for _ in range(rng.randint(8, 12))),
               fill=(30, 30, 35), font=body)
    d.rounded_rectangle([282, 400, 560, 430], radius=5, fill=(255, 255, 255), outline=(170, 172, 180))
    d.text((292, 407), "Search contacts", fill=(150, 150, 158), font=body)
    d.rounded_rectangle([462, 462, 552, 494], radius=7, fill=(229, 230, 234), outline=(190, 192, 198))
    d.text((482, 469), "Cancel", fill=(40, 40, 45), font=body)
    d.rounded_rectangle([568, 462, 666, 494], radius=7, fill=(0, 110, 230))
    d.text((594, 469), "Send", fill=(255, 255, 255), font=title)

    window((700, 300, 1250, 690), "Quarterly report.xlsx")
    for j in range(9):
        d.rounded_rectangle([716 + 30 * j, 340, 738 + 30 * j, 362], radius=4,
                            fill=rng.choice([(66, 133, 244), (219, 68, 55), (244, 180, 0), (15, 157, 88)]))
    cols = (716, 806, 926, 1046, 1166)
    for r in range(11):
        top = 376 + 26 * r
        if r == 0:
            d.rectangle([710, top, 1240, top + 26], fill=(242, 244, 247))
        d.line([(710, top), (1240, top)], fill=(220, 222, 226))
        for c, cx in enumerate(cols):
            text = ("Region", "Q1", "Q2", "Q3", "Q4")[c] if r == 0 else (
                rng.choice(["North", "South", "East", "West", "Online"]) if c == 0 else f"{rng.randint(10, 999)}.{rng.randint(0, 9)}")
            d.text((cx, top + 6), text, fill=(30, 30, 35) if r else (90, 90, 100), font=small)
    for cx in cols[1:]:
        d.line([(cx - 8, 376), (cx - 8, 376 + 26 * 11)], fill=(220, 222, 226))
    d.rounded_rectangle([400, 650, 880, 712], radius=14, fill=(225, 228, 234), outline=(200, 203, 210))
    for j in range(8):
        d.rounded_rectangle([414 + 58 * j, 658, 460 + 58 * j, 704], radius=10,
                            fill=((40 * j) % 255, (90 + 23 * j) % 255, (200 - 17 * j) % 255))
    return im


IMAGES = [
    # name, drawer, folder (relative to OUT), what it exercises
    ("a_square", draw_a, "", "126x126 square: Lanczos downscale to 112x112, a smart_resize tie, pos-emb "
                             "interpolation at 8x8, a 4x4 merged grid; committed"),
    ("b_square448", draw_b, "large", "448x448 square: no-op resize, identity pos-emb table, one 32x32 window "
                                     "(window and full layers coincide), 256 tokens"),
    ("c_screen1280x720", draw_c, "large", "1280x720 screenshot-like: Lanczos upscale to 1288x728, 6 ragged "
                                          "windows, pos-emb interpolation at 52x92, 1196 tokens"),
]


# ----------------------------------------------------------------------------------------------- weights


def dequant_int4(packed, scale, wmin, to_bf16=True, swap_nibbles=False):
    """packed_quant_config.json vision_encoder.int4_affine: unpack + dequant, verbatim."""
    n, k = packed.shape[0], packed.shape[1] * 2
    q_even, q_odd = packed & 0x0F, packed >> 4
    if swap_nibbles:  # a planted bug, for the sensitivity check only
        q_even, q_odd = q_odd, q_even
    q = torch.stack([q_even, q_odd], -1).reshape(n, k)
    w = (q.float().view(n, k // 32, 32) * scale.float()[..., None] + wmin.float()[..., None]).view(n, k)
    return w.to(torch.bfloat16).float() if to_bf16 else w


def dequant_int8(weight, scale, to_bf16=True):
    """packed_quant_config.json vision_encoder.int8_symmetric: dequant, verbatim."""
    n, k = weight.shape
    w = (weight.float().view(n, k // 32, 32) * scale.float()[..., None]).view(n, k)
    return w.to(torch.bfloat16).float() if to_bf16 else w


PREFIXES = {"model.vision_tower.": "vision_tower", "model.vision_adapter.": "vision_adapter",
            "model.vision_projection.": "vision_projection"}


def split_name(full):
    for p, mod in PREFIXES.items():
        if full.startswith(p):
            return mod, full[len(p):]
    raise KeyError(full)


def read_vision_weights(shard, to_bf16=True, swap_nibbles=False, only_quantized=False):
    """Yields (module, param_name, float32 tensor, kind) for every vision tensor of shard 4, one at a time."""
    with safe_open(str(shard), "pt") as f:
        keys = sorted(f.keys())
        consumed = set()
        for key in keys:
            if key.endswith(".weight_packed"):
                base = key[: -len(".weight_packed")]
                w = dequant_int4(f.get_tensor(key), f.get_tensor(base + ".weight_scale"),
                                 f.get_tensor(base + ".weight_min"), to_bf16, swap_nibbles)
                consumed |= {key, base + ".weight_scale", base + ".weight_min"}
                yield (*split_name(base + ".weight"), w, "int4_affine")
            elif key.endswith((".weight_scale", ".weight_min")):
                continue
            else:
                t = f.get_tensor(key)
                if t.dtype == torch.int8:
                    assert key.endswith(".weight")
                    base = key[: -len(".weight")]
                    w = dequant_int8(t, f.get_tensor(base + ".weight_scale"), to_bf16)
                    consumed |= {key, base + ".weight_scale"}
                    yield (*split_name(key), w, "int8_symmetric")
                else:
                    assert t.dtype == torch.bfloat16, (key, t.dtype)
                    consumed.add(key)
                    if not only_quantized:
                        yield (*split_name(key), t.float(), "bf16")
        missing = set(keys) - consumed
        assert not missing, f"shard-4 tensors not used: {sorted(missing)[:5]}"


def build_vision_path(cfg, shard, log):
    """transformers' MuseGlimmerModel with only its vision submodules materialized (float32)."""
    with torch.device("meta"):
        model = M.MuseGlimmerModel(cfg)
    model.language_model = torch.nn.Module()  # the 30B decoder: never materialized, never read
    sds = {m: {} for m in PREFIXES.values()}
    kinds = {}
    for mod, name, w, kind in read_vision_weights(shard):
        sds[mod][name] = w
        kinds[kind] = kinds.get(kind, 0) + 1
    mismatch = {}
    for mod, sd in sds.items():
        module = getattr(model, mod)
        expected = set(module.state_dict().keys())
        mismatch[mod] = {"missing": sorted(expected - set(sd)), "unexpected": sorted(set(sd) - expected)}
        log(f"  {mod}: {len(sd)} tensors, missing {mismatch[mod]['missing']}, unexpected "
            f"{mismatch[mod]['unexpected']}")
        module.load_state_dict(sd, strict=True, assign=True)
    assert not list(model.perception_emb_norm.state_dict()), "perception_emb_norm is expected to be weight-less"
    # inv_freq is a non-persistent buffer (not in any checkpoint): build the rotary module for real.
    model.vision_tower.rotary_emb = M.MuseGlimmerVisionRotaryEmbedding(cfg.vision_config)
    for mod in ("vision_tower", "vision_adapter", "vision_projection", "perception_emb_norm"):
        for n, t in itertools.chain(getattr(model, mod).named_parameters(), getattr(model, mod).named_buffers()):
            assert t.device.type == "cpu" and t.dtype == torch.float32, (mod, n, t.device, t.dtype)
    model.eval()
    return model, {"tensor_kinds": kinds, "key_mismatch": mismatch}


def reload_quantized(model, shard, to_bf16, swap_nibbles=False):
    """Overwrites the 300 quantized weights in place (for the precision variants and the planted bug)."""
    params = {}
    for mod in PREFIXES.values():
        params.update({(mod, n): p for n, p in getattr(model, mod).named_parameters()})
    for mod, name, w, _ in read_vision_weights(shard, to_bf16, swap_nibbles, only_quantized=True):
        params[(mod, name)].data.copy_(w)


# ----------------------------------------------------------------------------------------------- the forward


class RecordHelpers:
    """Wraps the vision_utils helpers modeling_muse_glimmer calls, recording what they return (unchanged)."""

    NAMES = ("get_vision_cu_seqlens", "get_vision_window_index", "get_vision_interpolation_indices_and_weights",
             "get_vision_position_ids", "get_vision_pixel_shuffle_index")

    def __enter__(self):
        self.out, self.orig = {}, {n: getattr(M, n) for n in self.NAMES}
        for n in self.NAMES:
            setattr(M, n, self._wrap(n))
        return self

    def _wrap(self, n):
        def wrapped(*args, **kwargs):
            r = self.orig[n](*args, **kwargs)
            self.out[n] = r
            return r
        return wrapped

    def __exit__(self, *exc):
        for n, f in self.orig.items():
            setattr(M, n, f)


def run_vision(model, pixel_values, grid, rope_to_bf16=False):
    """MuseGlimmerModel.get_image_features, with every stage the fixtures need recorded."""
    vt = model.vision_tower
    cap, seg = {}, {}
    hooks = []

    def keep(name):
        def hook(_mod, _args, out):
            cap[name] = out.detach().float().clone()
        return hook

    def rope_hook(_mod, args, _kwargs, out):
        cap["rope.position_ids"] = args[1].detach().clone()
        cap["_rope_dtype"] = str(out[0].dtype)
        if rope_to_bf16:  # variant: what transformers uses when the hidden states are bfloat16
            out = (out[0].to(torch.bfloat16).to(out[0].dtype), out[1].to(torch.bfloat16).to(out[1].dtype))
        cap["rope.cos"], cap["rope.sin"] = out[0].detach().float().clone(), out[1].detach().float().clone()
        return out

    def seg_hook(i):
        def hook(_mod, _args, kwargs):
            seg[i] = kwargs["cu_seqlens"].detach().clone()
        return hook

    hooks.append(vt.patch_embedder.patch_embedding.register_forward_hook(keep("patch_embed.pre_pos")))
    hooks.append(vt.patch_embedder.register_forward_hook(keep("patch_embed.post_pos")))
    hooks.append(vt.ln_pre.register_forward_hook(keep("ln_pre.out")))
    hooks.append(vt.rotary_emb.register_forward_hook(rope_hook, with_kwargs=True))
    for i, layer in enumerate(vt.layers):
        hooks.append(layer.register_forward_pre_hook(seg_hook(i), with_kwargs=True))
    l0 = vt.layers[0]
    for name, mod in (("norm1_out", l0.norm1), ("q_proj_out", l0.attn.q_proj), ("k_proj_out", l0.attn.k_proj),
                      ("v_proj_out", l0.attn.v_proj), ("attn_out", l0.attn), ("norm2_out", l0.norm2),
                      ("mlp_out", l0.mlp)):
        hooks.append(mod.register_forward_hook(keep(f"layer00.{name}")))
    for i in SAVED_LAYERS:
        hooks.append(vt.layers[i].register_forward_hook(keep(f"layer{i:02d}.out")))
    hooks.append(vt.ln_post.register_forward_hook(keep("ln_post.out")))
    hooks.append(model.vision_adapter.register_forward_hook(keep("adapter.out")))
    hooks.append(model.vision_projection.register_forward_hook(keep("projection.out")))
    hooks.append(model.perception_emb_norm.register_forward_hook(keep("perception_emb_norm.out")))
    try:
        with torch.inference_mode(), RecordHelpers() as rec:
            out = model.get_image_features(pixel_values=pixel_values, image_grid_thw=grid)
    finally:
        for h in hooks:
            h.remove()
    cap["merge.out"] = out.last_hidden_state.detach().float().clone()
    assert len(out.pooler_output) == 1 and torch.equal(out.pooler_output[0].float(), cap["perception_emb_norm.out"])
    window_index, cu_window = rec.out["get_vision_window_index"]
    interp_idx, interp_w = rec.out["get_vision_interpolation_indices_and_weights"]
    cap["pos_interp.indices"] = interp_idx.clone()
    cap["pos_interp.weights"] = interp_w.float().clone()
    cap["window.index"] = window_index.clone()
    cap["window.cu_seqlens"] = cu_window.clone()
    cap["full.cu_seqlens"] = rec.out["get_vision_cu_seqlens"].clone()
    cap["merge.shuffle_index"] = rec.out["get_vision_pixel_shuffle_index"].clone()
    cap["_layer_cu_seqlens"] = seg
    return cap


# ----------------------------------------------------------------------------------------------- checks


def bf16_round(x):
    """Round a Python float to float32 and then to bfloat16 (round to nearest even), returned as a float."""
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


@torch.no_grad()
def hand_dequant_check(shard, model):
    """A few entries of four modules computed by hand from the raw bytes, against the loaded weights."""
    rows, cols = (0, 1, 777, 1535), (0, 1, 2, 30, 31, 32, 33, 1534, 1535)
    cases = [("model.vision_tower.layers.0.attn.q_proj", "int4", 0, "attn.q_proj"),
             ("model.vision_tower.layers.0.attn.v_proj", "int8", 0, "attn.v_proj"),
             ("model.vision_tower.layers.49.mlp.fc1", "int4", 49, "mlp.fc1"),
             ("model.vision_tower.layers.49.mlp.fc2", "int8", 49, "mlp.fc2")]
    entries, worst = [], 0.0
    with safe_open(str(shard), "pt") as f:
        for base, kind, layer, local in cases:
            mod = model.vision_tower.layers[layer]
            for part in local.split("."):
                mod = getattr(mod, part)
            loaded = mod.weight
            scale = f.get_tensor(base + ".weight_scale").numpy()
            if kind == "int4":
                packed = f.get_tensor(base + ".weight_packed").numpy()
                wmin = f.get_tensor(base + ".weight_min").numpy()
            else:
                w8 = f.get_tensor(base + ".weight").numpy()
            for r in rows:
                for c in cols + ((8958, 8959) if loaded.shape[1] == 8960 else ()):
                    s = float(scale[r, c // 32])
                    if kind == "int4":
                        byte = int(packed[r, c // 2])
                        code = byte & 0x0F if c % 2 == 0 else byte >> 4  # low nibble = even column
                        m = float(wmin[r, c // 32])
                        want = bf16_round(code * s + m)
                        entry = {"row": r, "col": c, "byte": byte, "code": code, "scale": s, "min": m}
                    else:
                        code = int(w8[r, c])  # signed int8, no offset
                        want = bf16_round(code * s)
                        entry = {"row": r, "col": c, "int8": code, "scale": s}
                    got = float(loaded[r, c])
                    worst = max(worst, abs(got - want))
                    entries.append({"tensor": base, **entry, "dequant_bf16": want, "loaded": got})
    return {"entries": entries, "max_abs_diff": worst, "pass": worst == 0.0}


def quant_stats(shard):
    """Sign and range facts of the stored codes and group parameters."""
    st = {"int8_min": 127, "int8_max": -128, "int8_count_minus128": 0, "int4_code_hist": [0] * 16,
          "scale_min": math.inf, "scale_max": -math.inf, "scale_negative": 0, "scale_zero": 0,
          "wmin_min": math.inf, "wmin_max": -math.inf, "wmin_positive": 0}
    with safe_open(str(shard), "pt") as f:
        for key in f.keys():
            t = f.get_tensor(key)
            if t.dtype == torch.int8:
                st["int8_min"] = min(st["int8_min"], int(t.min()))
                st["int8_max"] = max(st["int8_max"], int(t.max()))
                st["int8_count_minus128"] += int((t == -128).sum())
            elif key.endswith(".weight_packed"):
                h = torch.bincount(torch.cat([(t & 0x0F).flatten(), (t >> 4).flatten()]).long(), minlength=16)
                st["int4_code_hist"] = [a + int(b) for a, b in zip(st["int4_code_hist"], h)]
            elif key.endswith(".weight_scale"):
                tf = t.float()
                st["scale_min"] = min(st["scale_min"], float(tf.min()))
                st["scale_max"] = max(st["scale_max"], float(tf.max()))
                st["scale_negative"] += int((tf < 0).sum())
                st["scale_zero"] += int((tf == 0).sum())
            elif key.endswith(".weight_min"):
                tf = t.float()
                st["wmin_min"] = min(st["wmin_min"], float(tf.min()))
                st["wmin_max"] = max(st["wmin_max"], float(tf.max()))
                st["wmin_positive"] += int((tf > 0).sum())
    return st


@torch.no_grad()
def nibble_alignment_check(model):
    """Weight-only test of the nibble order, independent of the formula text.

    Swapping the two nibbles of every byte swaps input columns 2j and 2j+1 of a dequantized int4 matrix. The
    int8 matrices have no nibbles, so they fix the true column order. Input dims that matter to one projection
    tend to matter to its siblings, so the column norms of q_proj and k_proj (int4) should correlate with those of
    v_proj (int8), which reads the same LayerNorm output, and proj's (int4) input-column norms with v_proj's row
    norms, which make those dims. Under the right nibble order the correlations (of either sign) should be
    stronger than under the swapped order.
    """
    def swap(v):
        return v.view(-1, 2).flip(-1).reshape(-1)

    def corr(a, b):
        return float(torch.corrcoef(torch.stack([a, b]))[0, 1])

    res = {"q_vs_v": [], "k_vs_v": [], "proj_vs_v_rows": []}
    for layer in model.vision_tower.layers:
        a = layer.attn
        cv, rv = a.v_proj.weight.norm(dim=0), a.v_proj.weight.norm(dim=1)
        for key, c, ref in (("q_vs_v", a.q_proj.weight.norm(dim=0), cv), ("k_vs_v", a.k_proj.weight.norm(dim=0), cv),
                            ("proj_vs_v_rows", a.proj.weight.norm(dim=0), rv)):
            res[key].append((corr(c, ref), corr(swap(c), ref)))
    out = {}
    for key, pairs in res.items():
        right = [p[0] for p in pairs]
        swapped = [p[1] for p in pairs]
        out[key] = {"median_corr_documented_order": float(np.median(right)),
                    "median_corr_swapped_order": float(np.median(swapped)),
                    "layers_where_documented_has_larger_abs_corr": sum(abs(r) > abs(s) for r, s in pairs),
                    "layers": len(pairs)}
    return out


@torch.no_grad()
def spec_checks(cap, resized, model, cfg):
    """Independent re-derivations of vision-spec.md, checked against what transformers computed."""
    out = {}
    pv = cap["pixel_values"].numpy()
    u8 = resized.numpy()  # [3, H, W] uint8
    _, h_px, w_px = u8.shape
    gh, gw = h_px // 14, w_px // 14

    def patchify(x):  # spec 1.6: [C,H,W] -> [gh*gw, T*C*14*14], T outermost, duplicated
        p = x.reshape(3, gh, 14, gw, 14).transpose(1, 3, 0, 2, 4).reshape(gh * gw, 1, 3 * 196)
        return np.concatenate([p, p], 1).reshape(gh * gw, 1176)

    f32 = np.float32
    fused = (u8.astype(f32) - f32(127.5)) / f32(127.5)
    spec_div = (u8.astype(f32) / f32(255) - f32(0.5)) / f32(0.5)
    spec_mul = (u8.astype(f32) * f32(1 / 255) - f32(0.5)) / f32(0.5)
    out["pixels"] = {
        "patch_order_and_fused_formula_bitexact": bool(np.array_equal(patchify(fused), pv)),
        "fused_formula": "(u8 - 127.5) / 127.5 in float32",
        "mismatches_vs_(u8/255-0.5)/0.5": int((patchify(spec_div) != pv).sum()),
        "mismatches_vs_(u8*(1/255)-0.5)/0.5": int((patchify(spec_mul) != pv).sum()),
        "max_abs_diff_vs_(u8/255-0.5)/0.5": float(np.abs(patchify(spec_div) - pv).max()),
        "values": int(pv.size)}

    # spec 3a: separable bilinear, half-pixel centres, zero padding
    def axis(n):
        i = np.arange(n, dtype=f32)
        src = (i + f32(0.5)) * f32(32) / f32(n) - f32(0.5)
        fl = np.floor(src)
        taps = np.stack([fl, fl + 1], 1).astype(np.int64)
        w = np.clip(1 - np.abs(src[:, None] - taps), 0, None) * ((taps >= 0) & (taps <= 31))
        return np.clip(taps, 0, 31), w.astype(f32)

    ht, hw_ = axis(gh)
    wt, ww = axis(gw)
    rows, cols = np.repeat(np.arange(gh), gw), np.tile(np.arange(gw), gh)
    idx = (ht[rows][:, :, None] * 32 + wt[cols][:, None, :]).reshape(-1, 4)
    wts = (hw_[rows][:, :, None] * ww[cols][:, None, :]).reshape(-1, 4)
    table = model.vision_tower.patch_embedder.position_embedding_table.weight.detach().double()
    pos = (table[torch.from_numpy(idx)] * torch.from_numpy(wts).double()[:, :, None]).sum(1)
    delta = (cap["patch_embed.post_pos"] - cap["patch_embed.pre_pos"]).double()
    out["pos_embedding"] = {
        "indices_equal": bool(np.array_equal(idx, cap["pos_interp.indices"].numpy())),
        "weights_max_abs_diff": float(np.abs(wts - cap["pos_interp.weights"].numpy()).max()),
        "added_rows_max_abs_diff": float((pos - delta).abs().max()),
        "edge_weight_mass_min": float(wts.sum(1).min())}

    # spec 4: window index (MV-style (-g) % 32 padding) and segments
    idx_grid = np.arange(gh * gw).reshape(gh, gw)
    ph, pw = (-gh) % 32, (-gw) % 32
    padded = np.pad(idx_grid, ((0, ph), (0, pw)), constant_values=-100)
    win = padded.reshape((gh + ph) // 32, 32, (gw + pw) // 32, 32).transpose(0, 2, 1, 3).reshape(-1, 32 * 32)
    lens = (win != -100).sum(1)
    window_index = win.reshape(-1)[win.reshape(-1) != -100]
    cu = np.concatenate([[0], np.cumsum(lens[lens > 0])])
    out["windows"] = {"window_index_equal": bool(np.array_equal(window_index, cap["window.index"].numpy())),
                      "cu_window_seqlens_equal": bool(np.array_equal(cu, cap["window.cu_seqlens"].numpy())),
                      "full_cu_seqlens_equal": cap["full.cu_seqlens"].tolist() == [0, gh * gw]}
    segs = cap["_layer_cu_seqlens"]
    types = cfg.vision_config.layer_types
    out["windows"]["layer_segments_follow_layer_types"] = all(
        torch.equal(segs[i], cap["full.cu_seqlens" if types[i] == "full_attention" else "window.cu_seqlens"])
        for i in range(len(types)))

    # spec 3b: rope, positions (w+1, h+1) in window order, angles [fw | fh | fw | fh]
    hh, ww2 = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    pos_ids = np.stack([ww2.reshape(-1) + 1, hh.reshape(-1) + 1], 1)[window_index]
    inv = (1.0 / (10000.0 ** (torch.arange(0, 48, 2, dtype=torch.float32) / 48))).double().numpy()
    fw, fh = pos_ids[:, :1] * inv, pos_ids[:, 1:] * inv
    ang = np.concatenate([fw, fh, fw, fh], 1)
    out["rope"] = {"position_ids_equal": bool(np.array_equal(pos_ids, cap["rope.position_ids"].numpy())),
                   "cos_max_abs_diff_vs_f64": float(np.abs(np.cos(ang) - cap["rope.cos"].numpy()).max()),
                   "sin_max_abs_diff_vs_f64": float(np.abs(np.sin(ang) - cap["rope.sin"].numpy()).max()),
                   "dtype_used_by_transformers": cap["_rope_dtype"]}

    # spec 4: layer 0 recomputed in float64 from its own input, segment by segment, rotate_half rope
    L = model.vision_tower.layers[0]
    D = {k: v.detach().double() for k, v in L.state_dict().items()}
    x = cap["ln_pre.out"].double()[torch.from_numpy(window_index)]
    cos, sin = torch.from_numpy(np.cos(ang)), torch.from_numpy(np.sin(ang))

    def ln(t, p):
        return F.layer_norm(t, (1536,), D[p + ".weight"], D[p + ".bias"], 1e-5)

    def rot(t):  # [n, 16, 96]
        return torch.cat([-t[..., 48:], t[..., :48]], -1)

    h1 = ln(x, "norm1")
    q = (h1 @ D["attn.q_proj.weight"].T + D["attn.q_proj.bias"]).view(-1, 16, 96)
    k = (h1 @ D["attn.k_proj.weight"].T + D["attn.k_proj.bias"]).view(-1, 16, 96)
    v = (h1 @ D["attn.v_proj.weight"].T + D["attn.v_proj.bias"]).view(-1, 16, 96)
    q = q * cos[:, None] + rot(q) * sin[:, None]
    k = k * cos[:, None] + rot(k) * sin[:, None]
    o = torch.empty_like(q)
    for a, b in zip(cu[:-1], cu[1:]):
        s = torch.einsum("qhd,khd->hqk", q[a:b], k[a:b]) / math.sqrt(96)
        o[a:b] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v[a:b])
    attn = o.reshape(-1, 1536) @ D["attn.proj.weight"].T + D["attn.proj.bias"]
    hmid = x + attn
    mlp = F.gelu(ln(hmid, "norm2") @ D["mlp.fc1.weight"].T + D["mlp.fc1.bias"]) @ D["mlp.fc2.weight"].T \
        + D["mlp.fc2.bias"]
    l0 = hmid + mlp

    def rel(a, b):
        return float((a.double() - b.double()).abs().max() / b.double().abs().max())

    out["layer0"] = {"attn_out_rel_err": rel(cap["layer00.attn_out"], attn),
                     "mlp_out_rel_err": rel(cap["layer00.mlp_out"], mlp),
                     "out_rel_err": rel(cap["layer00.out"], l0)}
    del D, x, h1, q, k, v, o, attn, hmid, mlp, l0, table, pos, delta

    # spec 5: un-permute, ln_post, feature-major 2x2 merge, adapter, projection, scale-free RMSNorm
    lnp = cap["ln_post.out"].numpy()
    blocks = lnp.reshape(gh // 2, 2, gw // 2, 2, 1536).transpose(0, 2, 4, 1, 3).reshape(-1, 1536 * 4)
    patch_major = lnp.reshape(gh // 2, 2, gw // 2, 2, 1536).transpose(0, 2, 1, 3, 4).reshape(-1, 1536 * 4)
    ad = model.vision_adapter
    m = torch.from_numpy(blocks).double()
    a1 = F.gelu(m @ ad.fc1.weight.double().T)
    a2 = F.gelu(a1 @ ad.fc2.weight.double().T)
    pr = a2 @ model.vision_projection.weight.double().T
    fin = pr * (pr.pow(2).mean(-1, keepdim=True) + 1e-5).pow(-0.5)
    out["post"] = {"merge_feature_major_bitexact": bool(np.array_equal(blocks, cap["merge.out"].numpy())),
                   "merge_patch_major_would_differ": bool(not np.array_equal(patch_major, cap["merge.out"].numpy())),
                   "adapter_rel_err": rel(cap["adapter.out"], a2),
                   "projection_rel_err": rel(cap["projection.out"], pr),
                   "final_rel_err": rel(cap["perception_emb_norm.out"], fin),
                   "final_row_rms_min_max": [float(fin.pow(2).mean(-1).sqrt().min()),
                                             float(fin.pow(2).mean(-1).sqrt().max())]}
    out["pass"] = bool(out["pixels"]["patch_order_and_fused_formula_bitexact"]
                       and out["pos_embedding"]["indices_equal"] and out["pos_embedding"]["weights_max_abs_diff"] < 1e-6
                       and out["pos_embedding"]["added_rows_max_abs_diff"] < 1e-4
                       and all(v for k, v in out["windows"].items())
                       and out["rope"]["position_ids_equal"] and out["rope"]["cos_max_abs_diff_vs_f64"] < 1e-4
                       and max(out["layer0"].values()) < 1e-4 and out["post"]["merge_feature_major_bitexact"]
                       and max(out["post"][k] for k in ("adapter_rel_err", "projection_rel_err", "final_rel_err")) < 1e-4)
    return out


@torch.no_grad()
def sanity(cap):
    """Not garbage: finite, sensible norms, content-dependent."""
    s = {}
    for k in ("patch_embed.pre_pos", "patch_embed.post_pos", "ln_pre.out", "layer00.out", "layer03.out",
              "layer49.out", "ln_post.out", "merge.out", "adapter.out", "projection.out", "perception_emb_norm.out"):
        t = cap[k].double()
        n = t.norm(dim=-1)
        s[k] = {"finite": bool(torch.isfinite(t).all()), "row_l2_min": float(n.min()), "row_l2_mean": float(n.mean()),
                "row_l2_max": float(n.max()), "max_abs": float(t.abs().max())}
    pv = cap["pixel_values"]
    flat = (pv.std(-1) == 0)  # uniform patches (one colour)
    pre = cap["patch_embed.pre_pos"]
    s["uniform_patches"] = int(flat.sum())
    if flat.sum() >= 2:
        same = [(pv[i] == pv[j]).all() for i, j in itertools.combinations(torch.nonzero(flat).flatten()[:20].tolist(), 2)]
        s["uniform_patches_identical_pixels_give_identical_pre_pos_rows"] = all(
            torch.equal(pre[i], pre[j]) for (i, j), eq in
            zip(itertools.combinations(torch.nonzero(flat).flatten()[:20].tolist(), 2), same) if eq)
    # do final rows track content? cosine similarity of final rows vs. of the mean pixel of each 28x28 cell
    fin = F.normalize(cap["perception_emb_norm.out"].double(), dim=-1)
    n_tok = fin.shape[0]
    if n_tok >= 4:
        cell = cap["merge.out"].shape[0]
        sim_feat = (fin @ fin.T)[torch.triu_indices(cell, cell, 1).unbind()]
        s["final_rows_pairwise_cosine_mean"] = float(sim_feat.mean())
        s["final_rows_pairwise_cosine_min_max"] = [float(sim_feat.min()), float(sim_feat.max())]
    return s


def checksum(t):
    d = t.double()
    return {"sum": float(d.sum()), "sum_sq": float((d * d).sum()), "max_abs": float(d.abs().max()) if d.numel() else 0.0}


def compare(a, b):
    a, b = a.double(), b.double()
    cos = F.cosine_similarity(a, b, dim=-1)
    return {"max_abs_diff": float((a - b).abs().max()), "rel_err": float((a - b).abs().max() / b.abs().max()),
            "rms_diff": float((a - b).pow(2).mean().sqrt()), "min_row_cosine": float(cos.min())}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def square_tie_table():
    """smart_resize on squares whose side / 28 is not an integer: (f, f) and (f+1, f+1) tie exactly, and
    transformers takes the first in CPython's set order. Returned as the winning cells per side for f = 1..63."""
    table = {}
    for f in range(1, 64):
        h, _ = smart_resize(28 * f + 14, 28 * f + 14, 28, 4096)
        table[f] = h // 28
    return {"floor_wins": [f for f, w in table.items() if w == f],
            "ceil_wins": [f for f, w in table.items() if w == f + 1],
            "candidate_order_example_f4": [list(c) for c in set(itertools.product([4, 5], [4, 5]))]}


# ----------------------------------------------------------------------------------------------- main


TENSOR_DOCS = {
    "pixel_values": "processor output [n_patches, 1176], raster patch order, feature t*588 + c*196 + y*14 + x",
    "image_grid_thw": "(t, h, w) in 14-px patches",
    "resized_rgb_u8": "the processor's resized image [H', W', 3] uint8 (torchvision Lanczos, antialias)",
    "patch_embed.pre_pos": "patch_embedding Linear output, before the position embedding (raster order)",
    "patch_embed.post_pos": "after adding the interpolated position embedding (raster order)",
    "pos_interp.indices": "the 4 bilinear taps per patch into the 32x32 table (row*32 + col), clamped",
    "pos_interp.weights": "their weights (out-of-range taps weigh 0)",
    "ln_pre.out": "after ln_pre (raster order); layer 0's input is ln_pre.out[window.index]",
    "rope.position_ids": "(w+1, h+1) per token, in window order",
    "rope.cos": "cos used by every layer [n, 96], window order, float32 (this run's hidden dtype)",
    "rope.sin": "sin, same",
    "rope.cos_bf16": "rope.cos rounded to bfloat16 (what transformers uses when it runs in bfloat16)",
    "rope.sin_bf16": "rope.sin rounded to bfloat16",
    "window.index": "window_index: raster index of each token in window order",
    "window.cu_seqlens": "segment boundaries of the window-attention layers",
    "full.cu_seqlens": "segment boundaries of the full-attention layers (3, 7, ..., 47, 49)",
    "merge.shuffle_index": "the pixel-shuffle gather: 2x2 blocks row-major, (0,0),(0,1),(1,0),(1,1) within",
    "layer00.norm1_out": "layer 0 internals, window order: norm1 output",
    "layer00.q_proj_out": "q_proj output before RoPE (rows in stored half-split order)",
    "layer00.k_proj_out": "k_proj output before RoPE",
    "layer00.v_proj_out": "v_proj output",
    "layer00.attn_out": "attention output after proj, before the residual add",
    "layer00.norm2_out": "norm2 output (of input + attn_out)",
    "layer00.mlp_out": "fc2(gelu(fc1(.))) output, before the residual add",
    "layer00.out": "output of layer 0 (window attention), window order",
    "layer03.out": "output of layer 3 (first full-attention layer), window order",
    "layer49.out": "output of layer 49 (last, full attention), window order",
    "ln_post.out": "after un-permuting (raster order) and ln_post",
    "merge.out": "after the 2x2 feature-major merge [n_tokens, 6144] (vision_tower last_hidden_state)",
    "adapter.out": "gelu(fc2(gelu(fc1(.)))) [n_tokens, 4096]",
    "projection.out": "vision_projection [n_tokens, 6656]",
    "perception_emb_norm.out": "FINAL: scale-free RMSNorm; the rows that replace the image tokens' embeddings",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only-a", action="store_true", help="image A only (quick iteration); keeps the manifest")
    ap.add_argument("--natural", type=Path, help="also run this photo through the path (sanity only, nothing saved)")
    args = ap.parse_args()
    torch.set_num_threads(THREADS)
    torch.manual_seed(0)
    t_start = time.time()
    lines = []

    rss = {}

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    def mark(stage):
        rss[stage] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)

    warnings = []

    class Catch(logging.Handler):
        def emit(self, record):
            warnings.append(record.getMessage())

    logging.getLogger("transformers").addHandler(Catch(level=logging.WARNING))

    shard = args.ckpt / SHARD
    cfg = MuseGlimmerConfig.from_pretrained(args.ckpt)
    proc = MuseGlimmerImageProcessor.from_pretrained(args.ckpt)
    try:  # transformers has no loader for this layout; record what it says
        from transformers.quantizers.auto import AutoHfQuantizer
        AutoHfQuantizer.from_config(cfg.quantization_config if isinstance(cfg.quantization_config, dict)
                                    else cfg.quantization_config.to_dict())
        native = "transformers accepted the quantization config (unexpected)"
    except Exception as e:  # noqa: BLE001
        native = f"{type(e).__name__}: {str(e).split(' - ')[0]}"
    log(f"native load: {native}")

    qstats = quant_stats(shard)
    mark("after_quant_stats")
    t0 = time.time()
    model, load_info = build_vision_path(cfg, shard, log)
    mark("after_load")
    t_load = time.time() - t0
    log(f"vision path built and loaded in {t_load:.1f}s; rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30:.2f} GiB")
    hand = hand_dequant_check(shard, model)
    log(f"hand dequant check: {len(hand['entries'])} entries, max abs diff {hand['max_abs_diff']}")
    align = nibble_alignment_check(model)
    log(f"nibble alignment: {json.dumps(align)}")

    manifest_path = args.out / "manifest.json"
    manifest = {"images": {}}
    images = IMAGES[:1] if args.only_a else IMAGES
    timings = {"load_and_dequantize_s": round(t_load, 1)}
    for name, draw, folder, what in images:
        d = args.out / folder
        d.mkdir(parents=True, exist_ok=True)
        png = d / f"{name}.png"
        draw().save(png, format="PNG")
        img = Image.open(png)
        img.load()
        rec = {}
        orig_resize = proc.resize

        def resize(images, **kw):
            out = orig_resize(images, **kw)
            rec["resized"] = out.detach().clone()
            return out

        proc.resize = resize
        try:
            feats = proc(images=[img], return_tensors="pt")
        finally:
            del proc.resize
        pv, grid = feats["pixel_values"], feats["image_grid_thw"]
        resized = rec["resized"][0]
        assert pv.dtype == torch.float32 and resized.dtype == torch.uint8
        t0 = time.time()
        cap = run_vision(model, pv, grid)
        dt = time.time() - t0
        mark(f"after_forward_{name}")
        timings[f"forward_{name}_s"] = round(dt, 1)
        cap["pixel_values"] = pv
        cap["image_grid_thw"] = grid.long()
        cap["resized_rgb_u8"] = resized.permute(1, 2, 0).contiguous()
        cap["rope.cos_bf16"] = cap["rope.cos"].to(torch.bfloat16).float()
        cap["rope.sin_bf16"] = cap["rope.sin"].to(torch.bfloat16).float()
        t0 = time.time()
        checks = spec_checks(cap, resized, model, cfg)
        timings[f"spec_checks_{name}_s"] = round(time.time() - t0, 1)
        mark(f"after_spec_checks_{name}")
        san = sanity(cap)
        pil = np.asarray(img.convert("RGB").resize((resized.shape[2], resized.shape[1]), Image.Resampling.LANCZOS))
        tv = cap["resized_rgb_u8"].numpy()
        lanczos = {"max_abs_diff": int(np.abs(pil.astype(int) - tv.astype(int)).max()),
                   "fraction_values_differing": float((pil != tv).mean()),
                   "resize_was_noop": (img.height, img.width) == tuple(resized.shape[1:])}
        tensors = {k: v.contiguous() for k, v in cap.items() if not k.startswith("_")}
        for k, v in tensors.items():
            if v.dtype in (torch.int32, torch.int64):
                tensors[k] = v.long()
            elif v.dtype != torch.uint8:
                tensors[k] = v.float()
        assert set(tensors) == set(TENSOR_DOCS), set(tensors) ^ set(TENSOR_DOCS)
        st = d / f"{name}.safetensors"
        save_file(tensors, str(st), metadata={"image": name, "precision": "float32 compute, float32 tensors",
                                              "token_order": "layerNN.* and rope.* are in window order"})
        n_tok = int(grid.prod()) // 4
        manifest["images"][name] = {
            "what": what, "png": str(png.relative_to(args.out)), "safetensors": str(st.relative_to(args.out)),
            "png_sha256": sha256(png), "safetensors_sha256": sha256(st),
            "safetensors_bytes": st.stat().st_size,
            "source_size_wh": [img.width, img.height], "resized_size_hw": list(resized.shape[1:]),
            "grid_thw": grid[0].tolist(), "n_patches": int(grid.prod()), "n_image_tokens": n_tok,
            "prompt_tokens": n_tok + 2,
            "window_cu_seqlens": cap["window.cu_seqlens"].tolist(), "full_cu_seqlens": cap["full.cu_seqlens"].tolist(),
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", ""), **checksum(v),
                            "doc": TENSOR_DOCS[k]} for k, v in tensors.items()},
            "spec_checks": checks, "sanity": san, "pil_lanczos_vs_processor": lanczos,
            "forward_seconds": round(dt, 1)}
        log(f"{name}: {img.width}x{img.height} -> {resized.shape[2]}x{resized.shape[1]}, grid {grid[0].tolist()}, "
            f"{n_tok} tokens, forward {dt:.1f}s, spec checks pass={checks['pass']}, "
            f"lanczos vs PIL max {lanczos['max_abs_diff']}; {st.stat().st_size / 2**20:.1f} MiB")
        if name == "a_square":
            a_pv, a_grid, a_final = pv, grid, cap["perception_emb_norm.out"]
        del cap, tensors

    if args.natural:
        img = Image.open(args.natural)
        img.load()
        feats = proc(images=[img], return_tensors="pt")
        cap = run_vision(model, feats["pixel_values"], feats["image_grid_thw"])
        cap["pixel_values"] = feats["pixel_values"]
        manifest["natural_photo_sanity"] = {"source_size_wh": [img.width, img.height],
                                            "grid_thw": feats["image_grid_thw"][0].tolist(), **sanity(cap)}
        log(f"natural photo: {json.dumps(manifest['natural_photo_sanity'])[:600]}")
        del cap

    # precision variants of A (final rows only), then a planted bug; the main fixtures are already written
    variants, vstats = {}, {}
    t0 = time.time()
    cap = run_vision(model, a_pv, a_grid, rope_to_bf16=True)
    variants["f32_compute_bf16_rope"] = cap["perception_emb_norm.out"]
    vt_parts = ("vision_tower", "vision_adapter", "vision_projection")
    for part in vt_parts:
        getattr(model, part).to(torch.bfloat16)
    model.vision_tower.rotary_emb = M.MuseGlimmerVisionRotaryEmbedding(cfg.vision_config)  # inv_freq stays f32
    cap = run_vision(model, a_pv, a_grid)
    variants["bf16_compute"] = cap["perception_emb_norm.out"]
    vstats["bf16_compute_rope_dtype"] = cap["_rope_dtype"]
    for part in vt_parts:
        getattr(model, part).to(torch.float32)
    model.vision_tower.rotary_emb = M.MuseGlimmerVisionRotaryEmbedding(cfg.vision_config)
    reload_quantized(model, shard, to_bf16=False)
    variants["f32_unrounded_dequant"] = run_vision(model, a_pv, a_grid)["perception_emb_norm.out"]
    reload_quantized(model, shard, to_bf16=True, swap_nibbles=True)
    swapped = run_vision(model, a_pv, a_grid)["perception_emb_norm.out"]
    timings["variants_s"] = round(time.time() - t0, 1)
    for k, v in variants.items():
        vstats[k] = compare(v, a_final)
    vstats["planted_bug_swapped_nibbles"] = compare(swapped, a_final)
    vpath = args.out / "large" / "a_square_variants.safetensors"
    save_file({f"{k}.perception_emb_norm.out": v.float().contiguous() for k, v in variants.items()}, str(vpath),
              metadata={"image": "a_square", "reference": "a_square.safetensors perception_emb_norm.out"})
    mark("after_variants")
    log(f"variants vs reference: {json.dumps(vstats)}")

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    manifest.update({
        "generator": "muse-rs/scripts/make_vision_fixture.py",
        "command": "cd muse-rs && nice -n 19 ~/.pyenv/versions/lmdev01/bin/python scripts/make_vision_fixture.py",
        "checkpoint": {"repo": REPO, "revision": REVISION, "shard": SHARD,
                       "shard_sha256": "6508c18bc571cbda27c20d9108741641b9ac0cf4bc180efc1cf032512650acd5 (HF blob name)",
                       "vision_tensors_read": 1309, "language_model_loaded": False},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "torchvision": torchvision.__version__,
                     "pillow": PIL.__version__, "safetensors": safetensors.__version__, "numpy": np.__version__,
                     "platform": platform.platform()},
        "weights": {
            "native_transformers_load": native,
            "method": "dequantized in this script with packed_quant_config.json's formulas (vision_encoder), "
                      "then load_state_dict(strict=True, assign=True) into transformers' muse_glimmer modules",
            "load": load_info,
            "int4_affine": "q = low nibble (even col) / high nibble (odd col); w = bf16(q * scale + min), f32 math",
            "int8_symmetric": "w = bf16(int8 * scale), f32 math, int8 read signed",
            "row_order": "q_proj/k_proj rows, scales, mins and biases used as stored (half-split order), no permutation",
            "hand_check": hand, "quant_stats": qstats, "nibble_alignment": align},
        "precision": {
            "compute": "float32 everywhere on the CPU (torch.set_num_threads(6)); transformers' default for this "
                       "checkpoint would be bfloat16 (config.json dtype)",
            "weights": "the bfloat16 values packed_quant_config.json's dequant formulas produce, held in float32 "
                       "(exact); bf16 tensors (patch embedder, norms, biases, adapter, projection) upcast exactly",
            "attention": f"attn_implementation={cfg.vision_config._attn_implementation} (torch CPU), per-segment, "
                         "non-causal, scale 96**-0.5",
            "rope_cos_sin": "float32: modeling_muse_glimmer.py:765 casts cos/sin to the hidden dtype, which is "
                            "float32 here; rope.cos_bf16 / rope.sin_bf16 hold the bfloat16 rounding transformers "
                            "would use in bfloat16",
            "pixels": "processor output (float32), torchvision 0.27.1 Lanczos on CPU (no BICUBIC fallback)",
            "processor_warnings": warnings},
        "variants_of_a": {"file": str(vpath.relative_to(args.out)), "vs_reference": vstats,
                          "notes": {"f32_compute_bf16_rope": "float32 run with cos/sin rounded to bfloat16",
                                    "bf16_compute": "all vision weights and activations in bfloat16 (transformers' "
                                                    "default dtype), rotary inv_freq float32, CPU kernels",
                                    "f32_unrounded_dequant": "q*scale+min and int8*scale kept in float32 (no bfloat16 "
                                                             "cast): what an in-register f32 dequant computes",
                                    "planted_bug_swapped_nibbles": "nibbles swapped in all 200 int4 modules; "
                                                                   "not saved, shows the fixture pins nibble order"}},
        "smart_resize_square_ties": square_tie_table(),
        "timings": {**timings, "total_s": round(time.time() - t_start, 1)},
        "peak_rss_gib": round(peak / 2**30, 2),
        "max_rss_gib_by_stage": rss,
        "tensor_docs": TENSOR_DOCS,
        "integer_tensors": "image_grid_thw, pos_interp.indices, rope.position_ids, window.*, full.cu_seqlens and "
                           "merge.shuffle_index are int64; resized_rgb_u8 is uint8; everything else float32",
    })
    manifest["open_questions_spec_section_10"] = open_questions(manifest)
    if args.only_a and manifest_path.exists():
        log("--only-a: manifest not rewritten")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"done in {time.time() - t_start:.0f}s, peak rss {peak / 2**30:.2f} GiB")


def open_questions(m):
    a = m["images"].get("a_square", {})
    c = m["images"].get("c_screen1280x720", {})
    v = m["variants_of_a"]["vs_reference"]
    lz = {k: im["pil_lanczos_vs_processor"] for k, im in m["images"].items()}
    maxabs = {k: {n: im["tensors"][n]["max_abs"] for n in ("layer00.out", "layer03.out", "layer49.out")}
              for k, im in m["images"].items()}
    return {
        "1_cos_sin_precision": {
            "status": "resolved for these fixtures",
            "resolution": "fixtures use float32 cos/sin (float32 run; modeling_muse_glimmer.py:765 casts to the hidden "
                          "dtype). bfloat16-rounded copies are stored as rope.cos_bf16/rope.sin_bf16. Effect on A's "
                          "final rows of bf16 cos/sin alone: " + json.dumps(v["f32_compute_bf16_rope"])},
        "2_lanczos": {
            "status": "measured",
            "resolution": "pixel_values come from torchvision 0.27.1's Lanczos (CPU, antialias). PIL's Lanczos on the "
                          "same PNGs differs by: " + json.dumps(lz) + ". Test the encoder from the fixture's "
                          "pixel_values; test the Rust resize against resized_rgb_u8 with a +-LSB tolerance."},
        "3_smart_resize_ties": {
            "status": "resolved (pinned by image A)",
            "resolution": "every square input whose side/28 is not an integer is an exact tie between (f,f) and "
                          "(f+1,f+1); transformers keeps the first in CPython set order, which is irregular in f "
                          "(table in smart_resize_square_ties). A (126x126, f=4) resolves to "
                          f"{a.get('resized_size_hw')}. Rust must reproduce the table, not floor or ceil."},
        "4_use_ij_pos_encoding_and_video_compression_ratio": {
            "status": "left open",
            "resolution": "still unread by transformers 5.19.0; pos-emb gather row*32+col confirmed (spec check "
                          "pos_embedding.indices_equal). Video is out of scope here."},
        "5_window_pad_quirk": {
            "status": "resolved",
            "resolution": "(-g) % 32 padding reproduces transformers' window_index and cu_window_seqlens exactly on all "
                          f"images; C: {c.get('window_cu_seqlens')}"},
        "6_square_pos_table": {"status": "not an issue", "resolution": "the checkpoint's table is 32x32"},
        "7_window_size_32": {
            "status": "resolved", "resolution": "windows of 32x32 patches confirmed on C (cu_window_seqlens above)"},
        "8_residual_precision": {
            "status": "data recorded, f16 left open",
            "resolution": "max |activation| of the layer outputs (float32 run): " + json.dumps(maxabs)
                          + " (f16 max is 65504). Full bfloat16 run vs float32 on A: " + json.dumps(v["bf16_compute"])},
        "9_sliding_window_long_images": {"status": "not applicable", "resolution": "decoder-side; nothing to fix here"},
        "10_mlx_vlm_cannot_load": {
            "status": "same for transformers",
            "resolution": "transformers rejects quant_method fractional_q4 (" + m["weights"]["native_transformers_load"]
                          + "); weights dequantized here from packed_quant_config.json"},
        "11_video_defaults": {"status": "not applicable", "resolution": "images only"},
    }


if __name__ == "__main__":
    sys.exit(main())
