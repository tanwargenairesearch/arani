"""Conversations rendered by Muse's chat template through transformers, and their token ids, for
the Rust chat crate's tests (tests/fixtures/chat_cases.json).

    cd ../engine && HF_HUB_OFFLINE=1 python3 <this repository>/scripts/make_chat_fixture.py
"""

import json
import pathlib
import sys

from transformers import AutoTokenizer

sys.path.insert(0, ".")
from tinyengine.muse.__main__ import DEFAULT_MODEL, resolve  # noqa: E402
from tinyengine.muse.agent import Workspace  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests/fixtures/chat_cases.json"
tok = AutoTokenizer.from_pretrained(resolve(DEFAULT_MODEL))
tools = Workspace(".", edits=True, tests=True).schemas()
call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": {"path": 'a "q" <b> & c.py', "start_line": 3}}}
edit = {"id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": {
    "path": "x.py", "old_text": "def f():\n    return 1\n", "new_text": "def f():\n    return [1, 2]\n"}}}
cases = [
    dict(messages=[{"role": "user", "content": "Why does an LLM need a KV cache?"}], tools=None, gen=True, effort="xhigh"),
    dict(messages=[{"role": "system", "content": "Be brief. Reasoning effort: low."}, {"role": "user", "content": "Hi <|eot|> <image> ünïcødé 日本語 🙂"}],
         tools=None, gen=True, effort="low"),
    dict(messages=[{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Read it."},
                   {"role": "assistant", "content": "", "reasoning_content": "Look first.", "tool_calls": [call, edit]},
                   {"role": "tool", "tool_call_id": "c1", "content": "1: x = '<|eom|>'\n2: \ttabs & <tags>"},
                   {"role": "tool", "tool_call_id": "c2", "content": "edited x.py"},
                   {"role": "assistant", "content": "Done: it returns a list now.", "reasoning_content": "Check."},
                   {"role": "user", "content": "Thanks"}], tools=tools, gen=True, effort="medium"),
    dict(messages=[{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [call]}],
         tools=tools, gen=False, effort="high"),
]
for c in cases:
    text = tok.apply_chat_template(c["messages"], tools=c["tools"], add_generation_prompt=c["gen"], tokenize=False,
                                   reasoning_effort=c["effort"], current_date="2026-12-20")
    c["text"], c["ids"] = text, tok.encode(text, add_special_tokens=False)
OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=1))
print(f"wrote {len(cases)} cases to {OUT}; token counts {[len(c['ids']) for c in cases]}")
