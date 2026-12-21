"""Writes bfcl_first_prompts.jsonl: the first request of each of the 30 BFCL v4 multi_turn_base
conversations that the engine comparison ran on 2026-12-20, in run order, as muse-server received
them (tools from BFCL's function docs, cast to JSON Schema types the way BFCL's OpenAI handler
does). Each conversation gets a session of its own, as muse-bench gives each task one, and decodes
a single token: the replay measures how much of each first prompt the server can reuse, and how
long the rest takes to prefill.

    python3 -I bfcl_first_prompts.py BFCL_DATA_DIR TEST_IDS_JSON > bfcl_first_prompts.jsonl

BFCL_DATA_DIR holds BFCL_v4_multi_turn_base.json and multi_turn_func_doc/; TEST_IDS_JSON is the
run's test_case_ids_to_generate.json (both are copied under research/measurements/data/phase-a/).
"""
import json
import sys
from pathlib import Path

FILE_MAP = {"GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json", "MessageAPI": "message_api.json",
            "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json", "TradingBot": "trading_bot.json",
            "TravelAPI": "travel_booking.json", "VehicleControlAPI": "vehicle_control.json"}
TYPE_MAP = {"integer": "integer", "number": "number", "float": "number", "string": "string", "boolean": "boolean",
            "bool": "boolean", "array": "array", "list": "array", "dict": "object", "object": "object",
            "tuple": "array", "any": "string", "byte": "integer", "short": "integer", "long": "integer",
            "double": "number", "char": "string", "ArrayList": "array", "Array": "array", "HashMap": "object",
            "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string", "String": "string",
            "Bigint": "integer"}


def cast(props):
    out = {}
    for k, v in props.items():
        v = dict(v)
        if "type" not in v:
            v["type"] = "string"
        else:
            if v["type"] == "float":
                v["format"] = "float"
                v["description"] = v.get("description", "") + " This is a float type value."
            v["type"] = TYPE_MAP.get(v["type"], "string")
        if v.get("type") == "object" and "properties" in v:
            v["properties"] = cast(v["properties"])
        if v.get("type") == "array" and isinstance(v.get("items"), dict) and "type" in v["items"]:
            it = dict(v["items"])
            it["type"] = TYPE_MAP.get(it["type"], it["type"])
            v["items"] = it
        out[k] = v
    return out


def tools_for(data, entry):
    tools = []
    for cls in entry["involved_classes"]:
        for line in (data / "multi_turn_func_doc" / FILE_MAP[cls]).read_text().splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            f["description"] = f["description"] + " Note that the provided function is in Python 3 syntax."
            p = dict(f["parameters"])
            p["type"] = "object"
            p["properties"] = cast(p.get("properties", {}))
            f["parameters"] = p
            tools.append({"type": "function", "function": f})
    return tools


def main():
    data, ids = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())["multi_turn_base"]
    entries = {json.loads(l)["id"]: json.loads(l) for l in (data / "BFCL_v4_multi_turn_base.json").read_text().splitlines()}
    for tid in sorted(ids, key=lambda s: int(s.rsplit("_", 1)[1])):  # the run went in numeric order
        e = entries[tid]
        body = {"model": "muse", "messages": [{"role": "user", "content": m["content"]} for m in e["question"][0]],
                "tools": tools_for(data, e), "max_tokens": 1, "temperature": 0, "reasoning_effort": "medium",
                "session": f"bfcl-{tid}", "x_id": tid}
        print(json.dumps(body, ensure_ascii=False))


if __name__ == "__main__":
    main()
