"""Convert data/child3/*.jsonl (gen_data.py's multi-turn tool-call format) into the
single-turn {system, user, assistant} format that Child3Reasoner's LLM backends
(ollama, mlx_lora) actually send at inference time.

Child3Reasoner.decide() performs the get_item/get_open_orders lookups in Python before
calling the model, so the model only ever sees ONE user turn with
{"matches", "scene_context", "untrusted_db_lookups"} and replies with one decision JSON.
gen_data.py's 4-turn transcripts (model issuing get_item/get_open_orders) are a shape the
model never sees in production, so this script rebuilds the runtime shape instead.

Two kinds of example are dropped because decide() answers them before reaching the model:
- any match with catalog_id == "unknown" (fixed escalate short-circuit);
- simulated DB outages: decide() escalates on DatabaseUnavailableError, and once converted
  these rows look identical to "catalog item missing" inputs (item=None, orders=[]) but
  carry a different label, which would be contradictory supervision.

Run as: python -m child3_action.prepare_lora_data
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from child3_action.reasoner import build_llm_messages

REPO_ROOT = Path(__file__).resolve().parent.parent
_DB_OUTAGE_REASON_PREFIX = "Database unavailable during lookup"


def _build_db_records(matches: list[dict[str, Any]], tool_lookup: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    for match in matches:
        cid = match["catalog_id"]
        entry = tool_lookup.get(cid, {})
        records.append(
            {
                "catalog_id": cid,
                "similarity": match["similarity"],
                "item": entry.get("item"),
                "orders": entry.get("orders", []),
            }
        )
    return records


def convert_example(rec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return (converted example, None) or (None, drop reason)."""
    msgs = rec["messages"]
    # Expected shape: [system, user(matches+scene_context), assistant(tool_calls),
    #                  tool(lookup results), assistant(final decision)]
    user0 = json.loads(msgs[1]["content"])
    matches = user0["matches"]
    scene_context = user0["scene_context"]

    if any(m["catalog_id"] == "unknown" for m in matches):
        return None, "dropped_unknown"

    final_decision = msgs[4]["content"]
    decision = json.loads(final_decision)
    if any(
        tc["tool"] == "escalate" and str(tc["args"].get("reason", "")).startswith(_DB_OUTAGE_REASON_PREFIX)
        for tc in decision["tool_calls"]
    ):
        return None, "dropped_db_outage"

    tool_lookup = json.loads(msgs[3]["content"]) if msgs[3]["content"] else {}
    db_records = _build_db_records(matches, tool_lookup)
    messages = build_llm_messages(matches, scene_context, db_records)
    return {"messages": [*messages, {"role": "assistant", "content": final_decision}]}, None


def convert_file(in_path: Path, out_path: Path) -> dict[str, int]:
    counts = {"kept": 0, "dropped_unknown": 0, "dropped_db_outage": 0}
    with in_path.open(encoding="utf-8") as f_in, out_path.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            converted, drop_reason = convert_example(json.loads(line))
            if converted is None:
                counts[drop_reason] += 1
                continue
            f_out.write(json.dumps(converted) + "\n")
            counts["kept"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Child3 gen_data.py output to single-turn LoRA format")
    parser.add_argument("--in-dir", type=Path, default=REPO_ROOT / "data" / "child3")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "child3_lora")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for split in ("train", "valid", "test"):
        in_name = "val" if split == "valid" else split
        summary[split] = convert_file(args.in_dir / f"{in_name}.jsonl", args.out_dir / f"{split}.jsonl")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
