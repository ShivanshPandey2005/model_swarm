"""Capture the Child 3 requests that the 30 held-out Open Images photos actually produce.

Each photo is run through the trained Child 1 -> Child 2 -> orchestrator pipeline (policy backend,
rules_distill.yaml, fresh in-memory DB with the distill catalog), exactly as the dashboard's Model
Demo tab does. Every request that would reach the Child 3 model (no `unknown` match) is written as
a single-turn LoRA row whose gold answer is the deterministic policy's decision, so
eval/child3_lora_eval.py can score the LoRA model on real, out-of-distribution inputs.

Run as: python -m eval.child3_real_requests
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from child3_action.reasoner import Child3Reasoner, build_llm_messages
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase

DEFAULT_OUT = REPO_ROOT / "data" / "child3_real_requests" / "test.jsonl"


def collect(out_path: Path) -> dict[str, int]:
    from eval.run_child import DISTILL_CATALOG, DISTILL_RULES
    from review.model_demo import load_demo_records, run_demo_frame

    rules = load_rules(DISTILL_RULES)
    catalog = json.loads(DISTILL_CATALOG.read_text(encoding="utf-8"))
    counts = {"photos": 0, "reached_child3": 0, "unknown_short_circuit": 0, "rows": 0}
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for rec in load_demo_records():
            counts["photos"] += 1
            res = run_demo_frame(rec, backend="policy", work_dir=Path(td))
            req = res.get("c3_request")
            if not req:
                continue
            counts["reached_child3"] += 1
            if any(m["catalog_id"] == "unknown" for m in req["matches"]):
                counts["unknown_short_circuit"] += 1
                continue
            # Fresh DB per row: the gold decision must see the catalog state the request saw.
            db = SwarmDatabase(":memory:")
            db.upsert_catalog_and_orders(catalog["catalog"], catalog["orders"])
            reasoner = Child3Reasoner(db, backend="policy", rules=rules)
            db_records = reasoner.lookup_db_records(req["matches"])
            gold = reasoner._decide_via_policy(db_records)
            messages = build_llm_messages(req["matches"], req["scene_context"], db_records)
            rows.append(
                {
                    "frame_id": rec["frame_id"],
                    "messages": [*messages, {"role": "assistant", "content": json.dumps(gold)}],
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    counts["rows"] = len(rows)
    return counts


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    print(json.dumps(collect(args.out), indent=2))


if __name__ == "__main__":
    main()
