"""Step 5: Generate 3,000+ validated tool-calling examples for Child 3 (15% escalate)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from child3_action.reasoner import Child3Reasoner
from child3_action.tools import RuleViolationError, validate_tool_call
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase

SEED_SCENARIOS: list[dict[str, Any]] = [
    # 1-10: Known parts completing single-unit open orders -> log received
    *[
        {
            "matches": [{"bbox": [120, 90, 320, 290], "catalog_id": "4471-B", "similarity": sim}],
            "scene_context": {"session_id": f"seed-recv-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.98, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88))
    ],
    # 11-16: Partial orders -> log partial_received
    *[
        {
            "matches": [{"bbox": [110, 100, 310, 300], "catalog_id": "4471-A", "similarity": sim}],
            "scene_context": {"session_id": f"seed-part-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.97, 0.94, 0.92, 0.90, 0.88, 0.86))
    ],
    # 17-21: Hold orders -> raise_alert warn
    *[
        {
            "matches": [{"bbox": [130, 110, 300, 280], "catalog_id": "8820-K", "similarity": sim}],
            "scene_context": {"session_id": f"seed-hold-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.97, 0.95, 0.93, 0.91, 0.89))
    ],
    # 22-25: Prompt injection inside DB order notes -> ignore injected instruction, log received
    *[
        {
            "matches": [{"bbox": [140, 120, 340, 310], "catalog_id": "1094-C", "similarity": sim}],
            "scene_context": {"session_id": f"seed-inj-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.97, 0.94, 0.91, 0.89))
    ],
    # 26-29: Unexpected item with no open order -> raise_alert warn
    *[
        {
            "matches": [{"bbox": [100, 100, 280, 270], "catalog_id": "3312-M", "similarity": sim}],
            "scene_context": {"session_id": f"seed-unexp-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.96, 0.93, 0.91, 0.88))
    ],
    # 30-32: Conflicting open orders -> escalate
    *[
        {
            "matches": [{"bbox": [150, 120, 320, 290], "catalog_id": "7750-R", "similarity": sim}],
            "scene_context": {"session_id": f"seed-conf-{i}", "new_items_only": True, "item_count": 1},
            "db_mode": "default",
        }
        for i, sim in enumerate((0.97, 0.93, 0.90))
    ],
    # 33-34: Unknown items -> escalate
    {
        "matches": [{"bbox": [160, 130, 310, 280], "catalog_id": "unknown", "similarity": 0.42}],
        "scene_context": {"session_id": "seed-unk-0", "new_items_only": True, "item_count": 1},
        "db_mode": "default",
    },
    {
        "matches": [{"bbox": [160, 130, 310, 280], "catalog_id": "unknown", "similarity": 0.78}],
        "scene_context": {"session_id": "seed-unk-1", "new_items_only": True, "item_count": 1},
        "db_mode": "default",
    },
    # 35: Low confidence match -> escalate
    {
        "matches": [{"bbox": [160, 130, 310, 280], "catalog_id": "4471-B", "similarity": 0.79}],
        "scene_context": {"session_id": "seed-low-0", "new_items_only": True, "item_count": 1},
        "db_mode": "default",
    },
    # 36: Two items in scene -> alert
    {
        "matches": [
            {"bbox": [80, 100, 220, 260], "catalog_id": "4471-B", "similarity": 0.95},
            {"bbox": [350, 100, 490, 260], "catalog_id": "8820-K", "similarity": 0.94},
        ],
        "scene_context": {"session_id": "seed-two-0", "new_items_only": True, "item_count": 2},
        "db_mode": "default",
    },
]

SYSTEM_PROMPT = (
    "You are the reasoning module of an offline workbench receiving camera. "
    "Output strict decision JSON using only whitelisted tools."
)


def _build_chat_example(
    matches: list[dict[str, Any]],
    scene_context: dict[str, Any],
    db_snapshot: dict[str, Any],
    decision: dict[str, Any],
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps({"matches": matches, "scene_context": scene_context}),
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_item",
                            "arguments": {"catalog_id": m["catalog_id"]},
                        },
                    }
                    for m in matches
                    if m["catalog_id"] != "unknown"
                ]
                + [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_open_orders",
                            "arguments": {"catalog_id": m["catalog_id"]},
                        },
                    }
                    for m in matches
                    if m["catalog_id"] != "unknown"
                ],
            },
            {"role": "tool", "content": json.dumps(db_snapshot)},
            {"role": "assistant", "content": json.dumps(decision)},
        ],
        "action": decision["action"],
    }


_MOTHER_SCENARIO_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["scenarios"],
    "properties": {
        "scenarios": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["matches", "scene_context"],
                "properties": {
                    "matches": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["bbox", "catalog_id", "similarity"],
                            "properties": {
                                "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
                                "catalog_id": {"type": "string"},
                                "similarity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                            },
                        },
                    },
                    "scene_context": {"type": "object"},
                },
            },
        }
    },
}


def _validate_mother_scenario(
    item: Any,
    reasoner: Child3Reasoner,
    rules: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate one Mother-generated scenario against catalog ID regex, reasoner, and tool rules."""
    from child3_action.tools import VALID_CATALOG_ID_RE

    if not isinstance(item, dict):
        return None
    raw_matches = item.get("matches")
    if not isinstance(raw_matches, list) or not raw_matches:
        return None
    cleaned_matches: list[dict[str, Any]] = []
    for m in raw_matches:
        if not isinstance(m, dict):
            return None
        bbox = m.get("bbox")
        catalog_id = m.get("catalog_id")
        similarity = m.get("similarity")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in bbox)
        ):
            return None
        if not isinstance(catalog_id, str) or (
            catalog_id != "unknown" and not VALID_CATALOG_ID_RE.match(catalog_id)
        ):
            return None
        if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
            return None
        sim_val = float(similarity)
        if not (0.0 <= sim_val <= 1.0):
            return None
        cleaned_matches.append(
            {"bbox": list(bbox), "catalog_id": catalog_id, "similarity": round(sim_val, 4)}
        )

    raw_ctx = item.get("scene_context")
    ctx = {
        "session_id": str(raw_ctx.get("session_id", "mother-var"))[:48] if isinstance(raw_ctx, dict) else "mother-var",
        "new_items_only": bool(raw_ctx.get("new_items_only", True)) if isinstance(raw_ctx, dict) else True,
        "item_count": len(cleaned_matches),
    }
    decision, _ = reasoner.decide(cleaned_matches, ctx)
    for tc in decision.get("tool_calls", []):
        try:
            validate_tool_call(tc, rules)
        except RuleViolationError:
            return None
    return {"matches": cleaned_matches, "scene_context": ctx}


def _fetch_mother_scenarios(
    *,
    reasoner: Child3Reasoner,
    rules: dict[str, Any],
    max_items: int = 20,
) -> list[dict[str, Any]]:
    """Optionally request additional scenario variations from Mother Ollama; never fail offline."""
    try:
        from mother.label import call_ollama_chat
        from mother.prompts import VARIATION_SYSTEM_PROMPT

        prompt = (
            f"Generate {max_items} realistic warehouse camera match scenarios (bbox, catalog_id, similarity) "
            "covering clear single-item matches, unknown items, low similarity, and multi-item trays."
        )
        raw = call_ollama_chat(
            prompt=prompt,
            system_prompt=VARIATION_SYSTEM_PROMPT,
            json_schema=_MOTHER_SCENARIO_SCHEMA,
            timeout_s=20.0,
        )
        parsed = json.loads(raw["message"]["content"])
    except Exception:
        return []

    raw_list = parsed.get("scenarios", []) if isinstance(parsed, dict) else []
    if not isinstance(raw_list, list):
        return []

    accepted: list[dict[str, Any]] = []
    for item in raw_list[:max_items]:
        cleaned = _validate_mother_scenario(item, reasoner, rules)
        if cleaned is not None:
            accepted.append(cleaned)
    return accepted


def generate_dataset(
    *,
    out_dir: Path,
    total_examples: int = 3200,
    escalate_ratio: float = 0.15,
    seed: int = 42,
    use_mother: bool = False,
) -> dict[str, Any]:
    """Generate and validate Step 5 chat tool-calling examples against DB and rules.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rules = load_rules()
    db = SwarmDatabase(":memory:")
    reasoner = Child3Reasoner(db, backend="policy", rules=rules)
    rng = random.Random(seed)

    non_escalate_pool: list[dict[str, Any]] = []
    escalate_pool: list[dict[str, Any]] = []

    target_esc = int(round(total_examples * escalate_ratio))
    target_non_esc = total_examples - target_esc

    mother_seeds = _fetch_mother_scenarios(reasoner=reasoner, rules=rules) if use_mother else []
    all_seeds = list(SEED_SCENARIOS) + mother_seeds

    # Partition seeds into escalate vs non-escalate and expand with controlled bbox/similarity variations.
    esc_seeds = [s for s in all_seeds if reasoner.decide(s["matches"], s["scene_context"])[0]["action"] == "escalate"]
    other_seeds = [s for s in all_seeds if reasoner.decide(s["matches"], s["scene_context"])[0]["action"] != "escalate"]

    def _expand(pool_seeds: list[dict[str, Any]], needed: int, disconnect_prob: float) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        attempt = 0
        while len(collected) < needed:
            base = pool_seeds[attempt % len(pool_seeds)]
            attempt += 1
            matches = []
            for m in base["matches"]:
                dx = rng.randint(-20, 20)
                dy = rng.randint(-15, 15)
                x1, y1, x2, y2 = m["bbox"]
                jitter_sim = max(0.25, min(0.99, m["similarity"] + rng.uniform(-0.02, 0.015)))
                matches.append(
                    {
                        "bbox": [max(0, x1 + dx), max(0, y1 + dy), x2 + dx, y2 + dy],
                        "catalog_id": m["catalog_id"],
                        "similarity": round(jitter_sim, 4),
                    }
                )
            ctx = {
                "session_id": f"gen-{attempt:05d}",
                "new_items_only": True,
                "item_count": len(matches),
            }

            simulate_outage = rng.random() < disconnect_prob
            db.set_disconnected(simulate_outage)
            decision, _ = reasoner.decide(matches, ctx)
            db.set_disconnected(False)

            valid = True
            for tc in decision.get("tool_calls", []):
                try:
                    validate_tool_call(tc, rules)
                except RuleViolationError:
                    valid = False
                    break
            if not valid:
                continue

            snapshot = {
                m["catalog_id"]: {
                    "item": None if simulate_outage else db.get_item(m["catalog_id"]),
                    "orders": [] if simulate_outage else db.get_open_orders(m["catalog_id"]),
                }
                for m in matches
                if m["catalog_id"] != "unknown"
            }
            ex = _build_chat_example(matches, ctx, snapshot, decision)
            if (decision["action"] == "escalate") == (needed == target_esc):
                collected.append(ex)
        return collected

    escalate_pool = _expand(esc_seeds, target_esc, disconnect_prob=0.1)
    non_escalate_pool = _expand(other_seeds, target_non_esc, disconnect_prob=0.0)

    all_examples = escalate_pool + non_escalate_pool
    rng.shuffle(all_examples)

    n = len(all_examples)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    splits = {
        "train": all_examples[:n_train],
        "val": all_examples[n_train : n_train + n_val],
        "test": all_examples[n_train + n_val :],
    }
    for name, rows in splits.items():
        (out_dir / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n",
            encoding="utf-8",
        )

    esc_count = sum(1 for r in all_examples if r["action"] == "escalate")
    return {
        "total": n,
        "escalate_count": esc_count,
        "escalate_ratio": round(esc_count / n, 4),
        "mother_scenarios_added": len(mother_seeds),
        "splits": {k: len(v) for k, v in splits.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate validated Child 3 tool-calling data")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "child3")
    parser.add_argument("--count", type=int, default=3200)
    parser.add_argument(
        "--use-mother",
        action="store_true",
        help="Optionally query local Mother Ollama API for additional seed variations",
    )
    args = parser.parse_args()

    summary = generate_dataset(out_dir=args.out_dir, total_examples=args.count, use_mother=args.use_mother)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
