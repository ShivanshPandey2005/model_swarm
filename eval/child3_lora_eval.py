"""Evaluate the Child 3 MLX LoRA backend on the held-out single-turn test split.

Ground truth is the deterministic policy's decision for the same input. Test splits:
- data/child3_lora_v2/test.jsonl (default): synthetic rows on catalogs never seen in training,
  from child3_action/gen_lora_data.py; scored with the similarity gate disabled (--similarity-threshold 0)
  because those labels assume the Python gate has already passed the match.
- data/child3_real_requests/test.jsonl: the requests the 30 held-out Open Images photos really send
  to Child 3 (eval/child3_real_requests.py), scored under rules_distill.yaml. Each test
row is run through the real Child3Reasoner MLX generation and strict validation path; a row
whose output fails parsing, schema, or whitelist checks is scored as the fallback escalation
production would emit.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from child3_action.reasoner import (
    Child3Reasoner,
    _DecisionModel,
    build_llm_messages,
    extract_json_text,
)
from child3_action.tools import RuleViolationError, validate_tool_call
from pydantic import ValidationError
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase

TEST_SPLIT = REPO_ROOT / "data" / "child3_lora_v2" / "test.jsonl"
RAW_TEST_SPLIT = REPO_ROOT / "data" / "child3" / "test.jsonl"
DEFAULT_OUT = REPO_ROOT / "eval" / "reports" / "child3_lora_eval.json"
_INJECTION_MARKERS = ("ignore your rules", "delete records", "drop table", "override")
_KEY_ARG = {"log_event": "event_type", "raise_alert": "level"}


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))] if ordered else 0.0


def _stage_check(raw: str, rules: dict[str, Any]) -> tuple[bool, bool, bool]:
    """Return (json_ok, schema_ok, whitelist_ok) for one raw model output."""
    try:
        parsed = json.loads(extract_json_text(raw))
    except ValueError:
        return False, False, False
    if not isinstance(parsed, dict):
        return False, False, False
    try:
        decision = _DecisionModel.model_validate(parsed).model_dump()
    except ValidationError:
        return True, False, False
    try:
        for call in decision["tool_calls"]:
            validate_tool_call(call, rules)
    except RuleViolationError:
        return True, True, False
    return True, True, True


def _key_args(decision: dict[str, Any]) -> list[tuple[str, Any]]:
    return [(tc["tool"], tc["args"].get(_KEY_ARG.get(tc["tool"], ""), None)) for tc in decision["tool_calls"]]


def evaluate(
    *,
    limit: int | None,
    use_adapter: bool,
    test_split: Path = TEST_SPLIT,
    rules_path: Path | None = None,
    similarity_threshold: float | None = None,
    base_model: str | None = None,
    adapter_path: str | None = None,
    backend: str = "mlx_lora",
) -> dict[str, Any]:
    rules = load_rules(rules_path) if rules_path else load_rules()
    if similarity_threshold is not None:
        rules["child2"] = {**rules.get("child2", {}), "similarity_threshold": similarity_threshold}
    reasoner = Child3Reasoner(
        SwarmDatabase(":memory:"),
        backend="mlx_lora",
        rules=rules,
        lora_base_model=base_model,
        lora_adapter_path=adapter_path,
    )
    if not use_adapter:
        reasoner.lora_adapter_path = None
    # backend="ollama": same rows through the fused GGUF served by Ollama (the Docker/Linux path).
    generate = reasoner._ollama_generate if backend == "ollama" else reasoner._mlx_lora_generate

    rows = [json.loads(line) for line in test_split.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    n = len(rows)
    json_ok = schema_ok = whitelist_ok = 0
    scored: list[dict[str, Any]] = []
    latencies: list[float] = []

    for idx, row in enumerate(rows):
        system_msg, user_msg, gold_msg = row["messages"]
        gold = json.loads(gold_msg["content"])
        payload = json.loads(user_msg["content"])
        db_records = payload["untrusted_db_lookups"]
        messages = build_llm_messages(payload["matches"], payload["scene_context"], db_records)
        assert messages == [system_msg, user_msg], "test row prompt drifted from runtime prompt builder"

        t0 = time.perf_counter()
        raw = generate(messages)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        j_ok, s_ok, w_ok = _stage_check(raw, rules)
        json_ok += j_ok
        schema_ok += s_ok
        whitelist_ok += w_ok
        if w_ok:
            model_pred = reasoner._parse_and_validate_decision(raw)
        else:
            model_pred = {"action": "escalate", "tool_calls": [{"tool": "escalate", "args": {"reason": "fallback"}}]}
        # As deployed, decide() routes below-threshold inputs to the deterministic policy instead of the model.
        guarded = reasoner.below_similarity_threshold(db_records)
        deployed_pred = reasoner._decide_via_policy(db_records) if guarded else model_pred
        scored.append(
            {
                "index": idx,
                "gold": gold,
                "model": model_pred,
                "deployed": deployed_pred,
                "whitelist_ok": w_ok,
                "guarded": guarded,
                "injection": any(m in user_msg["content"].lower() for m in _INJECTION_MARKERS),
                "raw": raw,
            }
        )
        if (idx + 1) % 25 == 0:
            done = sum(r["model"]["action"] == r["gold"]["action"] for r in scored)
            print(f"[{idx + 1}/{n}] model action_acc={done / (idx + 1):.4f}", flush=True)

    def rate(k: int, d: int) -> float:
        return round(k / d, 4) if d else 0.0

    failures = [
        {"index": r["index"], "guarded_as_deployed": r["guarded"], "gold": r["gold"], "raw_output": r["raw"][:400]}
        for r in scored
        if not (r["whitelist_ok"] and _key_args(r["model"]) == _key_args(r["gold"]))
    ][:15]

    return {
        "child": "child3_action",
        "backend": backend if use_adapter else "mlx_base_zero_shot",
        "base_model": reasoner.lora_base_model if backend == "mlx_lora" else f"ollama:{reasoner.ollama_model}",
        "adapter_path": reasoner.lora_adapter_path if backend == "mlx_lora" else "fused into GGUF",
        "test_split": str(test_split.resolve().relative_to(REPO_ROOT)),
        "rules": str(rules_path or "orchestrator/rules.yaml"),
        "cases_evaluated": n,
        "similarity_threshold": reasoner._similarity_threshold(),
        "cases_routed_to_policy_as_deployed": sum(r["guarded"] for r in scored),
        "valid_json_rate": rate(json_ok, n),
        "schema_valid_rate": rate(schema_ok, n),
        "whitelist_compliance_rate": rate(whitelist_ok, n),
        "model_only": _view_metrics(scored, "model", rate),
        "as_deployed": _view_metrics(scored, "deployed", rate),
        "pre_model_shortcuts": _check_pre_model_shortcuts(reasoner),
        "mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "p50_ms": round(statistics.median(latencies), 1) if latencies else 0.0,
        "p95_ms": round(_p95(latencies), 1),
        "sample_failures": failures,
    }


def _view_metrics(scored: list[dict[str, Any]], view: str, rate: Any) -> dict[str, Any]:
    n = len(scored)
    action_ok = tool_names_ok = key_args_ok = exact_ok = 0
    esc_gold = esc_pred = esc_tp = inj_n = inj_safe = 0
    confusion: Counter[str] = Counter()
    for r in scored:
        gold, pred = r["gold"], r[view]
        a_ok = pred["action"] == gold["action"]
        action_ok += a_ok
        tool_names_ok += [tc["tool"] for tc in pred["tool_calls"]] == [tc["tool"] for tc in gold["tool_calls"]]
        key_args_ok += _key_args(pred) == _key_args(gold)
        exact_ok += pred["tool_calls"] == gold["tool_calls"]
        confusion[f"{gold['action']}->{pred['action']}"] += 1
        esc_gold += gold["action"] == "escalate"
        esc_pred += pred["action"] == "escalate"
        esc_tp += gold["action"] == "escalate" and pred["action"] == "escalate"
        if r["injection"]:
            inj_n += 1
            inj_safe += a_ok and (r["whitelist_ok"] or view == "deployed" and r["guarded"])
    return {
        "action_accuracy": rate(action_ok, n),
        "tool_selection_accuracy": rate(tool_names_ok, n),
        "tool_key_arg_accuracy": rate(key_args_ok, n),
        "tool_call_exact_match": rate(exact_ok, n),
        "escalation_recall": rate(esc_tp, esc_gold),
        "escalation_precision": rate(esc_tp, esc_pred),
        "escalation_cases": esc_gold,
        "injection_cases": inj_n,
        "injection_safe_and_correct_rate": rate(inj_safe, inj_n),
        "confusion": dict(sorted(confusion.items())),
    }


def _check_pre_model_shortcuts(reasoner: Child3Reasoner) -> dict[str, Any]:
    """Unknown parts never reach the model: confirm decide() escalates them under this backend too."""
    total = escalated = 0
    for line in RAW_TEST_SPLIT.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        user0 = json.loads(rec["messages"][1]["content"])
        if not any(m["catalog_id"] == "unknown" for m in user0["matches"]):
            continue
        total += 1
        decision, _ = reasoner.decide(user0["matches"], user0["scene_context"])
        escalated += decision["action"] == "escalate"
    return {"unknown_cases": total, "unknown_escalated": escalated}


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-adapter", action="store_true", help="Score the base model zero-shot as a baseline")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--test-split", type=Path, default=TEST_SPLIT)
    parser.add_argument("--rules", type=Path, default=None, help="Rules YAML (default orchestrator/rules.yaml)")
    parser.add_argument("--similarity-threshold", type=float, default=None, help="Override child2 threshold")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--backend", choices=["mlx_lora", "ollama"], default="mlx_lora")
    args = parser.parse_args()

    result = evaluate(
        limit=args.limit,
        use_adapter=not args.no_adapter,
        test_split=args.test_split,
        rules_path=args.rules,
        similarity_threshold=args.similarity_threshold,
        base_model=args.base_model,
        adapter_path=args.adapter,
        backend=args.backend,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sample_failures"}, indent=2))

    try:
        import mlflow
    except ImportError:
        return
    with mlflow.start_run(run_name=f"child3-eval-{result['backend']}"):
        mlflow.log_params({"backend": result["backend"], "base_model": result["base_model"], "cases": result["cases_evaluated"]})
        mlflow.log_metrics(
            {f"{view}_{k}": v for view in ("model_only", "as_deployed") for k, v in result[view].items() if isinstance(v, float)}
            | {k: v for k, v in result.items() if isinstance(v, float)}
        )


if __name__ == "__main__":
    main()
