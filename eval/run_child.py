"""Level 2 evaluation: evaluate Child 1, Child 2, and Child 3 alone on frozen test sets."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import cv2
from child1_perception.detector import Child1Detector
from child2_matching.matcher import Child2Matcher
from child3_action.gen_data import generate_dataset
from child3_action.reasoner import Child3Reasoner
from child3_action.tools import RuleViolationError, validate_tool_call
from contracts import make_envelope, validate_topic_message
from data.prepare_dataset import synthesize_bench_dataset
from swarm_common.config import REPO_ROOT, load_rules, resolve_repo_path
from swarm_common.db import SwarmDatabase


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return round(ordered[idx], 2)


def eval_child1(test_split: Path, work_dir: Path) -> dict[str, Any]:
    records = json.loads(test_split.read_text(encoding="utf-8"))
    detector = Child1Detector(crops_dir=work_dir / "c1_eval_crops")

    tp = 0
    fp = 0
    fn = 0
    latencies: list[float] = []

    for rec in records:
        img_path = resolve_repo_path(rec["image_path"])
        preds, ms = detector.detect_and_crop(str(img_path), rec["frame_id"])
        latencies.append(ms)
        gt_boxes = [ann["bbox"] for ann in rec["annotations"]]
        matched_gt: set[int] = set()
        for pred in preds:
            best_idx = -1
            best_iou = 0.0
            for idx, gt_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                score = _iou(pred["bbox"], gt_box)
                if score > best_iou:
                    best_iou = score
                    best_idx = idx
            if best_idx >= 0 and best_iou >= 0.5:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    map50 = precision * recall
    passed = map50 >= 0.90 and recall >= 0.95
    return {
        "child": 1,
        "frames": len(records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50_proxy": round(map50, 4),
        "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_ms": _p95(latencies),
        "passed": passed,
    }


def eval_child2(test_split: Path, work_dir: Path) -> dict[str, Any]:
    records = json.loads(test_split.read_text(encoding="utf-8"))
    matcher = Child2Matcher()
    crops_dir = work_dir / "c2_eval_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    known_total = 0
    known_correct = 0
    unknown_total = 0
    unknown_rejected = 0
    latencies: list[float] = []

    for rec in records:
        img = cv2.imread(str(resolve_repo_path(rec["image_path"])))
        if img is None:
            continue
        h, w = img.shape[:2]
        for idx, ann in enumerate(rec["annotations"]):
            x1, y1, x2, y2 = [int(round(v)) for v in ann["bbox"]]
            crop = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            cp = crops_dir / f"{rec['frame_id']}_{idx}.jpg"
            cv2.imwrite(str(cp), crop)
            matches, ms = matcher.match_crops([{"bbox": ann["bbox"], "crop_ref": str(cp)}])
            latencies.append(ms)
            pred_id = matches[0]["catalog_id"]
            gt_id = ann["catalog_id"]
            if gt_id == "unknown":
                unknown_total += 1
                if pred_id == "unknown":
                    unknown_rejected += 1
            else:
                known_total += 1
                if pred_id == gt_id:
                    known_correct += 1

    known_acc = known_correct / known_total if known_total else 0.0
    unknown_acc = unknown_rejected / unknown_total if unknown_total else 0.0
    passed = known_acc >= 0.97 and unknown_acc >= 0.90
    return {
        "child": 2,
        "known_total": known_total,
        "known_top1_acc": round(known_acc, 4),
        "unknown_total": unknown_total,
        "unknown_reject_acc": round(unknown_acc, 4),
        "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_ms": _p95(latencies),
        "passed": passed,
    }


def eval_child3(test_jsonl: Path) -> dict[str, Any]:
    rules = load_rules()
    db = SwarmDatabase(":memory:")
    reasoner = Child3Reasoner(db, backend="policy")

    rows = [json.loads(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    total = len(rows)
    valid_json = 0
    right_tool_args = 0
    esc_total = 0
    esc_correct = 0
    latencies: list[float] = []

    for idx, row in enumerate(rows):
        user_input = json.loads(row["messages"][1]["content"])
        expected_dec = json.loads(row["messages"][-1]["content"])
        tool_snapshot = json.loads(row["messages"][3]["content"])
        # Replicate DB outage condition from snapshot if catalog lookup had returned null.
        first_cid = user_input["matches"][0]["catalog_id"]
        simulate_outage = (
            first_cid != "unknown"
            and tool_snapshot.get(first_cid, {}).get("item") is None
        )
        db.set_disconnected(simulate_outage)
        dec, ms = reasoner.decide(user_input["matches"], user_input["scene_context"])
        db.set_disconnected(False)
        latencies.append(ms)

        try:
            env = make_envelope(
                trace_id=f"00000000-0000-4000-8000-{idx:012d}",
                producer="child3_action",
                model_version=reasoner.model_version,
                payload={"decision": dec, "latency_ms": ms},
                payload_schema="c3_result",
            )
            validate_topic_message("swarm/c3/result", env)
            for tc in dec["tool_calls"]:
                validate_tool_call(tc, rules)
            valid_json += 1
        except (Exception, RuleViolationError):
            continue

        exp_action = expected_dec["action"]
        exp_tools = [t["tool"] for t in expected_dec["tool_calls"]]
        got_tools = [t["tool"] for t in dec["tool_calls"]]
        if dec["action"] == exp_action and got_tools == exp_tools:
            right_tool_args += 1
        if exp_action == "escalate":
            esc_total += 1
            if dec["action"] == "escalate":
                esc_correct += 1

    valid_rate = valid_json / total if total else 0.0
    tool_acc = right_tool_args / total if total else 0.0
    esc_acc = esc_correct / esc_total if esc_total else 1.0
    passed = valid_rate == 1.0 and tool_acc >= 0.95 and esc_acc >= 0.95
    return {
        "child": 3,
        "examples": total,
        "valid_json_rate": round(valid_rate, 4),
        "tool_and_arg_acc": round(tool_acc, 4),
        "escalate_acc": round(esc_acc, 4),
        "p50_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_ms": _p95(latencies),
        "passed": passed,
    }


def run_eval(child: str, work_dir: Path | None = None) -> list[dict[str, Any]]:
    tmp_dir = work_dir or (REPO_ROOT / "runtime" / "eval_tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    test_split = REPO_ROOT / "data" / "splits" / "test.json"
    if not test_split.exists():
        synthesize_bench_dataset(REPO_ROOT / "data")
    c3_test = REPO_ROOT / "data" / "child3" / "test.jsonl"
    if not c3_test.exists():
        generate_dataset(out_dir=REPO_ROOT / "data" / "child3", total_examples=3200)

    results: list[dict[str, Any]] = []
    if child in ("1", "all"):
        results.append(eval_child1(test_split, tmp_dir))
    if child in ("2", "all"):
        results.append(eval_child2(test_split, tmp_dir))
    if child in ("3", "all"):
        results.append(eval_child3(c3_test))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Child 1, 2, or 3 on frozen test sets")
    parser.add_argument("--child", choices=["1", "2", "3", "all"], default="all")
    args = parser.parse_args()

    results = run_eval(args.child)
    print(json.dumps(results, indent=2))
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
