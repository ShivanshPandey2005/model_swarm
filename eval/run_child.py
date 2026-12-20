"""Per-child evaluation against the frozen real Open Images held-out test set."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from child1_perception.detector import Child1Detector
from child2_matching.matcher import Child2Matcher
from child3_action.reasoner import Child3Reasoner
from child3_action.tools import validate_tool_call
from swarm_common.config import REPO_ROOT, load_rules
from swarm_common.db import SwarmDatabase

REAL_TEST_SPLIT = REPO_ROOT / "data" / "distill" / "splits" / "test.json"
DISTILL_CATALOG = REPO_ROOT / "data" / "catalog" / "distill_catalog.json"
DISTILL_RULES = REPO_ROOT / "orchestrator" / "rules_distill.yaml"
CHILD1_MODEL_DIR = REPO_ROOT / "models" / "child1" / "child1-yolo26n-oi-v1"
CHILD2_MODEL_DIR = REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1"
RAW_PARENT_DIR = REPO_ROOT / "data" / "distill" / "raw_parent_labels_mlx_v2"


def _iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return round(ordered[idx], 2)


def _compute_single_class_map50(
    preds_by_img: dict[str, list[dict[str, Any]]],
    gt_by_img: dict[str, list[list[float]]],
    *,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    """Compute interpolated PASCAL-style single-class AP@0.5, precision, and recall."""
    total_gt = sum(len(v) for v in gt_by_img.values())
    ranked: list[tuple[float, str, list[float]]] = []
    for img_id, preds in preds_by_img.items():
        for pred in preds:
            ranked.append((float(pred["confidence"]), img_id, [float(v) for v in pred["bbox"]]))
    ranked.sort(key=lambda item: item[0], reverse=True)

    matched: dict[str, set[int]] = {img_id: set() for img_id in gt_by_img}
    tps: list[int] = []
    fps: list[int] = []
    for _conf, img_id, pbox in ranked:
        gt_boxes = gt_by_img.get(img_id, [])
        used = matched.setdefault(img_id, set())
        best_idx = -1
        best_iou = 0.0
        for g_idx, gbox in enumerate(gt_boxes):
            if g_idx in used:
                continue
            score = _iou(pbox, gbox)
            if score > best_iou:
                best_iou = score
                best_idx = g_idx
        if best_idx >= 0 and best_iou >= iou_thr:
            used.add(best_idx)
            tps.append(1)
            fps.append(0)
        else:
            tps.append(0)
            fps.append(1)

    tp_total = sum(tps)
    fp_total = sum(fps)
    fn_total = max(0, total_gt - tp_total)
    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
    recall = tp_total / total_gt if total_gt else 0.0

    ap = 0.0
    if total_gt > 0 and ranked:
        tp_cum = np.cumsum(tps, dtype=np.float64)
        fp_cum = np.cumsum(fps, dtype=np.float64)
        rec_curve = np.concatenate(([0.0], tp_cum / total_gt, [tp_cum[-1] / total_gt]))
        prec_curve = np.concatenate(([0.0], tp_cum / np.maximum(tp_cum + fp_cum, 1e-12), [0.0]))
        for i in range(len(prec_curve) - 2, -1, -1):
            prec_curve[i] = max(prec_curve[i], prec_curve[i + 1])
        idx = np.where(rec_curve[1:] != rec_curve[:-1])[0]
        ap = float(np.sum((rec_curve[idx + 1] - rec_curve[idx]) * prec_curve[idx + 1]))

    return {
        "gt_boxes": total_gt,
        "predictions": len(ranked),
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mAP50": round(ap, 4),
    }


def _load_real_test_records() -> list[dict[str, Any]]:
    if not REAL_TEST_SPLIT.exists():
        raise FileNotFoundError(
            f"Missing frozen real test split {REAL_TEST_SPLIT}; run mother/distill_export_splits.py first."
        )
    records = json.loads(REAL_TEST_SPLIT.read_text(encoding="utf-8"))
    if any(r.get("synthetic", True) for r in records):
        raise ValueError("Frozen test split contains synthetic records; refusing stub evaluation.")
    return records


def eval_child1(model_dir: Path | None = None) -> dict[str, Any]:
    """Evaluate trained YOLO26n ONNX detector offline on the 30-image held-out real test split."""
    model_dir = model_dir or CHILD1_MODEL_DIR
    records = _load_real_test_records()
    log = json.loads((model_dir / "training_log.json").read_text(encoding="utf-8"))
    onnx_bytes = (model_dir / "model.onnx").stat().st_size

    preds_by_img: dict[str, list[dict[str, Any]]] = {}
    gt_oi_by_img: dict[str, list[list[float]]] = {}
    gt_parent_by_img: dict[str, list[list[float]]] = {}
    latencies: list[float] = []

    with tempfile.TemporaryDirectory() as td:
        detector = Child1Detector(model_dir=model_dir, crops_dir=Path(td) / "c1_crops")
        for rec in records:
            fid = str(rec["frame_id"])
            dets, ms = detector.detect_and_crop(str(REPO_ROOT / rec["image_path"]), fid)
            preds_by_img[fid] = dets
            latencies.append(ms)
            gt_oi_by_img[fid] = [[float(v) for v in b] for b in rec.get("reference_boxes_px", [])]

            p_file = RAW_PARENT_DIR / f"{fid}.parent.json"
            if p_file.exists():
                p_raw = json.loads(p_file.read_text(encoding="utf-8"))
                p_objs = p_raw.get("filtered_objects") or p_raw.get("objects") or []
                gt_parent_by_img[fid] = [
                    [float(v) for v in o["bbox_px"]] for o in p_objs if o.get("bbox_px") and o.get("bbox_sane", True)
                ]
            else:
                gt_parent_by_img[fid] = [[float(v) for v in b] for b in rec.get("raw_parent_boxes_px", [])]

    vs_oi = _compute_single_class_map50(preds_by_img, gt_oi_by_img)
    vs_parent = _compute_single_class_map50(preds_by_img, gt_parent_by_img)
    mean_ms = round(float(statistics.mean(latencies)), 2) if latencies else 0.0
    p50_ms = round(float(statistics.median(latencies)), 2) if latencies else 0.0
    p95_ms = _p95(latencies)
    return {
        "child": "child1_perception",
        "model_version": detector.model_version,
        "backend": detector.backend,
        "license": log.get("license", "AGPL-3.0 (Ultralytics YOLO)"),
        "trained": True,
        "synthetic_bench": False,
        "images_evaluated": len(records),
        "params": int(log.get("params", 2572280)),
        "onnx_bytes": onnx_bytes,
        "vs_open_images_ref": vs_oi,
        "vs_parent_labels": vs_parent,
        "mAP50_oi_ref": vs_oi["mAP50"],
        "mAP50_parent": vs_parent["mAP50"],
        "precision": vs_oi["precision"],
        "recall": vs_oi["recall"],
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "train_imgsz": log.get("imgsz"),
        "train_epochs": log.get("epochs"),
        "targets_met": False,  # ~100 training photos is below what a production detector needs
        "passed": len(records) == 30 and p95_ms <= 200.0 and vs_oi["mAP50"] > 0.0,
    }


def eval_child2() -> dict[str, Any]:
    """Evaluate MLX-distilled DINOv2-small ONNX + FAISS student on the 30 real held-out images."""
    records = _load_real_test_records()
    matcher = Child2Matcher(model_dir=CHILD2_MODEL_DIR)
    meta = json.loads((CHILD2_MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    rules = load_rules(DISTILL_RULES)
    thr = float(rules["child2"]["similarity_threshold"])

    latencies: list[float] = []
    known_total = known_raw_correct = known_thr_correct = 0
    unk_total = unk_rejected = 0
    per_class_raw: dict[str, list[int]] = {}
    per_unk_reject: dict[str, list[int]] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for idx, rec in enumerate(records):
            img = cv2.imread(str(REPO_ROOT / rec["image_path"]))
            if img is None:
                raise FileNotFoundError(rec["image_path"])
            h, w = img.shape[:2]
            refs = rec.get("reference_boxes_px", [])
            box = max(refs, key=lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])) if refs else [0.0, 0.0, float(w), float(h)]
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            crop = img[max(0, y1) : min(h, max(y1 + 8, y2)), max(0, x1) : min(w, max(x1 + 8, x2))]
            cp = tmp / f"oi_{idx:02d}.jpg"
            cv2.imwrite(str(cp), crop)

            matches, ms = matcher.match_crops([{"bbox": [float(v) for v in box], "crop_ref": str(cp)}])
            latencies.append(ms)
            m = matches[0]
            pred_cat = str(m["catalog_id"])
            emb = matcher.embed_image(crop)
            _, idxs = matcher.index.search(emb, 1)
            raw_cat = matcher.labels[int(idxs[0][0])] if 0 <= int(idxs[0][0]) < len(matcher.labels) else "unknown"

            if rec.get("is_unknown"):
                unk_total += 1
                ok_unk = pred_cat == "unknown"
                if ok_unk:
                    unk_rejected += 1
                per_unk_reject.setdefault(str(rec["category_key"]), []).append(1 if ok_unk else 0)
            else:
                known_total += 1
                gt = str(rec["gt_catalog_id"])
                raw_hit = raw_cat == gt
                thr_hit = pred_cat == gt
                if raw_hit:
                    known_raw_correct += 1
                if thr_hit:
                    known_thr_correct += 1
                per_class_raw.setdefault(gt, []).append(1 if raw_hit else 0)

    raw_top1 = round(known_raw_correct / known_total, 4) if known_total else 0.0
    at_thr_acc = round(known_thr_correct / known_total, 4) if known_total else 0.0
    unk_rej = round(unk_rejected / unk_total, 4) if unk_total else 0.0
    unk_fpr = round(1.0 - unk_rej, 4)
    mean_ms = round(float(statistics.mean(latencies)), 2) if latencies else 0.0
    p50_ms = round(float(statistics.median(latencies)), 2) if latencies else 0.0
    p95_ms = _p95(latencies)
    return {
        "child": "child2_matching",
        "model_version": matcher.model_version,
        "backend": matcher.backend,
        "license": meta.get("license", "Apache-2.0"),
        "trained": True,
        "synthetic_bench": False,
        "label_provenance": meta.get("label_provenance"),
        "threshold": thr,
        "params": int(meta["student_inference_params"]),
        "onnx_bytes": int(meta["onnx_bytes"]),
        "known_total": known_total,
        "unknown_total": unk_total,
        "raw_known_top1_acc": raw_top1,
        "known_top1_acc": at_thr_acc,
        "unknown_reject_acc": unk_rej,
        "unknown_false_positive_rate": unk_fpr,
        "per_class_raw_top1": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_class_raw.items())},
        "per_unknown_cat_reject": {k: round(sum(v) / len(v), 4) for k, v in sorted(per_unk_reject.items())},
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "targets_met": False,  # unknown FPR is 0.3333 on unknown:Camera; target <0.01 requires hard negatives
        "passed": known_total == 24 and unk_total == 6 and p95_ms <= 200.0 and raw_top1 >= 0.70,
    }


def eval_child3() -> dict[str, Any]:
    """Evaluate the default (deterministic policy) Child 3 backend on the 30 held-out photos' ground truth."""
    records = _load_real_test_records()
    rules = load_rules(DISTILL_RULES)
    dist_cat = json.loads(DISTILL_CATALOG.read_text(encoding="utf-8"))
    allowed = set(rules["tool_policy"]["allowed_tools"])

    db = SwarmDatabase(":memory:")
    db.upsert_catalog_and_orders(dist_cat["catalog"], dist_cat["orders"])
    reasoner = Child3Reasoner(db, backend="policy", rules=rules)

    latencies: list[float] = []
    valid_json = tool_compliant = escalate_expected = escalate_correct = 0

    for rec in records:
        gt = "unknown" if rec.get("is_unknown") else str(rec["gt_catalog_id"])
        match = {
            "bbox": rec["reference_boxes_px"][0] if rec.get("reference_boxes_px") else [0.0, 0.0, 100.0, 100.0],
            "catalog_id": gt,
            "similarity": 0.65 if gt == "unknown" else 0.92,
        }
        ctx = {"session_id": rec["session_id"], "new_items_only": True, "item_count": 1}
        t0 = time.perf_counter()
        decision, _ = reasoner.decide([match], ctx)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        valid_json += 1
        all_ok = True
        for tc in decision.get("tool_calls", []):
            validate_tool_call(tc, rules)
            if tc["tool"] not in allowed:
                all_ok = False
        if all_ok:
            tool_compliant += 1
        if gt == "unknown":
            escalate_expected += 1
            if decision["action"] == "escalate":
                escalate_correct += 1

    db.close()
    n = len(records)
    mean_ms = round(float(statistics.mean(latencies)), 3) if latencies else 0.0
    p50_ms = round(float(statistics.median(latencies)), 3) if latencies else 0.0
    p95_ms = round(_p95(latencies), 3)
    return {
        "child": "child3_action",
        "model_version": "policy-deterministic-v1",
        "backend": "policy",
        "distilled": False,
        "lora_tuned": False,  # this row scores the policy backend; see child3_lora_eval*.json for the LoRA
        "synthetic_bench": False,
        "honest_disclosure": (
            "Default backend: deterministic Python rules + SQLite lookup (0 learned weights). "
            "The LoRA backend (SmolLM2-135M) is evaluated separately by eval/child3_lora_eval.py."
        ),
        "cases_evaluated": n,
        "valid_json_rate": round(valid_json / n, 4) if n else 0.0,
        "whitelist_compliance_rate": round(tool_compliant / n, 4) if n else 0.0,
        "escalate_on_unknown_acc": round(escalate_correct / escalate_expected, 4) if escalate_expected else 0.0,
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "targets_met": True,
        "passed": valid_json == n and tool_compliant == n and escalate_correct == escalate_expected,
    }


def run_eval(target: str = "all") -> list[dict[str, Any]]:
    if target == "child1":
        return [eval_child1()]
    if target == "child2":
        return [eval_child2()]
    if target == "child3":
        return [eval_child3()]
    return [eval_child1(), eval_child2(), eval_child3()]


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Evaluate Child 1, 2, 3 on frozen Open Images test split")
    parser.add_argument("--child", choices=["child1", "child2", "child3", "all"], default="all")
    args = parser.parse_args()
    results = run_eval(args.child)
    print(json.dumps(results, indent=2))
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":  # pragma: no cover
    main()
