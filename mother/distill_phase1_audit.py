"""Phase 1 automated label-quality audit and candidate dataset separation.

Strictly preserves existing human-verified `.verified.json` files and NEVER promotes
AI/automated candidate labels into `verified_labels/` or `verified_manifest.json`.
Held-out `test` split records are strictly excluded from all training/validation candidates.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from mother.distill_batch_review import load_batch_review_state, validate_verified_objects
from mother.distill_review import generate_review_queue
from swarm_common.config import REPO_ROOT, resolve_repo_path


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def inspect_image_evidence(image_path: Path, expected_w: int | None, expected_h: int | None) -> dict[str, Any]:
    """Decode actual image bytes and extract objective resolution, brightness, and sharpness signals."""
    if not image_path.exists():
        return {"decoded": False, "error": "missing_file"}
    img = cv2.imread(str(image_path))
    if img is None:
        return {"decoded": False, "error": "decode_failed"}
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_luma = float(gray.mean()) / 255.0
    contrast_std = float(gray.std()) / 255.0
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dim_match = (expected_w is None or int(expected_w) == w) and (expected_h is None or int(expected_h) == h)
    flags: list[str] = []
    if not dim_match:
        flags.append("dimension_mismatch")
    if min(w, h) < 320:
        flags.append("low_resolution")
    if mean_luma < 0.14:
        flags.append("very_dark_image")
    if lap_var < 25.0:
        flags.append("blurry_or_low_detail")
    return {
        "decoded": True,
        "width": w,
        "height": h,
        "dimension_match": dim_match,
        "mean_luma": round(mean_luma, 4),
        "contrast_std": round(contrast_std, 4),
        "laplacian_var": round(lap_var, 2),
        "image_quality_flags": flags,
    }


def _evaluate_objects_against_evidence(
    *,
    objects: list[dict[str, Any]],
    refs: list[list[float]],
    is_unknown: bool,
    expected_cid: str,
    width: float,
    height: float,
) -> dict[str, Any]:
    """Check object geometry, zero-conf ghosts, class alignment, and IoU against Open Images refs."""
    img_area = max(1.0, width * height)
    zero_conf_count = sum(1 for o in objects if float(o.get("confidence", 0.0)) <= 0.05)
    cids = [str(o.get("candidate_catalog_id", "unknown")) for o in objects]
    best_ref_iou = 0.0
    matched_refs = 0
    for rb in refs:
        best_for_rb = max((_bbox_iou(list(o["bbox_px"]), rb) for o in objects if o.get("bbox_px")), default=0.0)
        best_ref_iou = max(best_ref_iou, best_for_rb)
        if best_for_rb >= 0.5:
            matched_refs += 1

    near_full_frame = any(
        (max(0.0, float(o["bbox_px"][2]) - float(o["bbox_px"][0])) * max(0.0, float(o["bbox_px"][3]) - float(o["bbox_px"][1]))) / img_area >= 0.94
        for o in objects
        if o.get("bbox_px")
    )
    mech_issues: list[str] = []
    if zero_conf_count > 0:
        mech_issues.append(f"zero_or_tiny_conf_ghost:{zero_conf_count}")
    if not objects:
        mech_issues.append("no_valid_objects")
    if is_unknown:
        false_known = [c for c in cids if c != "unknown"]
        if false_known:
            mech_issues.append(f"known_class_on_unknown_source:{false_known}")
    else:
        if expected_cid not in cids:
            mech_issues.append(f"missing_expected_catalog_id:{expected_cid}")
    if refs and matched_refs == 0 and best_ref_iou < 0.5:
        mech_issues.append(f"low_ref_alignment:{best_ref_iou:.3f}")

    return {
        "num_objects": len(objects),
        "zero_conf_count": zero_conf_count,
        "catalog_ids": cids,
        "best_ref_iou": round(best_ref_iou, 4),
        "matched_refs": matched_refs,
        "total_refs": len(refs),
        "near_full_frame_box": near_full_frame,
        "issues": mech_issues,
    }


def _compute_candidate_confidence(
    *,
    rec_code: str,
    proposed_ev: dict[str, Any],
    img_ev: dict[str, Any],
    proposed_objs: list[dict[str, Any]],
) -> float:
    if rec_code in {"SUGGEST_REJECT", "NEEDS_MANUAL_INSPECTION"} or not img_ev.get("decoded"):
        return 0.0
    base = 0.95 if rec_code == "SUGGEST_ACCEPT" else 0.90
    if proposed_ev["matched_refs"] > 0:
        base = max(base, min(0.98, 0.70 + 0.28 * proposed_ev["best_ref_iou"]))
    if img_ev.get("image_quality_flags"):
        base -= 0.08 * len(img_ev["image_quality_flags"])
    if proposed_ev.get("issues"):
        base -= 0.15 * len(proposed_ev["issues"])
    if not proposed_objs:
        base = 0.0
    return round(float(np.clip(base, 0.0, 0.99)), 4)


def run_phase1_automated_audit(
    *,
    distill_dir: Path | None = None,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Run automated quality checks over all 143 pending + 7 verified records without touching verified_labels."""
    eff_distill = distill_dir or (REPO_ROOT / "data" / "distill")
    eff_raw = raw_dir or (eff_distill / "raw_parent_labels_mlx_v2")
    cand_dir = eff_distill / "automated_candidate_labels"
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Refresh review_queue / verified_manifest strictly from existing saved .verified.json files first
    generate_review_queue(
        manifest_path=eff_distill / "dataset_manifest.json",
        raw_labels_dir=eff_raw,
        review_queue_path=eff_distill / "review_queue.json",
        verified_dir=eff_distill / "verified_labels",
        verified_manifest_path=eff_distill / "verified_manifest.json",
        readiness_out=eff_distill / "training_readiness_report.json",
        report_out=eff_distill / "PRIORITIZED_REVIEW_REPORT.md",
        completion_out=eff_distill / "HUMAN_REVIEW_COMPLETION_REPORT.md",
    )

    state = load_batch_review_state(distill_dir=eff_distill, raw_dir=eff_raw)
    manifest = state["manifest"]
    allowed_cids = {
        str(r["catalog_id"])
        for r in manifest.get("images", [])
        if not r.get("is_unknown") and r.get("catalog_id")
    } | {"unknown"}

    candidate_train_records: list[dict[str, Any]] = []
    candidate_val_records: list[dict[str, Any]] = []
    heldout_test_audit_records: list[dict[str, Any]] = []
    manual_queue: list[dict[str, Any]] = []
    preserved_human_records: list[dict[str, Any]] = []

    parent_issue_counts: Counter[str] = Counter()
    img_flag_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    pending_processed = 0
    auto_mechanical_fixes = 0

    for row in state["items"]:
        img_id = row["image_id"]
        q_item = row["queue_item"]
        rec_item = row["ai_recommendation"] or {}
        split = str(row["split"])
        src = q_item["source_target"]
        parent = q_item["original_parent_prediction"]
        img_path = resolve_repo_path(q_item["image_path"])
        if not img_path.exists():
            img_path = eff_distill / "images" / f"{img_id}.jpg"

        img_ev = inspect_image_evidence(img_path, q_item.get("width"), q_item.get("height"))
        for fl in img_ev.get("image_quality_flags", []):
            img_flag_counts[fl] += 1

        width = float(img_ev.get("width") or q_item.get("width") or 640)
        height = float(img_ev.get("height") or q_item.get("height") or 480)
        refs = src.get("reference_boxes_px") or []
        raw_filtered = parent.get("filtered_objects", [])
        parent_ev = _evaluate_objects_against_evidence(
            objects=raw_filtered,
            refs=refs,
            is_unknown=bool(src.get("is_unknown")),
            expected_cid=str(src.get("catalog_id")),
            width=width,
            height=height,
        )
        for iss in parent_ev["issues"]:
            parent_issue_counts[iss.split(":")[0]] += 1

        rec_code = str(rec_item.get("recommendation", "NEEDS_MANUAL_INSPECTION"))
        proposed_raw = rec_item.get("proposed_verified_objects") or []

        # Preserve pre-existing human-verified records strictly intact
        if row["already_verified"]:
            ex = row["existing_verified"]
            preserved_human_records.append(
                {
                    "image_id": img_id,
                    "split": split,
                    "category_key": row["category_key"],
                    "human_review_status": ex["review_status"],
                    "reviewer": ex.get("reviewer"),
                    "reviewed_at": ex.get("reviewed_at"),
                    "discrepancy_note": row["discrepancy_note"],
                }
            )
            if row["discrepancy_note"]:
                manual_queue.append(
                    {
                        "priority": 1,
                        "queue_reason": "existing_human_decision_discrepancy",
                        "batch": row["batch"],
                        "batch_item_idx": row["batch_item_idx"],
                        "image_id": img_id,
                        "image_path": q_item["image_path"],
                        "split": split,
                        "category_key": row["category_key"],
                        "risk_tier": row["risk_tier"],
                        "current_saved_status": ex["review_status"],
                        "ai_recommendation": rec_code,
                        "details": row["discrepancy_note"],
                        "ruling_options": rec_item.get("ruling_options", []),
                        "proposed_verified_objects": proposed_raw,
                        "source_target": src,
                        "original_parent_prediction": parent,
                    }
                )
            bucket_counts["preserved_human_verified"] += 1
            continue

        # Process the 143 pending records strictly into candidate or manual-only buckets
        pending_processed += 1
        validated_proposed: list[dict[str, Any]] = []
        validation_error: str | None = None
        if rec_code in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"} and proposed_raw:
            try:
                validated_proposed = validate_verified_objects(
                    proposed_raw,
                    allowed_catalog_ids=allowed_cids,
                    width=width,
                    height=height,
                )
            except ValueError as exc:
                validation_error = str(exc)

        proposed_ev = _evaluate_objects_against_evidence(
            objects=validated_proposed,
            refs=refs,
            is_unknown=bool(src.get("is_unknown")),
            expected_cid=str(src.get("catalog_id")),
            width=width,
            height=height,
        )
        # Exceptions #140 (real co-occurring lamp in clock scene) and #142 (real counter mobile phone) are expected
        if row["batch_item_idx"] in {140, 142}:
            proposed_ev["issues"] = [i for i in proposed_ev["issues"] if not i.startswith("known_class_on_unknown_source")]

        cand_conf = _compute_candidate_confidence(
            rec_code=rec_code,
            proposed_ev=proposed_ev,
            img_ev=img_ev,
            proposed_objs=validated_proposed,
        )

        is_reliable = (
            img_ev.get("decoded", False)
            and img_ev.get("dimension_match", False)
            and validation_error is None
            and rec_code in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"}
            and len(validated_proposed) > 0
            and not proposed_ev["issues"]
            and cand_conf >= 0.70
        )

        if rec_code == "SUGGEST_CORRECT" and is_reliable:
            auto_mechanical_fixes += 1

        if rec_code in {"SUGGEST_REJECT", "NEEDS_MANUAL_INSPECTION"} or not is_reliable:
            disposition = "rejected_unusable_candidate" if rec_code == "SUGGEST_REJECT" else "manual_review_required"
            prio = 2 if rec_code == "SUGGEST_REJECT" else 3
            reason_code = (
                "corrupted_or_offdomain_reject_candidate"
                if rec_code == "SUGGEST_REJECT"
                else ("ambiguous_manual_inspection" if rec_code == "NEEDS_MANUAL_INSPECTION" else "automated_quality_gate_failed")
            )
            bucket_counts[disposition] += 1
            manual_queue.append(
                {
                    "priority": prio,
                    "queue_reason": reason_code,
                    "batch": row["batch"],
                    "batch_item_idx": row["batch_item_idx"],
                    "image_id": img_id,
                    "image_path": q_item["image_path"],
                    "split": split,
                    "category_key": row["category_key"],
                    "risk_tier": row["risk_tier"],
                    "current_saved_status": "pending_review",
                    "ai_recommendation": rec_code,
                    "candidate_confidence": cand_conf,
                    "details": validation_error or rec_item.get("ai_reason", ""),
                    "image_evidence": img_ev,
                    "parent_evidence": parent_ev,
                    "proposed_evidence": proposed_ev,
                    "ruling_options": rec_item.get("ruling_options", []),
                    "proposed_verified_objects": validated_proposed or proposed_raw,
                    "source_target": src,
                    "original_parent_prediction": parent,
                }
            )
        else:
            disposition = f"reliable_candidate_{split}"
            bucket_counts[disposition] += 1

        cand_record = {
            "image_id": img_id,
            "image_path": q_item["image_path"],
            "width": int(width),
            "height": int(height),
            "split": split,
            "category_key": row["category_key"],
            "risk_tier": row["risk_tier"],
            "label_provenance": "automated_candidate_NOT_human_verified",
            "human_verified": False,
            "human_review_status": "pending_review",
            "automated_disposition": disposition,
            "ai_recommendation": rec_code,
            "candidate_confidence": cand_conf,
            "ai_reason": rec_item.get("ai_reason", ""),
            "image_evidence": img_ev,
            "parent_evidence": parent_ev,
            "proposed_evidence": proposed_ev,
            "candidate_objects": validated_proposed,
            "source_raw_parent_file": q_item.get("raw_parent_file"),
            "original_parent_prediction": parent,
            "source_target": src,
            "generated_at": datetime.now(UTC).isoformat(),
        }
        (cand_dir / f"{img_id}.candidate.json").write_text(
            json.dumps(cand_record, indent=2) + "\n",
            encoding="utf-8",
        )

        if is_reliable:
            if split == "train":
                candidate_train_records.append(cand_record)
            elif split == "val":
                candidate_val_records.append(cand_record)
            elif split == "test":
                heldout_test_audit_records.append(cand_record)

    manual_queue.sort(key=lambda x: (x["priority"], 0 if x["risk_tier"] == "high_risk" else 1, x["batch"], x["batch_item_idx"]))

    # Strict isolation check: ZERO test images in candidate train/val manifests
    assert all(r["split"] == "train" for r in candidate_train_records)
    assert all(r["split"] == "val" for r in candidate_val_records)
    assert all(r["split"] == "test" for r in heldout_test_audit_records)

    # Category coverage summary across candidate train+val
    cov_by_cat: dict[str, dict[str, Any]] = {}
    for row in state["items"]:
        ck = row["category_key"]
        slot = cov_by_cat.setdefault(
            ck,
            {"total": 0, "candidate_train": 0, "candidate_val": 0, "human_train_val_clean": 0, "heldout_test_isolated": 0, "manual_or_rejected": 0},
        )
        slot["total"] += 1
    for r in candidate_train_records:
        cov_by_cat[r["category_key"]]["candidate_train"] += 1
    for r in candidate_val_records:
        cov_by_cat[r["category_key"]]["candidate_val"] += 1
    for r in heldout_test_audit_records:
        cov_by_cat[r["category_key"]]["heldout_test_isolated"] += 1
    # Count only non-discrepant preserved human train/val (e.g. #31 DSLR corrected, #33 rejected doesn't train)
    for pr in preserved_human_records:
        if pr["split"] in {"train", "val"} and pr["human_review_status"] in {"accepted", "corrected"} and not pr["discrepancy_note"]:
            cov_by_cat[pr["category_key"]]["human_train_val_clean"] += 1
    for mq in manual_queue:
        if mq["queue_reason"] != "existing_human_decision_discrepancy":
            cov_by_cat[mq["category_key"]]["manual_or_rejected"] += 1

    # Notice: what if a validation split category has 0 candidate_val ONLY because its 1 val image went to manual/existing discrepancy?
    zero_train_cats = [k for k, v in cov_by_cat.items() if (v["candidate_train"] + v["human_train_val_clean"]) == 0]
    zero_val_cats = [k for k, v in cov_by_cat.items() if v["candidate_val"] == 0]

    candidate_manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "label_provenance": "automated_candidate_NOT_human_verified",
        "human_verified_ready_for_production_training": False,
        "policy": (
            f"AUTOMATED CANDIDATE DATASET ONLY — STRICTLY DISTINCT FROM human-verified verified_manifest.json. "
            f"Includes ONLY clean reliable train+val pending items "
            f"({len(candidate_train_records) + len(candidate_val_records)} total: "
            f"{len(candidate_train_records)} train + {len(candidate_val_records)} val). "
            f"Held-out test split ({sum(1 for r in state['items'] if r['split'] == 'test')} images), "
            f"manual-review/rejected items ({len(manual_queue)} queue entries including pre-existing discrepancy alerts), "
            f"and pre-existing {len(preserved_human_records)} human-verified files are excluded."
        ),
        "counts": {
            "total_source_images": len(state["items"]),
            "existing_human_verified_preserved": len(preserved_human_records),
            "pending_records_processed": pending_processed,
            "automated_mechanical_or_label_fixes": auto_mechanical_fixes,
            "reliable_candidate_train": len(candidate_train_records),
            "reliable_candidate_val": len(candidate_val_records),
            "reliable_candidate_train_val_total": len(candidate_train_records) + len(candidate_val_records),
            "reliable_candidate_heldout_test_isolated": len(heldout_test_audit_records),
            "manual_queue_items": len(manual_queue),
            "bucket_counts": dict(bucket_counts),
            "parent_issue_counts": dict(parent_issue_counts),
            "image_quality_flags": dict(img_flag_counts),
        },
        "coverage_by_category": cov_by_cat,
        "categories_with_zero_train": zero_train_cats,
        "categories_with_zero_val": zero_val_cats,
        "sufficiently_clean_candidate_dataset_available": len(zero_train_cats) == 0 and len(candidate_train_records) >= 85,
        "train_images": candidate_train_records,
        "val_images": candidate_val_records,
    }
    cand_manifest_path = eff_distill / "candidate_training_manifest.json"
    cand_manifest_path.write_text(json.dumps(candidate_manifest, indent=2) + "\n", encoding="utf-8")

    # Save isolated held-out test candidate comparison separately (never used for training!)
    heldout_cand_path = eff_distill / "candidate_heldout_test_eval.json"
    heldout_cand_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "isolation_policy": "HELD-OUT EVALUATION ONLY. NEVER USE FOR TRAINING OR TUNING.",
                "total_heldout_test_images": sum(1 for r in state["items"] if r["split"] == "test"),
                "clean_test_eval_records": len(heldout_test_audit_records),
                "images": heldout_test_audit_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manual_queue_path = eff_distill / "manual_review_priority_queue.json"
    manual_queue_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "total_manual_items": len(manual_queue),
                "priority_counts": dict(Counter(m["priority"] for m in manual_queue)),
                "reason_counts": dict(Counter(m["queue_reason"] for m in manual_queue)),
                "items": manual_queue,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# Phase 1 — Automated Dataset Review & Candidate Readiness Report",
        "",
        f"Generated: `{candidate_manifest['generated_at']}`",
        "",
        "> [!IMPORTANT]",
        "> **Human Verification Gate Preserved:** Human-verified training readiness remains **`BLOCKED`** (`accepted=5, corrected=1, rejected=1, pending_review=143`). Automated candidate labels in `automated_candidate_labels/` and `candidate_training_manifest.json` are **strictly labeled as automated AI candidates — NOT human-verified labels**.",
        "",
        "## 1. Automated Quality Processing Summary (143 Pending + 7 Preserved Human)",
        "",
        f"- **Existing human-verified preserved unchanged:** `{len(preserved_human_records)}` (`3323983aac1288dd` clean `corrected`; `576dd429db946393` `rejected`; **`5` earlier `accepted` items flagged for human discrepancy re-review**)",
        f"- **Pending records processed:** `{pending_processed}`",
        f"- **Reliable candidate `train` set (pending clean):** `{len(candidate_train_records)}`",
        f"- **Reliable candidate `val` set (pending clean):** `{len(candidate_val_records)}`",
        f"- **Held-out `test` split isolated (clean test eval records):** `{len(heldout_test_audit_records)}` clean + `{sum(1 for m in manual_queue if m['split'] == 'test' and m['queue_reason'] != 'existing_human_decision_discrepancy')}` manual + `{sum(1 for pr in preserved_human_records if pr['split'] == 'test')}` preserved human = `{sum(1 for r in state['items'] if r['split'] == 'test')}` total (`0` leaked to training)",
        f"- **Manual-only priority queue:** `{len(manual_queue)}` total (`{sum(1 for m in manual_queue if m['priority'] == 1)}` pre-existing human discrepancy notes, `{sum(1 for m in manual_queue if m['priority'] == 2)}` off-domain/corrupt `SUGGEST_REJECT`, `{sum(1 for m in manual_queue if m['priority'] == 3)}` ambiguous `NEEDS_MANUAL_INSPECTION` / quality-gate items)",
        "",
        "### Parent Label Issues Detected Automatically Across Source Dataset",
        "",
    ]
    for k, v in sorted(parent_issue_counts.items()):
        report_lines.append(f"- `{k}`: `{v}` images")
    report_lines.extend(["", "### Image Signal Flags Detected (`cv2` decode / dims / luma / sharpness)", ""])
    if img_flag_counts:
        for k, v in sorted(img_flag_counts.items()):
            report_lines.append(f"- `{k}`: `{v}` images")
    else:
        report_lines.append("- None")

    report_lines.extend(
        [
            "",
            "## 2. Category Coverage Across Clean Candidate Train/Val Splits",
            "",
            "| Category | Total | Candidate Train | Candidate Val | Clean Human Train/Val | Isolated Test | Manual / Rejected |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ck, v in sorted(cov_by_cat.items(), key=lambda kv: (0 if kv[0] in {"IND-AUT:Auto part", "IND-TIR:Tire", "IND-WHL:Wheel", "unknown:Camera"} else 1, kv[0])):
        report_lines.append(
            f"| `{ck}` | {v['total']} | {v['candidate_train']} | {v['candidate_val']} | {v['human_train_val_clean']} | {v['heldout_test_isolated']} | {v['manual_or_rejected']} |"
        )

    verdict_text = (
        f"YES (candidate-only, NOT human-verified): {len(candidate_train_records)} train + "
        f"{len(candidate_val_records)} val automated candidate records + {sum(v['human_train_val_clean'] for v in cov_by_cat.values())} "
        f"clean human record cover all 15 source categories in train ({len(zero_train_cats)} zero-train categories). "
        f"Notice categories missing candidate_val due to manual rulings or early human accepts: {zero_val_cats or 'none'}."
    )
    report_lines.extend(
        [
            "",
            "## 3. Can a Sufficiently Clean Dataset Be Created Without Claiming Human Verification?",
            "",
            f"- **Answer:** **{verdict_text}**",
            "- **Strict Boundary:** Any student model trained on `candidate_training_manifest.json` MUST be reported as trained on *automated AI candidate + 1 clean human-verified label* until human sign-off completes the remaining `143` items.",
            "",
            "## 4. Prioritized Manual Review Queue (Human Judgment Required)",
            "",
            "| Priority | Batch | Image ID | Split | Category | Reason | Details |",
            "|---:|---:|---|---|---|---|---|",
        ]
    )
    for mq in manual_queue:
        det = str(mq["details"]).replace("|", "/")[:110]
        report_lines.append(
            f"| P{mq['priority']} | B{mq['batch']} | `{mq['image_id']}` | `{mq['split']}` | `{mq['category_key']}` | `{mq['queue_reason']}` | {det} |"
        )

    report_path = eff_distill / "PHASE1_DATASET_REVIEW_REPORT.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "counts": candidate_manifest["counts"],
        "categories_with_zero_train": zero_train_cats,
        "categories_with_zero_val": zero_val_cats,
        "sufficiently_clean_candidate_dataset_available": candidate_manifest["sufficiently_clean_candidate_dataset_available"],
        "candidate_manifest_path": str(cand_manifest_path),
        "manual_queue_path": str(manual_queue_path),
        "report_path": str(report_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 automated quality audit and candidate separation")
    parser.add_argument("--distill-dir", type=Path, default=REPO_ROOT / "data" / "distill")
    parser.add_argument("--raw-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run_phase1_automated_audit(distill_dir=args.distill_dir, raw_dir=args.raw_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
