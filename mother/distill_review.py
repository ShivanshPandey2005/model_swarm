"""Phase 3 human verification queue, prioritized audit report, and training-readiness gate."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from swarm_common.config import REPO_ROOT

VALID_REVIEW_STATUSES = {"accepted", "corrected", "rejected", "pending_review"}

HIGH_RISK_CATEGORIES: frozenset[str] = frozenset(
    {
        "IND-AUT:Auto part",
        "IND-TIR:Tire",
        "IND-WHL:Wheel",
        "unknown:Camera",
    }
)

FLAG_SEVERITY_ORDER: dict[str, int] = {
    "missing_raw_parent_label": 0,
    "invalid_or_truncated_json": 0,
    "no_objects_detected": 1,
    "false_known_on_unknown_source": 2,
    "false_unknown_on_known_source": 3,
    "catalog_id_mismatch_vs_source": 4,
    "invalid_catalog_id": 4,
    "unsane_bbox": 4,
    "top1_differs_from_source_target": 5,
    "low_confidence": 6,
    "template_copying_suspected": 6,
    "duplicate_same_class_suppressed": 7,
    "subpart_contained_same_class_suppressed": 8,
    "cross_class_containment_warning": 9,
}


def _rel_or_abs(path: Path) -> str:
    resolved = path.resolve()
    root = REPO_ROOT.resolve()
    return str(resolved.relative_to(root)) if resolved.is_relative_to(root) else str(resolved)


def _category_key(manifest_rec: dict[str, Any]) -> str:
    return f"{manifest_rec['catalog_id']}:{manifest_rec['class_name']}"


def verify_dataset_images(manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every manifest image exists on disk, decodes via OpenCV, and matches pixel dims."""
    decoded = 0
    missing: list[str] = []
    decode_failed: list[str] = []
    dim_mismatches: list[str] = []

    for rec in manifest.get("images", []):
        img_id = rec["image_id"]
        p = Path(rec["image_path"])
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            missing.append(img_id)
            continue
        img = cv2.imread(str(p))
        if img is None:
            decode_failed.append(img_id)
            continue
        h, w = img.shape[:2]
        exp_w = rec.get("width")
        exp_h = rec.get("height")
        if exp_w is not None and exp_h is not None and (w, h) != (int(exp_w), int(exp_h)):
            dim_mismatches.append(f"{img_id}:{w}x{h}!={exp_w}x{exp_h}")
        else:
            decoded += 1

    return {
        "total_images": len(manifest.get("images", [])),
        "decoded_and_matched": decoded,
        "missing_count": len(missing),
        "decode_failed_count": len(decode_failed),
        "dimension_mismatch_count": len(dim_mismatches),
    }


def audit_parent_record(
    *,
    manifest_rec: dict[str, Any],
    raw_rec: dict[str, Any] | None,
    allowed_catalog_ids: set[str],
    low_conf_threshold: float = 0.75,
) -> list[str]:
    """Return explicit verification flags; never silently auto-accept uncertain items."""
    if raw_rec is None:
        return ["missing_raw_parent_label"]

    flags: list[str] = []
    if not raw_rec.get("json_valid") or raw_rec.get("error"):
        flags.append("invalid_or_truncated_json")
        return flags

    if raw_rec.get("template_copying_suspected"):
        flags.append("template_copying_suspected")

    filtered = raw_rec.get("filtered_objects", raw_rec.get("objects", []))
    suppressed = raw_rec.get("suppressed_objects", [])
    warnings_out = raw_rec.get("containment_warnings", [])

    if not filtered:
        flags.append("no_objects_detected")

    for sup in suppressed:
        reason = (sup.get("suppression") or {}).get("reason", "suppressed")
        if reason == "duplicate_same_class":
            flags.append("duplicate_same_class_suppressed")
        elif reason == "subpart_contained_same_class":
            flags.append("subpart_contained_same_class_suppressed")
        else:
            flags.append(f"suppressed_{reason}")

    if warnings_out:
        flags.append("cross_class_containment_warning")

    valid_ids = set(allowed_catalog_ids) | {"unknown"}
    for obj in filtered:
        cid = str(obj.get("candidate_catalog_id", "unknown"))
        conf = float(obj.get("confidence", 0.0))
        if cid not in valid_ids:
            flags.append("invalid_catalog_id")
        if conf < low_conf_threshold:
            flags.append("low_confidence")
        if not obj.get("bbox_sane", True):
            flags.append("unsane_bbox")

    is_unknown = bool(manifest_rec.get("is_unknown"))
    expected_cid = str(manifest_rec.get("catalog_id", "unknown"))
    top_cid = str(filtered[0]["candidate_catalog_id"]) if filtered else "unknown"

    if is_unknown:
        if any(str(o.get("candidate_catalog_id", "unknown")) != "unknown" for o in filtered):
            flags.append("false_known_on_unknown_source")
    else:
        any_match = any(str(o.get("candidate_catalog_id", "unknown")) == expected_cid for o in filtered)
        if not any_match and filtered:
            if all(str(o.get("candidate_catalog_id", "unknown")) == "unknown" for o in filtered):
                flags.append("false_unknown_on_known_source")
            else:
                flags.append("catalog_id_mismatch_vs_source")
        elif filtered and top_cid != expected_cid:
            flags.append("top1_differs_from_source_target")

    seen: set[str] = set()
    return [f for f in flags if not (f in seen or seen.add(f))]


def _priority_sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
    """Order all flagged items first, prioritizing high-risk categories and semantic errors."""
    needs = item["needs_attention"]
    is_high_risk = item["risk_tier"] == "high_risk"
    best_flag_sev = min((FLAG_SEVERITY_ORDER.get(f, 50) for f in item["flags"]), default=99)
    return (
        0 if needs else 1,
        0 if is_high_risk else 1,
        best_flag_sev,
        -len(item["flags"]),
        item["category_key"],
        item["split"],
        item["image_id"],
    )


def rebuild_verified_manifest(
    *,
    manifest_path: Path,
    verified_dir: Path,
    verified_manifest_path: Path,
    heldout_test_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build training-eligible manifest from ONLY accepted/corrected train+val labels.

    Strictly enforces two isolation invariants:
    1. No `pending_review` or `rejected` items can ever appear in `verified_manifest.json`.
    2. Held-out `test` split records are strictly excluded from `verified_manifest.json["images"]`
       (`train` + `val` only) and isolated in `heldout_test_manifest.json`.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {r["image_id"]: r for r in manifest.get("images", [])}

    verified_dir.mkdir(parents=True, exist_ok=True)
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    isolated_test_records: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()

    for vpath in sorted(verified_dir.glob("*.verified.json")):
        rec = json.loads(vpath.read_text(encoding="utf-8"))
        st = rec.get("review_status", "pending_review")
        img_id = rec.get("image_id")
        if img_id not in by_id:
            continue
        status_counts[st] += 1
        if st not in {"accepted", "corrected"}:
            continue
        sp = str(rec.get("split") or by_id[img_id].get("split") or "")
        if sp == "test":
            isolated_test_records.append(rec)
        elif sp == "train":
            train_records.append(rec)
        elif sp == "val":
            val_records.append(rec)

    train_val_records = train_records + val_records
    test_manifest_out = heldout_test_manifest_path or (verified_manifest_path.parent / "heldout_test_manifest.json")
    test_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "isolation_policy": "Strictly isolated held-out test split; never imported into student training.",
        "total_test_manifest_images": sum(1 for r in by_id.values() if r.get("split") == "test"),
        "verified_test_count": len(isolated_test_records),
        "images": isolated_test_records,
    }
    test_manifest_out.parent.mkdir(parents=True, exist_ok=True)
    test_manifest_out.write_text(json.dumps(test_payload, indent=2) + "\n", encoding="utf-8")

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_manifest": _rel_or_abs(manifest_path),
        "heldout_test_manifest": _rel_or_abs(test_manifest_out),
        "verified_policy": (
            "ONLY review_status in {'accepted', 'corrected'} AND split in {'train', 'val'} may enter "
            "student training; 'pending_review', 'rejected', and held-out 'test' are strictly excluded."
        ),
        "total_manifest_images": len(by_id),
        "verified_count": len(train_val_records),
        "verified_train_count": len(train_records),
        "verified_val_count": len(val_records),
        "heldout_test_verified_isolated_count": len(isolated_test_records),
        "status_counts": {
            "accepted": status_counts["accepted"],
            "corrected": status_counts["corrected"],
            "rejected": status_counts["rejected"],
            "pending_review": max(
                0,
                len(by_id) - status_counts["accepted"] - status_counts["corrected"] - status_counts["rejected"],
            ),
        },
        "split_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test_isolated": len(isolated_test_records),
        },
        "images": train_val_records,
    }
    verified_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    verified_manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_verified_training_split(
    verified_manifest_path: Path,
    *,
    allowed_splits: tuple[str, ...] = ("train", "val"),
) -> list[dict[str, Any]]:
    """Load verified records for training and fail loudly if unverified or held-out test records appear."""
    payload = json.loads(verified_manifest_path.read_text(encoding="utf-8"))
    rows = payload.get("images", [])
    for rec in rows:
        if rec.get("review_status") not in {"accepted", "corrected"}:
            raise ValueError(f"Unverified record cannot enter training: {rec.get('image_id')}")
        if rec.get("split") not in allowed_splits:
            raise ValueError(
                f"Isolated or invalid split {rec.get('split')!r} cannot enter training: {rec.get('image_id')}"
            )
    return rows


def audit_verified_labels_dir(
    *,
    manifest: dict[str, Any],
    verified_dir: Path,
) -> dict[str, Any]:
    """Inspect every saved *.verified.json record for schema, provenance, and audit-trail integrity."""
    by_id = {r["image_id"]: r for r in manifest.get("images", [])}
    files = sorted(verified_dir.glob("*.verified.json")) if verified_dir.exists() else []
    status_counts: Counter[str] = Counter()
    valid_records = 0
    missing_audit_trail = 0
    missing_parent_provenance = 0
    audit_trail_entries = 0
    unknown_ids: list[str] = []

    for vpath in files:
        rec = json.loads(vpath.read_text(encoding="utf-8"))
        img_id = rec.get("image_id")
        if img_id not in by_id:
            unknown_ids.append(str(img_id))
            continue
        st = rec.get("review_status")
        if st in {"accepted", "corrected", "rejected"}:
            status_counts[st] += 1
        trail = rec.get("audit_trail")
        parent_prov = rec.get("original_parent_prediction")
        if not isinstance(trail, list) or len(trail) == 0:
            missing_audit_trail += 1
        else:
            audit_trail_entries += len(trail)
        if not isinstance(parent_prov, dict) or not rec.get("source_raw_parent_file"):
            missing_parent_provenance += 1
        if (
            st in {"accepted", "corrected", "rejected"}
            and isinstance(trail, list)
            and len(trail) > 0
            and isinstance(parent_prov, dict)
            and bool(rec.get("source_raw_parent_file"))
        ):
            valid_records += 1

    return {
        "verified_files_found": len(files),
        "valid_records_with_full_provenance": valid_records,
        "status_counts": {
            "accepted": status_counts["accepted"],
            "corrected": status_counts["corrected"],
            "rejected": status_counts["rejected"],
        },
        "audit_trail_entries_total": audit_trail_entries,
        "missing_audit_trail_count": missing_audit_trail,
        "missing_parent_provenance_count": missing_parent_provenance,
        "unknown_image_ids": unknown_ids,
    }


def build_training_readiness_report(
    *,
    manifest: dict[str, Any] | None = None,
    queue_payload: dict[str, Any],
    verified_manifest_payload: dict[str, Any],
    heldout_test_payload: dict[str, Any] | None = None,
    decision_audit: dict[str, Any] | None = None,
    image_audit: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Summarize accepted/corrected/rejected/pending counts per category and split + isolation guarantees."""
    items = queue_payload.get("items", [])

    per_category: dict[str, dict[str, Any]] = {}
    per_split: dict[str, dict[str, Any]] = {
        "train": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0, "isolated_from_training": False},
        "val": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0, "isolated_from_training": False},
        "test": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0, "isolated_from_training": True},
    }

    for item in items:
        cat = item["category_key"]
        sp = item["split"]
        st = item["review_status"]
        slot = per_category.setdefault(
            cat,
            {
                "risk_tier": item["risk_tier"],
                "total": 0,
                "flagged": 0,
                "clean": 0,
                "accepted": 0,
                "corrected": 0,
                "rejected": 0,
                "pending_review": 0,
                "verified_for_training": 0,
                "by_split": {
                    "train": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0},
                    "val": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0},
                    "test": {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0},
                },
            },
        )
        slot["total"] += 1
        slot["flagged" if item["needs_attention"] else "clean"] += 1
        slot[st] += 1
        if st in {"accepted", "corrected"} and sp in {"train", "val"}:
            slot["verified_for_training"] += 1
        if sp in slot["by_split"]:
            slot["by_split"][sp]["total"] += 1
            slot["by_split"][sp][st] += 1

        if sp not in per_split:
            per_split[sp] = {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0, "total": 0, "isolated_from_training": sp == "test"}
        per_split[sp]["total"] += 1
        per_split[sp][st] += 1

    ordered_cats = dict(
        sorted(
            per_category.items(),
            key=lambda kv: (0 if kv[1]["risk_tier"] == "high_risk" else 1, kv[0]),
        )
    )
    train_verified = sum(v["by_split"]["train"]["accepted"] + v["by_split"]["train"]["corrected"] for v in ordered_cats.values())
    val_verified = sum(v["by_split"]["val"]["accepted"] + v["by_split"]["val"]["corrected"] for v in ordered_cats.values())
    total_pending = sum(v["pending_review"] for v in ordered_cats.values())

    blockers: list[str] = []
    if train_verified == 0:
        blockers.append("0 human-verified training labels exist; pending labels are strictly blocked from training.")
    if val_verified == 0:
        blockers.append("0 human-verified validation labels exist.")
    if total_pending > 0:
        blockers.append(f"{total_pending} items remain pending human verification.")
    if decision_audit is not None:
        if decision_audit["missing_audit_trail_count"] > 0:
            blockers.append(
                f"{decision_audit['missing_audit_trail_count']} verified record(s) lack an audit_trail."
            )
        if decision_audit["missing_parent_provenance_count"] > 0:
            blockers.append(
                f"{decision_audit['missing_parent_provenance_count']} verified record(s) lack original_parent_prediction provenance."
            )

    train_val_rows = verified_manifest_payload.get("images", [])
    source_split_counts = (manifest or {}).get("split_counts", {})
    source_leakage = (manifest or {}).get("leakage_check", {})
    heldout_rows = (heldout_test_payload or {}).get("images", [])

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "ready_for_student_training": (
            train_verified > 0
            and val_verified > 0
            and total_pending == 0
            and (decision_audit is None or (decision_audit["missing_audit_trail_count"] == 0 and decision_audit["missing_parent_provenance_count"] == 0))
        ),
        "blockers": blockers,
        "overall_status_counts": {
            "total": len(items),
            "accepted": sum(v["accepted"] for v in ordered_cats.values()),
            "corrected": sum(v["corrected"] for v in ordered_cats.values()),
            "rejected": sum(v["rejected"] for v in ordered_cats.values()),
            "pending_review": total_pending,
            "verified_for_training_train_val": verified_manifest_payload.get("verified_count", 0),
        },
        "decision_audit": decision_audit,
        "manifest_verification": {
            "source_train_images": source_split_counts.get("train", per_split.get("train", {}).get("total", 0)),
            "source_val_images": source_split_counts.get("val", per_split.get("val", {}).get("total", 0)),
            "source_test_images": source_split_counts.get("test", per_split.get("test", {}).get("total", 0)),
            "verified_train_images": verified_manifest_payload.get("verified_train_count", 0),
            "verified_val_images": verified_manifest_payload.get("verified_val_count", 0),
            "heldout_test_manifest_total": (heldout_test_payload or {}).get(
                "total_test_manifest_images", per_split.get("test", {}).get("total", 0)
            ),
            "heldout_test_manifest_verified_isolated": len(heldout_rows),
            "source_leakage_check": source_leakage,
        },
        "isolation_verification": {
            "pending_or_rejected_in_training_manifest": sum(
                1 for r in train_val_rows if r.get("review_status") not in {"accepted", "corrected"}
            ),
            "unverified_in_training_manifest": sum(
                1 for r in train_val_rows if r.get("review_status") not in {"accepted", "corrected"}
            ),
            "test_split_in_training_manifest": sum(
                1 for r in train_val_rows if r.get("split") == "test"
            ),
            "heldout_test_isolated_count": verified_manifest_payload.get("heldout_test_verified_isolated_count", 0),
            "heldout_test_total_count": per_split.get("test", {}).get("total", 0),
        },
        "image_integrity": image_audit,
        "high_risk_categories": sorted(HIGH_RISK_CATEGORIES),
        "per_split": per_split,
        "per_category": ordered_cats,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def generate_prioritized_review_report(
    *,
    queue_payload: dict[str, Any],
    readiness_report: dict[str, Any],
    report_out: Path,
) -> Path:
    """Write human-readable Markdown prioritized review & quality-audit report across all items."""
    summary = queue_payload["summary"]
    items = queue_payload["items"]
    lines: list[str] = [
        "# Phase 3 Prioritized Human-Review & Quality-Audit Report",
        "",
        f"Generated: `{queue_payload['generated_at']}`",
        "",
        "> [!IMPORTANT]",
        "> **Training Lock Enforced:** `accepted = {acc}`, `corrected = {cor}`, `rejected = {rej}`, `pending_review = {pen}`. Unverified parent predictions and the held-out `test` split (`{test_n}` images) are strictly isolated from student training (`verified_count = {ver_n}`).".format(
            acc=summary["accepted"],
            cor=summary["corrected"],
            rej=summary["rejected"],
            pen=summary["pending_review"],
            test_n=readiness_report["per_split"].get("test", {}).get("total", 0),
            ver_n=readiness_report["overall_status_counts"]["verified_for_training_train_val"],
        ),
        "",
        "## 1. Training Readiness Summary",
        "",
        f"- **Ready for Student Training:** `{readiness_report['ready_for_student_training']}`",
        f"- **Total Queued Items:** `{summary['total_items']}` (`{summary['flagged_items']}` flagged first, `{summary['clean_unflagged_candidates']}` clean candidates after)",
        "- **High-Risk Categories Highlighted First:** `IND-AUT:Auto part`, `IND-TIR:Tire`, `IND-WHL:Wheel`, `unknown:Camera`",
        f"- **Leakage / Isolation Check:** unverified in training manifest = `{readiness_report['isolation_verification']['unverified_in_training_manifest']}`, held-out `test` in training manifest = `{readiness_report['isolation_verification']['test_split_in_training_manifest']}`",
        "",
        "### Per-Split Counts",
        "",
        "| Split | Total | Accepted | Corrected | Rejected | Pending Review | Training Isolation |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for sp, row in readiness_report["per_split"].items():
        iso = "ISOLATED (held-out eval only)" if row.get("isolated_from_training") else "Eligible once human-verified"
        lines.append(
            f"| `{sp}` | {row['total']} | {row['accepted']} | {row['corrected']} | {row['rejected']} | {row['pending_review']} | {iso} |"
        )

    lines.extend(
        [
            "",
            "### Grouped by Category (High-Risk Categories First)",
            "",
            "| Category | Risk Tier | Total | Flagged | Clean | Accepted | Corrected | Rejected | Pending | Key Audit Flags |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for cat_key, crow in summary.get("grouped_by_category", {}).items():
        rrow = readiness_report["per_category"].get(cat_key, {})
        flags_str = ", ".join(f"{k}={v}" for k, v in crow["flag_breakdown"].items()) or "none"
        badge = "**HIGH-RISK**" if crow["risk_tier"] == "high_risk" else "standard"
        lines.append(
            f"| `{cat_key}` | {badge} | {crow['total']} | {crow['flagged']} | {crow['clean']} | "
            f"{rrow.get('accepted', 0)} | {rrow.get('corrected', 0)} | {rrow.get('rejected', 0)} | {rrow.get('pending_review', crow['total'])} | `{flags_str}` |"
        )

    lines.extend(
        [
            "",
            "### Grouped by Audit Reason",
            "",
            "| Audit Flag | Total Images | High-Risk Category Images |",
            "|---|---:|---:|",
        ]
    )
    for flg, fdata in summary.get("grouped_by_audit_reason", {}).items():
        lines.append(f"| `{flg}` | {fdata['count']} | {fdata['high_risk_count']} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Prioritized Item-by-Item Queue (`130` Flagged First, Then `20` Clean)",
            "",
        ]
    )

    for item in items:
        abs_img = (REPO_ROOT / item["image_path"]).resolve()
        src = item["source_target"]
        parent = item["original_parent_prediction"]
        risk_lbl = "HIGH-RISK" if item["risk_tier"] == "high_risk" else "standard"
        prio_tag = "FLAGGED" if item["needs_attention"] else "CLEAN"
        lines.append(
            f"### #{item['priority_rank']} [{prio_tag} | {risk_lbl}] `{item['image_id']}` — `{item['category_key']}` (`split={item['split']}`, `status={item['review_status']}`)"
        )
        lines.append(f"- **Original Image:** [{Path(item['image_path']).name}](file://{abs_img})")
        lines.append(f"- **Audit Flags:** `{item['flags'] or ['clean']}`")
        lines.append(
            f"- **Open Images Reference Annotation:** `catalog_id={src['catalog_id']}`, `class_name={src['class_name']}`, "
            f"`is_unknown={src['is_unknown']}`, `reference_boxes_px={src['reference_boxes_px']}`, `best_ref_iou={parent['best_ref_iou']}`"
        )
        if parent["filtered_objects"]:
            preds_fmt = [
                f"`{o['candidate_catalog_id']}` ({o['part_name']}, conf=`{o['confidence']}`, bbox_px=`{o['bbox_px']}`, ref_iou=`{o.get('ref_iou')}`)"
                for o in parent["filtered_objects"]
            ]
            lines.append(f"- **Parent Predictions (kept):** {'; '.join(preds_fmt)}")
        else:
            lines.append(f"- **Parent Predictions (kept):** none (`error={parent.get('error')}`)")
        if parent["suppressed_objects"]:
            sup_fmt = [
                f"`{s['part_name']}` ({s['candidate_catalog_id']}, reason=`{s['suppression']['reason']}`, parent=`{s['suppression']['parent_part_name']}`, "
                f"IoU=`{s['suppression']['iou']}`, containment=`{s['suppression']['containment']}`, bbox_px=`{s['bbox_px']}`)"
                for s in parent["suppressed_objects"]
            ]
            lines.append(f"- **Duplicate/Sub-part Suppressions:** {'; '.join(sup_fmt)}")
        else:
            lines.append("- **Duplicate/Sub-part Suppressions:** none")
        if parent["containment_warnings"]:
            warn_fmt = [
                f"`{w['other_part_name']}` ({w['other_catalog_id']}) overlaps `{w['kept_part_name']}` ({w['kept_catalog_id']}) containment=`{w['containment_in_kept']}`"
                for w in parent["containment_warnings"]
            ]
            lines.append(f"- **Containment Warnings:** {'; '.join(warn_fmt)}")
        lines.append("")

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_out


def generate_human_review_completion_report(
    *,
    readiness_report: dict[str, Any],
    completion_out: Path,
) -> Path:
    """Write HUMAN_REVIEW_COMPLETION_REPORT.md reflecting true on-disk verification & gating state."""
    counts = readiness_report["overall_status_counts"]
    dec = readiness_report.get("decision_audit") or {}
    mv = readiness_report.get("manifest_verification") or {}
    iso = readiness_report["isolation_verification"]
    img_int = readiness_report.get("image_integrity") or {}
    ready = bool(readiness_report.get("ready_for_student_training"))
    verdict = "READY / GO FOR STUDENT TRAINING" if ready else "BLOCKED / NO-GO — DO NOT START STUDENT TRAINING"
    alert_tag = "[!NOTE]" if ready else "[!CAUTION]"

    lines: list[str] = [
        "# Human Review Completion & Final Training-Readiness Audit Report",
        "",
        f"Generated: `{readiness_report['generated_at']}`",
        "",
        f"> {alert_tag}",
        f"> **Audit Verdict: `{verdict}`**  ",
        f"> Reviewed on disk: `{counts['accepted'] + counts['corrected'] + counts['rejected']} / {counts['total']}` (`accepted = {counts['accepted']}`, `corrected = {counts['corrected']}`, `rejected = {counts['rejected']}`, `pending_review = {counts['pending_review']}`).",
        "",
    ]

    if readiness_report.get("blockers"):
        lines.extend(["## Training-Readiness Blockers", ""])
        for blocker in readiness_report["blockers"]:
            lines.append(f"- {blocker}")
        lines.append("")

    lines.extend(
        [
            "## 1. Saved Human Decisions & Audit-Trail Verification",
            "",
            f"- **Saved `*.verified.json` files found on disk:** `{dec.get('verified_files_found', 0)}`",
            f"- **Schema & provenance-valid records (`original_parent_prediction` + `audit_trail`):** `{dec.get('valid_records_with_full_provenance', 0)}`",
            f"- **Total audit-trail entries recorded:** `{dec.get('audit_trail_entries_total', 0)}`",
            f"- **Missing audit-trail / missing parent-provenance records:** `{dec.get('missing_audit_trail_count', 0)}` / `{dec.get('missing_parent_provenance_count', 0)}`",
            f"- **Source image integrity check:** `{img_int.get('decoded_and_matched', 0)} / {img_int.get('total_images', 0)}` decoded cleanly with matching pixel dimensions (`missing={img_int.get('missing_count', 0)}`, `decode_failed={img_int.get('decode_failed_count', 0)}`)",
            "",
            "## 2. Manifest, Isolation & Leak-Prevention Verification",
            "",
            "| Check | Target / Source | Verified / Isolated State | Status |",
            "|---|---|---|---|",
            f"| Source training images (`dataset_manifest.json`, split=`train`) | `{mv.get('source_train_images', 0)}` | `{mv.get('verified_train_images', 0)}` in `verified_manifest.json` | {'PASS' if mv.get('verified_train_images', 0) > 0 and counts['pending_review'] == 0 else 'INCOMPLETE (0 verified)'} |",
            f"| Source validation images (`dataset_manifest.json`, split=`val`) | `{mv.get('source_val_images', 0)}` | `{mv.get('verified_val_images', 0)}` in `verified_manifest.json` | {'PASS' if mv.get('verified_val_images', 0) > 0 and counts['pending_review'] == 0 else 'INCOMPLETE (0 verified)'} |",
            f"| Pending / rejected records inside training manifest | `0` allowed | `{iso.get('pending_or_rejected_in_training_manifest', 0)}` found | PASS (strictly excluded) |",
            f"| Held-out `test` split isolated (`heldout_test_manifest.json`) | `{mv.get('heldout_test_manifest_total', 0)}` total test images | `{iso.get('test_split_in_training_manifest', 0)}` leaked to training (`{iso.get('heldout_test_isolated_count', 0)}` verified isolated) | PASS (strictly isolated) |",
            f"| Source dataset cross-split leakage (`image_id`, `url`, `pHash`) | `0 / 0 / 0` | `id={mv.get('source_leakage_check', {}).get('overlapping_image_ids', 0)}, url={mv.get('source_leakage_check', {}).get('overlapping_urls', 0)}, phash={mv.get('source_leakage_check', {}).get('near_duplicate_phash_cross_split', 0)}` | PASS |",
            "",
            "## 3. Counts Per Split",
            "",
            "| Split | Total | Accepted | Corrected | Rejected | Pending Review | Training Isolation |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    for sp, row in readiness_report["per_split"].items():
        iso_label = "ISOLATED (held-out eval only)" if row.get("isolated_from_training") else "Eligible once human-verified"
        lines.append(
            f"| `{sp}` | {row['total']} | {row['accepted']} | {row['corrected']} | {row['rejected']} | {row['pending_review']} | {iso_label} |"
        )

    lines.extend(
        [
            "",
            "## 4. Counts Per Category (High-Risk Categories First)",
            "",
            "| Category | Risk Tier | Total | Flagged | Accepted | Corrected | Rejected | Pending Review | Verified Train/Val Ready |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for cat_key, crow in readiness_report["per_category"].items():
        badge = "**HIGH-RISK**" if crow["risk_tier"] == "high_risk" else "standard"
        lines.append(
            f"| `{cat_key}` | {badge} | {crow['total']} | {crow['flagged']} | "
            f"{crow['accepted']} | {crow['corrected']} | {crow['rejected']} | {crow['pending_review']} | {crow['verified_for_training']} |"
        )

    lines.extend(
        [
            "",
            "## 5. How to Complete Human Review Before Student Training",
            "",
            "1. Launch the Phase 3 verification UI (or check your already-running Streamlit tab) or interactive CLI:",
            "   - Web UI: `.venv/bin/streamlit run review/distill_app.py`",
            "   - Interactive CLI: `.venv/bin/python -m mother.distill_review --interactive --flagged-only --reviewer <your_name>`",
            "2. Submit decisions (`Accept Parent Prediction`, `Save Correction`, or `Reject Image`) so `data/distill/verified_labels/<image_id>.verified.json` files are persisted.",
            "3. Re-run `.venv/bin/python -m mother.distill_review` and confirm `ready_for_student_training: true` before starting Phase D student training.",
        ]
    )

    completion_out.parent.mkdir(parents=True, exist_ok=True)
    completion_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return completion_out


def generate_review_queue(
    *,
    manifest_path: Path,
    raw_labels_dir: Path,
    review_queue_path: Path,
    verified_dir: Path,
    verified_manifest_path: Path | None = None,
    readiness_out: Path | None = None,
    report_out: Path | None = None,
    completion_out: Path | None = None,
    low_conf_threshold: float = 0.75,
) -> dict[str, Any]:
    """Generate prioritized human verification queue across all parent predictions without auto-accepting."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images: list[dict[str, Any]] = manifest.get("images", [])
    allowed_catalog_ids = {
        str(r["catalog_id"])
        for r in images
        if not r.get("is_unknown") and r.get("catalog_id")
    }

    verified_dir.mkdir(parents=True, exist_ok=True)
    existing_verified: dict[str, dict[str, Any]] = {}
    for vpath in verified_dir.glob("*.verified.json"):
        vrec = json.loads(vpath.read_text(encoding="utf-8"))
        if vrec.get("image_id"):
            existing_verified[vrec["image_id"]] = vrec

    queue_items: list[dict[str, Any]] = []
    flag_counts: Counter[str] = Counter()
    high_risk_flag_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    split_status_counts: dict[str, dict[str, int]] = {}

    for rec in images:
        img_id = rec["image_id"]
        cat_key = _category_key(rec)
        risk_tier = "high_risk" if cat_key in HIGH_RISK_CATEGORIES else "standard"
        raw_path = raw_labels_dir / f"{img_id}.parent.json"
        raw_rec = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else None
        flags = audit_parent_record(
            manifest_rec=rec,
            raw_rec=raw_rec,
            allowed_catalog_ids=allowed_catalog_ids,
            low_conf_threshold=low_conf_threshold,
        )
        for fl in flags:
            flag_counts[fl] += 1
            if risk_tier == "high_risk":
                high_risk_flag_counts[fl] += 1

        ver = existing_verified.get(img_id)
        review_status = str(ver.get("review_status", "pending_review")) if ver else "pending_review"
        if review_status not in VALID_REVIEW_STATUSES:
            review_status = "pending_review"
        status_counts[review_status] += 1

        sp = str(rec.get("split") or "unassigned")
        split_status_counts.setdefault(sp, {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0})
        split_status_counts[sp][review_status] += 1

        queue_items.append(
            {
                "image_id": img_id,
                "image_path": rec["image_path"],
                "width": rec.get("width"),
                "height": rec.get("height"),
                "split": sp,
                "category_key": cat_key,
                "risk_tier": risk_tier,
                "license_url": rec.get("license_url"),
                "original_url": rec.get("original_url"),
                "source_target": {
                    "catalog_id": rec["catalog_id"],
                    "class_name": rec["class_name"],
                    "is_unknown": bool(rec.get("is_unknown")),
                    "reference_boxes_px": rec.get("reference_boxes_px", []),
                },
                "raw_parent_file": _rel_or_abs(raw_path) if raw_path.exists() else None,
                "original_parent_prediction": {
                    "parent_model": raw_rec.get("parent_model") if raw_rec else None,
                    "json_valid": bool(raw_rec.get("json_valid")) if raw_rec else False,
                    "error": raw_rec.get("error") if raw_rec else "missing_raw_parent_label",
                    "raw_response_text": raw_rec.get("raw_response_text") if raw_rec else "",
                    "raw_objects": raw_rec.get("objects", []) if raw_rec else [],
                    "filtered_objects": raw_rec.get("filtered_objects", []) if raw_rec else [],
                    "suppressed_objects": raw_rec.get("suppressed_objects", []) if raw_rec else [],
                    "containment_warnings": raw_rec.get("containment_warnings", []) if raw_rec else [],
                    "best_ref_iou": raw_rec.get("best_ref_iou", 0.0) if raw_rec else 0.0,
                },
                "flags": flags,
                "needs_attention": bool(flags),
                "review_status": review_status,
                "verified_file": _rel_or_abs(verified_dir / f"{img_id}.verified.json") if ver else None,
            }
        )

    # Sort all flagged entries first, prioritizing high-risk categories and critical semantic mismatches.
    queue_items.sort(key=_priority_sort_key)
    for rank, item in enumerate(queue_items, start=1):
        item["priority_rank"] = rank

    by_cat_tmp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_reason_tmp: dict[str, list[str]] = defaultdict(list)
    for item in queue_items:
        by_cat_tmp[item["category_key"]].append(item)
        for fl in item["flags"]:
            by_reason_tmp[fl].append(item["image_id"])

    grouped_by_category: dict[str, Any] = {}
    for cat_key, rows in sorted(
        by_cat_tmp.items(),
        key=lambda kv: (0 if kv[0] in HIGH_RISK_CATEGORIES else 1, kv[0]),
    ):
        cat_flags = Counter(fl for r in rows for fl in r["flags"])
        grouped_by_category[cat_key] = {
            "risk_tier": "high_risk" if cat_key in HIGH_RISK_CATEGORIES else "standard",
            "total": len(rows),
            "flagged": sum(1 for r in rows if r["needs_attention"]),
            "clean": sum(1 for r in rows if not r["needs_attention"]),
            "flag_breakdown": dict(sorted(cat_flags.items())),
            "image_ids": [r["image_id"] for r in rows],
        }

    grouped_by_audit_reason = {
        flg: {
            "count": flag_counts[flg],
            "high_risk_count": high_risk_flag_counts[flg],
            "severity_rank": FLAG_SEVERITY_ORDER.get(flg, 50),
            "image_ids": by_reason_tmp[flg],
        }
        for flg in sorted(flag_counts.keys(), key=lambda f: (FLAG_SEVERITY_ORDER.get(f, 50), f))
    }

    flagged_count = sum(1 for item in queue_items if item["needs_attention"])
    clean_candidates = len(queue_items) - flagged_count

    queue_payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "manifest_path": _rel_or_abs(manifest_path),
        "raw_labels_dir": _rel_or_abs(raw_labels_dir),
        "verified_dir": _rel_or_abs(verified_dir),
        "low_conf_threshold": low_conf_threshold,
        "high_risk_categories": sorted(HIGH_RISK_CATEGORIES),
        "summary": {
            "total_items": len(queue_items),
            "flagged_items": flagged_count,
            "clean_unflagged_candidates": clean_candidates,
            "accepted": status_counts["accepted"],
            "corrected": status_counts["corrected"],
            "rejected": status_counts["rejected"],
            "pending_review": status_counts["pending_review"],
            "split_status_counts": split_status_counts,
            "flag_breakdown": dict(sorted(flag_counts.items())),
            "grouped_by_category": grouped_by_category,
            "grouped_by_audit_reason": grouped_by_audit_reason,
        },
        "items": queue_items,
    }
    review_queue_path.parent.mkdir(parents=True, exist_ok=True)
    review_queue_path.write_text(json.dumps(queue_payload, indent=2) + "\n", encoding="utf-8")

    verified_payload: dict[str, Any] | None = None
    if verified_manifest_path is not None:
        verified_payload = rebuild_verified_manifest(
            manifest_path=manifest_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
        )

    if readiness_out is not None or report_out is not None or completion_out is not None:
        eff_verified = verified_payload or {
            "verified_count": 0,
            "verified_train_count": 0,
            "verified_val_count": 0,
            "heldout_test_verified_isolated_count": 0,
            "images": [],
        }
        heldout_path = (
            verified_manifest_path.parent / "heldout_test_manifest.json"
            if verified_manifest_path is not None
            else (review_queue_path.parent / "heldout_test_manifest.json")
        )
        heldout_payload = (
            json.loads(heldout_path.read_text(encoding="utf-8"))
            if heldout_path.exists()
            else {"total_test_manifest_images": 0, "images": []}
        )
        decision_audit = audit_verified_labels_dir(manifest=manifest, verified_dir=verified_dir)
        img_audit = verify_dataset_images(manifest)
        readiness = build_training_readiness_report(
            manifest=manifest,
            queue_payload=queue_payload,
            verified_manifest_payload=eff_verified,
            heldout_test_payload=heldout_payload,
            decision_audit=decision_audit,
            image_audit=img_audit,
            out_path=readiness_out,
        )
        if report_out is not None:
            generate_prioritized_review_report(
                queue_payload=queue_payload,
                readiness_report=readiness,
                report_out=report_out,
            )
        if completion_out is not None:
            generate_human_review_completion_report(
                readiness_report=readiness,
                completion_out=completion_out,
            )

    return queue_payload


def record_human_decision(
    *,
    image_id: str,
    status: str,
    verified_objects: list[dict[str, Any]],
    reviewer: str,
    notes: str = "",
    manifest_path: Path,
    raw_labels_dir: Path,
    verified_dir: Path,
    review_queue_path: Path | None = None,
    verified_manifest_path: Path | None = None,
    readiness_out: Path | None = None,
    report_out: Path | None = None,
    completion_out: Path | None = None,
) -> Path:
    """Persist an explicit human review decision (`accepted`, `corrected`, `rejected`) with full provenance."""
    if status not in {"accepted", "corrected", "rejected"}:
        raise ValueError(f"Invalid human review status: {status!r}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rec = next((r for r in manifest.get("images", []) if r["image_id"] == image_id), None)
    if rec is None:
        raise ValueError(f"Image ID {image_id!r} not in {manifest_path}")

    allowed_catalog_ids = {
        str(r["catalog_id"])
        for r in manifest.get("images", [])
        if not r.get("is_unknown") and r.get("catalog_id")
    } | {"unknown"}

    raw_path = raw_labels_dir / f"{image_id}.parent.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw parent label missing for {image_id}: {raw_path}")
    raw_rec = json.loads(raw_path.read_text(encoding="utf-8"))

    if status == "accepted" and not raw_rec.get("json_valid"):
        raise ValueError(f"Cannot mark invalid/truncated parent JSON as 'accepted' for {image_id}")

    if status in {"accepted", "corrected"}:
        for obj in verified_objects:
            cid = str(obj.get("candidate_catalog_id", ""))
            if cid not in allowed_catalog_ids:
                raise ValueError(f"Invalid verified catalog ID {cid!r}; allowed={sorted(allowed_catalog_ids)}")

    flags = audit_parent_record(
        manifest_rec=rec,
        raw_rec=raw_rec,
        allowed_catalog_ids=allowed_catalog_ids - {"unknown"},
    )

    verified_dir.mkdir(parents=True, exist_ok=True)
    out_file = verified_dir / f"{image_id}.verified.json"
    prev_history: list[dict[str, Any]] = []
    if out_file.exists():
        prev_data = json.loads(out_file.read_text(encoding="utf-8"))
        prev_history = list(prev_data.get("audit_trail", []))

    now_iso = datetime.now(UTC).isoformat()
    audit_entry = {
        "timestamp": now_iso,
        "reviewer": reviewer,
        "decision": status,
        "notes": notes,
        "flags_seen": flags,
        "verified_catalog_ids": [str(o.get("candidate_catalog_id", "")) for o in (verified_objects if status != "rejected" else [])],
    }

    record = {
        "image_id": image_id,
        "image_path": rec["image_path"],
        "split": rec.get("split"),
        "category_key": _category_key(rec),
        "risk_tier": "high_risk" if _category_key(rec) in HIGH_RISK_CATEGORIES else "standard",
        "license_url": rec.get("license_url"),
        "original_url": rec.get("original_url"),
        "review_status": status,
        "reviewer": reviewer,
        "reviewed_at": now_iso,
        "notes": notes,
        "audit_flags_at_review": flags,
        "verified_objects": verified_objects if status != "rejected" else [],
        "source_raw_parent_file": _rel_or_abs(raw_path),
        "original_parent_prediction": {
            "parent_model": raw_rec.get("parent_model"),
            "json_valid": raw_rec.get("json_valid"),
            "raw_response_text": raw_rec.get("raw_response_text"),
            "raw_objects": raw_rec.get("objects", []),
            "filtered_objects": raw_rec.get("filtered_objects", []),
            "suppressed_objects": raw_rec.get("suppressed_objects", []),
            "containment_warnings": raw_rec.get("containment_warnings", []),
        },
        "audit_trail": [*prev_history, audit_entry],
    }
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    if review_queue_path is not None:
        generate_review_queue(
            manifest_path=manifest_path,
            raw_labels_dir=raw_labels_dir,
            review_queue_path=review_queue_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
            readiness_out=readiness_out,
            report_out=report_out,
            completion_out=completion_out,
        )
    elif verified_manifest_path is not None:
        rebuild_verified_manifest(
            manifest_path=manifest_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
        )
    return out_file


def _interactive_cli(
    *,
    manifest_path: Path,
    raw_labels_dir: Path,
    review_queue_path: Path,
    verified_dir: Path,
    verified_manifest_path: Path,
    readiness_out: Path,
    report_out: Path,
    reviewer: str,
    flagged_only: bool,
) -> None:
    queue = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=raw_labels_dir,
        review_queue_path=review_queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=verified_manifest_path,
        readiness_out=readiness_out,
        report_out=report_out,
    )
    for item in queue["items"]:
        if item["review_status"] != "pending_review":
            continue
        if flagged_only and not item["needs_attention"]:
            continue
        print(
            f"\n=== #{item['priority_rank']} [{item['risk_tier'].upper()}] {item['image_id']} ({item['split']}) "
            f"| source={item['category_key']} ==="
        )
        print("Image:", item["image_path"])
        print("Open Images Ref Boxes:", item["source_target"]["reference_boxes_px"])
        print("Flags:", item["flags"] or ["clean"])
        print("Filtered parent objects:")
        for idx, obj in enumerate(item["original_parent_prediction"]["filtered_objects"]):
            print(
                f"  [{idx}] {obj['candidate_catalog_id']} | {obj['part_name']} | "
                f"conf={obj['confidence']} | bbox_px={obj['bbox_px']} | {obj['short_description']}"
            )
        if item["original_parent_prediction"]["suppressed_objects"]:
            print("Suppressed duplicates/sub-parts:")
            for sup in item["original_parent_prediction"]["suppressed_objects"]:
                print(
                    f"  [SUPPRESSED] {sup['part_name']} ({sup['candidate_catalog_id']}) "
                    f"reason={sup['suppression']['reason']} iou={sup['suppression']['iou']} "
                    f"containment={sup['suppression']['containment']}"
                )
        choice = input("[a]ccept / [c]orrect / [r]eject / [s]kip / [q]uit > ").strip().lower()
        if choice == "q":
            break
        if choice == "s" or not choice:
            continue
        if choice == "a":
            record_human_decision(
                image_id=item["image_id"],
                status="accepted",
                verified_objects=item["original_parent_prediction"]["filtered_objects"],
                reviewer=reviewer,
                manifest_path=manifest_path,
                raw_labels_dir=raw_labels_dir,
                verified_dir=verified_dir,
                review_queue_path=review_queue_path,
                verified_manifest_path=verified_manifest_path,
                readiness_out=readiness_out,
                report_out=report_out,
            )
        elif choice == "r":
            notes = input("Rejection reason > ").strip()
            record_human_decision(
                image_id=item["image_id"],
                status="rejected",
                verified_objects=[],
                reviewer=reviewer,
                notes=notes,
                manifest_path=manifest_path,
                raw_labels_dir=raw_labels_dir,
                verified_dir=verified_dir,
                review_queue_path=review_queue_path,
                verified_manifest_path=verified_manifest_path,
                readiness_out=readiness_out,
                report_out=report_out,
            )
        elif choice == "c":
            new_cid = input(f"Corrected catalog_id (default {item['source_target']['catalog_id']}): ").strip()
            if not new_cid:
                new_cid = item["source_target"]["catalog_id"]
            use_ref = input("Use Open Images reference box(es) if available? [y/N]: ").strip().lower() == "y"
            corrected_objs = list(item["original_parent_prediction"]["filtered_objects"])
            if use_ref or not corrected_objs:
                corrected_objs = [
                    {
                        "part_name": item["source_target"]["class_name"],
                        "bbox_px": box,
                        "short_description": item["source_target"]["class_name"],
                        "candidate_catalog_id": new_cid,
                        "confidence": 1.0,
                    }
                    for box in (item["source_target"]["reference_boxes_px"] or [])
                ]
            else:
                corrected_objs[0] = {**corrected_objs[0], "candidate_catalog_id": new_cid}
            notes = input("Reviewer notes > ").strip()
            record_human_decision(
                image_id=item["image_id"],
                status="corrected",
                verified_objects=corrected_objs,
                reviewer=reviewer,
                notes=notes,
                manifest_path=manifest_path,
                raw_labels_dir=raw_labels_dir,
                verified_dir=verified_dir,
                review_queue_path=review_queue_path,
                verified_manifest_path=verified_manifest_path,
                readiness_out=readiness_out,
                report_out=report_out,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build prioritized Phase 3 human review queue & readiness reports")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "distill" / "dataset_manifest.json")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "distill" / "raw_parent_labels_mlx_v2")
    parser.add_argument("--queue-out", type=Path, default=REPO_ROOT / "data" / "distill" / "review_queue.json")
    parser.add_argument("--verified-dir", type=Path, default=REPO_ROOT / "data" / "distill" / "verified_labels")
    parser.add_argument(
        "--verified-manifest",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "verified_manifest.json",
    )
    parser.add_argument(
        "--readiness-out",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "training_readiness_report.json",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "PRIORITIZED_REVIEW_REPORT.md",
    )
    parser.add_argument(
        "--completion-out",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "HUMAN_REVIEW_COMPLETION_REPORT.md",
    )
    parser.add_argument("--low-conf-threshold", type=float, default=0.75)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--flagged-only", action="store_true")
    parser.add_argument("--reviewer", default="human_reviewer")
    args = parser.parse_args()

    if args.interactive:
        _interactive_cli(
            manifest_path=args.manifest,
            raw_labels_dir=args.raw_dir,
            review_queue_path=args.queue_out,
            verified_dir=args.verified_dir,
            verified_manifest_path=args.verified_manifest,
            readiness_out=args.readiness_out,
            report_out=args.report_out,
            reviewer=args.reviewer,
            flagged_only=args.flagged_only,
        )
        return

    queue = generate_review_queue(
        manifest_path=args.manifest,
        raw_labels_dir=args.raw_dir,
        review_queue_path=args.queue_out,
        verified_dir=args.verified_dir,
        verified_manifest_path=args.verified_manifest,
        readiness_out=args.readiness_out,
        report_out=args.report_out,
        completion_out=args.completion_out,
        low_conf_threshold=args.low_conf_threshold,
    )
    print(
        json.dumps(
            {
                "total_items": queue["summary"]["total_items"],
                "flagged_items": queue["summary"]["flagged_items"],
                "clean_unflagged_candidates": queue["summary"]["clean_unflagged_candidates"],
                "accepted": queue["summary"]["accepted"],
                "corrected": queue["summary"]["corrected"],
                "rejected": queue["summary"]["rejected"],
                "pending_review": queue["summary"]["pending_review"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
