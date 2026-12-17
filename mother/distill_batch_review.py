"""Human-in-the-loop batch review workflow & CLI backed by AI audit recommendations."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from mother.distill_review import (
    generate_review_queue,
    record_human_decision,
)
from swarm_common.config import REPO_ROOT

VALID_RECOMMENDATIONS = {
    "SUGGEST_ACCEPT",
    "SUGGEST_CORRECT",
    "SUGGEST_REJECT",
    "NEEDS_MANUAL_INSPECTION",
}


def load_recommendations(recommendations_path: Path) -> dict[str, Any]:
    """Load advisory AI recommendations manifest if present; return empty structure otherwise."""
    if not recommendations_path.exists():
        return {"advisory_only": True, "total_items": 0, "items": []}
    return json.loads(recommendations_path.read_text(encoding="utf-8"))


def validate_verified_objects(
    verified_objects: list[dict[str, Any]],
    *,
    allowed_catalog_ids: set[str],
    width: float | None = None,
    height: float | None = None,
) -> list[dict[str, Any]]:
    """Validate and normalize human-approved objects (catalog IDs, bounds, confidence)."""
    normalized: list[dict[str, Any]] = []
    for idx, obj in enumerate(verified_objects):
        if not isinstance(obj, dict):
            raise ValueError(f"verified_objects[{idx}] must be an object, got {type(obj).__name__}")
        cid = str(obj.get("candidate_catalog_id", "")).strip()
        if cid not in allowed_catalog_ids:
            raise ValueError(f"verified_objects[{idx}] invalid catalog_id {cid!r}")
        part_name = str(obj.get("part_name", "")).strip()
        if not part_name:
            raise ValueError(f"verified_objects[{idx}] missing non-empty part_name")
        bbox = obj.get("bbox_px")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"verified_objects[{idx}] bbox_px must be a 4-element list")
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if not (0.0 <= x1 < x2 and 0.0 <= y1 < y2):
            raise ValueError(f"verified_objects[{idx}] invalid bbox geometry: {bbox}")
        if width is not None and x2 > float(width) + 1.0:
            raise ValueError(f"verified_objects[{idx}] x2={x2} exceeds image width={width}")
        if height is not None and y2 > float(height) + 1.0:
            raise ValueError(f"verified_objects[{idx}] y2={y2} exceeds image height={height}")
        conf = float(obj.get("confidence", 1.0))
        if conf <= 0.0 or conf > 1.0:
            raise ValueError(f"verified_objects[{idx}] confidence must be in (0, 1], got {conf}")
        desc = str(obj.get("short_description") or part_name).strip()
        normalized.append(
            {
                "part_name": part_name,
                "bbox_px": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "short_description": desc,
                "candidate_catalog_id": cid,
                "confidence": round(conf, 2),
            }
        )
    return normalized


def _existing_verified_map(verified_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not verified_dir.exists():
        return out
    for vpath in sorted(verified_dir.glob("*.verified.json")):
        rec = json.loads(vpath.read_text(encoding="utf-8"))
        img_id = rec.get("image_id")
        if img_id:
            out[str(img_id)] = rec
    return out


def _detect_discrepancy(existing: dict[str, Any] | None, rec_item: dict[str, Any] | None) -> str | None:
    if not existing or not rec_item:
        return None
    st = str(existing.get("review_status", "pending_review"))
    rec_code = str(rec_item.get("recommendation", ""))
    saved_cids = [str(o.get("candidate_catalog_id", "")) for o in existing.get("verified_objects", [])]
    if rec_code == "SUGGEST_REJECT" and st != "rejected":
        return f"Saved as {st} {saved_cids}, whereas AI audit flagged {rec_code}."
    if rec_code == "SUGGEST_CORRECT":
        prop_cids = [str(o.get("candidate_catalog_id", "")) for o in rec_item.get("proposed_verified_objects", [])]
        if st == "accepted" and saved_cids != prop_cids:
            return f"Saved as accepted {saved_cids}, whereas AI audit suggested CORRECT -> {prop_cids}."
    return None


def load_batch_review_state(
    *,
    distill_dir: Path,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Assemble joined queue, AI recommendations, existing verified decisions, batches, and 12 special rulings."""
    manifest_path = distill_dir / "dataset_manifest.json"
    queue_path = distill_dir / "review_queue.json"
    verified_dir = distill_dir / "verified_labels"
    recs_path = distill_dir / "ai_review_recommendations.json"
    eff_raw_dir = raw_dir or (distill_dir / "raw_parent_labels_mlx_v2")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    queue = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else {}
    recs = load_recommendations(recs_path)
    existing_map = _existing_verified_map(verified_dir)

    queue_by_id = {x["image_id"]: x for x in queue.get("items", [])}
    rec_by_id = {x["image_id"]: x for x in recs.get("items", [])}

    joined: list[dict[str, Any]] = []
    # Preserve AI batch ordering 1..150 when recommendations exist; otherwise fall back to queue priority order.
    if recs.get("items"):
        ordered_ids = [r["image_id"] for r in recs["items"]]
    else:
        ordered_ids = [q["image_id"] for q in queue.get("items", [])]

    for pos, img_id in enumerate(ordered_ids, start=1):
        q_item = queue_by_id.get(img_id, {})
        r_item = rec_by_id.get(img_id)
        ex_item = existing_map.get(img_id)
        batch_num = int(r_item["batch"]) if r_item else ((pos - 1) // 10 + 1)
        batch_idx = int(r_item["batch_item_idx"]) if r_item else pos
        discrepancy = _detect_discrepancy(ex_item, r_item)
        joined.append(
            {
                "batch": batch_num,
                "batch_item_idx": batch_idx,
                "image_id": img_id,
                "split": q_item.get("split") or (r_item or {}).get("split"),
                "category_key": q_item.get("category_key") or (r_item or {}).get("category_key"),
                "risk_tier": q_item.get("risk_tier") or (r_item or {}).get("risk_tier", "standard"),
                "review_status": ex_item.get("review_status", "pending_review") if ex_item else "pending_review",
                "already_verified": ex_item is not None,
                "existing_verified": ex_item,
                "discrepancy_note": discrepancy,
                "queue_item": q_item,
                "ai_recommendation": r_item,
            }
        )

    batches: dict[int, list[dict[str, Any]]] = {}
    for row in joined:
        batches.setdefault(row["batch"], []).append(row)

    special_rulings = [
        row
        for row in joined
        if row["ai_recommendation"] and row["ai_recommendation"].get("recommendation") in {"NEEDS_MANUAL_INSPECTION", "SUGGEST_REJECT"}
    ]
    existing_rows = [row for row in joined if row["already_verified"]]

    return {
        "distill_dir": distill_dir,
        "manifest_path": manifest_path,
        "raw_dir": eff_raw_dir,
        "queue_path": queue_path,
        "verified_dir": verified_dir,
        "verified_manifest_path": distill_dir / "verified_manifest.json",
        "readiness_path": distill_dir / "training_readiness_report.json",
        "report_path": distill_dir / "PRIORITIZED_REVIEW_REPORT.md",
        "completion_path": distill_dir / "HUMAN_REVIEW_COMPLETION_REPORT.md",
        "manifest": manifest,
        "queue": queue,
        "recommendations": recs,
        "items": joined,
        "by_id": {row["image_id"]: row for row in joined},
        "batches": batches,
        "special_rulings": special_rulings,
        "existing_verified_rows": existing_rows,
    }


def apply_human_batch_decisions(
    *,
    decisions: list[dict[str, Any]],
    reviewer: str,
    confirmed_by_human: bool,
    distill_dir: Path,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist ONLY explicitly human-approved decisions, preserving existing .verified.json files by default."""
    if not confirmed_by_human:
        raise ValueError("Refusing to write decisions without explicit confirmed_by_human=True approval.")
    reviewer_clean = reviewer.strip()
    if not reviewer_clean:
        raise ValueError("A non-empty human reviewer identifier is required.")

    manifest_path = distill_dir / "dataset_manifest.json"
    eff_raw_dir = raw_dir or (distill_dir / "raw_parent_labels_mlx_v2")
    verified_dir = distill_dir / "verified_labels"
    queue_path = distill_dir / "review_queue.json"
    verified_manifest_path = distill_dir / "verified_manifest.json"
    readiness_out = distill_dir / "training_readiness_report.json"
    report_out = distill_dir / "PRIORITIZED_REVIEW_REPORT.md"
    completion_out = distill_dir / "HUMAN_REVIEW_COMPLETION_REPORT.md"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {r["image_id"]: r for r in manifest.get("images", [])}
    allowed_cids = {
        str(r["catalog_id"])
        for r in manifest.get("images", [])
        if not r.get("is_unknown") and r.get("catalog_id")
    } | {"unknown"}

    applied: list[str] = []
    overridden: list[str] = []
    preserved_skipped: list[str] = []

    for idx, dec in enumerate(decisions):
        if dec.get("explicit_approval") is not True:
            raise ValueError(f"decisions[{idx}] ({dec.get('image_id')}) lacks explicit_approval=True; aborting.")
        img_id = str(dec.get("image_id", ""))
        if img_id not in by_id:
            raise ValueError(f"decisions[{idx}] unknown image_id {img_id!r}")
        status = str(dec.get("status", ""))
        if status not in {"accepted", "corrected", "rejected"}:
            raise ValueError(f"decisions[{idx}] invalid status {status!r}")

        vpath = verified_dir / f"{img_id}.verified.json"
        allow_override = bool(dec.get("allow_override", False))
        if vpath.exists() and not allow_override:
            preserved_skipped.append(img_id)
            continue

        mrec = by_id[img_id]
        raw_objs = dec.get("verified_objects") or []
        if status in {"accepted", "corrected"}:
            if not raw_objs:
                raise ValueError(f"decisions[{idx}] ({img_id}) status={status!r} requires non-empty verified_objects.")
            validated_objs = validate_verified_objects(
                raw_objs,
                allowed_catalog_ids=allowed_cids,
                width=mrec.get("width"),
                height=mrec.get("height"),
            )
        else:
            validated_objs = []

        was_existing = vpath.exists()
        # Write individual .verified.json while deferring expensive report rebuild until end of batch.
        record_human_decision(
            image_id=img_id,
            status=status,
            verified_objects=validated_objs,
            reviewer=reviewer_clean,
            notes=str(dec.get("notes", "")),
            manifest_path=manifest_path,
            raw_labels_dir=eff_raw_dir,
            verified_dir=verified_dir,
        )
        applied.append(img_id)
        if was_existing:
            overridden.append(img_id)

    queue = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=eff_raw_dir,
        review_queue_path=queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=verified_manifest_path,
        readiness_out=readiness_out,
        report_out=report_out,
        completion_out=completion_out,
    )
    readiness = json.loads(readiness_out.read_text(encoding="utf-8"))
    return {
        "applied_count": len(applied),
        "applied_ids": applied,
        "overridden_ids": overridden,
        "preserved_skipped_count": len(preserved_skipped),
        "preserved_skipped_ids": preserved_skipped,
        "summary": queue["summary"],
        "ready_for_student_training": readiness["ready_for_student_training"],
        "blockers": readiness["blockers"],
    }


def refresh_reports_from_saved_decisions(
    *,
    distill_dir: Path,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Regenerate queue, verified_manifest, heldout_test_manifest, and readiness reports strictly from saved labels."""
    manifest_path = distill_dir / "dataset_manifest.json"
    eff_raw_dir = raw_dir or (distill_dir / "raw_parent_labels_mlx_v2")
    verified_dir = distill_dir / "verified_labels"
    queue_path = distill_dir / "review_queue.json"
    verified_manifest_path = distill_dir / "verified_manifest.json"
    readiness_out = distill_dir / "training_readiness_report.json"
    report_out = distill_dir / "PRIORITIZED_REVIEW_REPORT.md"
    completion_out = distill_dir / "HUMAN_REVIEW_COMPLETION_REPORT.md"

    queue = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=eff_raw_dir,
        review_queue_path=queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=verified_manifest_path,
        readiness_out=readiness_out,
        report_out=report_out,
        completion_out=completion_out,
    )
    readiness = json.loads(readiness_out.read_text(encoding="utf-8"))
    return {
        "summary": queue["summary"],
        "ready_for_student_training": readiness["ready_for_student_training"],
        "blockers": readiness["blockers"],
        "isolation_verification": readiness["isolation_verification"],
    }


def _print_item_card(row: dict[str, Any]) -> None:
    q = row["queue_item"]
    rec = row["ai_recommendation"] or {}
    split_tag = f"{row['split'].upper()} [ISOLATED HELD-OUT TEST]" if row["split"] == "test" else str(row["split"]).upper()
    print(
        f"\n--- #{row['batch_item_idx']} (Batch {row['batch']}) | {row['image_id']} | "
        f"{row['category_key']} [{row['risk_tier'].upper()}] | {split_tag} | saved={row['review_status']} ---"
    )
    print("Image:", q.get("image_path"))
    print("Open Images Ref:", q.get("source_target", {}).get("reference_boxes_px"))
    print("Audit Flags:", q.get("flags") or ["clean"])
    print("Parent Filtered:", [(o.get("candidate_catalog_id"), o.get("part_name"), o.get("confidence"), o.get("bbox_px")) for o in q.get("original_parent_prediction", {}).get("filtered_objects", [])])
    if rec:
        print(f"AI Recommendation: {rec.get('recommendation')} -> suggested_status={rec.get('suggested_status')}")
        print("AI Reason:", rec.get("ai_reason"))
        if rec.get("proposed_verified_objects"):
            print(
                "AI Proposed Objects:",
                [(o["candidate_catalog_id"], o["part_name"], o["bbox_px"]) for o in rec["proposed_verified_objects"]],
            )
        if rec.get("ruling_options"):
            print("Ruling Options:")
            for i, opt in enumerate(rec["ruling_options"], start=1):
                print(f"  [{i}] {opt['label']} -> status={opt['status']} objs={[(o['candidate_catalog_id'], o['bbox_px']) for o in opt['verified_objects']]}")
    if row["existing_verified"]:
        ex = row["existing_verified"]
        print(
            f"EXISTING SAVED DECISION: status={ex.get('review_status')} reviewer={ex.get('reviewer')} "
            f"at={ex.get('reviewed_at')} trail_len={len(ex.get('audit_trail', []))}"
        )
        if row["discrepancy_note"]:
            print("  WARNING:", row["discrepancy_note"])


def _run_interactive_rows(
    *,
    rows: list[dict[str, Any]],
    state: dict[str, Any],
    reviewer: str,
    include_existing: bool,
) -> None:
    manifest = state["manifest"]
    allowed_cids = {str(r["catalog_id"]) for r in manifest.get("images", []) if not r.get("is_unknown") and r.get("catalog_id")} | {"unknown"}
    pending_decisions: list[dict[str, Any]] = []

    for row in rows:
        if row["already_verified"] and not include_existing:
            continue
        _print_item_card(row)
        rec = row["ai_recommendation"] or {}
        rec_code = rec.get("recommendation", "")
        prompt_parts = []
        if rec_code in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"} and rec.get("proposed_verified_objects"):
            prompt_parts.append("[a]pprove AI suggestion")
        if rec.get("ruling_options"):
            prompt_parts.append("[1..N] pick ruling option")
        prompt_parts.extend(["[p]arent accept", "[c]orrect cid+OI refs", "[r]eject", "[s]kip", "[q]uit"])
        choice = input(" > ".join(prompt_parts) + "\nChoice > ").strip().lower()

        if choice == "q":
            break
        if choice == "s" or not choice:
            continue

        status: str | None = None
        objs: list[dict[str, Any]] = []
        notes = ""
        if choice == "a" and rec_code in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"}:
            status = rec["suggested_status"]
            objs = rec["proposed_verified_objects"]
            notes = f"Human-approved AI {rec_code}: {rec.get('ai_reason', '')}"
        elif choice.isdigit() and rec.get("ruling_options"):
            opt_idx = int(choice) - 1
            if 0 <= opt_idx < len(rec["ruling_options"]):
                opt = rec["ruling_options"][opt_idx]
                status = opt["status"]
                objs = opt["verified_objects"]
                notes = f"Human ruling ({opt['option_key']}): {opt['notes']}"
        elif choice == "p":
            status = "accepted"
            objs = row["queue_item"]["original_parent_prediction"]["filtered_objects"]
            notes = input("Accept notes (optional) > ").strip()
        elif choice == "r":
            status = "rejected"
            objs = []
            notes = input("Rejection reason > ").strip() or "Rejected by human reviewer"
        elif choice == "c":
            cid = input(f"Catalog ID ({sorted(allowed_cids)}) > ").strip()
            refs = row["queue_item"]["source_target"].get("reference_boxes_px") or []
            if refs:
                objs = [
                    {
                        "part_name": row["queue_item"]["source_target"]["class_name"],
                        "bbox_px": rb,
                        "short_description": row["queue_item"]["source_target"]["class_name"],
                        "candidate_catalog_id": cid,
                        "confidence": 1.0,
                    }
                    for rb in refs
                ]
            else:
                raise ValueError("No OI ref boxes available for quick fallback; use Streamlit JSON editor.")
            status = "corrected"
            notes = input("Correction notes > ").strip()

        if status is None:
            print("Unrecognized choice; skipping.")
            continue

        pending_decisions.append(
            {
                "image_id": row["image_id"],
                "status": status,
                "verified_objects": objs,
                "notes": notes,
                "allow_override": row["already_verified"],
                "explicit_approval": True,
            }
        )

    if not pending_decisions:
        print("No decisions queued.")
        return

    print(f"\nQueued {len(pending_decisions)} decision(s): {[d['image_id'] + ':' + d['status'] for d in pending_decisions]}")
    confirm = input("Type YES to save these verified decisions on disk > ").strip()
    if confirm != "YES":
        print("Aborted without saving.")
        return

    res = apply_human_batch_decisions(
        decisions=pending_decisions,
        reviewer=reviewer,
        confirmed_by_human=True,
        distill_dir=state["distill_dir"],
        raw_dir=state["raw_dir"],
    )
    print(json.dumps(res, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe human-in-the-loop batch review CLI")
    parser.add_argument("--distill-dir", type=Path, default=REPO_ROOT / "data" / "distill")
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--summary", action="store_true", help="Print batch, split, and ruling summary without modifying files")
    parser.add_argument("--inspect-batch", type=int, default=None, help="Inspect batch 1..15 read-only")
    parser.add_argument("--inspect-rulings", action="store_true", help="Inspect the 8 ambiguous + 4 rejected items read-only")
    parser.add_argument("--inspect-existing", action="store_true", help="Inspect existing saved verified decisions and AI discrepancies")
    parser.add_argument("--interactive-batch", type=int, default=None, help="Interactively review pending items in batch 1..15")
    parser.add_argument("--interactive-rulings", action="store_true", help="Interactively review pending ambiguous & reject items")
    parser.add_argument("--include-existing", action="store_true", help="Include already-verified items during interactive review (appends audit_trail)")
    parser.add_argument("--refresh-reports", action="store_true", help="Regenerate manifests & readiness report solely from saved .verified.json files")
    parser.add_argument("--apply-plan", type=Path, default=None, help="Apply an explicitly human-confirmed JSON plan")
    parser.add_argument("--confirm-human-approval", action="store_true", help="Required alongside --apply-plan")
    parser.add_argument("--reviewer", default="human_reviewer")
    args = parser.parse_args()

    if args.refresh_reports:
        print(json.dumps(refresh_reports_from_saved_decisions(distill_dir=args.distill_dir, raw_dir=args.raw_dir), indent=2))
        return

    if args.apply_plan is not None:
        if not args.confirm_human_approval:
            raise SystemExit("Refused: --apply-plan requires explicit --confirm-human-approval.")
        plan = json.loads(args.apply_plan.read_text(encoding="utf-8"))
        if plan.get("advisory_only"):
            raise SystemExit("Refused: cannot apply advisory AI recommendations directly; requires explicit human-approved plan.")
        if plan.get("confirmed_by_human") is not True:
            raise SystemExit("Refused: approval plan JSON must explicitly set confirmed_by_human=true.")
        res = apply_human_batch_decisions(
            decisions=list(plan.get("decisions", [])),
            reviewer=args.reviewer,
            confirmed_by_human=True,
            distill_dir=args.distill_dir,
            raw_dir=args.raw_dir,
        )
        print(json.dumps(res, indent=2))
        return

    state = load_batch_review_state(distill_dir=args.distill_dir, raw_dir=args.raw_dir)

    if args.inspect_batch is not None:
        for row in state["batches"].get(args.inspect_batch, []):
            _print_item_card(row)
        return

    if args.inspect_rulings:
        for row in state["special_rulings"]:
            _print_item_card(row)
        return

    if args.inspect_existing:
        for row in state["existing_verified_rows"]:
            _print_item_card(row)
        return

    if args.interactive_batch is not None:
        _run_interactive_rows(
            rows=state["batches"].get(args.interactive_batch, []),
            state=state,
            reviewer=args.reviewer,
            include_existing=args.include_existing,
        )
        return

    if args.interactive_rulings:
        _run_interactive_rows(
            rows=state["special_rulings"],
            state=state,
            reviewer=args.reviewer,
            include_existing=args.include_existing,
        )
        return

    # Default / --summary output
    batch_rows = []
    for b_num, rows in sorted(state["batches"].items()):
        st_cnt = Counter(r["review_status"] for r in rows)
        rec_cnt = Counter((r["ai_recommendation"] or {}).get("recommendation", "NONE") for r in rows)
        batch_rows.append(
            {
                "batch": b_num,
                "category_key": rows[0]["category_key"],
                "risk_tier": rows[0]["risk_tier"],
                "total": len(rows),
                "saved_counts": dict(st_cnt),
                "ai_recommendations": dict(rec_cnt),
            }
        )
    discrepancies = [
        {"image_id": r["image_id"], "note": r["discrepancy_note"]}
        for r in state["existing_verified_rows"]
        if r["discrepancy_note"]
    ]
    print(
        json.dumps(
            {
                "queue_summary": state["queue"].get("summary", {}),
                "ai_recommendation_counts": state["recommendations"].get("recommendation_counts", {}),
                "special_rulings_count": len(state["special_rulings"]),
                "existing_verified_count": len(state["existing_verified_rows"]),
                "existing_verified_discrepancies": discrepancies,
                "batches": batch_rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
