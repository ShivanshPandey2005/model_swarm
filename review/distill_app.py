"""Streamlit UI for Phase 3 human-in-the-loop batch verification & training-readiness audit."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
from mother.distill_batch_review import (
    apply_human_batch_decisions,
    load_batch_review_state,
    validate_verified_objects,
)
from mother.distill_review import (
    build_training_readiness_report,
    generate_review_queue,
    rebuild_verified_manifest,
    record_human_decision,
    verify_dataset_images,
)
from swarm_common.config import REPO_ROOT


def _load_rgb(image_path: Path) -> Any:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _draw_comparison_rgb(
    image_path: Path,
    parent_objs: list[dict[str, Any]],
    suppressed_objs: list[dict[str, Any]],
    ref_boxes: list[list[float]],
) -> Any:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    for rb in ref_boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in rb]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 215, 255), 2)
        cv2.putText(img, "OI_REF", (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 1)
    for s_idx, sup in enumerate(suppressed_objs):
        box = sup.get("bbox_px") or [0, 0, 0, 0]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), (60, 60, 235), 1)
        reason = (sup.get("suppression") or {}).get("reason", "suppressed")
        cv2.putText(
            img,
            f"SUP[{s_idx}]:{reason[:12]}",
            (x1 + 2, max(16, y1 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (60, 60, 235),
            1,
        )
    for idx, obj in enumerate(parent_objs):
        box = obj.get("bbox_px") or [0, 0, 0, 0]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cid = obj.get("candidate_catalog_id", "unknown")
        color = (80, 220, 100) if cid != "unknown" else (50, 165, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"[{idx}] {cid} ({obj.get('confidence', 0.0):.2f})"
        cv2.putText(img, label, (x1, min(img.shape[0] - 6, y2 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _draw_proposed_rgb(image_path: Path, proposed_objs: list[dict[str, Any]]) -> Any:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    for idx, obj in enumerate(proposed_objs):
        box = obj.get("bbox_px") or [0, 0, 0, 0]
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cid = obj.get("candidate_catalog_id", "unknown")
        color = (255, 225, 0) if cid != "unknown" else (180, 180, 180)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"FIX[{idx}] {cid}: {str(obj.get('part_name', ''))[:16]}"
        cv2.putText(img, label, (x1, min(img.shape[0] - 6, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _resolve_img_path(item: dict[str, Any], distill_dir: Path) -> Path:
    img_full = Path(item["image_path"])
    if not img_full.is_absolute():
        img_full = REPO_ROOT / img_full
    if not img_full.exists():
        img_full = distill_dir / "images" / f"{item['image_id']}.jpg"
    return img_full


def _render_single_item_view(
    *,
    st: Any,
    item: dict[str, Any],
    rec_item: dict[str, Any] | None,
    existing_verified: dict[str, Any] | None,
    allowed_cids: list[str],
    distill_dir: Path,
    manifest_path: Path,
    raw_dir: Path,
    queue_path: Path,
    verified_dir: Path,
    verified_manifest_path: Path,
    readiness_path: Path,
    report_path: Path,
    completion_path: Path,
) -> None:
    st.subheader(
        f"#{item.get('priority_rank', 1)} | {item['image_id']} | Split: {item['split']} | "
        f"Source: {item['category_key']} ({'HIGH-RISK' if item.get('risk_tier') == 'high_risk' else 'standard'})"
    )
    if item["split"] == "test":
        st.info("Held-Out Test Split: Reviewable for benchmark audit integrity, strictly isolated from training export.")
    if existing_verified is not None:
        st.warning(
            f"Already Verified on disk ({existing_verified.get('review_status')} by {existing_verified.get('reviewer')} at "
            f"{existing_verified.get('reviewed_at')} | audit_trail entries={len(existing_verified.get('audit_trail', []))}). "
            "New explicit save will append to audit_trail without erasing history."
        )
    if rec_item is not None:
        rec_code = rec_item["recommendation"]
        banner_fn = st.success if rec_code == "SUGGEST_ACCEPT" else (st.warning if rec_code == "SUGGEST_CORRECT" else st.error)
        banner_fn(f"AI Advisory Recommendation (Batch {rec_item['batch']}): {rec_code} — {rec_item['ai_reason']}")
    st.write("**Audit Flags:**", item["flags"] or ["clean_candidate"])

    img_full = _resolve_img_path(item, distill_dir)
    proposed_objs = (rec_item or {}).get("proposed_verified_objects") or item["original_parent_prediction"]["filtered_objects"]
    orig_rgb = _load_rgb(img_full)
    cmp_rgb = _draw_comparison_rgb(
        img_full,
        item["original_parent_prediction"]["filtered_objects"],
        item["original_parent_prediction"].get("suppressed_objects", []),
        item["source_target"].get("reference_boxes_px", []),
    )
    if rec_item is not None and proposed_objs:
        col_orig, col_cmp, col_prop = st.columns(3)
        prop_rgb = _draw_proposed_rgb(img_full, proposed_objs)
    else:
        col_orig, col_cmp = st.columns(2)
        col_prop = None
        prop_rgb = None

    with col_orig:
        if orig_rgb is not None:
            st.image(orig_rgb, caption=f"Original ({item['image_id']})", use_container_width=True)
    with col_cmp:
        if cmp_rgb is not None:
            st.image(
                cmp_rgb,
                caption="Green/Orange = Parent | Red = Suppressed | Yellow = OI Ref",
                use_container_width=True,
            )
    if col_prop is not None and prop_rgb is not None:
        with col_prop:
            st.image(
                prop_rgb,
                caption="Cyan = Proposed Verified Boxes (Advisory Only)",
                use_container_width=True,
            )

    col_meta, col_ctrl = st.columns([3, 2])
    with col_meta:
        st.markdown("**Parent-Predicted Objects (Filtered)**")
        st.json(item["original_parent_prediction"]["filtered_objects"])
        st.markdown("**Open Images Source Annotations (Comparison)**")
        st.json(
            {
                **item["source_target"],
                "best_ref_iou": item["original_parent_prediction"].get("best_ref_iou", 0.0),
            }
        )
        if item["original_parent_prediction"].get("suppressed_objects") or item["original_parent_prediction"].get("containment_warnings"):
            st.markdown("**Duplicate / Sub-part Suppression & Containment Warnings**")
            st.json(
                {
                    "suppressed_objects": item["original_parent_prediction"].get("suppressed_objects", []),
                    "containment_warnings": item["original_parent_prediction"].get("containment_warnings", []),
                }
            )

    with col_ctrl:
        default_cid = item["source_target"]["catalog_id"]
        idx_default = allowed_cids.index(default_cid) if default_cid in allowed_cids else len(allowed_cids) - 1
        chosen_cid = st.selectbox("Quick Fallback Catalog ID", allowed_cids, index=idx_default, key=f"cid_{item['image_id']}")
        reviewer = st.text_input("Reviewer", value="human_reviewer", key=f"rev_{item['image_id']}")
        notes = st.text_input("Notes", value="", key=f"note_{item['image_id']}")

        default_json = json.dumps(proposed_objs, indent=2)
        edited_json = st.text_area(
            "Verified Objects JSON (Editable Per-Object Catalog ID + BBoxes)",
            value=default_json,
            height=220,
            key=f"objs_json_{item['image_id']}",
        )

        if st.button("Accept Parent Prediction", key=f"acc_{item['image_id']}"):
            record_human_decision(
                image_id=item["image_id"],
                status="accepted",
                verified_objects=item["original_parent_prediction"]["filtered_objects"],
                reviewer=reviewer,
                notes=notes,
                manifest_path=manifest_path,
                raw_labels_dir=raw_dir,
                verified_dir=verified_dir,
                review_queue_path=queue_path,
                verified_manifest_path=verified_manifest_path,
                readiness_out=readiness_path,
                report_out=report_path,
                completion_out=completion_path,
            )
            st.rerun()

        if st.button("Save Correction (Edited Objects JSON)", key=f"cor_{item['image_id']}"):
            try:
                parsed_objs = json.loads(edited_json) if edited_json.strip() else []
                if not parsed_objs:
                    ref_boxes = item["source_target"].get("reference_boxes_px") or []
                    filtered = item["original_parent_prediction"]["filtered_objects"]
                    parsed_objs = (
                        [
                            {
                                "part_name": item["source_target"]["class_name"],
                                "bbox_px": rb,
                                "short_description": item["source_target"]["class_name"],
                                "candidate_catalog_id": chosen_cid,
                                "confidence": 1.0,
                            }
                            for rb in ref_boxes
                        ]
                        if ref_boxes
                        else [{**obj, "candidate_catalog_id": chosen_cid} for obj in filtered]
                    )
                validated = validate_verified_objects(
                    parsed_objs,
                    allowed_catalog_ids=set(allowed_cids),
                    width=item.get("width"),
                    height=item.get("height"),
                )
                record_human_decision(
                    image_id=item["image_id"],
                    status="corrected",
                    verified_objects=validated,
                    reviewer=reviewer,
                    notes=notes,
                    manifest_path=manifest_path,
                    raw_labels_dir=raw_dir,
                    verified_dir=verified_dir,
                    review_queue_path=queue_path,
                    verified_manifest_path=verified_manifest_path,
                    readiness_out=readiness_path,
                    report_out=report_path,
                    completion_out=completion_path,
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid corrected verified_objects: {exc}")

        if st.button("Reject Image", key=f"rej_{item['image_id']}"):
            record_human_decision(
                image_id=item["image_id"],
                status="rejected",
                verified_objects=[],
                reviewer=reviewer,
                notes=notes or "Rejected in Streamlit review",
                manifest_path=manifest_path,
                raw_labels_dir=raw_dir,
                verified_dir=verified_dir,
                review_queue_path=queue_path,
                verified_manifest_path=verified_manifest_path,
                readiness_out=readiness_path,
                report_out=report_path,
                completion_out=completion_path,
            )
            st.rerun()


def render_distill_review() -> None:
    import streamlit as st

    st.set_page_config(page_title="Model Swarm — Phase 3 Distillation Review", layout="wide")
    st.title("Phase 3: Human-in-the-Loop Distillation Batch Review & Readiness Audit")

    distill_dir = Path(os.environ.get("SWARM_DISTILL_DIR", str(REPO_ROOT / "data" / "distill")))
    manifest_path = distill_dir / "dataset_manifest.json"
    raw_dir = Path(os.environ.get("SWARM_DISTILL_RAW_DIR", str(distill_dir / "raw_parent_labels_mlx_v2")))
    queue_path = distill_dir / "review_queue.json"
    verified_dir = distill_dir / "verified_labels"
    verified_manifest_path = distill_dir / "verified_manifest.json"
    readiness_path = distill_dir / "training_readiness_report.json"
    report_path = distill_dir / "PRIORITIZED_REVIEW_REPORT.md"
    completion_path = distill_dir / "HUMAN_REVIEW_COMPLETION_REPORT.md"

    if not manifest_path.exists():
        st.error(f"Dataset manifest not found: {manifest_path}")
        return

    queue = (
        json.loads(queue_path.read_text(encoding="utf-8"))
        if queue_path.exists()
        else generate_review_queue(
            manifest_path=manifest_path,
            raw_labels_dir=raw_dir,
            review_queue_path=queue_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
            readiness_out=readiness_path,
            report_out=report_path,
            completion_out=completion_path,
        )
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified_manifest = (
        json.loads(verified_manifest_path.read_text(encoding="utf-8"))
        if verified_manifest_path.exists()
        else rebuild_verified_manifest(
            manifest_path=manifest_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
        )
    )
    readiness = (
        json.loads(readiness_path.read_text(encoding="utf-8"))
        if readiness_path.exists()
        else build_training_readiness_report(
            queue_payload=queue,
            verified_manifest_payload=verified_manifest,
            image_audit=verify_dataset_images(manifest),
        )
    )
    batch_state = load_batch_review_state(distill_dir=distill_dir, raw_dir=raw_dir)
    rec_by_id = {row["image_id"]: row["ai_recommendation"] for row in batch_state["items"] if row["ai_recommendation"]}
    existing_by_id = {row["image_id"]: row["existing_verified"] for row in batch_state["items"] if row["existing_verified"]}

    summary = queue["summary"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", summary["total_items"])
    c2.metric("Pending Review", summary["pending_review"])
    c3.metric("Accepted", summary["accepted"])
    c4.metric("Corrected", summary["corrected"])
    c5.metric("Rejected", summary["rejected"])

    if not readiness["ready_for_student_training"]:
        st.warning(
            "Student Training BLOCKED: "
            + " | ".join(readiness.get("blockers", ["Human review incomplete."]))
            + f" (Held-out test split: {readiness['isolation_verification']['heldout_test_total_count']} images isolated.)"
        )
    else:
        st.success("Student Training READY: all pending items verified and test split strictly isolated.")

    allowed_cids = sorted(
        {str(r["catalog_id"]) for r in manifest.get("images", []) if not r.get("is_unknown")}
    ) + ["unknown"]

    filter_mode = st.radio(
        "Filter Queue / Workflow Mode",
        [
            "Pending Flagged",
            "High-Risk Pending",
            "All Pending",
            "AI Batch Review (10/batch)",
            "Ambiguous & Reject Rulings (12)",
            "Existing Verified (Discrepancy Check)",
            "All Items",
        ],
        horizontal=True,
        key="distill_filter_mode",
    )

    if filter_mode == "AI Batch Review (10/batch)":
        if not batch_state["recommendations"].get("items"):
            st.info("No ai_review_recommendations.json found in distill directory.")
            return
        b_nums = sorted(batch_state["batches"].keys())
        sel_batch = st.selectbox(
            "Select Batch (High-Risk Batches 1-4 First)",
            b_nums,
            format_func=lambda b: (
                f"Batch {b} [{'HIGH-RISK' if batch_state['batches'][b][0]['risk_tier'] == 'high_risk' else 'standard'}]: "
                f"{batch_state['batches'][b][0]['category_key']} — "
                f"{sum(1 for r in batch_state['batches'][b] if r['review_status'] == 'pending_review')} pending / "
                f"{len(batch_state['batches'][b])} total"
            ),
            key="distill_batch_select",
        )
        rows = batch_state["batches"][sel_batch]
        reviewer = st.text_input("Batch Reviewer Identity", value="human_reviewer", key="batch_reviewer_input")
        st.caption(
            "All checkboxes default UNCHECKED. Pre-existing verified decisions (e.g., the 7 prior reviews) and "
            "ambiguous/reject items (NEEDS_MANUAL_INSPECTION / SUGGEST_REJECT) are locked out of batch approval so they "
            "cannot be overwritten or silently auto-accepted."
        )

        selected_decisions: list[dict[str, Any]] = []
        for row in rows:
            q_item = row["queue_item"]
            r_item = row["ai_recommendation"] or {}
            img_id = row["image_id"]
            rec_code = r_item.get("recommendation", "NONE")
            img_full = _resolve_img_path(q_item, distill_dir)
            proposed = r_item.get("proposed_verified_objects") or []

            with st.container(border=True):
                st.markdown(
                    f"**#{row['batch_item_idx']} `{img_id}`** | split=`{row['split']}`"
                    f"{' [HELD-OUT TEST - ISOLATED]' if row['split'] == 'test' else ''} "
                    f"| saved=`{row['review_status']}` | AI=`{rec_code}`"
                )
                ca, cb, cc = st.columns([1, 1, 1])
                orig_rgb = _load_rgb(img_full)
                cmp_rgb = _draw_comparison_rgb(
                    img_full,
                    q_item["original_parent_prediction"]["filtered_objects"],
                    q_item["original_parent_prediction"].get("suppressed_objects", []),
                    q_item["source_target"].get("reference_boxes_px", []),
                )
                prop_rgb = _draw_proposed_rgb(img_full, proposed) if proposed else None
                if orig_rgb is not None:
                    ca.image(orig_rgb, caption="Original", use_container_width=True)
                if cmp_rgb is not None:
                    cb.image(cmp_rgb, caption="Parent (Green) vs OI Ref (Yellow)", use_container_width=True)
                if prop_rgb is not None:
                    cc.image(prop_rgb, caption="Proposed Verified (Cyan)", use_container_width=True)

                st.write(f"**AI Reason:** {r_item.get('ai_reason', '')}")
                if proposed:
                    st.code(json.dumps(proposed, indent=2), language="json")

                if row["already_verified"]:
                    st.info(
                        f"Preserved (Already Verified as `{row['review_status']}`). "
                        + (f"Discrepancy note: {row['discrepancy_note']}" if row["discrepancy_note"] else "")
                    )
                elif rec_code in {"NEEDS_MANUAL_INSPECTION", "SUGGEST_REJECT"}:
                    st.warning(f"Requires explicit individual ruling in 'Ambiguous & Reject Rulings (12)' tab ({rec_code}).")
                elif rec_code in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"} and proposed:
                    chk = st.checkbox(
                        f"Approve AI {rec_code} ({r_item['suggested_status']}) for #{row['batch_item_idx']} `{img_id}`",
                        value=False,
                        key=f"batch_chk_{img_id}",
                    )
                    if chk:
                        selected_decisions.append(
                            {
                                "image_id": img_id,
                                "status": r_item["suggested_status"],
                                "verified_objects": proposed,
                                "notes": f"Human-approved AI {rec_code}: {r_item.get('ai_reason', '')}",
                                "allow_override": False,
                                "explicit_approval": True,
                            }
                        )

        confirm_batch = st.checkbox(
            "I confirm I have visually inspected each checked item above and explicitly approve saving them.",
            value=False,
            key="batch_human_confirm",
        )
        if st.button("Record Explicitly Checked Pending Decisions in Batch", key="batch_submit_btn"):
            if not selected_decisions:
                st.warning("No pending batch items checked.")
            elif not confirm_batch:
                st.error("Check the explicit human-verification confirmation box before saving.")
            else:
                res = apply_human_batch_decisions(
                    decisions=selected_decisions,
                    reviewer=reviewer,
                    confirmed_by_human=True,
                    distill_dir=distill_dir,
                    raw_dir=raw_dir,
                )
                st.success(f"Saved {res['applied_count']} decision(s). Preserved existing: {res['preserved_skipped_count']}.")
                st.rerun()
        return

    if filter_mode == "Ambiguous & Reject Rulings (12)":
        rulings = batch_state["special_rulings"]
        if not rulings:
            st.info("No ambiguous or reject recommendations loaded.")
            return
        r_idx = st.selectbox(
            "Select Special Ruling Item (8 Ambiguous + 4 Suggested Reject)",
            range(len(rulings)),
            format_func=lambda i: (
                f"#{rulings[i]['batch_item_idx']} [{rulings[i]['ai_recommendation']['recommendation']} | saved={rulings[i]['review_status']}] "
                f"{rulings[i]['image_id']} ({rulings[i]['category_key']} | split={rulings[i]['split']})"
            ),
            key="distill_ruling_idx",
        )
        row = rulings[r_idx]
        r_item = row["ai_recommendation"]
        q_item = row["queue_item"]
        opts = r_item.get("ruling_options") or []
        if opts:
            st.markdown("**Structured AI Ruling Options:**")
            opt_idx = st.radio(
                "Choose explicit ruling",
                range(len(opts)),
                format_func=lambda i: opts[i]["label"],
                key=f"ruling_opt_{row['image_id']}",
            )
            chosen_opt = opts[opt_idx]
            st.json(chosen_opt)
            r_rev = st.text_input("Reviewer", value="human_reviewer", key=f"ruling_rev_{row['image_id']}")
            r_notes = st.text_input("Ruling Notes", value=chosen_opt["notes"], key=f"ruling_note_{row['image_id']}")
            if st.button("Approve & Save Selected Ruling", key=f"ruling_save_{row['image_id']}"):
                record_human_decision(
                    image_id=row["image_id"],
                    status=chosen_opt["status"],
                    verified_objects=chosen_opt["verified_objects"],
                    reviewer=r_rev,
                    notes=r_notes,
                    manifest_path=manifest_path,
                    raw_labels_dir=raw_dir,
                    verified_dir=verified_dir,
                    review_queue_path=queue_path,
                    verified_manifest_path=verified_manifest_path,
                    readiness_out=readiness_path,
                    report_out=report_path,
                    completion_out=completion_path,
                )
                st.rerun()
        _render_single_item_view(
            st=st,
            item=q_item,
            rec_item=r_item,
            existing_verified=row["existing_verified"],
            allowed_cids=allowed_cids,
            distill_dir=distill_dir,
            manifest_path=manifest_path,
            raw_dir=raw_dir,
            queue_path=queue_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
            readiness_path=readiness_path,
            report_path=report_path,
            completion_path=completion_path,
        )
        return

    if filter_mode == "Existing Verified (Discrepancy Check)":
        rows = batch_state["existing_verified_rows"]
        if not rows:
            st.info("No saved .verified.json records exist yet.")
            return
        ex_idx = st.selectbox(
            "Saved Verified Records (Read-Only Audit Trail Unless Explicitly Revised)",
            range(len(rows)),
            format_func=lambda i: (
                f"#{rows[i]['batch_item_idx']} {rows[i]['image_id']} ({rows[i]['category_key']} | saved={rows[i]['review_status']}) "
                + ("⚠ AI DISCREPANCY" if rows[i]["discrepancy_note"] else "OK")
            ),
            key="distill_existing_idx",
        )
        row = rows[ex_idx]
        if row["discrepancy_note"]:
            st.warning(row["discrepancy_note"])
        st.markdown("**Saved Record & Full Append-Only Audit Trail**")
        st.json(row["existing_verified"])
        with st.expander("Explicit Revision (Preserves Prior Audit Trail)", expanded=False):
            _render_single_item_view(
                st=st,
                item=row["queue_item"],
                rec_item=row["ai_recommendation"],
                existing_verified=row["existing_verified"],
                allowed_cids=allowed_cids,
                distill_dir=distill_dir,
                manifest_path=manifest_path,
                raw_dir=raw_dir,
                queue_path=queue_path,
                verified_dir=verified_dir,
                verified_manifest_path=verified_manifest_path,
                readiness_path=readiness_path,
                report_path=report_path,
                completion_path=completion_path,
            )
        return

    items = queue["items"]
    if filter_mode == "Pending Flagged":
        items = [x for x in items if x["review_status"] == "pending_review" and x["needs_attention"]]
    elif filter_mode == "High-Risk Pending":
        items = [x for x in items if x["review_status"] == "pending_review" and x.get("risk_tier") == "high_risk"]
    elif filter_mode == "All Pending":
        items = [x for x in items if x["review_status"] == "pending_review"]

    col_f1, col_f2 = st.columns(2)
    cats = ["ALL"] + sorted({x["category_key"] for x in items})
    flags_avail = ["ALL"] + sorted({fl for x in items for fl in x["flags"]})
    sel_cat = col_f1.selectbox("Group Filter: Category", cats, key="distill_filter_category")
    sel_flag = col_f2.selectbox("Group Filter: Audit Flag", flags_avail, key="distill_filter_flag")

    if sel_cat != "ALL":
        items = [x for x in items if x["category_key"] == sel_cat]
    if sel_flag != "ALL":
        items = [x for x in items if sel_flag in x["flags"]]

    if not items:
        st.success("No matching items in the queue for this filter.")
    else:
        labels = [
            f"#{x.get('priority_rank', idx + 1)} [{'HIGH-RISK' if x.get('risk_tier') == 'high_risk' else 'std'} | "
            f"{'FLAGGED' if x['needs_attention'] else 'CLEAN'}] {x['image_id']} ({x['category_key']} | split={x['split']})"
            for idx, x in enumerate(items)
        ]
        chosen_idx = st.selectbox(
            "Prioritized Queue Item",
            range(len(items)),
            format_func=lambda i: labels[i],
            key="distill_selected_idx",
        )
        item = items[chosen_idx]
        _render_single_item_view(
            st=st,
            item=item,
            rec_item=rec_by_id.get(item["image_id"]),
            existing_verified=existing_by_id.get(item["image_id"]),
            allowed_cids=allowed_cids,
            distill_dir=distill_dir,
            manifest_path=manifest_path,
            raw_dir=raw_dir,
            queue_path=queue_path,
            verified_dir=verified_dir,
            verified_manifest_path=verified_manifest_path,
            readiness_path=readiness_path,
            report_path=report_path,
            completion_path=completion_path,
        )

    with st.expander("Training Readiness Report (Per-Category & Per-Split, Held-Out Test Isolated)", expanded=False):
        st.json(readiness)


if __name__ == "__main__":
    render_distill_review()
