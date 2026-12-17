"""Tests for human-in-the-loop batch review workflow, strict approval guards, and Streamlit UI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from mother.distill_batch_review import (
    apply_human_batch_decisions,
    load_batch_review_state,
    validate_verified_objects,
)
from mother.distill_review import generate_review_queue, record_human_decision
from swarm_common.config import REPO_ROOT


def _seed_mini_distill_env(tmp_path: Path) -> tuple[Path, Path]:
    distill_dir = tmp_path / "distill"
    img_dir = distill_dir / "images"
    raw_dir = distill_dir / "raw_parent_labels_mlx_v2"
    verified_dir = distill_dir / "verified_labels"
    img_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    verified_dir.mkdir(parents=True)

    items = [
        ("ex1", "train", "unknown", "Camera", True, [[10.0, 10.0, 90.0, 90.0]], "CONT-BOX", "camera"),
        ("p_acc", "train", "CONT-BOX", "Box", False, [[10.0, 10.0, 100.0, 100.0]], "CONT-BOX", "box"),
        ("p_cor", "val", "IND-TIR", "Tire", False, [[15.0, 15.0, 95.0, 95.0]], "IND-WHL", "wheel"),
        ("p_amb", "train", "CONT-BTL", "Bottle", False, [[12.0, 12.0, 88.0, 88.0]], "CONT-BTL", "paint bottle"),
        ("p_rej", "train", "IND-AUT", "Auto part", False, [[5.0, 5.0, 30.0, 30.0]], "unknown", "vinyl record"),
        ("p_test", "test", "IND-WHL", "Wheel", False, [[20.0, 20.0, 85.0, 85.0]], "IND-TIR", "wheel"),
    ]
    manifest_images = []
    for img_id, sp, cid, cname, is_unk, refs, raw_cid, raw_part in items:
        ip = img_dir / f"{img_id}.jpg"
        cv2.imwrite(str(ip), np.full((128, 128, 3), 180, dtype=np.uint8))
        manifest_images.append(
            {
                "image_id": img_id,
                "image_path": str(ip),
                "width": 128,
                "height": 128,
                "split": sp,
                "catalog_id": cid,
                "class_name": cname,
                "is_unknown": is_unk,
                "license_url": "https://creativecommons.org/licenses/by/2.0/",
                "original_url": f"https://example.org/{img_id}.jpg",
                "reference_boxes_px": refs,
            }
        )
        (raw_dir / f"{img_id}.parent.json").write_text(
            json.dumps(
                {
                    "image_id": img_id,
                    "parent_model": "test-vlm",
                    "json_valid": True,
                    "error": None,
                    "raw_response_text": "{}",
                    "objects": [
                        {
                            "part_name": raw_part,
                            "short_description": raw_part,
                            "candidate_catalog_id": raw_cid,
                            "confidence": 0.95,
                            "bbox_px": refs[0],
                            "bbox_sane": True,
                            "ref_iou": 0.95,
                        }
                    ],
                    "filtered_objects": [
                        {
                            "part_name": raw_part,
                            "short_description": raw_part,
                            "candidate_catalog_id": raw_cid,
                            "confidence": 0.95,
                            "bbox_px": refs[0],
                            "bbox_sane": True,
                            "ref_iou": 0.95,
                        }
                    ],
                    "suppressed_objects": [],
                    "containment_warnings": [],
                    "best_ref_iou": 0.95,
                }
            ),
            encoding="utf-8",
        )

    (distill_dir / "dataset_manifest.json").write_text(json.dumps({"images": manifest_images}), encoding="utf-8")

    # Pre-existing verified file (must be preserved unless explicitly overridden)
    record_human_decision(
        image_id="ex1",
        status="accepted",
        verified_objects=[{"part_name": "camera", "bbox_px": [10.0, 10.0, 90.0, 90.0], "short_description": "camera", "candidate_catalog_id": "CONT-BOX", "confidence": 0.95}],
        reviewer="prior_human",
        notes="Pre-existing decision",
        manifest_path=distill_dir / "dataset_manifest.json",
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
    )

    recs = {
        "generated_at": "2026-12-17T00:00:00+00:00",
        "advisory_only": True,
        "total_items": 6,
        "recommendation_counts": {
            "SUGGEST_ACCEPT": 1,
            "SUGGEST_CORRECT": 3,
            "NEEDS_MANUAL_INSPECTION": 1,
            "SUGGEST_REJECT": 1,
        },
        "manual_ruling_queue_ids": ["p_amb", "p_rej"],
        "items": [
            {
                "batch": 1,
                "batch_item_idx": 1,
                "image_id": "ex1",
                "split": "train",
                "category_key": "unknown:Camera",
                "risk_tier": "high_risk",
                "recommendation": "SUGGEST_CORRECT",
                "suggested_status": "corrected",
                "requires_manual_ruling": False,
                "ai_reason": "Camera mislabeled CONT-BOX -> unknown.",
                "proposed_verified_objects": [{"part_name": "Camera", "bbox_px": [10.0, 10.0, 90.0, 90.0], "short_description": "camera", "candidate_catalog_id": "unknown", "confidence": 1.0}],
                "ruling_options": [],
            },
            {
                "batch": 1,
                "batch_item_idx": 2,
                "image_id": "p_acc",
                "split": "train",
                "category_key": "CONT-BOX:Box",
                "risk_tier": "standard",
                "recommendation": "SUGGEST_ACCEPT",
                "suggested_status": "accepted",
                "requires_manual_ruling": False,
                "ai_reason": "Clean box.",
                "proposed_verified_objects": [{"part_name": "box", "bbox_px": [10.0, 10.0, 100.0, 100.0], "short_description": "box", "candidate_catalog_id": "CONT-BOX", "confidence": 0.95}],
                "ruling_options": [],
            },
            {
                "batch": 1,
                "batch_item_idx": 3,
                "image_id": "p_cor",
                "split": "val",
                "category_key": "IND-TIR:Tire",
                "risk_tier": "high_risk",
                "recommendation": "SUGGEST_CORRECT",
                "suggested_status": "corrected",
                "requires_manual_ruling": False,
                "ai_reason": "Wheel mislabeled Tire -> IND-TIR.",
                "proposed_verified_objects": [{"part_name": "Tire", "bbox_px": [15.0, 15.0, 95.0, 95.0], "short_description": "car tire", "candidate_catalog_id": "IND-TIR", "confidence": 1.0}],
                "ruling_options": [],
            },
            {
                "batch": 1,
                "batch_item_idx": 4,
                "image_id": "p_amb",
                "split": "train",
                "category_key": "CONT-BTL:Bottle",
                "risk_tier": "standard",
                "recommendation": "NEEDS_MANUAL_INSPECTION",
                "suggested_status": "manual_ruling_required",
                "requires_manual_ruling": True,
                "ai_reason": "Tube vs bottle ambiguity.",
                "proposed_verified_objects": [{"part_name": "paint bottle", "bbox_px": [12.0, 12.0, 88.0, 88.0], "short_description": "paint tube", "candidate_catalog_id": "CONT-BTL", "confidence": 0.95}],
                "ruling_options": [
                    {"option_key": "accept_btl", "label": "Option A: CONT-BTL", "status": "accepted", "verified_objects": [{"part_name": "paint bottle", "bbox_px": [12.0, 12.0, 88.0, 88.0], "short_description": "paint bottle", "candidate_catalog_id": "CONT-BTL", "confidence": 0.95}], "notes": "Keep OI Bottle"},
                    {"option_key": "relabel_unk", "label": "Option B: unknown", "status": "corrected", "verified_objects": [{"part_name": "paint tube", "bbox_px": [12.0, 12.0, 88.0, 88.0], "short_description": "paint tube", "candidate_catalog_id": "unknown", "confidence": 1.0}], "notes": "Paint tube out-of-catalog"},
                ],
            },
            {
                "batch": 1,
                "batch_item_idx": 5,
                "image_id": "p_rej",
                "split": "train",
                "category_key": "IND-AUT:Auto part",
                "risk_tier": "high_risk",
                "recommendation": "SUGGEST_REJECT",
                "suggested_status": "rejected",
                "requires_manual_ruling": True,
                "ai_reason": "Off-domain vinyl LP.",
                "proposed_verified_objects": [],
                "ruling_options": [
                    {"option_key": "reject", "label": "Reject off-domain sample", "status": "rejected", "verified_objects": [], "notes": "Off-domain vinyl LP"},
                ],
            },
            {
                "batch": 1,
                "batch_item_idx": 6,
                "image_id": "p_test",
                "split": "test",
                "category_key": "IND-WHL:Wheel",
                "risk_tier": "high_risk",
                "recommendation": "SUGGEST_CORRECT",
                "suggested_status": "corrected",
                "requires_manual_ruling": False,
                "ai_reason": "Tire mislabeled Wheel -> IND-WHL.",
                "proposed_verified_objects": [{"part_name": "Wheel", "bbox_px": [20.0, 20.0, 85.0, 85.0], "short_description": "alloy wheel", "candidate_catalog_id": "IND-WHL", "confidence": 1.0}],
                "ruling_options": [],
            },
        ],
    }
    (distill_dir / "ai_review_recommendations.json").write_text(json.dumps(recs, indent=2), encoding="utf-8")

    generate_review_queue(
        manifest_path=distill_dir / "dataset_manifest.json",
        raw_labels_dir=raw_dir,
        review_queue_path=distill_dir / "review_queue.json",
        verified_dir=verified_dir,
        verified_manifest_path=distill_dir / "verified_manifest.json",
        readiness_out=distill_dir / "training_readiness_report.json",
        report_out=distill_dir / "PRIORITIZED_REVIEW_REPORT.md",
        completion_out=distill_dir / "HUMAN_REVIEW_COMPLETION_REPORT.md",
    )
    return distill_dir, raw_dir


def test_validate_verified_objects_rejects_bad_geometry_and_zero_conf() -> None:
    allowed = {"CONT-BOX", "IND-TIR", "unknown"}
    with pytest.raises(ValueError, match="invalid catalog_id"):
        validate_verified_objects([{"part_name": "x", "bbox_px": [1, 1, 10, 10], "candidate_catalog_id": "BAD"}], allowed_catalog_ids=allowed)
    with pytest.raises(ValueError, match="confidence"):
        validate_verified_objects([{"part_name": "x", "bbox_px": [1, 1, 10, 10], "candidate_catalog_id": "unknown", "confidence": 0.0}], allowed_catalog_ids=allowed)
    with pytest.raises(ValueError, match="invalid bbox geometry"):
        validate_verified_objects([{"part_name": "x", "bbox_px": [20, 10, 10, 50], "candidate_catalog_id": "CONT-BOX", "confidence": 1.0}], allowed_catalog_ids=allowed)
    with pytest.raises(ValueError, match="exceeds image width"):
        validate_verified_objects([{"part_name": "x", "bbox_px": [1, 1, 200, 50], "candidate_catalog_id": "CONT-BOX", "confidence": 1.0}], allowed_catalog_ids=allowed, width=100, height=100)


def test_batch_decisions_require_explicit_approval_preserve_existing_and_isolate_test(tmp_path: Path) -> None:
    distill_dir, raw_dir = _seed_mini_distill_env(tmp_path)
    orig_ex1_text = (distill_dir / "verified_labels" / "ex1.verified.json").read_text(encoding="utf-8")

    # Cannot commit without explicit confirmation flag
    with pytest.raises(ValueError, match="confirmed_by_human=True"):
        apply_human_batch_decisions(
            decisions=[{"image_id": "p_acc", "status": "accepted", "verified_objects": [{"part_name": "box", "bbox_px": [10, 10, 100, 100], "candidate_catalog_id": "CONT-BOX", "confidence": 0.95}], "explicit_approval": True}],
            reviewer="alice",
            confirmed_by_human=False,
            distill_dir=distill_dir,
            raw_dir=raw_dir,
        )

    # Cannot commit any item lacking explicit_approval=True
    with pytest.raises(ValueError, match="explicit_approval=True"):
        apply_human_batch_decisions(
            decisions=[{"image_id": "p_acc", "status": "accepted", "verified_objects": [{"part_name": "box", "bbox_px": [10, 10, 100, 100], "candidate_catalog_id": "CONT-BOX", "confidence": 0.95}], "explicit_approval": False}],
            reviewer="alice",
            confirmed_by_human=True,
            distill_dir=distill_dir,
            raw_dir=raw_dir,
        )

    # Apply explicitly approved batch including ex1 (allow_override=False MUST preserve ex1!) + test split p_test
    res = apply_human_batch_decisions(
        decisions=[
            {
                "image_id": "ex1",
                "status": "corrected",
                "verified_objects": [{"part_name": "Camera", "bbox_px": [10, 10, 90, 90], "candidate_catalog_id": "unknown", "confidence": 1.0}],
                "allow_override": False,
                "explicit_approval": True,
            },
            {
                "image_id": "p_acc",
                "status": "accepted",
                "verified_objects": [{"part_name": "box", "bbox_px": [10, 10, 100, 100], "candidate_catalog_id": "CONT-BOX", "confidence": 0.95}],
                "notes": "Approved box",
                "explicit_approval": True,
            },
            {
                "image_id": "p_cor",
                "status": "corrected",
                "verified_objects": [{"part_name": "Tire", "bbox_px": [15, 15, 95, 95], "candidate_catalog_id": "IND-TIR", "confidence": 1.0}],
                "notes": "Fixed tire class",
                "explicit_approval": True,
            },
            {
                "image_id": "p_test",
                "status": "corrected",
                "verified_objects": [{"part_name": "Wheel", "bbox_px": [20, 20, 85, 85], "candidate_catalog_id": "IND-WHL", "confidence": 1.0}],
                "notes": "Fixed held-out test wheel",
                "explicit_approval": True,
            },
        ],
        reviewer="alice",
        confirmed_by_human=True,
        distill_dir=distill_dir,
        raw_dir=raw_dir,
    )

    # Pre-existing ex1 was preserved byte-for-byte!
    assert res["preserved_skipped_ids"] == ["ex1"]
    assert (distill_dir / "verified_labels" / "ex1.verified.json").read_text(encoding="utf-8") == orig_ex1_text

    # Test item p_test NEVER enters verified_manifest.json training manifest
    vm = json.loads((distill_dir / "verified_manifest.json").read_text(encoding="utf-8"))
    vm_ids = {r["image_id"] for r in vm["images"]}
    assert "p_test" not in vm_ids
    assert vm_ids == {"ex1", "p_acc", "p_cor"}
    assert vm["heldout_test_verified_isolated_count"] == 1

    # Explicitly revising ex1 with allow_override=True appends to audit_trail instead of overwriting history
    res2 = apply_human_batch_decisions(
        decisions=[
            {
                "image_id": "ex1",
                "status": "corrected",
                "verified_objects": [{"part_name": "Camera", "bbox_px": [10, 10, 90, 90], "candidate_catalog_id": "unknown", "confidence": 1.0}],
                "notes": "Fixed earlier camera mistake",
                "allow_override": True,
                "explicit_approval": True,
            }
        ],
        reviewer="alice",
        confirmed_by_human=True,
        distill_dir=distill_dir,
        raw_dir=raw_dir,
    )
    assert res2["overridden_ids"] == ["ex1"]
    ex1_updated = json.loads((distill_dir / "verified_labels" / "ex1.verified.json").read_text(encoding="utf-8"))
    assert len(ex1_updated["audit_trail"]) == 2
    assert ex1_updated["audit_trail"][0]["reviewer"] == "prior_human"
    assert ex1_updated["audit_trail"][1]["reviewer"] == "alice"
    assert ex1_updated["verified_objects"][0]["candidate_catalog_id"] == "unknown"


def test_cli_refuses_applying_advisory_recommendations_directly(tmp_path: Path) -> None:
    distill_dir, _ = _seed_mini_distill_env(tmp_path)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mother.distill_batch_review",
            "--distill-dir",
            str(distill_dir),
            "--apply-plan",
            str(distill_dir / "ai_review_recommendations.json"),
            "--confirm-human-approval",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode != 0
    assert "advisory" in (proc.stderr + proc.stdout).lower()


def test_streamlit_batch_and_ruling_views_require_explicit_approval(tmp_path: Path, monkeypatch) -> None:
    from streamlit.testing.v1 import AppTest

    distill_dir, raw_dir = _seed_mini_distill_env(tmp_path)
    monkeypatch.setenv("SWARM_DISTILL_DIR", str(distill_dir))
    monkeypatch.setenv("SWARM_DISTILL_RAW_DIR", str(raw_dir))

    state = load_batch_review_state(distill_dir=distill_dir, raw_dir=raw_dir)
    assert state["by_id"]["ex1"]["discrepancy_note"] is not None

    at = AppTest.from_file(str(REPO_ROOT / "review" / "distill_app.py")).run()
    assert not at.exception

    # Switch to AI Batch Review (10/batch)
    at.radio("distill_filter_mode").set_value("AI Batch Review (10/batch)").run()
    assert not at.exception
    # Pre-existing ex1 and manual/reject items p_amb, p_rej MUST NOT expose batch checkboxes
    chk_keys = {cb.key for cb in at.checkbox}
    assert "batch_chk_p_acc" in chk_keys
    assert "batch_chk_p_cor" in chk_keys
    assert "batch_chk_ex1" not in chk_keys
    assert "batch_chk_p_amb" not in chk_keys
    assert "batch_chk_p_rej" not in chk_keys
    # Submitting with nothing checked should not write p_acc or p_cor
    at.button("batch_submit_btn").click().run()
    assert not (distill_dir / "verified_labels" / "p_acc.verified.json").exists()

    # Check only p_acc without confirmation toggle -> still blocked
    at.checkbox("batch_chk_p_acc").set_value(True).run()
    at.button("batch_submit_btn").click().run()
    assert not (distill_dir / "verified_labels" / "p_acc.verified.json").exists()

    # Confirm explicit inspection + click submit -> writes ONLY p_acc
    at.checkbox("batch_human_confirm").set_value(True).run()
    at.button("batch_submit_btn").click().run()
    assert not at.exception
    assert (distill_dir / "verified_labels" / "p_acc.verified.json").exists()
    assert not (distill_dir / "verified_labels" / "p_cor.verified.json").exists()

    # Switch to Ambiguous & Reject Rulings (12) and apply Option B on p_amb
    at.radio("distill_filter_mode").set_value("Ambiguous & Reject Rulings (12)").run()
    assert not at.exception
    at.radio("ruling_opt_p_amb").set_value(1).run()
    at.button("ruling_save_p_amb").click().run()
    assert not at.exception
    p_amb_saved = json.loads((distill_dir / "verified_labels" / "p_amb.verified.json").read_text(encoding="utf-8"))
    assert p_amb_saved["review_status"] == "corrected"
    assert p_amb_saved["verified_objects"][0]["candidate_catalog_id"] == "unknown"

    # Existing Verified (Discrepancy Check) renders cleanly without mutating files
    at.radio("distill_filter_mode").set_value("Existing Verified (Discrepancy Check)").run()
    assert not at.exception


def test_repo_ai_review_recommendations_integrity() -> None:
    recs_path = REPO_ROOT / "data" / "distill" / "ai_review_recommendations.json"
    if not recs_path.exists():
        pytest.skip("ai_review_recommendations.json not generated in workspace")
    payload = json.loads(recs_path.read_text(encoding="utf-8"))
    assert payload["advisory_only"] is True
    assert payload["total_items"] == 150
    assert payload["recommendation_counts"] == {
        "SUGGEST_ACCEPT": 61,
        "SUGGEST_CORRECT": 77,
        "NEEDS_MANUAL_INSPECTION": 8,
        "SUGGEST_REJECT": 4,
    }
    assert len(payload["manual_ruling_queue_ids"]) == 12
    for item in payload["items"]:
        if item["recommendation"] in {"SUGGEST_ACCEPT", "SUGGEST_CORRECT"}:
            assert len(item["proposed_verified_objects"]) >= 1
        else:
            assert len(item["ruling_options"]) >= 2
