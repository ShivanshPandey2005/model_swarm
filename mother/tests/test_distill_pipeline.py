"""Unit tests for Phase 1–3 knowledge-distillation pipeline fixes, dataset splits, and human review."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from data.distill_fetch import assign_stratified_splits
from jsonschema import ValidationError
from mother.distill_label import (
    _SCHEMA_VALIDATOR,
    filter_duplicate_and_subpart_objects,
)
from mother.distill_review import (
    generate_review_queue,
    load_verified_training_split,
    record_human_decision,
)


def test_parent_schema_enforces_max_items_three() -> None:
    obj = {
        "part_name": "box",
        "bbox": [10, 10, 200, 200],
        "short_description": "cardboard box",
        "candidate_catalog_id": "CONT-BOX",
        "confidence": 0.95,
    }
    valid_payload = {"image_id": "img1", "objects": [obj, obj, obj]}
    _SCHEMA_VALIDATOR.validate(valid_payload)

    too_many = {"image_id": "img1", "objects": [obj, obj, obj, obj]}
    with pytest.raises(ValidationError):
        _SCHEMA_VALIDATOR.validate(too_many)


def test_filter_duplicate_and_subpart_objects_cases() -> None:
    # Case 1: phone + screen (sub-part even at 0.99 conf) + hand (unknown cross-class overlap)
    objs = [
        {
            "part_name": "mobile phone",
            "candidate_catalog_id": "ELEC-PHN",
            "confidence": 0.98,
            "bbox_px": [294.7, 45.9, 663.4, 594.0],
        },
        {
            "part_name": "hand",
            "candidate_catalog_id": "unknown",
            "confidence": 0.95,
            "bbox_px": [10.6, 130.8, 692.2, 638.0],
        },
        {
            "part_name": "screen",
            "candidate_catalog_id": "ELEC-PHN",
            "confidence": 0.99,
            "bbox_px": [315.8, 119.9, 605.8, 504.7],
        },
    ]
    kept, suppressed, warnings = filter_duplicate_and_subpart_objects(objs)
    assert [o["part_name"] for o in kept] == ["mobile phone", "hand"]
    assert len(suppressed) == 1
    assert suppressed[0]["part_name"] == "screen"
    assert suppressed[0]["suppression"]["reason"] == "subpart_contained_same_class"
    assert any(w["warning"] == "cross_class_containment" for w in warnings)

    # Case 2: same-class duplicate box (IoU >= 0.65)
    dup_objs = [
        {
            "part_name": "helmet a",
            "candidate_catalog_id": "PPE-HLM",
            "confidence": 0.96,
            "bbox_px": [100.0, 50.0, 500.0, 450.0],
        },
        {
            "part_name": "helmet b",
            "candidate_catalog_id": "PPE-HLM",
            "confidence": 0.91,
            "bbox_px": [110.0, 55.0, 495.0, 445.0],
        },
    ]
    kept2, supp2, _ = filter_duplicate_and_subpart_objects(dup_objs)
    assert len(kept2) == 1
    assert len(supp2) == 1
    assert supp2[0]["suppression"]["reason"] == "duplicate_same_class"

    # Case 3: unknown desk containing unknown cup must NOT suppress distinct unknown object
    unk_objs = [
        {
            "part_name": "desk",
            "candidate_catalog_id": "unknown",
            "confidence": 0.95,
            "bbox_px": [0.0, 400.0, 960.0, 720.0],
        },
        {
            "part_name": "coffee cup",
            "candidate_catalog_id": "unknown",
            "confidence": 0.95,
            "bbox_px": [600.0, 450.0, 700.0, 580.0],
        },
    ]
    kept3, supp3, _ = filter_duplicate_and_subpart_objects(unk_objs)
    assert len(kept3) == 2
    assert len(supp3) == 0


def test_assign_stratified_splits_70_10_20_zero_leakage() -> None:
    records = []
    for c_idx in range(15):
        is_unk = c_idx >= 12
        cname = f"Class_{c_idx}"
        for i in range(10):
            records.append(
                {
                    "image_id": f"img_{c_idx}_{i}",
                    "is_unknown": is_unk,
                    "class_name": cname,
                    "original_url": f"https://example.org/{c_idx}_{i}.jpg",
                    "phash": hashlib.sha256(f"{c_idx}_{i}".encode()).hexdigest()[:16],
                }
            )
    split_recs, audit = assign_stratified_splits(records)
    assert len(split_recs) == 150
    assert audit["split_counts"] == {"train": 105, "val": 15, "test": 30}
    assert audit["split_percentages"] == {"train": 70.0, "val": 10.0, "test": 20.0}
    assert audit["leakage_check"] == {
        "overlapping_image_ids": 0,
        "overlapping_urls": 0,
        "near_duplicate_phash_cross_split": 0,
    }


def test_review_queue_flags_and_traceable_human_decisions(tmp_path: Path) -> None:
    manifest_path = tmp_path / "dataset_manifest.json"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    verified_dir = tmp_path / "verified"
    queue_path = tmp_path / "review_queue.json"
    v_manifest_path = tmp_path / "verified_manifest.json"

    manifest = {
        "images": [
            {
                "image_id": "clean1",
                "image_path": "images/clean1.jpg",
                "split": "train",
                "catalog_id": "CONT-BOX",
                "class_name": "Box",
                "is_unknown": False,
                "license_url": "https://creativecommons.org/licenses/by/2.0/",
                "original_url": "https://example.org/clean1.jpg",
                "reference_boxes_px": [[10, 10, 200, 200]],
            },
            {
                "image_id": "unk1",
                "image_path": "images/unk1.jpg",
                "split": "val",
                "catalog_id": "unknown",
                "class_name": "Camera",
                "is_unknown": True,
                "license_url": "https://creativecommons.org/licenses/by/2.0/",
                "original_url": "https://example.org/unk1.jpg",
                "reference_boxes_px": [[20, 20, 180, 180]],
            },
            {
                "image_id": "bad1",
                "image_path": "images/bad1.jpg",
                "split": "test",
                "catalog_id": "CONT-BTL",
                "class_name": "Bottle",
                "is_unknown": False,
                "license_url": "https://creativecommons.org/licenses/by/2.0/",
                "original_url": "https://example.org/bad1.jpg",
                "reference_boxes_px": [[30, 30, 90, 250]],
            },
        ]
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    (raw_dir / "clean1.parent.json").write_text(
        json.dumps(
            {
                "image_id": "clean1",
                "parent_model": "test-vlm",
                "json_valid": True,
                "error": None,
                "raw_response_text": "{}",
                "objects": [
                    {
                        "part_name": "box",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.96,
                        "bbox_px": [10, 10, 200, 200],
                        "bbox_sane": True,
                    }
                ],
                "filtered_objects": [
                    {
                        "part_name": "box",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.96,
                        "bbox_px": [10, 10, 200, 200],
                        "bbox_sane": True,
                    }
                ],
                "suppressed_objects": [],
                "containment_warnings": [],
                "best_ref_iou": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "unk1.parent.json").write_text(
        json.dumps(
            {
                "image_id": "unk1",
                "parent_model": "test-vlm",
                "json_valid": True,
                "error": None,
                "raw_response_text": "{}",
                "objects": [
                    {
                        "part_name": "camera lens",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.62,
                        "bbox_px": [20, 20, 180, 180],
                        "bbox_sane": True,
                    }
                ],
                "filtered_objects": [
                    {
                        "part_name": "camera lens",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.62,
                        "bbox_px": [20, 20, 180, 180],
                        "bbox_sane": True,
                    }
                ],
                "suppressed_objects": [],
                "containment_warnings": [],
                "best_ref_iou": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "bad1.parent.json").write_text(
        json.dumps(
            {
                "image_id": "bad1",
                "parent_model": "test-vlm",
                "json_valid": False,
                "error": "JSONDecodeError",
                "raw_response_text": "{truncated",
                "objects": [],
                "filtered_objects": [],
                "suppressed_objects": [],
                "containment_warnings": [],
                "best_ref_iou": 0.0,
            }
        ),
        encoding="utf-8",
    )

    q = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        review_queue_path=queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=v_manifest_path,
    )
    # Never auto-accepted!
    assert q["summary"]["accepted"] == 0
    assert q["summary"]["pending_review"] == 3
    assert q["summary"]["clean_unflagged_candidates"] == 1
    assert q["summary"]["flagged_items"] == 2
    by_id = {x["image_id"]: x for x in q["items"]}
    assert "false_known_on_unknown_source" in by_id["unk1"]["flags"]
    assert "low_confidence" in by_id["unk1"]["flags"]
    assert "invalid_or_truncated_json" in by_id["bad1"]["flags"]

    # Verified manifest starts empty (unverified labels excluded).
    vm0 = json.loads(v_manifest_path.read_text(encoding="utf-8"))
    assert vm0["verified_count"] == 0

    # Cannot accept invalid JSON directly.
    with pytest.raises(ValueError, match="invalid/truncated"):
        record_human_decision(
            image_id="bad1",
            status="accepted",
            verified_objects=[],
            reviewer="alice",
            manifest_path=manifest_path,
            raw_labels_dir=raw_dir,
            verified_dir=verified_dir,
        )

    # Record accepted, corrected, rejected with full provenance.
    record_human_decision(
        image_id="clean1",
        status="accepted",
        verified_objects=by_id["clean1"]["original_parent_prediction"]["filtered_objects"],
        reviewer="alice",
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
        review_queue_path=queue_path,
        verified_manifest_path=v_manifest_path,
    )
    record_human_decision(
        image_id="unk1",
        status="corrected",
        verified_objects=[
            {
                "part_name": "camera",
                "candidate_catalog_id": "unknown",
                "confidence": 1.0,
                "bbox_px": [20, 20, 180, 180],
            }
        ],
        reviewer="alice",
        notes="Corrected misclassified unknown camera back to unknown",
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
        review_queue_path=queue_path,
        verified_manifest_path=v_manifest_path,
    )
    record_human_decision(
        image_id="bad1",
        status="rejected",
        verified_objects=[],
        reviewer="alice",
        notes="Truncated response",
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
        review_queue_path=queue_path,
        verified_manifest_path=v_manifest_path,
    )

    q2 = json.loads(queue_path.read_text(encoding="utf-8"))
    assert q2["summary"]["accepted"] == 1
    assert q2["summary"]["corrected"] == 1
    assert q2["summary"]["rejected"] == 1
    assert q2["summary"]["pending_review"] == 0

    vm1 = json.loads(v_manifest_path.read_text(encoding="utf-8"))
    assert vm1["verified_count"] == 2  # rejected excluded
    ver_unk = json.loads((verified_dir / "unk1.verified.json").read_text(encoding="utf-8"))
    assert ver_unk["original_parent_prediction"]["raw_objects"][0]["candidate_catalog_id"] == "CONT-BOX"
    assert ver_unk["verified_objects"][0]["candidate_catalog_id"] == "unknown"


def test_distill_review_streamlit_ui_accepts_item(tmp_path: Path, monkeypatch) -> None:
    import cv2
    import numpy as np
    from streamlit.testing.v1 import AppTest
    from swarm_common.config import REPO_ROOT

    distill_dir = tmp_path / "distill"
    img_dir = distill_dir / "images"
    raw_dir = distill_dir / "raw"
    img_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    cv2.imwrite(str(img_dir / "ui1.jpg"), np.full((64, 64, 3), 200, dtype=np.uint8))

    (distill_dir / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "images": [
                    {
                        "image_id": "ui1",
                        "image_path": str(img_dir / "ui1.jpg"),
                        "split": "train",
                        "catalog_id": "CONT-BOX",
                        "class_name": "Box",
                        "is_unknown": False,
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "original_url": "https://example.org/ui1.jpg",
                        "reference_boxes_px": [[4, 4, 60, 60]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "ui1.parent.json").write_text(
        json.dumps(
            {
                "image_id": "ui1",
                "parent_model": "test-vlm",
                "json_valid": True,
                "error": None,
                "raw_response_text": "{}",
                "objects": [
                    {
                        "part_name": "box",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.96,
                        "bbox_px": [4, 4, 60, 60],
                        "bbox_sane": True,
                    }
                ],
                "filtered_objects": [
                    {
                        "part_name": "box",
                        "candidate_catalog_id": "CONT-BOX",
                        "confidence": 0.96,
                        "bbox_px": [4, 4, 60, 60],
                        "bbox_sane": True,
                    }
                ],
                "suppressed_objects": [],
                "containment_warnings": [],
                "best_ref_iou": 1.0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("SWARM_DISTILL_DIR", str(distill_dir))
    monkeypatch.setenv("SWARM_DISTILL_RAW_DIR", str(raw_dir))

    at = AppTest.from_file(str(REPO_ROOT / "review" / "distill_app.py")).run()
    assert not at.exception
    assert at.metric[0].value == "1"  # Total
    assert at.metric[1].value == "1"  # Pending
    at.radio("distill_filter_mode").set_value("All Pending").run()
    at.button("acc_ui1").click().run()
    assert not at.exception
    assert at.metric[2].value == "1"  # Accepted
    assert (distill_dir / "verified_labels" / "ui1.verified.json").exists()


def test_prioritized_queue_high_risk_order_audit_trail_and_test_isolation(tmp_path: Path) -> None:
    import cv2
    import numpy as np

    img_dir = tmp_path / "images"
    raw_dir = tmp_path / "raw"
    verified_dir = tmp_path / "verified"
    img_dir.mkdir()
    raw_dir.mkdir()
    for name in ["std_clean", "std_flag", "hr_tire_test", "hr_cam_train"]:
        cv2.imwrite(str(img_dir / f"{name}.jpg"), np.full((64, 64, 3), 120, dtype=np.uint8))

    manifest_path = tmp_path / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "image_id": "std_clean",
                        "image_path": str(img_dir / "std_clean.jpg"),
                        "width": 64,
                        "height": 64,
                        "split": "train",
                        "catalog_id": "CONT-BOX",
                        "class_name": "Box",
                        "is_unknown": False,
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "original_url": "https://example.org/1.jpg",
                        "reference_boxes_px": [[4, 4, 60, 60]],
                    },
                    {
                        "image_id": "std_flag",
                        "image_path": str(img_dir / "std_flag.jpg"),
                        "width": 64,
                        "height": 64,
                        "split": "val",
                        "catalog_id": "PPE-BOT",
                        "class_name": "Boot",
                        "is_unknown": False,
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "original_url": "https://example.org/2.jpg",
                        "reference_boxes_px": [[4, 4, 60, 60]],
                    },
                    {
                        "image_id": "hr_tire_test",
                        "image_path": str(img_dir / "hr_tire_test.jpg"),
                        "width": 64,
                        "height": 64,
                        "split": "test",
                        "catalog_id": "IND-TIR",
                        "class_name": "Tire",
                        "is_unknown": False,
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "original_url": "https://example.org/3.jpg",
                        "reference_boxes_px": [[4, 4, 60, 60]],
                    },
                    {
                        "image_id": "hr_cam_train",
                        "image_path": str(img_dir / "hr_cam_train.jpg"),
                        "width": 64,
                        "height": 64,
                        "split": "train",
                        "catalog_id": "unknown",
                        "class_name": "Camera",
                        "is_unknown": True,
                        "license_url": "https://creativecommons.org/licenses/by/2.0/",
                        "original_url": "https://example.org/4.jpg",
                        "reference_boxes_px": [[4, 4, 60, 60]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    def _write_raw(img_id: str, cid: str, conf: float = 0.96, suppressed: list[dict] | None = None) -> None:
        (raw_dir / f"{img_id}.parent.json").write_text(
            json.dumps(
                {
                    "image_id": img_id,
                    "parent_model": "test-vlm",
                    "json_valid": True,
                    "error": None,
                    "raw_response_text": f'{{"id": "{img_id}"}}',
                    "objects": [
                        {
                            "part_name": img_id,
                            "candidate_catalog_id": cid,
                            "confidence": conf,
                            "bbox_px": [4, 4, 60, 60],
                            "bbox_sane": True,
                            "ref_iou": 1.0,
                        }
                    ],
                    "filtered_objects": [
                        {
                            "part_name": img_id,
                            "candidate_catalog_id": cid,
                            "confidence": conf,
                            "bbox_px": [4, 4, 60, 60],
                            "bbox_sane": True,
                            "ref_iou": 1.0,
                        }
                    ],
                    "suppressed_objects": suppressed or [],
                    "containment_warnings": [],
                    "best_ref_iou": 1.0,
                }
            ),
            encoding="utf-8",
        )

    _write_raw("std_clean", "CONT-BOX", 0.96)
    _write_raw("std_flag", "PPE-BOT", 0.60)  # low_confidence
    _write_raw("hr_tire_test", "IND-AUT", 0.95)  # catalog_id_mismatch_vs_source on high-risk IND-TIR
    _write_raw("hr_cam_train", "ELEC-PHN", 0.95)  # false_known_on_unknown_source on high-risk unknown:Camera

    queue_path = tmp_path / "review_queue.json"
    v_manifest_path = tmp_path / "verified_manifest.json"
    readiness_path = tmp_path / "training_readiness_report.json"
    report_md_path = tmp_path / "PRIORITIZED_REVIEW_REPORT.md"

    q = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        review_queue_path=queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=v_manifest_path,
        readiness_out=readiness_path,
        report_out=report_md_path,
    )

    # All 3 flagged items come before the 1 clean item; high-risk flagged precede standard flagged.
    ordered_ids = [item["image_id"] for item in q["items"]]
    assert ordered_ids[-1] == "std_clean"
    assert set(ordered_ids[:2]) == {"hr_cam_train", "hr_tire_test"}
    assert ordered_ids[2] == "std_flag"
    assert q["items"][0]["priority_rank"] == 1
    assert "grouped_by_category" in q["summary"]
    assert "grouped_by_audit_reason" in q["summary"]

    # Held-out test item accepted into verified_labels must NEVER enter verified_manifest.json training images!
    record_human_decision(
        image_id="hr_tire_test",
        status="corrected",
        verified_objects=[{"part_name": "Tire", "candidate_catalog_id": "IND-TIR", "bbox_px": [4, 4, 60, 60], "confidence": 1.0}],
        reviewer="bob",
        notes="Corrected Tire on test split",
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
        review_queue_path=queue_path,
        verified_manifest_path=v_manifest_path,
        readiness_out=readiness_path,
        report_out=report_md_path,
    )
    vm = json.loads(v_manifest_path.read_text(encoding="utf-8"))
    assert vm["verified_count"] == 0  # test item MUST stay out of train/val training manifest!
    assert vm["heldout_test_verified_isolated_count"] == 1
    assert (tmp_path / "heldout_test_manifest.json").exists()
    assert load_verified_training_split(v_manifest_path) == []

    # Correcting train item writes audit_trail + preserves original_parent_prediction, and passes training gate.
    record_human_decision(
        image_id="hr_cam_train",
        status="corrected",
        verified_objects=[{"part_name": "Camera", "candidate_catalog_id": "unknown", "bbox_px": [4, 4, 60, 60], "confidence": 1.0}],
        reviewer="bob",
        notes="Corrected Sony DSLR to unknown",
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        verified_dir=verified_dir,
        review_queue_path=queue_path,
        verified_manifest_path=v_manifest_path,
        readiness_out=readiness_path,
        report_out=report_md_path,
    )
    ver_cam = json.loads((verified_dir / "hr_cam_train.verified.json").read_text(encoding="utf-8"))
    assert ver_cam["audit_trail"][-1]["reviewer"] == "bob"
    assert ver_cam["audit_trail"][-1]["decision"] == "corrected"
    assert ver_cam["original_parent_prediction"]["raw_objects"][0]["candidate_catalog_id"] == "ELEC-PHN"

    loaded_train = load_verified_training_split(v_manifest_path)
    assert [r["image_id"] for r in loaded_train] == ["hr_cam_train"]

    # Guardrail: attempting to train on an injected test or unverified entry raises ValueError.
    bad_vm = tmp_path / "bad_vm.json"
    bad_vm.write_text(json.dumps({"images": [{"image_id": "leak", "review_status": "accepted", "split": "test"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Isolated or invalid split"):
        load_verified_training_split(bad_vm)

    bad_vm2 = tmp_path / "bad_vm2.json"
    bad_vm2.write_text(json.dumps({"images": [{"image_id": "unv", "review_status": "pending_review", "split": "train"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unverified record"):
        load_verified_training_split(bad_vm2)

    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert readiness["ready_for_student_training"] is False  # val=0 and pending=2
    assert readiness["isolation_verification"]["test_split_in_training_manifest"] == 0
    assert readiness["per_split"]["test"]["isolated_from_training"] is True
    assert report_md_path.exists()
    assert "# Phase 3 Prioritized Human-Review & Quality-Audit Report" in report_md_path.read_text(encoding="utf-8")

    completion_md_path = tmp_path / "HUMAN_REVIEW_COMPLETION_REPORT.md"
    q_final = generate_review_queue(
        manifest_path=manifest_path,
        raw_labels_dir=raw_dir,
        review_queue_path=queue_path,
        verified_dir=verified_dir,
        verified_manifest_path=v_manifest_path,
        readiness_out=readiness_path,
        report_out=report_md_path,
        completion_out=completion_md_path,
    )
    assert q_final["summary"]["corrected"] == 2
    r_final = json.loads(readiness_path.read_text(encoding="utf-8"))
    assert r_final["decision_audit"]["verified_files_found"] == 2
    assert r_final["decision_audit"]["valid_records_with_full_provenance"] == 2
    assert r_final["decision_audit"]["missing_audit_trail_count"] == 0
    assert r_final["manifest_verification"]["verified_train_images"] == 1
    assert r_final["manifest_verification"]["heldout_test_manifest_verified_isolated"] == 1
    comp_text = completion_md_path.read_text(encoding="utf-8")
    assert "BLOCKED / NO-GO" in comp_text
    assert "Counts Per Category" in comp_text
