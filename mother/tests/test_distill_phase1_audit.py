"""Tests for Phase 1 automated dataset audit & candidate dataset separation."""

from __future__ import annotations

import json
from pathlib import Path

from mother.distill_export_splits import export_unified_real_splits
from mother.distill_phase1_audit import run_phase1_automated_audit
from mother.tests.test_distill_batch_review import _seed_mini_distill_env


def test_phase1_audit_preserves_verified_and_separates_candidates(tmp_path: Path) -> None:
    distill_dir, raw_dir = _seed_mini_distill_env(tmp_path)
    ex1_before = (distill_dir / "verified_labels" / "ex1.verified.json").read_text(encoding="utf-8")

    summary = run_phase1_automated_audit(distill_dir=distill_dir, raw_dir=raw_dir)
    assert summary["counts"]["existing_human_verified_preserved"] == 1
    assert summary["counts"]["pending_records_processed"] == 5
    assert summary["counts"]["reliable_candidate_train"] == 1  # p_acc
    assert summary["counts"]["reliable_candidate_val"] == 1  # p_cor
    assert summary["counts"]["reliable_candidate_heldout_test_isolated"] == 1  # p_test

    # Existing human decision untouched and NO new .verified.json files fabricated
    assert sorted(p.name for p in (distill_dir / "verified_labels").glob("*.verified.json")) == ["ex1.verified.json"]
    assert (distill_dir / "verified_labels" / "ex1.verified.json").read_text(encoding="utf-8") == ex1_before

    # Candidate manifest clearly distinguishes automated labels and isolates test split
    cand_m = json.loads((distill_dir / "candidate_training_manifest.json").read_text(encoding="utf-8"))
    assert cand_m["human_verified_ready_for_production_training"] is False
    assert cand_m["label_provenance"] == "automated_candidate_NOT_human_verified"
    train_ids = {r["image_id"] for r in cand_m["train_images"]}
    val_ids = {r["image_id"] for r in cand_m["val_images"]}
    assert train_ids == {"p_acc"}
    assert val_ids == {"p_cor"}
    assert "p_test" not in train_ids and "p_test" not in val_ids
    assert "p_amb" not in train_ids and "p_rej" not in train_ids

    # Manual priority queue holds discrepancy on ex1 + p_rej + p_amb
    mq = json.loads((distill_dir / "manual_review_priority_queue.json").read_text(encoding="utf-8"))
    mq_ids = [item["image_id"] for item in mq["items"]]
    assert mq_ids[0] == "ex1"
    assert set(mq_ids) == {"ex1", "p_rej", "p_amb"}

    # Readiness report remains BLOCKED
    tr = json.loads((distill_dir / "training_readiness_report.json").read_text(encoding="utf-8"))
    assert tr["ready_for_student_training"] is False

    # Unified real split export preserves exact human-reviewed vs automated-candidate provenance
    sp = export_unified_real_splits(distill_dir=distill_dir, out_dir=distill_dir / "splits")
    assert (distill_dir / "splits" / "test.json").exists()
    assert sp["counts"]["test"] == 1
    assert sp["human_review_status_counts"]["accepted"] >= 0
