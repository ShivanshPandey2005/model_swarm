"""Tests for the Model Demo tab: trained Child 1/2 + policy Child 3 on held-out photos."""

from __future__ import annotations

from pathlib import Path

from review.model_demo import (
    annotate_image,
    detection_rows,
    explain_reason,
    load_demo_records,
    record_label,
    run_demo_frame,
    webcam_record,
)
from streamlit.testing.v1 import AppTest
from swarm_common.config import REPO_ROOT


def _first(records: list[dict], *, unknown: bool) -> dict:
    return next(r for r in records if bool(r["is_unknown"]) is unknown)


def test_demo_records_are_the_30_held_out_photos() -> None:
    records = load_demo_records()
    assert len(records) == 30
    assert all((REPO_ROOT / r["image_path"]).exists() for r in records)


def test_run_demo_frame_policy_on_every_held_out_photo(tmp_path: Path) -> None:
    allowed = {"log", "alert", "escalate", "ignore"}
    for rec in load_demo_records():
        result = run_demo_frame(rec, backend="policy", work_dir=tmp_path)
        assert result["action"] in allowed, (rec["frame_id"], result["reason"])
        assert not result["reason"].startswith("persistence_wait"), rec["frame_id"]
        assert result["frames_used"] <= result["frames_needed"]
        assert explain_reason(result["reason"])
        if result["c3"] is not None:
            assert result["c3"]["decision"]["action"] == result["action"]


def test_unknown_photo_is_never_logged_as_a_known_part(tmp_path: Path) -> None:
    rec = _first(load_demo_records(), unknown=True)
    result = run_demo_frame(rec, backend="policy", work_dir=tmp_path)
    assert result["action"] in {"escalate", "ignore"}


def test_detection_rows_and_annotation_match_child1_output(tmp_path: Path) -> None:
    rec = _first(load_demo_records(), unknown=False)
    result = run_demo_frame(rec, backend="policy", work_dir=tmp_path)
    rows = detection_rows(result)
    n_dets = len((result["c1"] or {}).get("detections", []))
    assert len(rows) == n_dets
    img = annotate_image(result)
    assert img.shape[0] == rec["height"] and img.shape[1] == rec["width"] and img.shape[2] == 3


def test_webcam_snapshot_runs_through_the_swarm(tmp_path: Path) -> None:
    import pytest

    known = _first(load_demo_records(), unknown=False)
    jpeg = (REPO_ROOT / known["image_path"]).read_bytes()
    rec = webcam_record(jpeg, tmp_path)
    assert Path(rec["image_path"]).exists() and rec["gt_catalog_id"] is None
    assert (rec["width"], rec["height"]) == (known["width"], known["height"])
    assert "no ground truth" in record_label(rec)
    result = run_demo_frame(rec, backend="policy", work_dir=tmp_path)
    assert result["action"] in {"log", "alert", "escalate", "ignore"}
    assert annotate_image(result).shape[:2] == (rec["height"], rec["width"])
    with pytest.raises(ValueError):
        webcam_record(b"not an image", tmp_path)


def test_model_demo_tab_runs_in_app(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SWARM_DB_DSN", str(tmp_path / "ui.db"))
    monkeypatch.setenv("SWARM_FEEDBACK_DIR", str(tmp_path / "fb"))
    at = AppTest.from_file(str(REPO_ROOT / "review" / "app.py"), default_timeout=120).run()
    at.radio("active_view").set_value("Model Demo").run()
    assert not at.exception
    at.radio("demo_backend").set_value("policy").run()
    at.button("demo_run").click().run()
    assert not at.exception
    assert any(m.label == "Ground truth" for m in at.metric)
