"""Unit and matching tests for Child 2 ONNX + FAISS pipeline."""

from __future__ import annotations

import uuid
from pathlib import Path

import cv2
from child2_matching.build_index import build_index
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child2_matching.train import export_laptop_encoder_onnx
from contracts import make_envelope
from data.prepare_dataset import (
    UNKNOWN_SPECS,
    load_catalog,
    render_bench_frame,
    synthesize_bench_dataset,
)
from swarm_common.mqtt_client import InMemorySwarmBus


def test_matcher_identifies_known_and_rejects_unknown(tmp_path: Path) -> None:
    synthesize_bench_dataset(tmp_path / "data")
    model_dir = tmp_path / "model"
    export_laptop_encoder_onnx(model_dir)
    info = build_index(
        model_dir=model_dir,
        train_split=tmp_path / "data" / "splits" / "train.json",
        val_split=tmp_path / "data" / "splits" / "val.json",
    )
    assert info["index_size"] >= 6

    matcher = Child2Matcher(model_dir=model_dir)
    assert matcher.health_probe()["status"] == "ok"

    cat = load_catalog()
    known_img, anns = render_bench_frame([cat[0]], seed=999, low_light=True)
    x1, y1, x2, y2 = anns[0]["bbox"]
    known_crop = tmp_path / "known_4471b.jpg"
    cv2.imwrite(str(known_crop), known_img[y1:y2, x1:x2])

    unk_img, u_anns = render_bench_frame([UNKNOWN_SPECS[0]], seed=998)
    ux1, uy1, ux2, uy2 = u_anns[0]["bbox"]
    unk_crop = tmp_path / "unk.jpg"
    cv2.imwrite(str(unk_crop), unk_img[uy1:uy2, ux1:ux2])

    bus = InMemorySwarmBus()
    Child2Service(bus, matcher)
    results = []
    bus.subscribe("swarm/c2/result", lambda _t, m: results.append(m), role="orchestrator")

    req = make_envelope(
        trace_id=str(uuid.uuid4()),
        producer="orchestrator",
        model_version="orch-1.0",
        payload={
            "crops": [
                {"bbox": [x1, y1, x2, y2], "class": "part", "confidence": 0.9, "crop_ref": str(known_crop)},
                {"bbox": [ux1, uy1, ux2, uy2], "class": "part", "confidence": 0.9, "crop_ref": str(unk_crop)},
            ]
        },
        payload_schema="c2_request",
    )
    bus.publish("swarm/c2/request", req, role="orchestrator")
    assert len(results) == 1
    matches = results[0]["payload"]["matches"]
    assert matches[0]["catalog_id"] == "4471-B"
    assert matches[1]["catalog_id"] == "unknown"
