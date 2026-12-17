"""Unit and inference tests for Child 1 perception."""

from __future__ import annotations

import uuid
from pathlib import Path

import cv2
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child1_perception.train import convert_splits_to_yolo, export_laptop_saliency_onnx
from contracts import make_envelope
from data.prepare_dataset import load_catalog, render_bench_frame, synthesize_bench_dataset
from swarm_common.mqtt_client import InMemorySwarmBus


def test_detector_finds_one_two_and_empty_frames(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    export_laptop_saliency_onnx(model_dir)
    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops")
    assert detector.health_probe()["status"] == "ok"

    cat = load_catalog()
    # Single item
    img1, _ = render_bench_frame([cat[0]], seed=11)
    p1 = tmp_path / "one.jpg"
    cv2.imwrite(str(p1), img1)
    dets1, _ = detector.detect_and_crop(str(p1), "trace-1")
    assert len(dets1) == 1
    assert Path(dets1[0]["crop_ref"]).exists()

    # Two items
    img2, _ = render_bench_frame([cat[0], cat[2]], seed=12)
    p2 = tmp_path / "two.jpg"
    cv2.imwrite(str(p2), img2)
    dets2, _ = detector.detect_and_crop(str(p2), "trace-2")
    assert len(dets2) == 2

    # Empty scene
    img0, _ = render_bench_frame([], seed=13)
    p0 = tmp_path / "empty.jpg"
    cv2.imwrite(str(p0), img0)
    dets0, _ = detector.detect_and_crop(str(p0), "trace-3")
    assert dets0 == []


def test_service_roundtrip_and_yolo_label_export(tmp_path: Path) -> None:
    ds_info = synthesize_bench_dataset(tmp_path / "data")
    assert ds_info["counts"]["test"] > 0
    yaml_path = convert_splits_to_yolo(tmp_path / "data" / "splits", tmp_path / "yolo")
    assert yaml_path.exists()

    model_dir = tmp_path / "model"
    export_laptop_saliency_onnx(model_dir)
    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops")

    bus = InMemorySwarmBus()
    Child1Service(bus, detector)
    results = []
    bus.subscribe("swarm/c1/result", lambda _t, m: results.append(m), role="orchestrator")

    cat = load_catalog()
    img, _ = render_bench_frame([cat[0]], seed=21)
    frame_path = tmp_path / "frame.jpg"
    cv2.imwrite(str(frame_path), img)

    req = make_envelope(
        trace_id=str(uuid.uuid4()),
        producer="orchestrator",
        model_version="orch-1.0",
        payload={"frame_ref": str(frame_path), "session_id": "s1", "frame_index": 0},
        payload_schema="c1_request",
    )
    bus.publish("swarm/c1/request", req, role="orchestrator")
    assert len(results) == 1
    assert len(results[0]["payload"]["detections"]) == 1
