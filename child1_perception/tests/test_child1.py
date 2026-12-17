"""Unit and inference tests for Child 1 perception."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
import onnx
from child1_perception.detector import (
    Child1Detector,
    create_onnx_session,
    select_onnx_providers,
)
from child1_perception.service import Child1Service
from child1_perception.train import convert_splits_to_yolo, export_laptop_saliency_onnx
from contracts import make_envelope
from data.prepare_dataset import load_catalog, render_bench_frame, synthesize_bench_dataset
from onnx import TensorProto, helper, numpy_helper
from swarm_common.mqtt_client import InMemorySwarmBus


def _build_constant_yolo_onnx(out_path: Path, output_array: np.ndarray, *, input_size: int = 640) -> None:
    """Create a tiny valid ONNX graph returning a fixed detection tensor for input [1,3,H,W]."""
    x_in = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, input_size, input_size])
    y_out = helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output_array.shape))
    const_tensor = numpy_helper.from_array(output_array.astype(np.float32), name="const_dets")
    # Zero-compute dependence on input shape + constant output via Identity on constant initializer.
    const_node = helper.make_node("Constant", [], ["det_const"], value=const_tensor)
    shape_node = helper.make_node("Shape", ["images"], ["img_shape"])
    slice_const = helper.make_node("Identity", ["det_const"], ["output0"])
    _ = shape_node
    graph = helper.make_graph(
        [const_node, slice_const],
        "tiny_yolo_fixture",
        [x_in],
        [y_out],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def test_detector_finds_one_two_and_empty_frames(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    export_laptop_saliency_onnx(model_dir)
    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops")
    probe = detector.health_probe()
    assert probe["status"] == "ok"
    assert "CPUExecutionProvider" in probe["providers"]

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


def test_onnx_provider_fallback_order(tmp_path: Path) -> None:
    ordered = select_onnx_providers(
        available=["CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"]
    )
    assert ordered == ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

    only_cpu = select_onnx_providers(available=["CoreMLExecutionProvider"])
    assert only_cpu == ["CPUExecutionProvider"]

    attempts: list[list[str]] = []

    def flaky_factory(_path: str, providers: list[str]) -> str:
        attempts.append(list(providers))
        if providers[0] in {"TensorrtExecutionProvider", "CUDAExecutionProvider"}:
            raise RuntimeError(f"{providers[0]} unavailable")
        return "cpu-session"

    session = create_onnx_session(
        tmp_path / "dummy.onnx",
        available=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        session_factory=flaky_factory,
    )
    assert session == "cpu-session"
    assert attempts == [
        ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        ["CPUExecutionProvider"],
    ]


def test_yolo_nms_free_format_and_class_mapping(tmp_path: Path) -> None:
    model_dir = tmp_path / "yolo_nms_free"
    model_dir.mkdir(parents=True)
    # Shape [1, 3, 6]: [x1, y1, x2, y2, conf, cls_id] in 640x640 coordinates.
    preds = np.array(
        [
            [
                [100.0, 100.0, 220.0, 220.0, 0.92, 1.0],
                [350.0, 140.0, 480.0, 260.0, 0.84, 0.0],
                [10.0, 10.0, 50.0, 50.0, 0.12, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    _build_constant_yolo_onnx(model_dir / "model.onnx", preds, input_size=640)
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "child1-yolo26n-v1",
                "backend": "yolo_onnx",
                "input_size": 640,
                "class_names": ["bracket", "coupling"],
            }
        ),
        encoding="utf-8",
    )

    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops", min_confidence=0.35)
    assert detector.health_probe()["backend"] == "yolo_onnx"

    frame_path = tmp_path / "bench.jpg"
    cv2.imwrite(str(frame_path), np.full((480, 640, 3), 40, dtype=np.uint8))
    dets, _ = detector.detect_and_crop(str(frame_path), "trace-nms-free")

    assert len(dets) == 2
    assert dets[0]["class"] == "coupling"
    assert dets[0]["bbox"] == [100.0, 75.0, 220.0, 165.0]
    assert dets[1]["class"] == "bracket"
    assert Path(dets[0]["crop_ref"]).exists()
    assert Path(dets[1]["crop_ref"]).exists()


def test_yolo_raw_cxcywh_format_with_nms(tmp_path: Path) -> None:
    model_dir = tmp_path / "yolo_raw"
    model_dir.mkdir(parents=True)
    # Shape [1, 6, 3]: [cx, cy, w, h, cls0_score, cls1_score].
    # Anchor 0 and 1 heavily overlap on class 0 -> NMS should suppress Anchor 1; Anchor 2 is class 1.
    raw = np.array(
        [
            [
                [160.0, 162.0, 420.0],
                [160.0, 162.0, 200.0],
                [100.0, 96.0, 110.0],
                [100.0, 96.0, 110.0],
                [0.91, 0.72, 0.05],
                [0.04, 0.08, 0.88],
            ]
        ],
        dtype=np.float32,
    )
    _build_constant_yolo_onnx(model_dir / "model.onnx", raw, input_size=640)
    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "child1-yolov8n-raw",
                "backend": "yolo_onnx",
                "input_size": 640,
                "class_names": {0: "gear", 1: "spacer"},
            }
        ),
        encoding="utf-8",
    )

    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops", min_confidence=0.35)
    frame_path = tmp_path / "bench_raw.jpg"
    cv2.imwrite(str(frame_path), np.full((640, 640, 3), 40, dtype=np.uint8))
    dets, _ = detector.detect_and_crop(str(frame_path), "trace-raw")

    assert len(dets) == 2
    assert dets[0]["class"] == "gear"
    assert dets[0]["confidence"] == 0.91
    assert dets[1]["class"] == "spacer"
    assert dets[1]["confidence"] == 0.88


def test_trained_yolo26n_onnx_letterbox_loads_and_detects(tmp_path: Path) -> None:
    model_dir = Path("models/child1/child1-yolo26n-oi-v1")
    if not (model_dir / "model.onnx").exists():
        return
    detector = Child1Detector(model_dir=model_dir, crops_dir=tmp_path / "crops")
    probe = detector.health_probe()
    assert probe["status"] == "ok"
    assert probe["backend"] == "yolo_onnx"
    assert detector.preprocess == "letterbox"

    val_rec = json.loads(Path("data/distill/splits/val.json").read_text(encoding="utf-8"))[0]
    dets, lat_ms = detector.detect_and_crop(val_rec["image_path"], "trace-real-c1")
    assert lat_ms > 0.0
    for d in dets:
        assert Path(d["crop_ref"]).exists()
        assert 0.0 <= d["bbox"][0] < d["bbox"][2] <= float(val_rec["width"]) + 1.0
        assert 0.0 <= d["bbox"][1] < d["bbox"][3] <= float(val_rec["height"]) + 1.0
