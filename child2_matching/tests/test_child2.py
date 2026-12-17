"""Unit and matching tests for Child 2 ONNX + FAISS pipeline."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path

import cv2
import faiss
import numpy as np
import onnx
import pytest
from child2_matching.build_index import build_index
from child2_matching.matcher import Child2Matcher, l2_normalize, preprocess_crop
from child2_matching.service import Child2Service
from child2_matching.train import export_laptop_encoder_onnx
from contracts import make_envelope
from data.prepare_dataset import (
    UNKNOWN_SPECS,
    load_catalog,
    render_bench_frame,
    synthesize_bench_dataset,
)
from onnx import TensorProto, helper, numpy_helper
from swarm_common.mqtt_client import InMemorySwarmBus


def _build_tiny_vision_encoder_onnx(out_path: Path, *, emb_dim: int = 16, input_size: int = 224) -> None:
    """Create a tiny valid ONNX vision encoder taking [N, 3, H, W] and outputting [N, emb_dim]."""
    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, input_size, input_size])
    y_out = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", emb_dim])

    rng = np.random.default_rng(7)
    weights = rng.normal(0.0, 0.25, size=(3, emb_dim)).astype(np.float32)
    w_init = numpy_helper.from_array(weights, name="proj_w")

    pool = helper.make_node("GlobalAveragePool", ["input"], ["pooled"])
    squeeze = helper.make_node(
        "Squeeze",
        ["pooled", "axes"],
        ["flat"],
    )
    axes_init = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="axes")
    matmul = helper.make_node("MatMul", ["flat", "proj_w"], ["raw"])
    norm = helper.make_node("LpNormalization", ["raw"], ["embedding"], axis=1, p=2)

    graph = helper.make_graph(
        [pool, squeeze, matmul, norm],
        "tiny_vision_encoder",
        [x_in],
        [y_out],
        initializer=[w_init, axes_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))


def test_matcher_identifies_known_and_rejects_unknown(tmp_path: Path) -> None:
    synthesize_bench_dataset(tmp_path / "data")
    model_dir = tmp_path / "model"
    export_laptop_encoder_onnx(model_dir, train_split=tmp_path / "data" / "splits" / "train.json")
    info = build_index(
        model_dir=model_dir,
        train_split=tmp_path / "data" / "splits" / "train.json",
        val_split=tmp_path / "data" / "splits" / "val.json",
    )
    assert info["index_size"] >= 6

    matcher = Child2Matcher(model_dir=model_dir)
    probe = matcher.health_probe()
    assert probe["status"] == "ok"
    assert probe["embedding_dim"] == 32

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


@pytest.mark.parametrize("backend_tag", ["dinov2_onnx", "siglip2_onnx"])
def test_build_index_preserves_existing_dinov2_and_siglip2_encoders(
    tmp_path: Path,
    backend_tag: str,
) -> None:
    synthesize_bench_dataset(tmp_path / "data")
    model_dir = tmp_path / f"model_{backend_tag}"
    model_dir.mkdir(parents=True)
    enc_path = model_dir / "encoder.onnx"
    _build_tiny_vision_encoder_onnx(enc_path, emb_dim=16, input_size=224)
    orig_sha = hashlib.sha256(enc_path.read_bytes()).hexdigest()

    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": f"child2-{backend_tag}-v1",
                "backend": backend_tag,
                "embedding_dim": 16,
                "input_size": 224,
            }
        ),
        encoding="utf-8",
    )

    info = build_index(
        model_dir=model_dir,
        train_split=tmp_path / "data" / "splits" / "train.json",
        val_split=tmp_path / "data" / "splits" / "val.json",
        reexport_laptop=False,
    )
    assert hashlib.sha256(enc_path.read_bytes()).hexdigest() == orig_sha
    assert info["backend"] == backend_tag
    assert info["embedding_dim"] == 16

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        build_index(
            model_dir=model_dir,
            train_split=tmp_path / "data" / "splits" / "train.json",
            reexport_laptop=True,
        )

    matcher = Child2Matcher(model_dir=model_dir)
    assert matcher.health_probe()["embedding_dim"] == 16


def test_embedding_normalization_and_index_dim_compatibility(tmp_path: Path) -> None:
    vec = l2_normalize(np.array([[3.0, 4.0, 0.0]], dtype=np.float32))
    assert np.isclose(np.linalg.norm(vec[0]), 1.0, atol=1e-6)
    zero_vec = l2_normalize(np.zeros((1, 4), dtype=np.float32))
    assert np.all(zero_vec == 0.0)

    siglip_inp = preprocess_crop(np.full((32, 32, 3), 255, dtype=np.uint8), "siglip2_onnx", 224)
    assert siglip_inp.shape == (1, 3, 224, 224)
    assert np.allclose(siglip_inp, 1.0)

    # Mismatched FAISS index dimension must raise ValueError on load.
    model_dir = tmp_path / "mismatch"
    export_laptop_encoder_onnx(model_dir)
    bad_index = faiss.IndexFlatIP(16)
    bad_index.add(np.ones((1, 16), dtype=np.float32))
    faiss.write_index(bad_index, str(model_dir / "index.faiss"))
    (model_dir / "labels.json").write_text('["4471-B"]\n', encoding="utf-8")

    with pytest.raises(ValueError, match="dimension"):
        Child2Matcher(model_dir=model_dir)


def test_threshold_cutoff_boundary(tmp_path: Path) -> None:
    model_dir = tmp_path / "boundary"
    model_dir.mkdir(parents=True)
    _build_tiny_vision_encoder_onnx(model_dir / "encoder.onnx", emb_dim=16, input_size=224)

    img_a = np.full((64, 64, 3), [180, 90, 40], dtype=np.uint8)
    img_b = np.full((64, 64, 3), [40, 180, 210], dtype=np.uint8)
    pa = tmp_path / "a.jpg"
    pb = tmp_path / "b.jpg"
    cv2.imwrite(str(pa), img_a)
    cv2.imwrite(str(pb), img_b)

    (model_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_version": "child2-dinov2-v1",
                "backend": "dinov2_onnx",
                "embedding_dim": 16,
                "input_size": 224,
                "threshold": 0.999,
            }
        ),
        encoding="utf-8",
    )
    # Build dummy index first, then replace with exact unit embedding of img_a.
    tmp_idx = faiss.IndexFlatIP(16)
    tmp_idx.add(np.eye(1, 16, dtype=np.float32))
    faiss.write_index(tmp_idx, str(model_dir / "index.faiss"))
    (model_dir / "labels.json").write_text('["4471-B"]\n', encoding="utf-8")

    matcher = Child2Matcher(model_dir=model_dir)
    emb_a = matcher.embed_image(img_a)
    real_idx = faiss.IndexFlatIP(16)
    real_idx.add(emb_a)
    matcher.index = real_idx

    matches, _ = matcher.match_crops(
        [
            {"bbox": [0, 0, 64, 64], "crop_ref": str(pa)},
            {"bbox": [0, 0, 64, 64], "crop_ref": str(pb)},
        ]
    )
    assert matches[0]["catalog_id"] == "4471-B"
    assert matches[1]["catalog_id"] == "unknown"
