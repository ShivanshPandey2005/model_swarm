"""Child 2 ONNX embedding extraction and FAISS cosine-similarity matching."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import faiss
import numpy as np
import onnxruntime as ort
from swarm_common.config import REPO_ROOT


def preprocess_crop(img: np.ndarray, backend: str, input_size: int) -> np.ndarray:
    """Convert a BGR crop image to the tensor format expected by encoder.onnx."""
    resized = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if backend == "dinov2_onnx":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (rgb - mean) / std
        return np.transpose(normed, (2, 0, 1))[None, ...]

    # 6 foreground-masked, illumination-invariant channels: [chroma_r, chroma_g, chroma_b, fg_bin, signed_sil, edges].
    rgb_sum = np.maximum(rgb.sum(axis=2, keepdims=True), 1e-4)
    chroma = rgb / rgb_sum
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    bg_corner = float(
        np.median(
            np.concatenate(
                [gray[:6, :6].ravel(), gray[:6, -6:].ravel(), gray[-6:, :6].ravel(), gray[-6:, -6:].ravel()]
            )
        )
    )
    bg_rgb = np.median(
        np.concatenate(
            [rgb[:6, :6].reshape(-1, 3), rgb[:6, -6:].reshape(-1, 3), rgb[-6:, :6].reshape(-1, 3), rgb[-6:, -6:].reshape(-1, 3)]
        ),
        axis=0,
    )
    fg_diff = np.abs(rgb - bg_rgb).mean(axis=2)
    fg_thresh = max(0.02, float(fg_diff.max()) * 0.22)
    fg_bin = (fg_diff > fg_thresh).astype(np.float32)

    sil = gray - bg_corner
    sil = sil / max(float(np.std(sil)), 0.04)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(gx * gx + gy * gy)
    edges = (edges - float(edges.mean())) / max(float(edges.std()), 0.02)

    stacked = np.stack(
        [
            (chroma[..., 0] - 0.3333) * fg_bin * 2.5,
            (chroma[..., 1] - 0.3333) * fg_bin * 2.5,
            (chroma[..., 2] - 0.3333) * fg_bin * 2.5,
            (fg_bin - 0.5) * 2.0,
            sil * 0.8,
            edges * 0.8,
        ],
        axis=2,
    ).astype(np.float32)
    return np.transpose(stacked, (2, 0, 1))[None, ...]


class Child2Matcher:
    """Encodes detected crops with ONNX Runtime and matches against FAISS catalog index."""

    def __init__(self, model_dir: Path | None = None) -> None:
        default_dir = REPO_ROOT / "models" / "child2" / "child2-dinov2s-v1"
        self.model_dir = Path(model_dir or os.environ.get("SWARM_C2_MODEL_DIR", default_dir))
        meta_path = self.model_dir / "metadata.json"
        if not meta_path.exists() or not (self.model_dir / "index.faiss").exists():
            from child2_matching.build_index import build_laptop_default_index

            build_laptop_default_index(self.model_dir)

        meta = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.model_version = meta.get("model_version", "child2-dinov2s-v1")
        self.backend = meta.get("backend", "bench_onnx")
        self.input_size = int(meta.get("input_size", 64))
        self.threshold = float(meta.get("threshold", 0.90))

        self.session = ort.InferenceSession(
            str(self.model_dir / "encoder.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.index = faiss.read_index(str(self.model_dir / "index.faiss"))
        self.labels: list[str] = json.loads((self.model_dir / "labels.json").read_text(encoding="utf-8"))

    def embed_image(self, img: np.ndarray) -> np.ndarray:
        inp = preprocess_crop(img, self.backend, self.input_size)
        in_name = self.session.get_inputs()[0].name
        emb = self.session.run(None, {in_name: inp})[0].astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.maximum(norms, 1e-8)

    def health_probe(self) -> dict[str, Any]:
        ch = 3 if self.backend == "dinov2_onnx" else 6
        dummy = np.zeros((1, ch, self.input_size, self.input_size), dtype=np.float32)
        in_name = self.session.get_inputs()[0].name
        vec = self.session.run(None, {in_name: dummy})[0].astype(np.float32)
        self.index.search(vec, 1)
        return {"status": "ok", "model_version": self.model_version}

    def match_crops(self, crops: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        matches: list[dict[str, Any]] = []
        for crop in crops:
            img = cv2.imread(str(crop["crop_ref"]))
            if img is None:
                raise FileNotFoundError(f"Crop not found: {crop['crop_ref']}")
            emb = self.embed_image(img)
            sims, idxs = self.index.search(emb, 1)
            sim = float(sims[0][0])
            idx = int(idxs[0][0])
            sim_clamped = max(-1.0, min(1.0, sim))
            catalog_id = self.labels[idx] if idx >= 0 and sim_clamped >= self.threshold else "unknown"
            matches.append(
                {
                    "bbox": [float(v) for v in crop["bbox"]],
                    "catalog_id": catalog_id,
                    "similarity": round(sim_clamped, 4),
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return matches, latency_ms
