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
from swarm_common.ort_options import session_options


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings along axis=1 with zero-division guard."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def preprocess_crop(img: np.ndarray, backend: str, input_size: int) -> np.ndarray:
    """Convert a BGR crop image to the tensor format expected by encoder.onnx."""
    resized = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if backend == "dinov2_onnx":
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normed = (rgb - mean) / std
        return np.transpose(normed, (2, 0, 1))[None, ...]

    if backend == "siglip2_onnx":
        normed = (rgb - 0.5) / 0.5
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
        env_dir = os.environ.get("SWARM_C2_MODEL_DIR")
        explicit_requested = model_dir is not None or bool(env_dir)
        self.model_dir = Path(model_dir or env_dir or default_dir)
        meta_path = self.model_dir / "metadata.json"
        required = (
            meta_path,
            self.model_dir / "encoder.onnx",
            self.model_dir / "index.faiss",
            self.model_dir / "labels.json",
        )
        if not all(p.exists() for p in required):
            if explicit_requested:
                raise FileNotFoundError(
                    f"Missing Child 2 model artifact(s) in explicit model_dir: {self.model_dir}"
                )
            from child2_matching.build_index import build_laptop_default_index

            build_laptop_default_index(self.model_dir)

        meta = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.model_version = meta.get("model_version", "child2-dinov2s-v1")
        self.backend = meta.get("backend", "bench_onnx")
        self.input_size = int(meta.get("input_size", 64))
        self.threshold = float(meta.get("threshold", 0.90))

        self.session = ort.InferenceSession(
            str(self.model_dir / "encoder.onnx"),
            sess_options=session_options(),
            providers=["CPUExecutionProvider"],
        )
        self.index = faiss.read_index(str(self.model_dir / "index.faiss"))
        self.labels: list[str] = json.loads((self.model_dir / "labels.json").read_text(encoding="utf-8"))

        out_shape = self.session.get_outputs()[0].shape
        model_dim = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else meta.get("embedding_dim")
        if model_dim is not None and int(model_dim) != int(self.index.d):
            raise ValueError(
                f"FAISS index dimension ({self.index.d}) does not match encoder output dimension ({model_dim})"
            )
        if len(self.labels) != int(self.index.ntotal):
            raise ValueError(
                f"labels.json length ({len(self.labels)}) does not match FAISS index size ({self.index.ntotal})"
            )

    def embed_image(self, img: np.ndarray) -> np.ndarray:
        inp = preprocess_crop(img, self.backend, self.input_size)
        in_name = self.session.get_inputs()[0].name
        emb = self.session.run(None, {in_name: inp})[0]
        return l2_normalize(emb)

    def health_probe(self) -> dict[str, Any]:
        ch = 3 if self.backend in {"dinov2_onnx", "siglip2_onnx"} else 6
        dummy = np.zeros((1, ch, self.input_size, self.input_size), dtype=np.float32)
        in_name = self.session.get_inputs()[0].name
        vec = l2_normalize(self.session.run(None, {in_name: dummy})[0])
        self.index.search(vec, 1)
        return {
            "status": "ok",
            "model_version": self.model_version,
            "backend": self.backend,
            "embedding_dim": int(self.index.d),
            "threshold": self.threshold,
        }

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
            catalog_id = self.labels[idx] if 0 <= idx < len(self.labels) and sim_clamped >= self.threshold else "unknown"
            matches.append(
                {
                    "bbox": [float(v) for v in crop["bbox"]],
                    "catalog_id": catalog_id,
                    "similarity": round(sim_clamped, 4),
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return matches, latency_ms
