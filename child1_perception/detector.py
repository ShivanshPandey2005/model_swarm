"""Child 1 ONNX Runtime detector supporting YOLO/RF-DETR ONNX and laptop saliency ONNX."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from swarm_common.config import REPO_ROOT


@dataclass(slots=True)
class Detection:
    bbox: list[float]
    cls_name: str
    confidence: float
    crop_ref: str


class Child1Detector:
    """Runs perception inference and saves cropped detections to a shared local volume."""

    def __init__(
        self,
        model_dir: Path | None = None,
        crops_dir: Path | None = None,
        *,
        min_confidence: float = 0.35,
    ) -> None:
        default_dir = REPO_ROOT / "models" / "child1" / "child1-bench-v1"
        self.model_dir = Path(model_dir or os.environ.get("SWARM_C1_MODEL_DIR", default_dir))
        self.crops_dir = Path(crops_dir or os.environ.get("SWARM_CROPS_DIR", REPO_ROOT / "runtime" / "crops"))
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.min_confidence = min_confidence

        meta_path = self.model_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.model_version = meta.get("model_version", "child1-bench-v1")
        self.backend = meta.get("backend", "saliency_onnx")

        onnx_path = self.model_dir / ("model.onnx" if (self.model_dir / "model.onnx").exists() else "saliency.onnx")
        if not onnx_path.exists():
            from child1_perception.train import export_laptop_saliency_onnx

            onnx_path = export_laptop_saliency_onnx(self.model_dir)
            meta = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
            self.model_version = meta.get("model_version", "child1-bench-v1")
            self.backend = meta.get("backend", "saliency_onnx")

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    def health_probe(self) -> dict[str, Any]:
        dummy = np.zeros((1, 3, 64, 64), dtype=np.float32)
        if self.backend == "saliency_onnx":
            bg = np.zeros((1, 3, 1, 1), dtype=np.float32)
            self.session.run(None, {"image": dummy, "bg_rgb": bg})
        else:
            in_name = self.session.get_inputs()[0].name
            self.session.run(None, {in_name: np.zeros((1, 3, 640, 640), dtype=np.float32)})
        return {"status": "ok", "model_version": self.model_version}

    def detect_and_crop(
        self,
        frame_ref: str,
        trace_id: str,
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        img = cv2.imread(str(frame_ref))
        if img is None:
            raise FileNotFoundError(f"Frame not found: {frame_ref}")

        if self.backend == "saliency_onnx":
            raw_dets = self._detect_saliency_onnx(img)
        else:
            raw_dets = self._detect_yolo_onnx(img)

        h, w = img.shape[:2]
        out: list[dict[str, Any]] = []
        for idx, det in enumerate(raw_dets):
            if det["confidence"] < self.min_confidence:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            crop = img[y1:y2, x1:x2]
            crop_path = self.crops_dir / f"{trace_id}_c1_{idx}.jpg"
            cv2.imwrite(str(crop_path), crop)
            out.append(
                {
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "class": det["class"],
                    "confidence": round(float(det["confidence"]), 4),
                    "crop_ref": str(crop_path),
                }
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out, latency_ms

    def _detect_saliency_onnx(self, img: np.ndarray) -> list[dict[str, Any]]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Estimate flat bench background from bottom-left & bottom-right corners.
        corners = np.concatenate([rgb[-24:, :24].reshape(-1, 3), rgb[-24:, -24:].reshape(-1, 3)], axis=0)
        bg = np.median(corners, axis=0).astype(np.float32).reshape(1, 3, 1, 1)
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

        sal = self.session.run(None, {"image": tensor, "bg_rgb": bg})[0][0, 0]
        # Adapt threshold slightly in dim conditions while reflecting lower confidence.
        mean_luma = float(rgb.mean())
        thresh_val = 0.035 if mean_luma < 0.12 else 0.06
        mask = (sal > thresh_val).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[dict[str, Any]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 900.0:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            pad = 4
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(img.shape[1], x + bw + pad)
            y2 = min(img.shape[0], y + bh + pad)
            peak_sal = float(sal[y : y + bh, x : x + bw].mean())
            # Normal lighting yields > 0.85 confidence; dim or low-contrast drops into 0.55..0.75 band.
            raw_conf = min(0.98, max(0.45, 0.45 + peak_sal * 2.4))
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "class": "part",
                    "confidence": raw_conf,
                }
            )
        detections.sort(key=lambda d: d["bbox"][0])
        return detections

    def _detect_yolo_onnx(self, img: np.ndarray) -> list[dict[str, Any]]:
        h, w = img.shape[:2]
        resized = cv2.resize(img, (640, 640))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        in_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {in_name: inp})[0]
        # Support end-to-end NMS-free YOLO26 [1, N, 6] output: [x1, y1, x2, y2, conf, cls].
        preds = outputs[0] if outputs.ndim == 3 else outputs
        sx, sy = w / 640.0, h / 640.0
        dets: list[dict[str, Any]] = []
        for row in preds:
            if len(row) < 6:
                continue
            conf = float(row[4])
            if conf < self.min_confidence:
                continue
            dets.append(
                {
                    "bbox": [row[0] * sx, row[1] * sy, row[2] * sx, row[3] * sy],
                    "class": "part",
                    "confidence": min(1.0, max(0.0, conf)),
                }
            )
        return dets
