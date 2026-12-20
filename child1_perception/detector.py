"""Child 1 ONNX Runtime detector supporting YOLO/RF-DETR ONNX and laptop saliency ONNX."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from swarm_common.config import REPO_ROOT
from swarm_common.ort_options import session_options

PREFERRED_ONNX_PROVIDERS: tuple[str, ...] = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)


def select_onnx_providers(
    preferred: Sequence[str] = PREFERRED_ONNX_PROVIDERS,
    available: Sequence[str] | None = None,
) -> list[str]:
    """Return ordered execution providers available on this host, falling back to CPU."""
    avail_set = set(ort.get_available_providers() if available is None else available)
    selected = [provider for provider in preferred if provider in avail_set]
    if "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    return selected


def create_onnx_session(
    onnx_path: Path,
    *,
    preferred: Sequence[str] = PREFERRED_ONNX_PROVIDERS,
    available: Sequence[str] | None = None,
    session_factory: Callable[..., Any] = ort.InferenceSession,
) -> Any:
    """Create an ONNX Runtime session trying TensorRT -> CUDA -> CPU with graceful fallback."""
    candidates = select_onnx_providers(preferred=preferred, available=available)
    last_exc: Exception | None = None
    for idx in range(len(candidates)):
        attempt = candidates[idx:]
        try:
            if session_factory is ort.InferenceSession:
                return session_factory(str(onnx_path), sess_options=session_options(), providers=attempt)
            return session_factory(str(onnx_path), providers=attempt)
        except Exception as exc:
            last_exc = exc
            continue
    if last_exc is not None:  # pragma: no cover - CPU fallback should always run last
        raise last_exc
    return session_factory(str(onnx_path), providers=["CPUExecutionProvider"])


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
        min_confidence: float | None = None,
        nms_iou_threshold: float = 0.45,
    ) -> None:
        default_dir = REPO_ROOT / "models" / "child1" / "child1-bench-v1"
        self.model_dir = Path(model_dir or os.environ.get("SWARM_C1_MODEL_DIR", default_dir))
        self.crops_dir = Path(crops_dir or os.environ.get("SWARM_CROPS_DIR", REPO_ROOT / "runtime" / "crops"))
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.nms_iou_threshold = nms_iou_threshold

        meta_path = self.model_dir / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.model_version = meta.get("model_version", "child1-bench-v1")
        self.backend = meta.get("backend", "saliency_onnx")
        self.input_size = int(meta.get("input_size", 640))
        self.preprocess = str(meta.get("preprocess", "stretch"))
        self.min_confidence = (
            float(min_confidence)
            if min_confidence is not None
            else float(meta.get("min_confidence", 0.35))
        )
        self.class_names = self._load_class_names(meta.get("class_names"))

        onnx_path = self.model_dir / ("model.onnx" if (self.model_dir / "model.onnx").exists() else "saliency.onnx")
        if not onnx_path.exists():
            from child1_perception.train import export_laptop_saliency_onnx

            onnx_path = export_laptop_saliency_onnx(self.model_dir)
            meta = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
            self.model_version = meta.get("model_version", "child1-bench-v1")
            self.backend = meta.get("backend", "saliency_onnx")
            self.input_size = int(meta.get("input_size", 640))
            self.preprocess = str(meta.get("preprocess", "stretch"))
            self.class_names = self._load_class_names(meta.get("class_names"))

        self.session = create_onnx_session(onnx_path)
        self.active_providers: list[str] = (
            list(self.session.get_providers()) if hasattr(self.session, "get_providers") else ["CPUExecutionProvider"]
        )

    @staticmethod
    def _load_class_names(raw: Any) -> dict[int, str]:
        if isinstance(raw, dict):
            return {int(k): str(v) for k, v in raw.items()}
        if isinstance(raw, list) and raw:
            return {idx: str(name) for idx, name in enumerate(raw)}
        return {0: "part"}

    def _resolve_class_name(self, cls_id: int) -> str:
        return self.class_names.get(cls_id, f"class_{cls_id}")

    def health_probe(self) -> dict[str, Any]:
        if self.backend == "saliency_onnx":
            dummy = np.zeros((1, 3, 64, 64), dtype=np.float32)
            bg = np.zeros((1, 3, 1, 1), dtype=np.float32)
            self.session.run(None, {"image": dummy, "bg_rgb": bg})
        else:
            in_name = self.session.get_inputs()[0].name
            self.session.run(
                None,
                {in_name: np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)},
            )
        return {
            "status": "ok",
            "model_version": self.model_version,
            "backend": self.backend,
            "providers": self.active_providers,
        }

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
                    "class": self._resolve_class_name(0),
                    "confidence": raw_conf,
                }
            )
        detections.sort(key=lambda d: d["bbox"][0])
        return detections

    def letterbox_input(self, img: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Letterbox a BGR frame to the model's square input; returns (NCHW float input, scale, left, top).

        Shared by inference and by INT8 calibration (eval/child1_int8.py) so both see identical inputs.
        """
        h, w = img.shape[:2]
        sz = self.input_size
        scale = min(sz / max(h, 1), sz / max(w, 1))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (sz - nw) / 2.0, (sz - nh) / 2.0
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        if canvas.shape[0] != sz or canvas.shape[1] != sz:
            canvas = cv2.resize(canvas, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.transpose(rgb, (2, 0, 1))[None, ...], scale, left, top

    def _detect_yolo_onnx(self, img: np.ndarray) -> list[dict[str, Any]]:
        h, w = img.shape[:2]
        sz = self.input_size
        if self.preprocess == "letterbox":
            inp, scale, left, top = self.letterbox_input(img)
            in_name = self.session.get_inputs()[0].name
            outputs = np.asarray(self.session.run(None, {in_name: inp})[0], dtype=np.float32)
            dets = self._decode_yolo_outputs(outputs, orig_w=sz, orig_h=sz)
            for det in dets:
                x1, y1, x2, y2 = det["bbox"]
                det["bbox"] = [
                    max(0.0, min(float(w), (x1 - left) / scale)),
                    max(0.0, min(float(h), (y1 - top) / scale)),
                    max(0.0, min(float(w), (x2 - left) / scale)),
                    max(0.0, min(float(h), (y2 - top) / scale)),
                ]
            dets.sort(key=lambda d: d["bbox"][0])
            return dets

        resized = cv2.resize(img, (sz, sz))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        in_name = self.session.get_inputs()[0].name
        outputs = np.asarray(self.session.run(None, {in_name: inp})[0], dtype=np.float32)
        return self._decode_yolo_outputs(outputs, orig_w=w, orig_h=h)

    def _decode_yolo_outputs(
        self,
        outputs: np.ndarray,
        *,
        orig_w: int,
        orig_h: int,
    ) -> list[dict[str, Any]]:
        """Decode either [1, N, 6] NMS-free outputs or [1, 4+C, N] / [1, N, 4+C] raw YOLO outputs."""
        if outputs.size == 0:
            return []

        if (outputs.ndim == 3 and outputs.shape[2] == 6) or (outputs.ndim == 2 and outputs.shape[1] == 6):
            preds = outputs[0] if outputs.ndim == 3 else outputs
            return self._decode_nms_free(preds, orig_w=orig_w, orig_h=orig_h)

        arr = outputs[0] if outputs.ndim == 3 else outputs
        if arr.ndim != 2 or max(arr.shape) < 5:
            return []
        expected_channels = 4 + len(self.class_names)
        if arr.shape[0] == expected_channels and arr.shape[1] != expected_channels:
            rows = arr.T
        elif arr.shape[1] == expected_channels and arr.shape[0] != expected_channels:
            rows = arr
        else:
            # Standard Ultralytics ONNX raw format is [4 + num_classes, num_anchors].
            rows = arr.T if arr.shape[0] < arr.shape[1] else arr
        return self._decode_raw_cxcywh(rows, orig_w=orig_w, orig_h=orig_h)

    def _decode_nms_free(
        self,
        preds: np.ndarray,
        *,
        orig_w: int,
        orig_h: int,
    ) -> list[dict[str, Any]]:
        if len(preds) == 0:
            return []
        max_coord = float(np.max(preds[:, :4])) if preds.shape[0] else 0.0
        is_normalized = max_coord <= 1.5 and self.input_size > 10
        sx = float(orig_w) if is_normalized else (orig_w / float(self.input_size))
        sy = float(orig_h) if is_normalized else (orig_h / float(self.input_size))

        dets: list[dict[str, Any]] = []
        for row in preds:
            conf = float(row[4])
            if conf < self.min_confidence:
                continue
            cls_id = int(round(float(row[5])))
            dets.append(
                {
                    "bbox": [float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy],
                    "class": self._resolve_class_name(cls_id),
                    "confidence": min(1.0, max(0.0, conf)),
                }
            )
        dets.sort(key=lambda d: d["bbox"][0])
        return dets

    def _decode_raw_cxcywh(
        self,
        rows: np.ndarray,
        *,
        orig_w: int,
        orig_h: int,
    ) -> list[dict[str, Any]]:
        if len(rows) == 0 or rows.shape[1] < 5:
            return []
        max_coord = float(np.max(rows[:, :4]))
        is_normalized = max_coord <= 1.5 and self.input_size > 10
        sx = float(orig_w) if is_normalized else (orig_w / float(self.input_size))
        sy = float(orig_h) if is_normalized else (orig_h / float(self.input_size))

        boxes_xywh: list[list[float]] = []
        scores: list[float] = []
        cls_ids: list[int] = []
        class_offset = max(orig_w, orig_h) * 2.0

        for row in rows:
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            conf = float(cls_scores[cls_id])
            if conf < self.min_confidence:
                continue
            cx, cy, bw, bh = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            # Offset box coordinates by class id so NMS suppresses overlaps per class.
            offset = cls_id * class_offset
            boxes_xywh.append([x1 + offset, y1 + offset, bw, bh])
            scores.append(min(1.0, max(0.0, conf)))
            cls_ids.append(cls_id)

        if not boxes_xywh:
            return []

        keep = cv2.dnn.NMSBoxes(
            boxes_xywh,
            scores,
            score_threshold=self.min_confidence,
            nms_threshold=self.nms_iou_threshold,
        )
        indices = np.asarray(keep).reshape(-1).tolist() if len(keep) > 0 else []
        dets: list[dict[str, Any]] = []
        for idx in indices:
            bx, by, bw, bh = boxes_xywh[idx]
            cls_id = cls_ids[idx]
            offset = cls_id * class_offset
            x1 = bx - offset
            y1 = by - offset
            dets.append(
                {
                    "bbox": [x1, y1, x1 + bw, y1 + bh],
                    "class": self._resolve_class_name(cls_id),
                    "confidence": scores[idx],
                }
            )
        dets.sort(key=lambda d: d["bbox"][0])
        return dets
