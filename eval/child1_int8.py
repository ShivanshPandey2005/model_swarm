"""Stretch goal: static INT8 quantisation of Child 1 (ONNX Runtime) and the accuracy it costs.

- Calibration: the 102 human-verified *train* photos, letterboxed by the detector's own
  `letterbox_input`, so the calibration distribution matches inference exactly. Test photos are
  never used for calibration.
- Format: QDQ, per-channel symmetric INT8 weights, UINT8 activations (MinMax calibration).
- Two variants: everything INT8 ("full"), and INT8 backbone/neck with the detection head
  (`/model.23/*`: box decode, sigmoid scores, concat) left in FP32 ("head_fp32"). Full INT8 collapses
  the head's mixed-range output (pixel coordinates next to 0-1 scores) into one uint8 scale.
- All models are scored by the same `eval_child1` on the 30 held-out photos.

Writes the INT8 models to models/child1/<version>-int8[-full]/ (metadata copied, so Child1Detector loads
them unchanged) and eval/reports/child1_eval.json with every row side by side, including the 640 px
retrain experiment (v2).

Run as: python -m eval.child1_int8
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from child1_perception.detector import Child1Detector
from swarm_common.config import REPO_ROOT

TRAIN_SPLIT = REPO_ROOT / "data" / "distill" / "splits" / "train.json"
OUT_REPORT = REPO_ROOT / "eval" / "reports" / "child1_eval.json"


class _CalibrationReader:
    def __init__(self, detector: Child1Detector, image_paths: list[Path]) -> None:
        self._in_name = detector.session.get_inputs()[0].name
        self._batches = iter(
            [{self._in_name: detector.letterbox_input(cv2.imread(str(p)))[0]} for p in image_paths]
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._batches, None)


HEAD_PREFIX = "/model.23/"


def quantize_int8(fp32_dir: Path, int8_dir: Path, *, keep_head_fp32: bool) -> Path:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    int8_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(TRAIN_SPLIT.read_text(encoding="utf-8"))
    paths = [REPO_ROOT / r["image_path"] for r in records]
    with tempfile.TemporaryDirectory() as td:
        detector = Child1Detector(model_dir=fp32_dir, crops_dir=Path(td))
        prep = Path(td) / "prep.onnx"
        quant_pre_process(str(fp32_dir / "model.onnx"), str(prep), skip_symbolic_shape=True)
        exclude = (
            [n.name for n in onnx.load(str(prep)).graph.node if n.name.startswith(HEAD_PREFIX)]
            if keep_head_fp32
            else []
        )
        quantize_static(
            str(prep),
            str(int8_dir / "model.onnx"),
            _CalibrationReader(detector, paths),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QUInt8,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=exclude,
        )
    meta = json.loads((fp32_dir / "metadata.json").read_text(encoding="utf-8"))
    meta["model_version"] = int8_dir.name
    meta["precision"] = "int8_qdq_static" + ("_head_fp32" if keep_head_fp32 else "_full")
    (int8_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    log = json.loads((fp32_dir / "training_log.json").read_text(encoding="utf-8"))
    log["model_version"] = meta["model_version"]
    log["quantization"] = {"format": "QDQ", "weights": "int8 per-channel", "activations": "uint8",
                           "calibration": f"MinMax over {len(paths)} train photos",
                           "fp32_nodes": f"{len(exclude)} detection-head nodes ({HEAD_PREFIX}*)" if exclude else "none"}
    (int8_dir / "training_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    if (fp32_dir / "MODEL_CARD.md").exists():
        shutil.copy2(fp32_dir / "MODEL_CARD.md", int8_dir / "MODEL_CARD.md")
    return int8_dir / "model.onnx"


def _summary(res: dict[str, Any]) -> dict[str, Any]:
    keys = ("model_version", "train_imgsz", "train_epochs", "params", "onnx_bytes", "mAP50_oi_ref",
            "mAP50_parent", "precision", "recall", "mean_ms", "p50_ms", "p95_ms")
    return {k: res.get(k) for k in keys} | {
        "tp_fp_fn_oi": [res["vs_open_images_ref"].get(k) for k in ("tp", "fp", "fn")],
    }


def main() -> None:  # pragma: no cover
    from eval.run_child import eval_child1

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models/child1/child1-yolo26n-oi-v1")
    parser.add_argument("--experiment-dir", type=Path, default=REPO_ROOT / "models/child1/child1-yolo26n-oi-v2")
    args = parser.parse_args()

    head_dir = args.model_dir.parent / f"{args.model_dir.name}-int8"
    full_dir = args.model_dir.parent / f"{args.model_dir.name}-int8-full"
    quantize_int8(args.model_dir, head_dir, keep_head_fp32=True)
    quantize_int8(args.model_dir, full_dir, keep_head_fp32=False)
    rows = {
        "v1_fp32_320px (deployed)": _summary(eval_child1(args.model_dir)),
        "v1_int8_head_fp32": _summary(eval_child1(head_dir)),
        "v1_int8_full": _summary(eval_child1(full_dir)),
    }
    if args.experiment_dir.exists():
        rows["v2_fp32_640px (retrain experiment, not deployed)"] = _summary(eval_child1(args.experiment_dir))
    fp32, int8 = rows["v1_fp32_320px (deployed)"], rows["v1_int8_head_fp32"]
    report = {
        "test_set": "data/distill/splits/test.json (30 held-out photos)",
        "models": rows,
        "int8_head_fp32_vs_fp32": {
            "mAP50_oi_ref_delta": round(int8["mAP50_oi_ref"] - fp32["mAP50_oi_ref"], 4),
            "mAP50_parent_delta": round(int8["mAP50_parent"] - fp32["mAP50_parent"], 4),
            "size_ratio": round(fp32["onnx_bytes"] / max(int8["onnx_bytes"], 1), 2),
            "mean_ms_ratio": round(fp32["mean_ms"] / max(int8["mean_ms"], 1e-6), 2),
        },
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
