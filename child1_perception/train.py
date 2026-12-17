"""Child 1 training pipeline: YOLO26n/s (or RF-DETR) plus laptop ONNX saliency baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper
from swarm_common.config import REPO_ROOT, resolve_repo_path


def convert_splits_to_yolo(splits_dir: Path, out_dir: Path) -> Path:
    """Write normalized YOLO .txt label files and data.yaml from session splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "val", "test"):
        split_file = splits_dir / f"{split_name}.json"
        if not split_file.exists():
            continue
        records = json.loads(split_file.read_text(encoding="utf-8"))
        lbl_dir = out_dir / "labels" / split_name
        lbl_dir.mkdir(parents=True, exist_ok=True)
        img_list_lines: list[str] = []

        for rec in records:
            w, h = float(rec["width"]), float(rec["height"])
            img_abs = resolve_repo_path(rec["image_path"])
            img_list_lines.append(str(img_abs))
            lines: list[str] = []
            for ann in rec.get("annotations", []):
                x1, y1, x2, y2 = ann["bbox"]
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{rec['frame_id']}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
        (out_dir / f"{split_name}.txt").write_text(
            "\n".join(img_list_lines) + "\n",
            encoding="utf-8",
        )

    data_yaml = {
        "path": str(out_dir),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "nc": 1,
        "names": ["part"],
    }
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def export_laptop_saliency_onnx(out_dir: Path) -> Path:
    """Build a lightweight ONNX foreground-contrast model for CPU laptop inference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 3-channel RGB -> absolute deviation from border bench background + 5x5 box smoothing.
    x_input = helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, "H", "W"])
    bg_input = helper.make_tensor_value_info("bg_rgb", TensorProto.FLOAT, [1, 3, 1, 1])
    y_output = helper.make_tensor_value_info("saliency", TensorProto.FLOAT, [1, 1, "H", "W"])

    kernel = np.full((1, 3, 5, 5), 1.0 / (3.0 * 25.0), dtype=np.float32)
    w_init = numpy_helper.from_array(kernel, name="smooth_kernel")

    sub_node = helper.make_node("Sub", ["image", "bg_rgb"], ["centered"])
    abs_node = helper.make_node("Abs", ["centered"], ["abs_diff"])
    conv_node = helper.make_node(
        "Conv",
        ["abs_diff", "smooth_kernel"],
        ["saliency"],
        pads=[2, 2, 2, 2],
    )

    graph = helper.make_graph(
        [sub_node, abs_node, conv_node],
        "child1_bench_saliency",
        [x_input, bg_input],
        [y_output],
        initializer=[w_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)

    onnx_path = out_dir / "saliency.onnx"
    onnx.save(model, str(onnx_path))
    meta = {
        "model_version": "child1-bench-v1",
        "backend": "saliency_onnx",
        "input_name": "image",
        "class_names": ["part"],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return onnx_path


def write_detector_metadata(
    out_dir: Path,
    *,
    model_version: str,
    backend: str,
    input_size: int = 640,
    class_names: list[str] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_version": model_version,
        "backend": backend,
        "input_size": input_size,
        "class_names": class_names or ["part"],
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta_path


def train_detector(
    *,
    splits_dir: Path,
    out_dir: Path,
    model_weights: str = "yolo26n.pt",
    model_family: str = "yolo26",
    epochs: int = 100,
    batch: int = 32,
    patience: int = 20,
    imgsz: int = 640,
    laptop_baseline: bool = False,
) -> dict[str, Any]:
    """Train YOLO26 (or RF-DETR) on GPU server, or export CPU baseline ONNX on laptop."""
    yolo_dir = out_dir / "yolo_dataset"
    data_yaml = convert_splits_to_yolo(splits_dir, yolo_dir)

    if laptop_baseline:
        onnx_path = export_laptop_saliency_onnx(out_dir)
        return {
            "mode": "laptop_baseline",
            "data_yaml": str(data_yaml),
            "onnx_path": str(onnx_path),
        }

    try:
        import mlflow
    except ImportError:
        mlflow = None

    if model_family == "rf_detr":
        from rfdetr import RFDETRSmall  # type: ignore[import-not-found]

        det = RFDETRSmall()
        det.train(dataset_dir=str(yolo_dir), epochs=epochs, batch_size=batch)
        write_detector_metadata(
            out_dir,
            model_version="child1-rfdetr-s-v1",
            backend="rf_detr_onnx",
            input_size=imgsz,
            class_names=["part"],
        )
        return {"mode": "rf_detr", "out_dir": str(out_dir)}

    from ultralytics import YOLO  # type: ignore[import-not-found]

    model = YOLO(model_weights)
    results = model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        project=str(out_dir),
        name="runs",
        exist_ok=True,
    )
    metrics = getattr(results, "results_dict", {})
    map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
    recall = float(metrics.get("metrics/recall(B)", 0.0))
    write_detector_metadata(
        out_dir,
        model_version=f"child1-{Path(model_weights).stem}-v1",
        backend="yolo_onnx",
        input_size=imgsz,
        class_names=["part"],
    )

    if mlflow is not None:
        with mlflow.start_run(run_name=f"child1-{model_weights}"):
            mlflow.log_params({"weights": model_weights, "epochs": epochs, "imgsz": imgsz})
            mlflow.log_metrics({"mAP50": map50, "recall": recall})

    return {
        "mode": "yolo26",
        "weights": model_weights,
        "mAP50": map50,
        "recall": recall,
        "meets_gate": map50 >= 0.90 and recall >= 0.95,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Child 1 perception detector")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models" / "child1" / "child1-bench-v1",
    )
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--family", choices=["yolo26", "rf_detr"], default="yolo26")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--laptop-baseline", action="store_true")
    args = parser.parse_args()

    res = train_detector(
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        model_weights=args.weights,
        model_family=args.family,
        epochs=args.epochs,
        batch=args.batch,
        laptop_baseline=args.laptop_baseline,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
