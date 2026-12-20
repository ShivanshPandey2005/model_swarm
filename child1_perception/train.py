"""Child 1 training pipeline: YOLO26n/s (or RF-DETR) plus laptop ONNX saliency baseline."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper
from swarm_common.config import REPO_ROOT, resolve_repo_path


def convert_splits_to_yolo(
    splits_dir: Path,
    out_dir: Path,
    *,
    include_test: bool = False,
) -> Path:
    """Write Ultralytics YOLO images + normalized .txt label files and data.yaml."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split_names = ("train", "val", "test") if include_test else ("train", "val")
    for split_name in split_names:
        split_file = splits_dir / f"{split_name}.json"
        if not split_file.exists():
            continue
        records = json.loads(split_file.read_text(encoding="utf-8"))
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        img_list_lines: list[str] = []

        for rec in records:
            w, h = float(rec["width"]), float(rec["height"])
            img_abs = resolve_repo_path(rec["image_path"])
            dest_img = img_dir / f"{rec['frame_id']}{img_abs.suffix or '.jpg'}"
            if img_abs.exists():
                if dest_img.exists() or dest_img.is_symlink():
                    dest_img.unlink()
                try:
                    os.symlink(img_abs, dest_img)
                except OSError:
                    shutil.copy2(img_abs, dest_img)
            img_list_lines.append(str(dest_img if dest_img.exists() else img_abs))

            lines: list[str] = []
            anns = list(rec.get("annotations", []))
            if not anns and rec.get("raw_parent_boxes_px"):
                anns = [{"bbox": b} for b in rec["raw_parent_boxes_px"]]
            for ann in anns:
                x1, y1, x2, y2 = [float(v) for v in ann["bbox"]]
                x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
                y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
                if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                    continue
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                bw = max(1e-4, min(1.0, (x2 - x1) / w))
                bh = max(1e-4, min(1.0, (y2 - y1) / h))
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{rec['frame_id']}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8",
            )
        (out_dir / f"{split_name}.txt").write_text(
            "\n".join(img_list_lines) + "\n",
            encoding="utf-8",
        )

    data_yaml: dict[str, Any] = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["part"],
    }
    if include_test and (out_dir / "images" / "test").exists():
        data_yaml["test"] = "images/test"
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
    preprocess: str = "stretch",
    min_confidence: float | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "model_version": model_version,
        "backend": backend,
        "input_size": input_size,
        "class_names": class_names or ["part"],
        "preprocess": preprocess,
    }
    if min_confidence is not None:
        meta["min_confidence"] = float(min_confidence)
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
    device: str = "cpu",
    seed: int = 42,
    laptop_baseline: bool = False,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Train YOLO26 (or RF-DETR) on parent-labeled splits, or export CPU baseline ONNX."""
    yolo_dir = out_dir / "yolo_dataset"
    data_yaml = convert_splits_to_yolo(splits_dir, yolo_dir, include_test=False)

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

    t0 = time.perf_counter()
    model = YOLO(model_weights)
    param_count = sum(int(p.numel()) for p in model.model.parameters())
    results = model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        patience=patience,
        device=device,
        workers=0,
        seed=seed,
        amp=False,
        plots=False,
        project=str(out_dir),
        name="runs",
        exist_ok=True,
    )
    train_s = round(time.perf_counter() - t0, 2)
    metrics = getattr(results, "results_dict", {})
    map50 = float(metrics.get("metrics/mAP50(B)", 0.0))
    recall = float(metrics.get("metrics/recall(B)", 0.0))
    precision = float(metrics.get("metrics/precision(B)", 0.0))

    save_dir = Path(getattr(results, "save_dir", out_dir / "runs"))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"

    exported_model = YOLO(str(best_pt)) if best_pt.exists() else model
    exported_onnx = Path(exported_model.export(format="onnx", imgsz=imgsz, simplify=False, opset=17))
    onnx_dest = out_dir / "model.onnx"
    shutil.copy2(exported_onnx, onnx_dest)
    onnx_bytes = onnx_dest.stat().st_size

    model_ver = model_version or f"child1-{Path(model_weights).stem}-oi-v1"
    write_detector_metadata(
        out_dir,
        model_version=model_ver,
        backend="yolo_onnx",
        input_size=imgsz,
        class_names=["part"],
        preprocess="letterbox",
        min_confidence=0.25,
    )

    train_log = {
        "model_version": model_ver,
        "weights_init": model_weights,
        "license": "AGPL-3.0 (Ultralytics YOLO)",
        "device": device,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "seed": seed,
        "params": param_count,
        "parent_logical_params": 2_127_532_032,
        "param_reduction_vs_parent": round(2_127_532_032 / max(param_count, 1), 2),
        "onnx_bytes": onnx_bytes,
        "train_duration_s": train_s,
        "splits_dir": str(splits_dir),
        "val_precision": round(precision, 4),
        "val_recall": round(recall, 4),
        "val_mAP50": round(map50, 4),
    }
    (out_dir / "training_log.json").write_text(json.dumps(train_log, indent=2) + "\n", encoding="utf-8")

    if mlflow is not None:
        with mlflow.start_run(run_name=f"child1-{model_weights}"):
            mlflow.log_params({"weights": model_weights, "epochs": epochs, "imgsz": imgsz})
            mlflow.log_metrics({"mAP50": map50, "recall": recall})

    return {
        "mode": "yolo26",
        "model_version": model_ver,
        "weights": model_weights,
        "params": param_count,
        "onnx_path": str(onnx_dest),
        "onnx_bytes": onnx_bytes,
        "train_duration_s": train_s,
        "mAP50": round(map50, 4),
        "recall": round(recall, 4),
        "meets_gate": map50 >= 0.90 and recall >= 0.95,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Child 1 perception detector")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "distill" / "splits")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models" / "child1" / "child1-yolo26n-oi-v1",
    )
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--family", choices=["yolo26", "rf_detr"], default="yolo26")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--model-version", default=None, help="Defaults to child1-<weights stem>-oi-v1")
    parser.add_argument("--laptop-baseline", action="store_true")
    args = parser.parse_args()

    res = train_detector(
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        model_weights=args.weights,
        model_family=args.family,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        seed=args.seed,
        patience=args.patience,
        laptop_baseline=args.laptop_baseline,
        model_version=args.model_version,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
