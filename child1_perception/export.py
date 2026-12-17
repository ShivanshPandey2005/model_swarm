"""Export Child 1 detector weights to ONNX (server) and TensorRT FP16 (Jetson)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from deploy.verify_models import verify_lock


def export_yolo_to_onnx(weights_path: Path, out_dir: Path, imgsz: int = 640) -> Path:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, simplify=True))
    dest = out_dir / "model.onnx"
    shutil.copy2(exported, dest)
    return dest


def build_tensorrt_engine(onnx_path: Path, engine_path: Path) -> Path:
    """Build hardware-specific FP16 TensorRT engine directly on the Jetson."""
    if shutil.which("trtexec") is None:
        raise FileNotFoundError("trtexec not found; run TensorRT export on the target Jetson")
    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--fp16",
    ]
    subprocess.run(cmd, check=True)
    return engine_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Child 1 weights to ONNX or TensorRT")
    parser.add_argument("--weights", type=Path, help="Path to trained best.pt")
    parser.add_argument("--onnx", type=Path, help="Existing ONNX path for TensorRT conversion")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tensorrt", action="store_true", help="Build FP16 TensorRT engine on Jetson")
    args = parser.parse_args()

    if args.tensorrt:
        if args.onnx is None:
            raise SystemExit("--onnx is required with --tensorrt")
        engine = build_tensorrt_engine(args.onnx, args.out_dir / "model.engine")
        print(f"Built TensorRT engine: {engine}")
        return

    if args.weights is None:
        raise SystemExit("--weights is required for ONNX export")
    onnx_out = export_yolo_to_onnx(args.weights, args.out_dir)
    verify_lock(update=True)
    print(f"Exported ONNX: {onnx_out}")


if __name__ == "__main__":
    main()
