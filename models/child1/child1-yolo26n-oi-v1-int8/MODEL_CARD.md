# Model Card: `child1-yolo26n-oi-v1` (Trained CPU Detector)

## Summary

- **Model Version:** `child1-yolo26n-oi-v1`
- **Base Weights & Architecture:** Ultralytics `yolo26n.pt` (`2,572,280` raw / `2,389,735` fused parameters — **`827.1x` fewer parameters** than `mlx-community/Qwen3-VL-2B-Instruct-4bit` `2.13B`-param parent)
- **License:** `AGPL-3.0 (Ultralytics YOLO)` — requires enterprise license or swap to Apache-2.0 `RF-DETR` prior to proprietary redistribution
- **Runtime Export:** `model.onnx` (`9,680,288` bytes = `9.23 MiB`, opset 17 FP32, `input_size=320`, `preprocess=letterbox`, `min_confidence=0.25`)

## Training Provenance (Strict Anti-Leakage)

- **Splits Used:** `data/distill/splits/train.json` (`104` images) and `data/distill/splits/val.json` (`15` images) from Open Images V7 CC-BY 2.0 real photographs with Parent VLM (`Qwen3-VL-2B-Instruct-4bit`) + candidate/human boxes.
- **Held-Out Test Isolation:** `data/distill/splits/test.json` (`30` images: `24` known, `6` unknown) was strictly excluded from YOLO dataset YAML generation and training (`include_test=False`).
- **Hardware & Time Box:** Apple A18 Pro CPU, `15` epochs, `batch=8`, `imgsz=320`, `seed=42`, elapsed `204.73 s` (`~3.4 min`). Due to CPU budget, dataset size (`104` images), input resolution (`320 px`), and epochs (`15`) were kept compact rather than falling back to the `saliency.onnx` stub.
- **Validation Metrics (`runs` best.pt):** `val_precision=0.7236`, `val_recall=0.4824`, `val_mAP50=0.5157`; exported ONNX letterbox ONNX Runtime validation (`conf >= 0.25`): `mAP@0.5=0.4995` vs parent boxes and `0.5712` vs Open Images boxes.
