# Model Card — `child2-student-scratch-mlx-v1`

- **Generated:** `2026-12-17T16:47:48.181956+00:00`
- **License:** `Apache-2.0`
- **Training Framework:** `mlx 0.32.5 (Apple A18 Pro Metal GPU)` (Apple Silicon Metal GPU)
- **Inference Runtime:** Offline ONNX Runtime (`CPUExecutionProvider`) + `FAISS IndexFlatIP`
- **Teacher / Parent Model:** `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`2,127,532,032` params, `1699.49 MiB`)
- **Student Parameters:** `257,792` (`8252.9x` fewer than parent)
- **Student File Size (`encoder.onnx`):** `0.99 MiB` (`1724.9x` smaller than parent)

## Provenance & Data Boundary Warning

- **Label Provenance:** `human_verified_labels`
- **Training Data:** Human-verified `train` crops (`232` crops across `102` verified train images, `0` unverified/test) + Qwen3-VL-2B `vision_tower` centered `2048-D` teacher representations.
- **Validation Data:** Human-verified `val` crops (`38` crops across `15` verified val images) used strictly for early stopping and similarity threshold calibration.
- **Held-Out Test Isolation:** All `30` held-out test images (`heldout_test_manifest.json`) were strictly excluded from training, indexing, and calibration (`0` overlap verified).

## Training Evidence & Validation Summary

- **Weight Delta (`||W_best - W_init||_2`):** `62.471` (confirms weights changed via gradient descent)
- **Before Training (Zero-Shot Backbone on Val):** `1-NN known_top1=0.0833`, `sim_gap=0.0000`
- **Selected Checkpoint Epoch:** `60` (peak Metal RAM `1.354 GB`)
- **Final Val Index Mode:** `exemplars` | `calibrated_threshold=0.8729`
- **Final Val Metrics:** `raw_known_top1=0.2381`, `val_known_acc@thr=0.2381`, `val_unknown_reject@thr=0.9412`, `sim_gap=0.0041`

## Known Limitations

- Low-shot Open Images sample size (`102` train images across `12` catalog IDs) limits generalization on rare subclasses without collecting more workbench photos.
- Low-shot real-world Open Images sample size (`102` train images / `12` catalog IDs) limits generalization on rare high-variance subclasses.
