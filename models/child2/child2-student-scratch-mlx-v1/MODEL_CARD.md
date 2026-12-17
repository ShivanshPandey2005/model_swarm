# Model Card — `child2-student-scratch-mlx-v1`

- **Generated:** `2026-12-17T14:05:09.264613+00:00`
- **License:** `Apache-2.0`
- **Training Framework:** `mlx 0.32.5 (Apple A18 Pro Metal GPU)` (Apple Silicon Metal GPU)
- **Inference Runtime:** Offline ONNX Runtime (`CPUExecutionProvider`) + `FAISS IndexFlatIP`
- **Teacher / Parent Model:** `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`2,127,532,032` params, `1699.49 MiB`)
- **Student Parameters:** `257,792` (`8252.9x` fewer than parent)
- **Student File Size (`encoder.onnx`):** `0.99 MiB` (`1724.9x` smaller than parent)

## Provenance & Data Boundary Warning

- **Label Provenance:** `automated_candidate_pseudo_labels_NOT_human_verified`
- **Training Data:** `89` automated candidate `train` images (`195` parent-generated crops: `102` known across `12` catalog IDs, `93` `unknown`) + Qwen3-VL-2B `vision_tower` centered `2048-D` teacher representations.
- **Validation Data:** `11` automated candidate `val` images (`29` crops: `15` known, `14` `unknown`) used strictly for early stopping and similarity threshold calibration.
- **Held-Out Test Isolation:** All `30` held-out test images (`heldout_test_manifest.json`) were strictly excluded from training, indexing, and calibration (`0` overlap verified).

## Training Evidence & Validation Summary

- **Weight Delta (`||W_best - W_init||_2`):** `61.7145` (confirms weights changed via gradient descent)
- **Before Training (Zero-Shot Backbone on Val):** `1-NN known_top1=0.0833`, `sim_gap=0.0000`
- **Selected Checkpoint Epoch:** `80` (peak Metal RAM `1.097 GB`)
- **Final Val Index Mode:** `centroids` | `calibrated_threshold=0.8568`
- **Final Val Metrics:** `raw_known_top1=0.2000`, `val_known_acc@thr=0.0667`, `val_unknown_reject@thr=1.0000`, `sim_gap=0.0064`

## Known Limitations

- Trained on **automated candidate pseudo-labels** (`pending_review=143` items still await human sign-off), NOT final human-verified ground truth.
- Low-shot real-world Open Images sample size (`5–12` train crops per catalog ID) limits generalization on rare subclasses.
