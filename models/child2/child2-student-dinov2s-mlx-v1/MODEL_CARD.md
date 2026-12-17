# Model Card — `child2-student-dinov2s-mlx-v1`

- **Generated:** `2026-12-17T14:04:55.783685+00:00`
- **License:** `Apache-2.0`
- **Training Framework:** `mlx 0.32.5 (Apple A18 Pro Metal GPU)` (Apple Silicon Metal GPU)
- **Inference Runtime:** Offline ONNX Runtime (`CPUExecutionProvider`) + `FAISS IndexFlatIP`
- **Teacher / Parent Model:** `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`2,127,532,032` params, `1699.49 MiB`)
- **Student Parameters:** `21,818,624` (`97.5x` fewer than parent)
- **Student File Size (`encoder.onnx`):** `83.25 MiB` (`20.4x` smaller than parent)

## Provenance & Data Boundary Warning

- **Label Provenance:** `automated_candidate_pseudo_labels_NOT_human_verified`
- **Training Data:** `89` automated candidate `train` images (`195` parent-generated crops: `102` known across `12` catalog IDs, `93` `unknown`) + Qwen3-VL-2B `vision_tower` centered `2048-D` teacher representations.
- **Validation Data:** `11` automated candidate `val` images (`29` crops: `15` known, `14` `unknown`) used strictly for early stopping and similarity threshold calibration.
- **Held-Out Test Isolation:** All `30` held-out test images (`heldout_test_manifest.json`) were strictly excluded from training, indexing, and calibration (`0` overlap verified).

## Training Evidence & Validation Summary

- **Weight Delta (`||W_best - W_init||_2`):** `11.0574` (confirms weights changed via gradient descent)
- **Before Training (Zero-Shot Backbone on Val):** `1-NN known_top1=0.6667`, `sim_gap=0.1895`
- **Selected Checkpoint Epoch:** `4` (peak Metal RAM `1.097 GB`)
- **Final Val Index Mode:** `exemplars` | `calibrated_threshold=0.8689`
- **Final Val Metrics:** `raw_known_top1=0.9333`, `val_known_acc@thr=0.8667`, `val_unknown_reject@thr=0.8571`, `sim_gap=0.2235`

## Known Limitations

- Trained on **automated candidate pseudo-labels** (`pending_review=143` items still await human sign-off), NOT final human-verified ground truth.
- Low-shot real-world Open Images sample size (`5–12` train crops per catalog ID) limits generalization on rare subclasses.
