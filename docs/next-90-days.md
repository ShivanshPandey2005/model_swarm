# Next 90 Days Roadmap & Deployment Gating

## What We Would NOT Ship Today

Based on direct verification against `eval/reports/2026-12-17.md`, the following gaps explicitly block production release right now:

1. **Low-Epoch Small-Dataset Detector (`mAP@0.5 = 0.3454` vs OI ref) & `AGPL-3.0` License:** `child1-yolo26n-oi-v1` was trained for only `15` epochs at `320 px` on `102` human-verified train images within our laptop CPU time box, resulting in `44` false positives (`recall = 0.5833`) and `0.5000` full-frame exact downstream matching on cluttered multi-object scenes. Additionally, Ultralytics YOLO is `AGPL-3.0` unless commercially licensed.
2. **Unknown Overlap (`unknown:Camera = 0.5000`, total FPR = `0.1667`) & Low-Shot Variance:** While 100% human verification halved unknown false positives from `0.3333` (Run 1) to `0.1667` (Run 2), held-out `unknown:Camera` still reaches `0.5000` false acceptance above `0.3935`, short of `<1%` FPR; and sparse classes (`IND-TIR=0.0000`, `IND-AUT=0.5000`, `CONT-BTL=0.5000`) show high variance at `5–12` training shots.
3. **Undistilled Child 3 Reasoner:** `child3_action` runs deterministic `policy` logic (`SWARM_C3_BACKEND=policy`) rather than a fine-tuned local LoRA model (Ollama `0.40.21` is stopped locally). Multi-order natural-language ambiguity still escalates via heuristics rather than learned tool reasoning.
4. **Unverified Multi-Container / Jetson Infrastructure:** `deploy/docker-compose.yml` is syntactically validated only; multi-container runtime (`Dockerfile.python` missing `child3_action` copy, `0600` mTLS key UID mismatch), live PostgreSQL 16 TCP queries, live Mosquitto broker TCP mTLS, and Jetson Orin NX TensorRT execution remain untested on target hardware.

---

## 90-Day Engineering Plan

### Days 1–30: Scale Beyond 102 Verified Train Images With Real Workbench Capture
- Capture **`5,000+` real workbench images** across target lighting, conveyor clutter, partial occlusion, and 20+ hard-negative out-of-catalog objects using `camera/capture_dataset.py` (`cv2.VideoCapture(0)`), enforcing strict session-level splits and perceptual-hash deduplication.
- Add hard-negative unknown prototypes (e.g., `Camera` vs. `ELEC-HDP`, reflective metal vs. `IND-AUT`) into Child 2 validation threshold tuning and exemplar/prototype ensembling to drive unknown FPR below `1%` without dropping known recall.

### Days 31–60: Permissive High-Res Detector & Genuine Child 3 LoRA Distillation
- Replace the 15-epoch `AGPL-3.0` CPU `YOLO26n` model with an **Apache-2.0 `RF-DETR`** (or commercially licensed YOLO model) trained at `640 px` for `50–100` epochs on GPU hardware, followed by INT8 ONNX/TensorRT calibration (`>= 0.85` `mAP@0.5` target).
- Generate verified SQLite tool-calling transcripts from a larger teacher model and QLoRA/MLX fine-tune a `0.5B–3B` `Qwen3.5` / `Granite` GGUF student for Child 3, benchmarking constrained JSON latency and prompt-injection refusal vs. the `policy` fallback.

### Days 61–90: Production Container Hardening & Jetson Soak Validation
- Fix `deploy/docker-compose.yml` / `deploy/Dockerfile.python` (`COPY child3_action`, non-root service UIDs for `deploy/certs/*.key`, secret injection replacing `change_me_local_only`).
- Execute live integration tests against **PostgreSQL 16** (verifying `swarm_child3` `SELECT`-only enforcement) and **Mosquitto** (verifying real TLS 1.3 handshake + unauthorized topic publish rejection).
- Run an **8-hour hardware soak test on Jetson Orin NX** (`TensorRTExecutionProvider -> CUDAExecutionProvider -> CPUExecutionProvider`) measuring thermal throttling, sustained FPS, and < 300 ms p95 latency before promotion.
