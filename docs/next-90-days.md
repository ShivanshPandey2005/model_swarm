# Next 90 Days Roadmap & Deployment Gating

## What We Would NOT Ship Today

Based on direct verification against `eval/reports/2026-12-17.md`, the following gaps explicitly block production release right now:

1. **Incomplete Human Verification (`143` Pending Review):** Out of `150` Open Images photos, only `7` have signed human decisions (`5` accepted, **`1` corrected by hand**, `1` rejected). Experimental student models were trained on automated candidate labels (`ready_for_student_training = false`) and must be re-trained from a 100% reviewed manifest before any field rollout.
2. **Low-Epoch CPU Detector (`mAP@0.5 = 0.3391`) & `AGPL-3.0` License:** `child1-yolo26n-oi-v1` was trained for only `15` epochs at `320 px` on `104` images within our laptop CPU time box, resulting in `30` false positives and `0.3333` full-frame exact downstream matching on cluttered multi-object scenes. Additionally, Ultralytics YOLO is `AGPL-3.0` unless commercially licensed.
3. **Unknown Overlap (`unknown:Camera` FPR = `0.3333`) & Low-Shot Variance:** Both held-out `Camera` samples scored above `0.8689` similarity against electronics catalog prototypes (`0/2` rejected), well above the `<1%` false-positive target, and `IND-AUT` scored `0/2` on held-out raw top-1.
4. **Undistilled Child 3 Reasoner:** `child3_action` runs deterministic `policy` logic (`SWARM_C3_BACKEND=policy`) rather than a fine-tuned local LoRA model (Ollama `0.40.21` is stopped locally). Multi-order natural-language ambiguity still escalates via heuristics rather than learned tool reasoning.
5. **Unverified Multi-Container / Jetson Infrastructure:** `deploy/docker-compose.yml` is syntactically validated only; multi-container runtime (`Dockerfile.python` missing `child3_action` copy, `0600` mTLS key UID mismatch), live PostgreSQL 16 TCP queries, live Mosquitto broker TCP mTLS, and Jetson Orin NX TensorRT execution remain untested on target hardware.

---

## 90-Day Engineering Plan

### Days 1–30: Human Verification & Real Workbench Dataset
- Clear all `143` remaining items in `review/distill_app.py` so `--use-verified-manifest` trains strictly on human-signed labels.
- Capture **`5,000+` real workbench images** across target lighting, conveyor clutter, partial occlusion, and 20+ hard-negative out-of-catalog objects using `camera/capture_dataset.py` (`cv2.VideoCapture(0)`), enforcing strict session-level splits and perceptual-hash deduplication.
- Add hard-negative unknown prototypes (e.g., `Camera` vs. `ELEC-HDP`, reflective metal vs. `IND-AUT`) into Child 2 validation threshold tuning to drive unknown FPR below `1%` (`roc_auc` & temperature calibration).

### Days 31–60: Permissive High-Res Detector & Genuine Child 3 LoRA Distillation
- Replace the 15-epoch `AGPL-3.0` CPU `YOLO26n` model with an **Apache-2.0 `RF-DETR`** (or commercially licensed YOLO model) trained at `640 px` for `50–100` epochs on GPU hardware, followed by INT8 ONNX/TensorRT calibration (`>= 0.85` `mAP@0.5` target).
- Generate verified SQLite tool-calling transcripts from a larger teacher model and QLoRA/MLX fine-tune a `0.5B–3B` `Qwen3.5` / `Granite` GGUF student for Child 3, benchmarking constrained JSON latency and prompt-injection refusal vs. the `policy` fallback.

### Days 61–90: Production Container Hardening & Jetson Soak Validation
- Fix `deploy/docker-compose.yml` / `deploy/Dockerfile.python` (`COPY child3_action`, non-root service UIDs for `deploy/certs/*.key`, secret injection replacing `change_me_local_only`).
- Execute live integration tests against **PostgreSQL 16** (verifying `swarm_child3` `SELECT`-only enforcement) and **Mosquitto** (verifying real TLS 1.3 handshake + unauthorized topic publish rejection).
- Run an **8-hour hardware soak test on Jetson Orin NX** (`TensorRTExecutionProvider -> CUDAExecutionProvider -> CPUExecutionProvider`) measuring thermal throttling, sustained FPS, and < 300 ms p95 latency before promotion.
