# Smart Camera Model Swarm

Offline hub-and-spoke smart camera pipeline built around three single-job child workers (`child1_perception`, `child2_matching`, `child3_action`), a self-hosted vision-language `mother` teacher (`Qwen3-VL-2B-Instruct-4bit`), human verification workflows (`review/`), and a deterministic Python `orchestrator` enforcing strict JSON contracts.

> [!IMPORTANT]
> **Honest Scope & Verification Status (`2026-12-17`):**
> - **Offline Python/CPU Runtime Verified:** `78` pytest checks, `ruff check .`, `deploy/verify_models.py`, [scripts/demo_distill.py](scripts/demo_distill.py), and the full real-model evaluation suite ([eval/reports/2026-12-17.md](eval/reports/2026-12-17.md)) run offline on Apple Silicon CPU with zero outbound network calls.
> - **What Was Trained:**
>   - **Child 1 (`child1-yolo26n-oi-v1`):** `YOLO26n` fine-tuned on CPU (`15` epochs @ `320 px` over `104` train / `15` val Open Images photos), exported to FP32 ONNX (`9.23 MiB`, `2.57M` params -> `827.1x` fewer parameters than Parent; **`AGPL-3.0`** unless commercially licensed). Held-out `30`-image `mAP@0.5 = 0.3391` vs. Open Images reference boxes (`0.3446` vs. Parent boxes), `25.02 ms` mean CPU latency.
>   - **Child 2 (`child2-student-dinov2s-mlx-v1`):** `facebook/dinov2-small` (`Apache-2.0`) distilled from `Qwen3-VL-2B-Instruct-4bit` on Apple Metal GPU, exported to FP32 ONNX + FAISS `IndexFlatIP` (`83.25 MiB`, `21.82M` params -> `20.41x` smaller disk footprint than Parent). Held-out `30`-image raw Top-1 = `0.8333` (`0.7917` @ `0.8689`), unknown reject = `0.6667`, `39.29 ms` mean CPU latency.
> - **What Remains Deterministic / Unverified:**
>   - **Child 3 (`child3_action`):** Runs the offline deterministic `policy` engine (`0` learned weights, **NOT** LoRA-tuned; Ollama `0.40.21` is installed locally with daemon stopped).
>   - **Human Verification:** On the `150`-image CC-BY 2.0 Open Images V7 subset (`data/distill/`), `7` human reviews are saved (`5` accepted, **`1` corrected by hand**, `1` rejected) and `143` items remain `pending_review` (`ready_for_student_training: false`).
>   - **Preserved Fixture Stubs (`deploy/models.lock`):** `models/child1/child1-bench-v1/saliency.onnx` and `models/child2/child2-dinov2s-v1/encoder.onnx` remain on disk strictly for unit tests and SHA-256 lock compatibility, and are excluded from benchmark scores in `eval/reports/`.
>   - **Infrastructure:** Multi-container Docker Compose runtime, live PostgreSQL 16, live Mosquitto mTLS, live webcam streaming (`camera/capture_dataset.py` is interactive), and NVIDIA Jetson Orin NX remain unverified on live hardware.

---

## Architecture & Data Flow

See [docs/architecture.md](docs/architecture.md) for the full Mermaid diagram, component contracts, database schema, and trust boundaries.

- **Camera (`camera/`):** Supports interactive webcam dataset capture (`cv2.VideoCapture(0)` in `camera/capture_dataset.py` with perceptual-hash deduplication and session splitting) plus RTSP/file publishing (`camera/capture.py`).
- **Child 1 (`child1_perception/`):** Offline ORT CPU `YOLO26n` letterbox ONNX detector ([child1-yolo26n-oi-v1](models/child1/child1-yolo26n-oi-v1/MODEL_CARD.md)) outputting bounding boxes, confidences, and ROI crop references (`TensorRT -> CUDA -> CPU` EP fallback implemented in `detector.py`).
- **Child 2 (`child2_matching/`):** Distilled `dinov2-small` ONNX encoder ([child2-student-dinov2s-mlx-v1](models/child2/child2-student-dinov2s-mlx-v1/MODEL_CARD.md)) + FAISS L2-normalized cosine similarity index with unknown rejection below `0.8689`.
- **Child 3 (`child3_action/`):** Deterministic `policy` engine (`SWARM_C3_BACKEND=policy`) with Pydantic schema validation, strict tool allowlist (`validate_tool_call()`), SQLite/Postgres parameterized lookups, prompt-injection defense, and mocked Ollama `Qwen3.5` harness.
- **Orchestrator (`orchestrator/`):** Pure Python router enforcing `contracts/*.schema.json`, [orchestrator/rules_distill.yaml](orchestrator/rules_distill.yaml), 3-frame persistence, scene dedup, retry-once, transactional PO updates, and 2 s heartbeats.
- **Human Review UIs (`review/`):** [review/app.py](review/app.py) (`:8501`) for runtime escalations & Trace JSON inspection, plus [review/distill_app.py](review/distill_app.py) (`:8502`) for dataset label audit & training-readiness gating.

---

## Quick Reproduction Commands (Offline Apple Silicon CPU)

### 1. Environment, Lint, Unit Tests & Model Lock
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt -r child1_perception/requirements.txt -r child2_matching/requirements.txt -r child3_action/requirements.txt -r orchestrator/requirements.txt -r review/requirements.txt

.venv/bin/ruff check .
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/pytest -v
.venv/bin/python deploy/verify_models.py
```

### 2. Full Real-Model Evaluation Suite (`30` Untouched Held-Out Open Images Test Samples)
```bash
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python -m eval.run_all
```
Writes updated measurements and failure/security checks to [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md), [eval/reports/2026-12-17.json](eval/reports/2026-12-17.json), and [eval/reports/DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md):
- **Parent (`Qwen3-VL-2B-Instruct-4bit`, Metal GPU):** `0.7083` known top-1, `0.5000` unknown reject, `12,598.54 ms` mean latency (`2.13B` params / `1699.49 MiB`).
- **Trained Child 1 (`child1-yolo26n-oi-v1`, ORT CPU):** `mAP@0.5 = 0.3391` vs. Open Images boxes (`0.3446` vs. Parent), `25.02 ms` mean (`29.55 ms` p95), `2.57M` params / `9.23 MiB`.
- **Distilled Child 2 (`child2-student-dinov2s-mlx-v1`, ORT CPU):** `0.8333` raw top-1 (`0.7917` @ `0.8689`), `0.6667` unknown reject, `39.29 ms` mean (`44.12 ms` p95), `21.82M` params / `83.25 MiB`.
- **End-to-End Offline Replay (`30` real test images):** Full-frame `p50/p95 = 35.53 / 79.70 ms`; Localized OI ROI `p50/p95 = 38.29 / 43.88 ms`; `0` forbidden tool calls; `0` outbound network attempts.

### 3. Run the 4-Scenario Offline Demo & Re-Training Commands
```bash
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python scripts/demo_distill.py

# Interactive Mac webcam dataset capture (when hardware camera is attached):
.venv/bin/python -m camera.capture_dataset --help

# Human-in-the-loop dataset verification UI & escalation dashboard:
.venv/bin/streamlit run review/distill_app.py --server.port 8502
.venv/bin/streamlit run review/app.py --server.port 8501

# Train Child 1 detector on CPU / Child 2 student after completing human review:
.venv/bin/python child1_perception/train.py --real-distill --splits-dir data/distill/splits --epochs 15 --imgsz 320
.venv/bin/python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42 --use-verified-manifest
```

---

## Documentation, Demo & Licensing

- **Architecture & Data Flow:** [docs/architecture.md](docs/architecture.md)
- **5-Minute Demo Shot List:** [docs/demo-script.md](docs/demo-script.md)
- **Next 90 Days & What We Would Not Ship:** [docs/next-90-days.md](docs/next-90-days.md)
- **Model & Dataset Licenses:** [docs/licenses.md](docs/licenses.md) (`Open Images V7` `CC BY 4.0` + per-image `CC BY 2.0`; `Qwen3-VL-2B` & `dinov2-small` `Apache-2.0`; **Ultralytics `YOLO26n` is `AGPL-3.0` unless commercially licensed**).
- **Detailed Reports:** [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md), [eval/reports/DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md), [TESTING_AND_BENCHMARK_REPORT.md](TESTING_AND_BENCHMARK_REPORT.md), [DOCX_COMPLIANCE_REPORT.md](DOCX_COMPLIANCE_REPORT.md), [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).
- **AI Coding Assistants Used:** Antigravity and ChatGPT were used for coding, debugging, test authoring, and documentation assistance; all reported training, evaluation, and test runs were executed locally on this machine.
