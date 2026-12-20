# Smart Camera Model Swarm

Offline hub-and-spoke smart camera pipeline built around three single-job child workers (`child1_perception`, `child2_matching`, `child3_action`), a self-hosted vision-language `mother` teacher (`Qwen3-VL-2B-Instruct-4bit`), full 150-image human verification (`review/`), and a deterministic Python `orchestrator` enforcing strict JSON contracts.

> [!IMPORTANT]
> **Honest Scope & Verification Status (`2026-12-17` — Run 2 Human-Verified):**
> - **Offline Python/CPU Runtime Verified:** `78` pytest checks (`21.44s`), `ruff check .`, `deploy/verify_models.py`, [scripts/demo_distill.py](scripts/demo_distill.py), and the full real-model evaluation suite ([eval/reports/2026-12-17.md](eval/reports/2026-12-17.md)) run offline on Apple Silicon CPU with `0` outbound network attempts.
> - **Human Review Completed (`150/150` items):** `51` accepted, **`96` corrected by hand**, `3` rejected, `0` pending review (`ready_for_student_training: true` -> `102` human-verified `train` / `15` `val` / `30` isolated held-out `test` images; `label_provenance: human_verified_labels`). Both **Run 1** (pseudo-labels, `N=7` human checks) and **Run 2** (`150/150` human-verified re-train) are recorded in [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md).
> - **What Was Trained:**
>   - **Child 1 (`child1-yolo26n-oi-v1`):** `YOLO26n` fine-tuned on CPU (`15` epochs @ `320 px` over `102` human-verified `train` / `15` `val` Open Images photos), exported to FP32 ONNX (`9.23 MiB`, `2.57M` params -> `827.1x` fewer parameters than Parent; **`AGPL-3.0`** unless commercially licensed). Held-out `30`-image `mAP@0.5 = 0.3454` vs. Open Images reference boxes (`0.3711` vs. Parent boxes), `19.89 ms` mean CPU latency (`22.96 ms` p95).
>   - **Child 3 (`child3-qwen25-1.5b-lora-v1`, optional `backend="mlx_lora"`):** `Qwen2.5-1.5B-Instruct-4bit` (`Apache-2.0`) LoRA-tuned on Apple Metal GPU (rank `16`, `10.55M` trainable params, `600` iters, ~`77` min) on `2,164` policy-labelled single-turn examples. Held-out `464` synthetic rows: `100%` valid JSON + whitelist compliance, model-only action accuracy `97.41%` (all `12` errors are below-threshold rows), `100%` as deployed (below-threshold inputs routed to the Python policy), `64/64` injection rows safe; `~2.95 s` p50 on this Mac vs. `0%` schema-valid for the untuned base model. See [MODEL_CARD.md](models/child3/child3-qwen25-1.5b-lora-v1/MODEL_CARD.md).
>   - **Child 2 (`child2-student-dinov2s-mlx-v1`):** `facebook/dinov2-small` (`Apache-2.0`) distilled from `Qwen3-VL-2B-Instruct-4bit` on Apple Metal GPU (ViT blocks `0–10` frozen, block `11` + light 2-layer head = `2.27M` trainable of `21.82M` total params over `232` human-verified train crops), exported to FP32 ONNX + FAISS `IndexFlatIP` (`83.25 MiB`, `20.4x` smaller disk footprint than Parent). Held-out `30`-image raw Top-1 = `0.8333` (`0.7083` @ `0.3935` `protos` cutoff), **`0.8333` unknown reject (`0.1667` FPR — halved from `0.3333` in Run 1)**, `30.83 ms` mean CPU latency (`35.66 ms` p95).
> - **What Remains Deterministic / Fixture-Only:**
>   - **Child 3 (`child3_action`):** The deployed default is still the offline deterministic `policy` engine (`0` learned weights): the LoRA adapter runs only via MLX on Apple Silicon and has not been exported to GGUF/Ollama for the Jetson target.
>   - **Preserved Fixture Stubs (`deploy/models.lock`):** `models/child1/child1-bench-v1/saliency.onnx` and `models/child2/child2-dinov2s-v1/encoder.onnx` remain on disk strictly for unit tests and SHA-256 lock verification and are excluded from `eval/reports/`.

---

## Fresh-Clone Quickstart (Reproducing `make test-all` & `eval/reports/2026-12-17.md`)

All trained ONNX weights (`child1-yolo26n-oi-v1/model.onnx`, `child2-student-dinov2s-mlx-v1/encoder.onnx`), FAISS indexes, `150` CC-BY 2.0 Open Images photos, and all `150` human `.verified.json` decisions are tracked in this repository (`<100 MiB` per file). The exact steps below reproduce unit tests and `eval/reports/2026-12-17.md` from a fresh clone:

```bash
git clone https://github.com/ShivanshPandey2005/model_swarm.git
cd model_swarm

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r eval/requirements.txt \
            -r camera/requirements.txt \
            -r mother/requirements.txt \
            -r child1_perception/requirements.txt \
            -r child2_matching/requirements.txt \
            -r child3_action/requirements.txt \
            -r orchestrator/requirements.txt \
            -r review/requirements.txt

# 1. Verify lint, all 78 offline unit/integration tests, and model SHA-256 lock:
.venv/bin/ruff check .
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/pytest -v
.venv/bin/python deploy/verify_models.py

# 2. Reproduce full real-model evaluation suite & eval/reports/2026-12-17.md:
make test-all

# 3. Reproduce the 4 offline demo scenarios (normal, unknown, low-conf, failures):
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python scripts/demo_distill.py
```

*(Note: Comparing against the zero-shot `facebook/dinov2-small` reference row inside `DISTILLATION_EVALUATION_REPORT.md` / `2026-12-17.md` additionally requires `huggingface-hub` + `safetensors` and locally cached `facebook/dinov2-small`; if absent in a minimal fresh environment, `make test-all` skips that optional comparison row cleanly and runs all real student benchmarks offline.)*

### Optional Interactive Commands (Review UIs, Webcam Capture & Re-Training)
```bash
# Human-in-the-loop dataset verification UI (:8502) & runtime escalation queue (:8501):
PYTHONPATH=. .venv/bin/streamlit run review/distill_app.py --server.port 8502
PYTHONPATH=. .venv/bin/streamlit run review/app.py --server.port 8501
#   -> "Model Demo" tab: pick one of the 30 held-out photos and run it through the trained
#      Child 1 / Child 2 and the policy or LoRA Child 3; shows boxes, similarity, decision, DB changes.

# Interactive Mac webcam dataset capture (when physical camera is attached):
.venv/bin/python -m camera.capture_dataset --help

# Re-train Child 1 / Child 2 on human-verified splits:
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python child1_perception/train.py --splits-dir data/distill/splits --out-dir models/child1/child1-yolo26n-oi-v1 --weights yolo26n.pt --family yolo26 --epochs 15 --batch 8 --imgsz 320 --device cpu --seed 42
KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 .venv/bin/python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42 --use-verified-manifest
```

---

## Architecture & Measured Results Summary

See [docs/architecture.md](docs/architecture.md) for the full Mermaid diagram, MQTT/JSON contracts, database schema, and trust boundaries, and [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md) for Run 1 vs. Run 2 tables:

- **Parent (`Qwen3-VL-2B-Instruct-4bit`, `mlx-vlm 0.8.5` Metal GPU):** `0.7083` known top-1, `0.5000` unknown reject, `12,598.54 ms` mean latency (`2.13B` params / `1699.49 MiB`).
- **Child 1 (`child1-yolo26n-oi-v1`, ORT CPU):** `mAP@0.5 = 0.3454` vs. Open Images boxes (`0.3711` vs. Parent boxes; improved from `0.3391` / `0.3446` in Run 1), `19.89 ms` mean (`22.96 ms` p95), `2.57M` params / `9.23 MiB`.
- **Child 2 (`child2-student-dinov2s-mlx-v1`, ORT CPU):** `0.8333` raw top-1 (`0.7083` @ `0.3935`), `0.8333` unknown reject (`0.1667` FPR, halved from `0.3333` in Run 1), `30.83 ms` mean (`35.66 ms` p95), `21.82M` params / `83.25 MiB`. *(Trails zero-shot `dinov2-small` `0.8750` by `1/24` images due to sparse `5–12` shot classes with blocks `0–10` frozen; see [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md).)*
- **End-to-End Offline Replay (`30` held-out real images):** Full-frame `p50/p95 = 58.92 / 91.10 ms` (`unknown_safe_escalation_rate = 1.0000`, `known_c2_exact_rate = 0.5000`); Localized OI ROI `p50/p95 = 34.09 / 38.21 ms` (`unknown_escalated_rate = 1.0000`); `0` forbidden tool calls; `0` outbound network attempts.

---

## Not Executed Live

The following components exist as code, tests, mocks, or configuration files in the repository and were **not** executed against live hardware or multi-service network runtimes:
1. **Live webcam capture:** `camera/capture_dataset.py` (`cv2.VideoCapture(0)`) is implemented with unit tests using mocked capture, but no live USB/FaceTime camera session was recorded on hardware.
2. **Docker Compose runtime:** `deploy/docker-compose.yml` and `deploy/docker-compose.laptop.yml` were validated statically (`config` inspection / file blockers documented in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)); containers were not booted live.
3. **Live PostgreSQL:** SQLite parity and SQL query behavior run via in-memory/local SQLite and mocked PostgreSQL deployment tests (`orchestrator/tests/test_postgres_deploy.py`); no live PostgreSQL 16 TCP server was executed.
4. **Mosquitto mTLS:** Topic ACL enforcement (`BusPermissionError`) runs on `InMemorySwarmBus` and certificates verify via `openssl verify`; no live Mosquitto TCP mTLS broker handshake was executed.
5. **Jetson and TensorRT:** Executed exclusively on macOS Apple Silicon CPU (`arm64`); NVIDIA Jetson Orin NX, CUDA EP, TensorRT EP (`FP16`/`INT8` engines), and GPU soak tests were not run.

---

## Demo Video, Documentation & Licensing

- **5-Minute Demo Script (`scripts/demo_distill.py`):** Follow the step-by-step shot list in [docs/demo-script.md](docs/demo-script.md) (normal known match, unknown escalation, low-confidence fallback, failure/security cases). *Status: Screen recording not yet attached; run `HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python scripts/demo_distill.py` locally to reproduce live output.*
- **Architecture & Data Flow:** [docs/architecture.md](docs/architecture.md)
- **Next 90 Days & What We Would Not Ship:** [docs/next-90-days.md](docs/next-90-days.md)
- **Licenses:** [docs/licenses.md](docs/licenses.md) (`Open Images V7` `CC BY 4.0` + per-image `CC BY 2.0`; `Qwen3-VL-2B` & `dinov2-small` `Apache-2.0`; **Ultralytics `YOLO26n` is `AGPL-3.0` unless commercially licensed**).
- **Reports & Audit Docs:** [eval/reports/2026-12-17.md](eval/reports/2026-12-17.md), [eval/reports/DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md), [TESTING_AND_BENCHMARK_REPORT.md](TESTING_AND_BENCHMARK_REPORT.md), [DOCX_COMPLIANCE_REPORT.md](DOCX_COMPLIANCE_REPORT.md), [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).
- **AI Coding Assistants Used:** Antigravity and ChatGPT were used for coding, debugging, test authoring, and documentation assistance; all reported training, evaluation, and test runs were executed locally on this machine.
