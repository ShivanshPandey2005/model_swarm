# Smart Camera Model Swarm

Offline hub-and-spoke smart camera pipeline built around three single-job child workers (`child1_perception`, `child2_matching`, `child3_action`), a self-hosted vision-language `mother` teacher (`Qwen3-VL`), human review loops (`review/`), and a deterministic Python `orchestrator` enforcing strict JSON contracts.

> [!IMPORTANT]
> **Current Verification & Scope Boundary:**
> - **Offline Python/CPU Runtime Verified:** `76` pytest cases, Ruff lint, `deploy/verify_models.py`, the experimental MLX knowledge-distillation pipeline (`Qwen3-VL-2B-Instruct-4bit` -> `child2-student-dinov2s-mlx-v1`), and [scripts/demo_distill.py](scripts/demo_distill.py) execute offline on Apple Silicon CPU.
> - **Data Provenance:** On the `150`-image CC-BY 2.0 Open Images V7 subset (`data/distill/`), `7` images have saved human `.verified.json` records while `143` items remain `pending_review` in [review/distill_app.py](review/distill_app.py) (`training_readiness_report.json`: `ready_for_student_training: false`). Current MLX student training and `30`-image held-out evaluation therefore reflect **automated candidate pseudo-labels**, not full human-verified ground truth.
> - **Baseline & Infra Caveats:** Child 1 runs the untrained [saliency.onnx](models/child1/child1-bench-v1/saliency.onnx) baseline; Child 3 runs deterministic `policy` logic offline (`Qwen3.5` LoRA GGUF is unbuilt); and multi-container Docker Compose / live PostgreSQL 16 / live Mosquitto / Jetson Orin NX remain unverified due to container build blockers in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

---

## Architecture & Data Flow

```mermaid
flowchart LR
    PAR["Self-Hosted Parent VLM<br/>(Qwen3-VL-2B-Instruct-4bit, 2.13B)<br/>mlx-vlm 0.8.5 on Metal GPU"] -->|raw JSON + bboxes + 2048-D features| REV["HITL Audit & Human Review<br/>(review/distill_app.py)"]
    REV -->|89 train + 11 val candidates<br/>30 test isolated| KD["MLX Knowledge Distillation<br/>(child2_matching/distill_mlx.py)"]
    KD -->|FP32 ONNX op17 + FAISS| C2M["Child 2 Student Artifact<br/>(child2-student-dinov2s-mlx-v1: 21.82M / 83.25 MiB)"]

    CAM["Camera Service<br/>(camera/capture.py)"] -->|swarm/frames JSON| ORCH["Deterministic Orchestrator<br/>(orchestrator/pipeline.py + rules)"]
    ORCH <-->|swarm/c1/request & result| C1["Child 1 Perception<br/>(saliency.onnx baseline; YOLO26 target)"]
    ORCH <-->|swarm/c2/request & result| C2["Child 2 Matching<br/>(ORT CPU + FAISS)"]
    C2M -.-> C2
    ORCH <-->|swarm/c3/request & result| C3["Child 3 Reasoning<br/>(policy engine; Qwen3.5 harness)"]
    ORCH -->|Validated PO / events / alerts| DB[("SQLite / Postgres 16")]
    ORCH -->|Unknown / low-conf -> swarm/escalations| OPS["Mother + Review UI<br/>(review/app.py -> data/feedback/)"]
```

- **Camera (`camera/`):** Captures frames (`cv2.VideoCapture` / RTSP / session replay), scores motion, writes frame paths locally, and publishes `swarm/frames`.
- **Child 1 (`child1_perception/`):** Extracts bounding boxes and cropped ROIs (`saliency_onnx` laptop baseline active; YOLO26n/s and RF-DETR training/ONNX/TensorRT export pipeline included).
- **Child 2 (`child2_matching/`):** Experimental distilled `facebook/dinov2-small` ONNX encoder ([child2-student-dinov2s-mlx-v1](models/child2/child2-student-dinov2s-mlx-v1/MODEL_CARD.md), `97.51x` fewer params and `20.41x` smaller file size than `Qwen3-VL-2B`) + FAISS cosine similarity index, alongside preserved synthetic baseline `child2-dinov2s-v1`.
- **Child 3 (`child3_action/`):** Deterministic `policy` engine (`SWARM_C3_BACKEND=policy`) with strict JSON schema, whitelisted tool validation, SQLite/Postgres parameterized lookups, prompt-injection defense, and mocked Ollama `Qwen3.5` harness.
- **Orchestrator (`orchestrator/`):** Pure Python router enforcing `contracts/*.schema.json`, [orchestrator/rules.yaml](orchestrator/rules.yaml) / [orchestrator/rules_distill.yaml](orchestrator/rules_distill.yaml), 3-frame persistence (`0.5–0.7`), scene dedup, retry-once, transactional PO updates, and 2 s heartbeats.
- **Human Review UIs (`review/`):** [review/app.py](review/app.py) (`:8501`) for runtime escalations & Trace JSON inspection, plus [review/distill_app.py](review/distill_app.py) (`:8502`) for dataset label audit & training-readiness gating.

See [ARCHITECTURE.md](ARCHITECTURE.md) for full contracts, database schema, and trust boundaries.

---

## Quick Reproduction Commands (Offline Laptop Setup)

### 1. Environment & Repository Checks
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt -r child1_perception/requirements.txt -r child2_matching/requirements.txt -r child3_action/requirements.txt -r orchestrator/requirements.txt -r review/requirements.txt

.venv/bin/ruff check .
.venv/bin/pytest -v
.venv/bin/python deploy/verify_models.py
```

### 2. Run the 4-Scenario Offline Student Demo (Normal, Unknown, Low-Confidence, Failures)
```bash
.venv/bin/python scripts/demo_distill.py
```

### 3. Run Parent vs. Student Held-Out Evaluation (`30` Untouched Open Images Test Samples)
```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m eval.distill_eval
```
Writes metrics & comparison tables to [eval/reports/distill_heldout_eval.json](eval/reports/distill_heldout_eval.json) and [eval/reports/DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md):
- **Parent (`Qwen3-VL-2B-Instruct-4bit`, Metal GPU):** `0.7083` top-1 known, `0.5000` unknown reject, `12,598.54 ms` mean latency (`2.13B` params / `1699.49 MiB`).
- **Distilled Child 2 Student (`child2-student-dinov2s-mlx-v1`, offline ORT CPU):** **`0.8333`** raw top-1 (`0.7917` @ `0.8689`), `0.6667` unknown reject, `31.01 ms` mean latency, `25.31 / 28.26 ms` localized E2E `p50/p95` (`21.82M` params / `83.25 MiB` ONNX).
- **Child 1 Baseline (`saliency.onnx` on cluttered OI photos):** `mAP@0.5 = 0.2303` vs. parent boxes (`0.1376` vs. Open Images boxes).

### 4. Re-Train After Completing Human Review (Apple Silicon MLX)
```bash
# Launch dataset audit UI & review all 143 pending items until READY:
.venv/bin/streamlit run review/distill_app.py --server.port 8502

# Extract teacher features & train strictly on human-verified train/val splits:
.venv/bin/python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42 --use-verified-manifest

# Launch runtime Escalation Review & Trace Inspector UI:
.venv/bin/streamlit run review/app.py --server.port 8501
```

### 5. Synthetic Bench Regression Suite & Docker Status
```bash
make certs && make data && make models && make golden && make test-all
```
> **Docker Compose Note:** Full multi-container configs live in [deploy/docker-compose.yml](deploy/docker-compose.yml) and [deploy/docker-compose.laptop.yml](deploy/docker-compose.laptop.yml) (`make up` / `make up-laptop`), and `docker-compose config` validates syntactically, but live container startup is currently blocked by missing `child3_action` COPY in `Dockerfile.python`, `0600` mTLS key ownership vs. non-root UIDs, and absent `child3` GGUF / L4T JetPack wheels (see [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) and [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)).

---

## Dataset & Model Licenses

- **Dataset:** `Open Images V7 Validation Subset` (`150` images; metadata `CC BY 4.0`, every selected image individually verified permissive `https://creativecommons.org/licenses/by/2.0/`, no NC/ND) in [data/distill/dataset_manifest.json](data/distill/dataset_manifest.json). Synthetic bench splits in `data/splits/` contain no private/personal data.
- **Models:** `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`Apache-2.0`), `facebook/dinov2-small` (`Apache-2.0`). See [docs/licenses.md](docs/licenses.md) for `YOLO26` (`AGPL-3.0`) vs. `RF-DETR` (`Apache-2.0`) licensing notes.

---

## What We Would Not Ship Yet & What We Would Do With 3 More Months

- **Would Not Ship Yet:** Unreviewed pseudo-label weights before clearing all `143` items in `review/distill_app.py`; `saliency.onnx` on cluttered real camera feeds (`0.2303` `mAP@0.5`); `unknown:Camera` rejection (`0.0000`) without hard-negative mining; or dev Postgres credentials (`change_me_local_only`) and unverified Docker/Jetson manifests.
- **With 3 More Months:**
  1. Complete `100%` human review of the `150` dataset images, collect `5,000+` real workbench camera frames under varied lighting/occlusion with active DVC versioning, and re-run `--use-verified-manifest` training.
  2. Train a real `RF-DETR` (`Apache-2.0`) or `YOLO26n` detector for Child 1 on GPU hardware + calibrate static INT8 ONNX/TensorRT quantization.
  3. Fine-tune a `0.5B–3B` `Qwen3.5` LoRA GGUF model for Child 3 JSON tool calling, fix container COPY/cert UID issues, and run end-to-end 8-hour stability soak tests on PostgreSQL 16, Mosquitto mTLS, and Jetson Orin NX.

---

## Documentation & AI Assistant Disclosure

- **Reports:** [DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md), [TESTING_AND_BENCHMARK_REPORT.md](TESTING_AND_BENCHMARK_REPORT.md), [DOCX_COMPLIANCE_REPORT.md](DOCX_COMPLIANCE_REPORT.md), [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md), [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), [docs/runbook.md](docs/runbook.md), [docs/decisions.md](docs/decisions.md).
- **AI Coding Assistants Used:** Antigravity and ChatGPT were used for code implementation support, refactoring, debugging, test authoring, and documentation, with all training, evaluation, and verification commands run locally on this repository.
