# DOCX Compliance Report

**Audit Date:** 2026-12-17  
**Reference Specification:** `Model_swarm_build_guide_for_interns.docx` (Dec 15, 2026)  
**Target Host Audited:** Darwin `arm64` (8 GB RAM, Python 3.12.15, CPU-only, Docker daemon stopped)  

> [!IMPORTANT]
> **Compliance Summary:** On local CPU/SQLite development infrastructure using `InMemorySwarmBus`, synthetic bench baselines, and the new Apple Silicon MLX Child 2 distillation pipeline (`Qwen3-VL-2B-Instruct-4bit` -> `child2-student-dinov2s-mlx-v1`), all `76` pytest cases, `ruff check .`, `deploy/verify_models.py`, offline student demo scenarios, and `make test-all` pass. **However, `143` human review items remain pending (`BLOCKED` human-verified training gate), Child 1 still relies on `saliency.onnx` on cluttered scenes, Child 3 Qwen3.5 LoRA weights are unbuilt, and live PostgreSQL 16 / Mosquitto 2.0 / Docker / Jetson remain unverified or blocked.** (AI coding assistants used in development: Antigravity and ChatGPT.)

---

## 1. Executive Summary

| Compliance Dimension | Status | Summary Finding |
|---|---|---|
| Architecture & Message Contracts | **Implemented & Tested** | Hub-and-spoke MQTT topics, envelope headers (`trace_id`, `frame_ts`, `model_version`, `schema_version`), JSON Schemas (`contracts/*.schema.json`), and `262,144`-byte limit enforced by unit and Hypothesis fuzz tests. |
| Camera & Child 1 Perception | **Hybrid (Baseline Tested / Target Untrained)** | CLI capture, heartbeats, bounded frame retention, ONNX EP fallback (`TensorRT -> CUDA -> CPU`), and NMS-free/raw YOLO decoders implemented & tested. Active model is synthetic `saliency.onnx` (`child1-bench-v1`); trained `YOLO26`/`RF-DETR` weights and TensorRT `.engine` do not exist. |
| Child 2 Visual Matching | **Experimental Student Trained (MLX KD) / Baseline Preserved** | Added pure-MLX teacher-student KD (`child2_matching/distill_mlx.py` -> `child2-student-dinov2s-mlx-v1`, `21.82M` params / `83.25 MiB` ONNX, `97.5x` fewer params & `20.4x` smaller than `Qwen3-VL-2B`; plus `child2-student-scratch-mlx-v1` ablation) trained on `89` train / `11` val candidate crops; achieved `0.8333` raw Top-1 (`22.23 ms` mean) on `30` isolated Open Images test images. Preserved `child2-dinov2s-v1` & `models.lock`. `< 1%` FPR on real scenes & human-verified sign-off remain open. |
| Child 3 Reasoning & Tools | **Hybrid (Policy Tested / Ollama Mocked)** | Deterministic `policy` backend, strict JSON extraction + Pydantic + `validate_tool_call`, 3,200 validated training examples, prompt-injection tests, and `--use-mother` hook pass. Live `Qwen3.5` LoRA GGUF model is absent (`pending-lora-export`). |
| Orchestrator, PO Consistency & Review UI | **Implemented & Tested (SQLite) / Mocked (Postgres)** | Similarity cutoff (`rules.yaml`), bounded degraded queue, retry-once, scene tracker, transactional SQLite PO updates (`received`/`partial_received`), Mother `/health` + `trace_id` correlation, `ingest_feedback.py`, and stateful Streamlit Review + Inspector implemented & tested. |
| Security, Containers & Jetson Deployment | **Blocked for Deployment** | OpenSSL certs verify locally (`test_mqtt_mtls.py`), and Compose YAML validates syntactically (`docker-compose config`), but live Mosquitto/Postgres never ran and 5 critical/high container/Jetson blockers exist (see [KNOWN_LIMITATIONS.md](../../docs/known-limitations.md)). |

---

## 2. Active Baselines vs. Intended Production Models

| Role | DOCX Intended Target | Currently Active in Repository | Verification Scope & Gap |
|---|---|---|---|
| **Mother** | `qwen3-vl:32b` (or Gemma 4) in Ollama on 48 GB GPU server | HTTP client (`mother/label.py`, `mother/service.py`) + OpenCV contour fallback (`_heuristic_box_fallback`) | Ollama JSON/image calls exist and `--use-mother` was mock-tested; live `qwen3-vl:32b` not pulled (`pending-gpu-server-pull` in [deploy/models.lock](../../deploy/models.lock)). |
| **Child 1** | Fine-tuned `YOLO26n`/`YOLO26s` (or `RF-DETR small`) -> ONNX -> TensorRT FP16 engine | Lightweight 3-node ONNX saliency graph ([models/child1/child1-bench-v1/saliency.onnx](../../models/child1/child1-bench-v1/saliency.onnx)) + OpenCV contour boxing | Synthetic test recall `1.0000`, `p95=40.5 ms` on CPU. Real `YOLO26`/`RF-DETR` weights not trained; `detector.py` has no direct `.engine` loader. |
| **Child 2** | Fine-tuned `DINOv2-small` or `SigLIP2-base` ONNX + FAISS `IndexFlatIP` (`<1%` FPR) | Preserved `bench_onnx` baseline ([models/child2/child2-dinov2s-v1/encoder.onnx](../../models/child2/child2-dinov2s-v1/encoder.onnx)); added MLX-distilled **experimental student** [child2-student-dinov2s-mlx-v1](../../models/child2/child2-student-dinov2s-mlx-v1/MODEL_CARD.md) (`21.82M` / `83.25 MiB` ONNX) + [child2-student-scratch-mlx-v1](../../models/child2/child2-student-scratch-mlx-v1/MODEL_CARD.md) (`258K` / `0.99 MiB`) | Synthetic baseline `known_top1=1.0`. Experimental student on `30` held-out Open Images photos: `raw_known_top1=0.8333`, `at_thr=0.7917`, `unk_reject=0.6667`, `22.23 ms` mean (from candidate pseudo-labels; `143` human reviews pending). |
| **Child 3** | LoRA-tuned `Qwen3.5` 2B/4B (or Granite 4.2 3B / SmolLM3-3B) GGUF `Q4_K_M` via Ollama | Deterministic Python rule engine (`SWARM_C3_BACKEND=policy` in [child3_action/reasoner.py](../../child3_action/reasoner.py)) + strict `ollama` JSON/Pydantic validator | Policy backend tested on `480` test JSONL examples (`1.0000` valid/tool/escalate, `p95=0.23 ms`). Ollama path verified with mocked HTTP; GGUF absent (`pending-lora-export`). |
| **Orchestrator** | Pure Python 3.12 deterministic router | [orchestrator/pipeline.py](../../orchestrator/pipeline.py) (`SwarmOrchestrator`) + [orchestrator/rules.yaml](../../orchestrator/rules.yaml) | Tested end-to-end with `InMemorySwarmBus` and SQLite; blocked in Docker by missing `child3_action` COPY in [Dockerfile.python](../../deploy/docker/Dockerfile.python). |

---

## 3. Section-by-Section DOCX Compliance Matrix

### 3.1 "What Done Looks Like" & System Goals

| DOCX Requirement | Codebase Implementation | Evidence Status | Notes & Limitations |
|---|---|---|---|
| Offline operation for 8 h without outbound internet | Local ONNX/FAISS/SQLite runtime; `internal: true` in `deploy/docker-compose.yml`; UFW script `deploy/firewall/setup_ufw.sh` | **Partially Tested (CPU) / Static Only (Firewall & 8 h)** | 200-loop memory soak passed on laptop (`5.13%` RSS growth). 8-hour continuous camera run and UFW `nftables`/`ufw` blocking on Jetson/GPU VLAN not tested. |
| End-to-end frame-to-action `< 1 s` on target hardware | Laptop replay p95 = `113.08 ms`/frame (340 frames) and `562.61 ms`/clip (200 clips) | **Tested on Synthetic CPU Only** | Measured only with laptop saliency/LDA baselines on CPU; target Jetson Orin NX + YOLO/DINOv2/Qwen3.5 latency unmeasured. |
| Correct action on `>= 95%` held-out test set; uncertain cases escalate | Synthetic `action_accuracy = 1.0000` (20 sessions) and `1.0000` (200 golden clips) | **Tested on Synthetic Data Only** | Real camera dataset and human-labeled held-out test set do not exist yet. |
| Swap/retrain each child independently | All child boundaries strictly separated by JSON contracts in `contracts/` and versioned mounts in Compose | **Implemented & Tested (Code) / Unbuilt (Containers)** | Demonstrated locally via unit tests; container rebuild/restart with `deploy/rollback.sh` not executed against running Docker daemon. |

### 3.2 Data Collection, Mother Pre-Labeling & Distillation (Data Steps 1–6)

| DOCX Requirement | Implementation & Files | Evidence Status | Remaining Gap |
|---|---|---|---|
| Step 1: Collect 5k–10k real camera frames, 2 s sampling, `imagehash` dedup | `sample_and_deduplicate_video`, `deduplicate_images`, `synthesize_bench_dataset` in [data/prepare_dataset.py](../../data/prepare_dataset.py) | **Implemented & Tested (Bench Synthetic)** | `187` synthetic rendered images exist (`119` train / `34` val / `34` test); real 5k–10k webcam/RTSP frames not collected. |
| Step 2: Mother pre-labeling via Ollama schema JSON without overwrite | `prelabel_image`, `call_ollama_chat`, `_heuristic_box_fallback` in [mother/label.py](../../mother/label.py) | **Tested (OpenCV Fallback) / Static (Ollama)** | `test_prelabel_writes_once_without_overwriting` verifies non-overwrite and OpenCV fallback; live `qwen3-vl:32b` call unexecuted. Grounding DINO / YOLOE-26 not implemented. |
| Step 3: Human review in Label Studio & `< 10%` error gate | `export_label_studio_tasks`, `compute_label_error_rate` in [mother/label.py](../../mother/label.py) | **Implemented & Tested** | Export format & error-rate calculation verified by unit tests; no live Label Studio instance or FiftyOne/CVAT setup. |
| Step 4: Matching crop pairs & `>= 20` crops/item check | `extract_crops_from_split`, `check_pair_with_mother`, `audit_crop_counts` in [mother/match_pairs.py](../../mother/match_pairs.py) | **Implemented & Tested (Offline Proxy)** | `check_pair_with_mother(use_ollama=True)` untested live; offline proxy tested in `test_mother.py`. |
| Step 5: 3,000–5,000 validated Child 3 examples, `15%` escalate, Mother variations | `generate_dataset` (`3,200` examples in `data/child3/`), `_fetch_mother_scenarios` (`--use-mother`) in [child3_action/gen_data.py](../../child3_action/gen_data.py) | **Implemented & Tested (Deterministic + Mocked Mother)** | Live text-mode Ollama variation unexecuted; `--use-mother` validated with mocked `call_ollama_chat` and offline fallback. |
| Step 6: 70/15/15 session split & DVC freeze | `split_by_session`, `data/splits/manifest.json`, [data/dvc.yaml](../../data/dvc.yaml) | **Implemented (Splits) / Not Initialized (DVC)** | Session split (`119/34/34`) and SHA-256 manifest exist; `.dvc/` repository is not initialized. |

### 3.3 Camera & Child Models (DOCX Training & Inference Specs)

| Module & Requirement | Files & Functions | Step 1–2 Changes | Evidence Status & Gaps |
|---|---|---|---|
| **Camera:** USB/RTSP capture, CLI args, heartbeats, motion check, bounded retention | [camera/capture.py](../../camera/capture.py) (`CameraService`, `capture_video_stream`, `parse_camera_source`, `build_arg_parser`) | Added CLI flags, periodic heartbeats, `deque`-backed file pruning (`max_stored_frames`), and AVI video capture tests | **Implemented & Tested** on OpenCV video fixtures and in-memory frames. Real USB/RTSP `15+ fps` hardware stream untested; base Compose service lacks camera device and crashes on missing source. |
| **Child 1:** YOLO26n/s or RF-DETR training, ONNX/TensorRT export, NMS-free & raw decoding | [child1_perception/detector.py](../../child1_perception/detector.py), [train.py](../../child1_perception/train.py), [export.py](../../child1_perception/export.py), [requirements-train.txt](../../child1_perception/requirements-train.txt) | Added `select_onnx_providers` / `create_onnx_session` (`TensorRT -> CUDA -> CPU`), dual YOLO decoders (`[1,N,6]` & `[1,4+C,N]`), RF-DETR training branch, isolated train deps | **Tested on Synthetic ONNX Fixtures.** `ultralytics`, `rfdetr`, `mlflow`, and `trtexec` untested (`Not Implemented` direct `.engine` runtime loader). |
| **Child 2:** DINOv2-small/SigLIP2 metric training, L2-norm FAISS index, non-overwrite guard, `< 1%` FPR cutoff | [child2_matching/matcher.py](../../child2_matching/matcher.py), [build_index.py](../../child2_matching/build_index.py), [train.py](../../child2_matching/train.py), [requirements-train.txt](../../child2_matching/requirements-train.txt) | Added `l2_normalize`, `siglip2_onnx` preprocessing, FAISS dim/`labels.json` validation, `--reexport-laptop` & DINOv2/SigLIP2 overwrite guard, `evaluate_threshold_metrics`, isolated train deps | **Tested on Synthetic Encoder & Tiny Vision ONNX Fixtures.** Real `DINOv2`/`SigLIP2` PyTorch fine-tuning untested; `<1%` real FPR unproven. |
| **Child 3:** 5 typed tools, LoRA->GGUF Q4_K_M, Ollama strict JSON, rule validation & prompt-injection immunity | [child3_action/tools.py](../../child3_action/tools.py), [reasoner.py](../../child3_action/reasoner.py), [train_lora.py](../../child3_action/train_lora.py), [Modelfile](../../child3_action/Modelfile), [requirements-train.txt](../../child3_action/requirements-train.txt) | Added `extract_json_text`, `_DecisionModel` Pydantic strict validation, `validate_tool_call` gate on Ollama outputs, untrusted DB data prompt guard, isolated train deps | **Policy Tested / Ollama & Injection Mock-Tested.** Live `Qwen3.5` LoRA training, GGUF quantization, and live Ollama inference untested. |

### 3.4 Harmonizing Rules 1–5, Database, Mother & Review Loop

| Requirement | Files & Functions | Step 3 Changes | Evidence Status & Gaps |
|---|---|---|---|
| **Rule 1–2:** Envelopes, schemas, MQTT ACLs, `256 KB` limit | [contracts/validator.py](../../contracts/validator.py), [swarm_common/mqtt_client.py](../../swarm_common/mqtt_client.py), [deploy/mosquitto/acl](../../deploy/mosquitto/acl) | Enforced ACL-before-schema in `PahoSwarmBus.publish`, strict TLS context builder, and automated Mosquitto ACL parity test | **Tested on `InMemorySwarmBus` + Mock `Paho` + Real OpenSSL Sockets.** Live `mosquitto` daemon untested. |
| **Rule 3–4:** Motion check, `0.5–0.7` persistence x3, `similarity_threshold`, scene dedup, retry-once, 2 s watchdog, degraded queue, shadow mode | [orchestrator/pipeline.py](../../orchestrator/pipeline.py), [orchestrator/rules.yaml](../../orchestrator/rules.yaml) | Enforced `child2.similarity_threshold`, replaced unbounded list with `deque(maxlen=health.max_degraded_frames)`, persisted escalations before Mother, thread-locked shared state | **Implemented & Tested (incl. 8-thread concurrency test).** |
| **Database (PostgreSQL 16 / SQLite):** Parameterized queries, PO transactional updates, `swarm_child3` least privilege | [swarm_common/db.py](../../swarm_common/db.py), [deploy/postgres/init.sql](../../deploy/postgres/init.sql) | Added `record_receiving_event` atomic PO transactions, `trace_id` event idempotency, Postgres `RETURNING` IDs & native `bool` bindings | **Tested on SQLite + Mocked `psycopg` + Static SQL.** Live Postgres 16 container untested. |
| **Rule 5 / Mother & Review UI:** Escalation listener, `/health`, stateful UI, resolved & trace inspection, `ingest_feedback.py` staging | [mother/service.py](../../mother/service.py), [mother/ingest_feedback.py](../../mother/ingest_feedback.py), [review/app.py](../../review/app.py) | Added Mother `/health`, `trace_id` escalation enrichment, feedback staging script without auto-overwrite, stateful `st.radio` nav + Resolved & Trace JSON Inspector + PO table | **Tested via `AppTest`, Unit Tests & In-Memory Socket Handler.** Live Ollama `qwen3-vl:32b` & browser automation of new Inspector not run. |

### 3.5 Security, Testing & Container Deployment

| Requirement | Files | Status | Critical Gaps |
|---|---|---|---|
| `make test-all` & regression gate against prior report | [eval/run_all.py](../../eval/run_all.py), [eval/replay.py](../../eval/replay.py), [eval/failure_tests.py](../../eval/failure_tests.py) | **Implemented & Tested** | Replay runs on synthetic bench renders & in-memory bus, not multi-container Docker. |
| mTLS certs, broker ACLs, Postgres roles, container hardening (`read_only`, `USER swarm`, `internal: true`) | [deploy/docker-compose.yml](../../deploy/docker-compose.yml), [deploy/make_certs.sh](../../deploy/make_certs.sh), [deploy/docker/](../../deploy/docker/Dockerfile.python) | **Static Configs Present / Blocked for Runtime** | Missing `child3_action` in `orchestrator` container; `0600` `.key` vs `UID 10001`/`1883` EACCES; uninitialized `ollama-child3`; L4T Python 3.12 / CPU ORT mismatch; Trivy/Prometheus/Grafana missing. |
| Rollback & Model Hash Locking | [deploy/rollback.sh](../../deploy/rollback.sh), [deploy/verify_models.py](../../deploy/verify_models.py), [deploy/models.lock](../../deploy/models.lock) | **Implemented & Locally Verified** | `rollback.sh` tested on temp dirs without active Docker daemon (`docker info` unreachable). |

---

## 4. Cross-References

- Module inventory: [IMPLEMENTATION_STATUS.md](../../docs/archive/IMPLEMENTATION_STATUS.md)
- System flows & contracts: [ARCHITECTURE.md](../../docs/runtime-architecture.md)
- Measured benchmarks & test classification: [TESTING_AND_BENCHMARK_REPORT.md](../../docs/archive/TESTING_AND_BENCHMARK_REPORT.md)
- Environment setup & hardening procedures: [DEPLOYMENT_GUIDE.md](../../docs/deployment.md)
- Complete list of blockers & "Do Not Claim" boundaries: [KNOWN_LIMITATIONS.md](../../docs/known-limitations.md)
