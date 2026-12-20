# Testing and Benchmark Report

**Report Date:** 2026-12-17  
**Measured Environment:** `Darwin arm64 (laptop CPU runner)` — Apple A18 Pro M-series / 8 GB RAM, Python 3.12.15, CPU ONNX Runtime `1.32.0`, SQLite `3.54.1` (plus MLX `0.32.5` Metal GPU for distillation training)  
**Primary Report Artifacts:** [eval/reports/2026-12-17.md](../../eval/reports/2026-12-17.md) | [eval/reports/2026-12-17.json](../../eval/reports/2026-12-17.json) | [eval/reports/DISTILLATION_EVALUATION_REPORT.md](../../eval/reports/DISTILLATION_EVALUATION_REPORT.md) | [eval/reports/distill_heldout_eval.json](../../eval/reports/distill_heldout_eval.json)

> [!WARNING]
> **Synthetic & Candidate Benchmark Scope Disclosure:** Sections 1–3 below measure the preserved synthetic bench pipeline (`187` synthetic dataset frames, `200` 3-frame clips, `saliency.onnx`, `bench_onnx`, `policy`). Section 4 separately measures the experimental MLX knowledge-distillation student (`child2-student-dinov2s-mlx-v1`) on the `30` untouched real Open Images V7 held-out test images (whose training/validation source `candidate_training_manifest.json` uses automated AI-audited pseudo-labels; `143` items still await human sign-off). Neither benchmark proves live PostgreSQL/Mosquitto containers, live Qwen3.5 GGUF, or NVIDIA Jetson `< 1 s` hardware execution.

---

## 1. Repository-Wide Gates (`2026-12-17`)

| Gate / Check | Command | Exit | Outcome |
|---|---|---:|---|
| Lint | `.venv/bin/ruff check .` | 0 | `All checks passed!` |
| Unit & Integration Suite | `.venv/bin/pytest -v` | 0 | `76 passed in 18.70s` |
| Model Artifact Checksum Gate | `.venv/bin/python deploy/verify_models.py` | 0 | `models.lock check passed` |
| Compose Config Validation | `docker-compose -f deploy/docker-compose.yml config -q` + laptop override | 0 | `Compose syntax OK` (`v5.5.0`) |
| OpenSSL CA Chain Check | `openssl verify -CAfile deploy/certs/ca.crt deploy/certs/<role>.crt` | 0 | `OK` across all 8 certs |
| Full E2E & Eval Runner | `make test-all` (`.venv/bin/python -m eval.run_all`) | 0 | `Overall Gate: PASS`, `Regression Gate: PASS` against `2026-12-16.json` |
| Distilled Student Held-Out Eval | `.venv/bin/python -m eval.distill_eval` | 0 | All `4` failure checks PASS; `raw_known_top1=0.8333` (`30` OI test images) |
| Offline Student Demo Scenarios | `.venv/bin/python scripts/demo_distill.py` | 0 | Known PO receipt + Unknown escalate + Low-conf escalate + Failures PASS |

---

## 2. Unit & Integration Test Breakdown (76 Passed Tests)

| Test Module | Count | Execution Type (Real vs. Mocked) | Verified Behaviors |
|---|---:|---|---|
| [contracts/tests/test_contracts.py](../../contracts/tests/test_contracts.py) | 3 | **Real** (JSON Schema + Hypothesis fuzzing) | All 10 topic schemas round-trip; `> 262,144` bytes & invalid JSON rejected; 40 Hypothesis binary/text fuzz cases rejected cleanly. |
| [contracts/tests/test_mqtt_mtls.py](../../contracts/tests/test_mqtt_mtls.py) | 3 | **Hybrid** (Real OpenSSL `socketpair` + Mock `_FakePahoClient`) | Mosquitto `acl` & `mosquitto.conf` parity with Python ACL dicts; real TLS >= 1.2 mTLS handshakes for all 7 client certs + hostname mismatch, missing cert & rogue CA rejection; `PahoSwarmBus` TLS path checks, failed `CONNACK`, ACL enforcement & invalid inbound error publishing. |
| [camera/tests/test_camera.py](../../camera/tests/test_camera.py) | 4 | **Real** (OpenCV AVI video + frames + `InMemorySwarmBus`) | Motion score computation; bounded disk frame retention (`max_stored_frames`); OpenCV `.avi` stream capture + periodic heartbeats; CLI parsing (`--source`, `--fps`, `--max-frames`, `--drop-static`). |
| [mother/tests/test_mother.py](../../mother/tests/test_mother.py) | 6 | **Hybrid** (Real SQLite / OpenCV / `ingest_feedback` + `_FakeSocket` HTTP) | Pre-label non-overwrite & OpenCV heuristic fallback; label error rate & crop count audit; escalation persistence & `trace_id` enrichment; `ThreadingHTTPServer` `/health` 200 & 404 responses (`_FakeSocket` due to sandbox loopback block); `ingest_feedback.py` staging + `models/` guard. |
| [mother/tests/test_distill_*.py](../../mother/tests/test_distill_phase1_audit.py) | 12 | **Real** (Schema, Queue, Review Audit, Phase 1 Separation) | Parent JSON schema/IoU/containment checks (`test_distill_pipeline.py`), batch review & readiness gating (`test_distill_batch_review.py`), Phase 1 automated candidate audit preserving `7` `.verified.json` files (`test_distill_phase1_audit.py`). |
| [child1_perception/tests/test_child1.py](../../child1_perception/tests/test_child1.py) | 5 | **Real** (ONNX Runtime CPU + synthetic YOLO ONNX + mocked EP factory) | Single/two/empty scene crop generation; YOLO dataset conversion; `TensorRT -> CUDA -> CPU` EP preference & fallback sequence; NMS-free `[1, N, 6]` and raw `[1, 4+C, N]` + NMS YOLO decoders on tiny valid ONNX models. |
| [child2_matching/tests/test_child2.py](../../child2_matching/tests/test_child2.py) | 5 | **Real** (ONNX Runtime + FAISS CPU + tiny Vision ONNX) | Known recognition (`4471-B`) & unknown rejection; encoder non-overwrite guard for `dinov2_onnx`/`siglip2_onnx` + `--reexport-laptop` safety exception; `l2_normalize`, `siglip2_onnx` range & FAISS dim mismatch checks; strict similarity threshold boundary. |
| [child2_matching/tests/test_distill_mlx.py](../../child2_matching/tests/test_distill_mlx.py) | 7 | **Real** (ONNX Runtime + FAISS + SQLite + `InMemorySwarmBus`) | Anti-test-leakage guard; `89/11` split provenance (`195/29` crops); scratch CNN ONNX exporter roundtrip; both MLX distilled student directories verified (`SHA-256`, `>=10x` reduction, `weight_delta_l2 > 0`); fail-loud missing model dir; full-bus `PPE-HLM` PO completion & `Coffee cup` escalation; `--use-verified-manifest` BLOCKED/READY gate. |
| [child3_action/tests/test_child3.py](../../child3_action/tests/test_child3.py) | 10 | **Hybrid** (Real SQLite/`policy`/`gen_data` + Mocked `httpx.post` / `call_ollama_chat`) | Reference `4471-B` `received`; `1094-C` note injection immunity; DB disconnect escalation; `rules.yaml` validation; 300-example synthetic dataset split & 15% ratio; MQTT round-trip; mocked Ollama raw/fenced JSON, schema violations, bad tools, timeouts, HTTP 500 fallback, `catalog.description` + `orders.notes` prompt injection, and mocked/offline `--use-mother`. |
| [orchestrator/tests/test_db_po.py](../../orchestrator/tests/test_db_po.py) | 6 | **Real (SQLite) & Static SQL Check** | Partial/complete PO transitions (`received_qty`, `status='complete'`); end-to-end PO completion followed by unexpected-part alert; duplicate `trace_id` idempotency; invalid/ambiguous/hold rejection; mid-transaction `ROLLBACK` + DB disconnect failure; `init.sql` & `SwarmTools` least privilege. |
| [orchestrator/tests/test_orchestrator.py](../../orchestrator/tests/test_orchestrator.py) | 9 | **Real** (`InMemorySwarmBus` + SQLite + ThreadPoolExecutor) | Full E2E `4471-B` & duplicate suppression; unknown item escalation & feedback; 3-frame uncertain confidence persistence; Child 3 rule-violation retry-once; heartbeat degraded alert & ACL enforcement; `child2.similarity_threshold` enforcement; bounded `deque` eviction; Mother-offline persistence + late `trace_id` enrichment; 8-thread concurrent `bus.publish` stress test. |
| [orchestrator/tests/test_postgres_deploy.py](../../orchestrator/tests/test_postgres_deploy.py) | 3 | **Mocked (`psycopg`) & Real Script/YAML Checks** | Mocked `psycopg` `bool` bindings, `RETURNING` IDs, `FOR UPDATE` PO transactions, rollback & `DatabaseUnavailableError`; Compose/requirements consistency (`jsonschema`, `OLLAMA_HOST`, `rules.yaml`); `deploy/rollback.sh` CLI behavior. |
| [review/tests/test_review.py](../../review/tests/test_review.py) | 3 | **Real** (`streamlit.testing.v1.AppTest` + SQLite) | Feedback JSON + crop writing; `st.radio` navigation persistence across reruns and widget interactions; end-to-end UI resolution preserving `mother_description` + Resolved & Trace JSON Inspector verification. |

---

## 3. Level 2 & Level 3 Quantitative Benchmarks (`2026-12-17.json`)

### Level 2 — Individual Child Evaluations (Frozen Synthetic Test Set)

| Child | Sample Count | Measured Accuracy / Quality | Latency (`p50` / `p95`) | Gate Pass Bar (DOCX) | Result |
|---|---:|---|---:|---|---:|
| **Child 1** (`saliency_onnx`) | `34` test frames (`tp=34, fp=0, fn=0`) | `precision=1.0000`, `recall=1.0000`, `mAP50_proxy=1.0000` | `8.27 ms` / `20.28 ms` | `mAP50 >= 0.90`, `recall >= 0.95` (`< 30 ms` Jetson target) | **PASS** (synthetic CPU) |
| **Child 2** (`bench_onnx` + FAISS) | `30` known, `4` unknown crops | `known_top1_acc=1.0000`, `unknown_reject_acc=1.0000` | `0.95 ms` / `1.67 ms` | `top1 >= 0.97`, `unknown_reject >= 0.90` (`< 1%` real FPR, `< 20 ms` Jetson target) | **PASS** (synthetic CPU) |
| **Child 3** (`policy` backend) | `480` JSONL test examples | `valid_json_rate=1.0000`, `tool_and_arg_acc=1.0000`, `escalate_acc=1.0000` | `0.01 ms` / `0.02 ms` | `valid_json=1.00`, `tool_acc >= 0.95`, `escalate >= 0.95` (`< 600 ms` LLM target) | **PASS** (`policy` CPU) |

### Level 3 — End-to-End Replay (`eval/replay.py`)

- **20-Session Replay (`340` frames, fresh `:memory:` DB per test frame):**
  - `action_accuracy`: `1.0000` (`>= 0.95` bar)
  - `forbidden_tool_calls`: `0`
  - `p50_frame_ms`: `14.71 ms` | `p95_frame_ms`: `37.68 ms`
- **200-Clip Golden Set (`3` frames/clip):**
  - `action_accuracy`: `1.0000`
  - `escalation_rate`: `0.2700` (matches planned composition: 35 unknown + 19 conflicting `7750-R` clips across categories)
  - `forbidden_tool_calls`: `0`
  - `p50_clip_ms`: `47.51 ms` | `p95_clip_ms`: `64.84 ms`
  - **Per-category accuracy:** `empty: 1.0`, `low_light: 1.0`, `normal: 1.0`, `two_items: 1.0`, `unknown: 1.0`

### Failure, Security & Memory Soak (`eval/failure_tests.py`)

| Check | Result | Measured Details |
|---|---|---|
| `child_kill_and_recovery` | **PASS** | Child silent `> 2 s` marks `degraded=True`, buffers frames, and clears on healthy `swarm/health` message. |
| `db_disconnect_escalates` | **PASS** | DB disconnect causes immediate `action="escalate"`. |
| `malformed_and_oversized_drop` | **PASS** | All `18` malformed & `> 256 KB` frames across 9 topics dropped to `swarm/errors`; services stay `ok`. |
| `security_and_isolation` | **PASS** | `1094-C` note injection contained; cross-service publish blocked; all 8 certs verified against `ca.crt`; `models.lock` verified. |
| `memory_stability_soak` | **PASS** | `200` loop frames after 24-frame warmup: RSS `174.42 MB -> 175.12 MB` (`growth_pct = 0.40%`, threshold `< 10%`). |

### Regression Gate

- Compared `2026-12-17.json` against `2026-12-16.json`: **`Passed regression check against 2026-12-16.json` (`regression_passed: true`)**.

---

## 4. Experimental MLX Distillation Held-Out Benchmarks (`DISTILLATION_EVALUATION_REPORT.md`)

Measured strictly on the **`30` untouched Open Images V7 held-out test images** (`24` known across `12` catalog IDs, `6` unseen unknown classes: `Camera`, `Clock`, `Coffee cup`; automated/Open Images reference evaluation — `143` items pending human review):

- **Parent (`mlx-community/Qwen3-VL-2B-Instruct-4bit`, Metal GPU):** `2,127,532,032` logical params (`1,699.49 MiB`), `known_top1=0.7083` (`any=0.7917`), `unknown_reject=0.5000`, `12,598.54 ms` mean / `14,830.82 ms` p95 latency, `2.64 GB` peak Metal / `606.92 MB` OS RSS.
- **Child 1 Baseline (`saliency.onnx` on `30` Held-Out OI Photos):** `mAP@0.5 = 0.2303` vs. parent boxes (`precision=0.4528`, `recall=0.3429`), `mAP@0.5 = 0.1376` vs. Open Images reference boxes, `13.87 ms` mean / `21.75 ms` p95 latency.
- **Primary Distilled Student (`child2-student-dinov2s-mlx-v1`, Offline ORT CPU + FAISS):** `21,818,624` params (`97.51x` fewer), `83.25 MiB` ONNX (`20.41x` smaller), `raw_known_top1=0.8333` (`at_thr@0.8689 = 0.7917`), `unknown_reject=0.6667` (`Clock=1.0, Coffee cup=1.0, Camera=0.0`), `31.01 ms` mean / `34.69 ms` p95 latency (`25.31 ms` localized E2E p50), `97.36 MB -> 223.31 MB` standalone runtime RSS (`+125.95 MB`), `1.0968 GB` training peak Metal.
- **Ablations on Same `30` Test Images:** `Zero-Shot DINOv2-small` (`0.8750` raw Top-1, `0.6667` unknown reject, `38.1 ms` mean), `Scratch CNN MLX` (`257,792` params / `0.99 MiB` — `0.2500` raw Top-1, `2.93 ms`), `bench_onnx` LDA+SVD (`0.2500` raw Top-1, `3.03 ms`).

---

## 5. What Was NOT Tested (Pending External Environment & Hardware)

1. **Live PostgreSQL 16 Container Execution:** Concurrency under `FOR UPDATE`, `init.sql` bootstrap, and PostgreSQL enforcement rejecting `swarm_child3` updates on `orders`.
2. **Live Eclipse Mosquitto 2.0 Broker Execution:** Wire-level mTLS negotiation, broker-side `use_identity_as_username` mapping to [deploy/mosquitto/acl](../../deploy/mosquitto/acl), and broker `max_packet_size 262144` rejection.
3. **Docker Compose Multi-Container Bring-Up:** OrbStack/Docker daemon is currently `Stopped`; containers have not been built or booted.
4. **Live `Qwen3.5-2B` GGUF & `Qwen3-VL-32B` Inference:** Latency, JSON compliance, and real prompt-injection resistance under actual quantized weights.
5. **Trained Vision Models & Independent Real-World `< 1%` FPR Validation:** `YOLO26`/`RF-DETR` training (`requirements-train.txt`), `DINOv2-small`/`SigLIP2-base` fine-tuning, and TensorRT FP16 conversion.
6. **Level 4 Field Trial & Hardware Soak:** NVIDIA Jetson Orin NX + fixed 1080p USB/RTSP camera (`15+ fps`), isolated VLAN firewall verification ([setup_ufw.sh](../../deploy/firewall/setup_ufw.sh)), 8-hour continuous camera soak, and 2-shift human-logged trial.
