# Known Limitations and Deployment Blockers

**Audit Date:** 2026-12-17 (Docker build fix + updated below: 2026-12-19)  
**Overall Verdict:** Local CPU/SQLite pipeline passes all `78` unit/integration tests, synthetic `make test-all` gates, and experimental MLX student distillation held-out evaluations. The `orchestrator` container build bug is now fixed and verified (see §2.1). Human label sign-off is complete (`150/150`, `0` pending). **PostgreSQL/Mosquitto live integration, cluttered-scene Child 1 object detection, and Jetson Orin NX readiness remain unverified or blocked.**

---

## 1. Risk Summary Table

| Severity | Area | Summary | Primary File(s) |
|---|---|---|---|
| ~~Critical~~ **FIXED** | Docker (`orchestrator`) | ~~`Dockerfile.python` omits `child3_action`~~ Now always `COPY child3_action /app/child3_action` regardless of `SERVICE_DIR`; verified with `docker build` + `python -c "from orchestrator.pipeline import SwarmOrchestrator"` inside the built image on 2026-12-19 | [Dockerfile.python](deploy/docker/Dockerfile.python), [pipeline.py](orchestrator/pipeline.py#L14-L19) |
| **Critical** | mTLS Key Permissions | `make_certs.sh` sets `0600` host-owned keys while containers run as non-root `UID 10001` (`swarm`) / `UID 1883` (`mosquitto`) -> `PermissionError` | [make_certs.sh](deploy/make_certs.sh#L55-L60), [Dockerfile.python](deploy/docker/Dockerfile.python#L8-L18) |
| ~~Critical~~ **FIXED (locally)** | Live Services | Live PostgreSQL 16 and Eclipse Mosquitto 2.0 now installed via Homebrew and exercised directly: [contracts/tests/test_live_mosquitto_broker.py](contracts/tests/test_live_mosquitto_broker.py) boots a real `mosquitto` process with the repo's real `deploy/certs/*` and `deploy/mosquitto/acl` and drives it with the project's own `PahoSwarmBus`; [orchestrator/tests/test_live_postgres.py](orchestrator/tests/test_live_postgres.py) boots a real ephemeral Postgres 16 cluster, applies `init.sql`, and exercises `SwarmDatabase`'s transactional `record_receiving_event` + the `swarm_child3` least-privilege role, all against the real server (not `_FakePahoClient`/`_FakePgConn`). Both are skipped automatically on a machine without those binaries. **Still not run on the actual Jetson Orin NX target hardware or inside the Docker Compose network** — that specific gap remains open. | [init.sql](deploy/postgres/init.sql), [mosquitto.conf](deploy/mosquitto/mosquitto.conf) |
| **High** | Compose `camera` & `ollama-child3` | `camera` exits on missing video device; `ollama-child3` mounts `/models:ro` without `ollama create` bootstrap; `child3` GGUF absent | [docker-compose.yml](deploy/docker-compose.yml#L48-L203), [Modelfile](child3_action/Modelfile) |
| **High** | Jetson L4T Dockerfiles & TensorRT | `Dockerfile.child1`/`child2` request `python3.12` on Ubuntu 22.04 JetPack 6 and CPU `onnxruntime`; no direct `.engine` loader | [Dockerfile.child1](deploy/docker/Dockerfile.child1), [Dockerfile.child2](deploy/docker/Dockerfile.child2), [detector.py](child1_perception/detector.py) |
| **High** | Synthetic Baselines vs. Target Models | Active models are synthetic CPU `saliency.onnx`, Fisher LDA+SVD 32-D ONNX, and `policy` backend — real `<1%` FPR & LLM accuracy unproven (the Child 3 MLX LoRA adapter scores 97.41% model-only / 100% as deployed, but only on synthetic rows drawn from the training seed scenarios) | [models.lock](deploy/models.lock), [reasoner.py](child3_action/reasoner.py) |
| **High** | Dev Credentials & Single-Host SANs | Default password `change_me_local_only` in SQL/Compose; `broker.crt` lacks multi-host LAN IP SAN | [init.sql](deploy/postgres/init.sql), [docker-compose.yml](deploy/docker-compose.yml), [make_certs.sh](deploy/make_certs.sh#L25) |
| ~~Medium~~ **PARTIALLY FIXED** | Unimplemented Tooling / `.dvc` | `.dvc/` now initialized with a local remote; `data/dvc.yaml`'s `prepare_splits` stage had a real bug (wrong relative paths, a `--raw-dir` flag that never existed) fixed and verified via `dvc repro` on 2026-12-19 (see [deploy/security/TRIVY_SCAN_REPORT.md](deploy/security/TRIVY_SCAN_REPORT.md) for Trivy, now run against every locally-buildable image: 0 CRITICAL). Prometheus/Grafana, FiftyOne, CVAT, OpenVINO, vLLM, and Grounding DINO remain unimplemented. | [data/dvc.yaml](data/dvc.yaml), [docs/licenses.md](docs/licenses.md) |
| **Medium** | Child 3 LoRA outside its training data | On the 30 real held-out photos (dashboard Model Demo tab) the LoRA agrees with the policy on 8 of 18 Child 3 decisions and escalates the other 10 (it was trained with a 0.90 similarity threshold on the bench catalog). It takes ~3 s per decision against a 2.0 s Child 3 timeout, and must run in its own process (`review/lora_worker.py`) because PyTorch's libomp crashes next to FAISS's. Policy stays the default backend. | [MODEL_CARD.md](models/child3/child3-qwen25-1.5b-lora-v1/MODEL_CARD.md), [model_demo.py](review/model_demo.py) |
| **Low** | Container `review` Live Runner & Sandbox Loopback | Container `review` lacks child/camera packages for `Live Swarm Runner`; host sandbox blocks outbound `127.0.0.1` `socket.connect` in tests | [app.py](review/app.py), [test_mother.py](mother/tests/test_mother.py#L72-L120) |

---

## 2. Detailed Deployment Blockers (From Step 5 Audit)

1. **`orchestrator` Container Startup Failure (`ModuleNotFoundError`) — FIXED 2026-12-19:**
   - [orchestrator/pipeline.py](orchestrator/pipeline.py#L14-L19) imports `RuleViolationError`, `SwarmTools`, `execute_tool_call`, and `validate_tool_call` from `child3_action.tools`.
   - [deploy/docker/Dockerfile.python](deploy/docker/Dockerfile.python#L14-L18) previously copied only `contracts`, `swarm_common`, and `${SERVICE_DIR}` (`orchestrator`), so the `orchestrator` image lacked `child3_action`. It now always runs `COPY child3_action /app/child3_action` before the `${SERVICE_DIR}` copy, regardless of which service is being built. Verified with `docker build -f deploy/docker/Dockerfile.python --build-arg SERVICE_DIR=orchestrator .` followed by `python -c "from orchestrator.pipeline import SwarmOrchestrator"` inside the resulting image — import succeeds.
2. **Non-Root Container vs. `0600` Key File Permission Conflict:**
   - [deploy/make_certs.sh](deploy/make_certs.sh#L5-L60) locks `deploy/certs/` (`chmod 700`) and private keys (`chmod 600`) to the host user executing the script.
   - Containers execute as `USER swarm` (`UID 10001`) or `mosquitto` (`UID 1883`), causing `EACCES` when reading `:ro` mounted `.key` files on Linux hosts unless UID/GID ownership or secrets permissions are adapted.
3. **Zero Runtime Proof for Live PostgreSQL 16 & Live Mosquitto 2.0:**
   - `psycopg 3` code paths (native `bool`, `RETURNING`, `FOR UPDATE`, rollback) were tested only against a mock cursor (`_FakePgConn`), and `PahoSwarmBus` was tested against `_FakePahoClient` plus in-process `socket.socketpair()` TLS handshakes. Real Mosquitto CN ACLs (`use_identity_as_username true`), `max_packet_size`, and Postgres `swarm_child3` privilege denials remain unverified.
4. **`camera` & `ollama-child3` Runtime Wiring:**
   - Base Compose (`docker-compose.yml`) launches `camera` without a mapped `/dev/video0` or RTSP URL; [`capture_video_stream`](camera/capture.py#L183-L185) exits with `RuntimeError` if capture cannot open.
   - `ollama-child3` mounts `/opt/swarm/models/child3/...:/models:ro` without initializing `/root/.ollama` via `ollama create child3-qwen35-2b -f /models/Modelfile`, `child3` does not `depends_on ollama-child3`, and the Qwen3.5 GGUF file does not exist (`pending-lora-export`).
5. **Jetson L4T Container & TensorRT Gaps:**
   - `Dockerfile.child1` and `Dockerfile.child2` target JetPack 6 (`nvcr.io/nvidia/l4t-*:r36.3.0`) but call `apt-get install python3.12` (absent from Ubuntu 22.04 default repos) and install CPU `onnxruntime` instead of Jetson GPU/TensorRT runtime wheels.
   - `Child1Detector` uses ONNX Runtime `TensorrtExecutionProvider` on `.onnx` files rather than loading pre-built `.engine` files generated by `child1_perception/export.py --tensorrt`.

---

## 3. Model, Dataset, and Environment Limitations

- **Synthetic Data Only:** All `187` split frames (`data/splits/`) and `200` golden clips (`eval/golden/`) are procedurally rendered 640x480 geometric parts. Models trained or evaluated on synthetic renders will not generalize to real factory camera optics, lighting glare, background clutter, or part variation without collecting the DOCX-specified `5,000–10,000` real frames.
- **Unproven `< 1%` Real FPR & Live LLM Behavior:** On the `30`-image untouched Open Images test split ([eval/reports/DISTILLATION_EVALUATION_REPORT.md](eval/reports/DISTILLATION_EVALUATION_REPORT.md)), the experimental MLX-distilled `dinov2-small` student (`child2-student-dinov2s-mlx-v1`) achieved `0.8333` raw Top-1 (`0.7917` at cutoff `0.8689`), `0.6667` unknown-rejection (`0.3333` false-positive rate due to `unknown:Camera` 2/2 visual overlap with `ELEC-HDP`), vs. zero-shot `dinov2-small` `0.8750` (`+1` sample variance on low-shot `IND-AUT`) and `0.2500` on `bench_onnx`/from-scratch CNN (`0.2500`). `< 1%` real-world FPR on `100+` real test negatives and live `Qwen3.5-2B` GGUF inference remain unproven.
- **Automated Candidate Pseudo-Label Boundary (`143` Pending Review):** Experimental student training (`89` train / `11` val) used AI-audited candidate pseudo-labels (`candidate_training_manifest.json`) while keeping `data/distill/verified_labels/` (`7` files) untouched and `training_readiness_report.json` `BLOCKED`. Must NOT be reported as human-verified ground truth.
- **Child 1 Saliency Limitation on Cluttered Real Scenes:** Default `child1-bench-v1/saliency.onnx` assumes uniform desk corners (`4/30` test scenes ignored or mis-cropped when run full-frame against Open Images scenes); real `YOLO26`/`RF-DETR` training remains required for production cluttered backgrounds.
- **Manual Feedback Promotion Boundary:** [mother/ingest_feedback.py](mother/ingest_feedback.py) validates and stages reviewed `data/feedback/*.json` crops into `data/feedback_staged/`, intentionally performing no automated model training or weight replacement.
- **Security & Sandbox Notes:**
  - `change_me_local_only` credentials in [deploy/postgres/init.sql](deploy/postgres/init.sql) and Compose defaults are unsafe outside local development.
  - Because this environment's sandbox forbids `socket.connect()` to `127.0.0.1`, [`test_mother_http_health_endpoint`](mother/tests/test_mother.py#L72-L120) exercised `ThreadingHTTPServer`'s request handler in-process via `_FakeSocket` rather than an external TCP client socket.

---

## 4. Explicit "Do Not Claim" Boundaries

Until the corresponding live services and hardware tests are executed and recorded:
1. **Do NOT claim** production readiness, Jetson Orin NX readiness, or TensorRT `.engine` execution.
2. **Do NOT claim** live PostgreSQL 16 or live Mosquitto 2.0 runtime verification (state explicitly that SQLite + mocks + OpenSSL sockets were tested).
3. **Do NOT claim** real-world `< 1%` false-positive rate, real-world `>= 95%` action accuracy, `< 1 s` Jetson latency, or 8-hour hardware soak completion.
4. **Do NOT claim** that `Qwen3.5-2B` LoRA fine-tuning, a Child 3 GGUF/Jetson build, or live `Qwen3-VL-32B` inference has been executed in this repository. A `Qwen2.5-1.5B-Instruct-4bit` LoRA adapter **was** trained and evaluated with MLX on 2026-12-20 ([MODEL_CARD.md](models/child3/child3-qwen25-1.5b-lora-v1/MODEL_CARD.md)); its accuracy is measured on synthetic in-distribution data only.
5. **Do NOT claim** `Prometheus` / `Grafana` observability is operational. (`.dvc` with a local remote and a `Trivy` scan of the locally buildable images were added on 2026-12-19; see the table above.)
