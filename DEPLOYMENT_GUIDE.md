# Deployment Guide

> [!CAUTION]
> **DO NOT DEPLOY DIRECTLY TO PRODUCTION OR JETSON HARDWARE AS-IS.**  
> As documented in the Step 5 readiness audit and [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), **local CPU development/CI passes**, whereas **containerized Docker Compose and Jetson L4T deployments are currently BLOCKED** by five critical/high packaging, permission, initialization, and hardware gaps that have not yet been executed against a running Docker daemon, live PostgreSQL 16, live Mosquitto 2.0, or Jetson Orin NX.

---

## 1. Prerequisites by Environment

| Environment | Hardware / OS | Verified Working Status | Purpose |
|---|---|---|---|
| **Laptop CPU Dev (Tested)** | macOS / Linux (`arm64` / `x86_64`), >= 8 GB RAM, Python 3.12 | **Verified Locally (`2026-12-17`)** | Unit tests, synthetic replay, ONNX CPU baselines, Streamlit Review UI, `InMemorySwarmBus` + SQLite. |
| **Containerized Staging (Blocked)** | Linux/macOS with running Docker Daemon & Compose, PostgreSQL 16, Mosquitto 2.0 | **Blocked (See Section 3)** | Live mTLS MQTT, Postgres least-privilege roles, container networking (`swarm_isolated`). |
| **Target GPU + Edge (Blocked)** | GPU Server (48 GB VRAM, Ubuntu 24.04) + Jetson Orin NX 16 GB (JetPack 6) + 1080p USB/RTSP camera | **Blocked / Unavailable Hardware** | Real `YOLO26`/`RF-DETR`, `DINOv2`/`SigLIP2`, `Qwen3.5-2B` GGUF, `Qwen3-VL:32B`, TensorRT, isolated VLAN, Level 4 8 h soak. |

---

## 2. Verified Local Development & Verification Workflow

Run these commands inside the repository root (`/Users/shivanshpandey/Downloads/model_swarm` or your local clone) with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt -r child1_perception/requirements.txt \
  -r child2_matching/requirements.txt -r child3_action/requirements.txt \
  -r orchestrator/requirements.txt -r mother/requirements.txt -r review/requirements.txt

# 1. Generate synthetic data, baselines & golden set (if not already present)
make data
make models
make golden

# 2. Verify lint, 75 unit/integration tests, model lock hashes & full eval report
.venv/bin/ruff check .
.venv/bin/pytest -v
.venv/bin/python deploy/verify_models.py
make test-all
```

### Starting the Review Dashboard Locally
```bash
.venv/bin/streamlit run review/app.py --server.port 8501 --server.address 127.0.0.1
```
Open `http://127.0.0.1:8501` to inspect open/resolved escalations, view Trace JSONs, run single frames through `InMemorySwarmBus`, and save feedback into `data/feedback/`.

### Validating & Staging Reviewed Feedback (Never Auto-Overwrites `models/`)
```bash
.venv/bin/python -m mother.ingest_feedback \
  --feedback-dir data/feedback \
  --out-dir data/feedback_staged
```
`ingest_feedback.py` strictly validates JSON schema fields, `parts_catalog.json` IDs, `review_status`, and image readability, refusing any destination under `models/`.

### Experimental Apple Silicon MLX Knowledge Distillation & Offline Demo
Run Steps 1–2 outside any headless Metal sandbox on an Apple Silicon host (8 GB+ unified memory), then run Steps 3–4 completely offline on CPU:
```bash
.venv/bin/python -m mother.distill_phase1_audit
.venv/bin/python -m child2_matching.distill_mlx --mode extract
.venv/bin/python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42
.venv/bin/python -m eval.distill_eval
.venv/bin/python scripts/demo_distill.py
```
Artifacts export to standalone directories (`models/child2/child2-student-dinov2s-mlx-v1/`, `models/child2/child2-student-scratch-mlx-v1/`) without modifying [models/child1/child1-bench-v1](models/child1/child1-bench-v1/metadata.json), [models/child2/child2-dinov2s-v1](models/child2/child2-dinov2s-v1/metadata.json), or [deploy/models.lock](deploy/models.lock).

---

## 3. Mandatory Pre-Deployment Blocker Checklist (Must Resolve Before Compose Up)

Before booting `deploy/docker-compose.yml` or `deploy/docker-compose.laptop.yml`, resolve **all five Step 5 blockers**:

1. **Fix `orchestrator` Missing `child3_action` Copy ([deploy/docker/Dockerfile.python](deploy/docker/Dockerfile.python)):**
   - Currently [orchestrator/pipeline.py](orchestrator/pipeline.py#L14-L19) imports `child3_action.tools`, while `Dockerfile.python` only copies `contracts`, `swarm_common`, and `${SERVICE_DIR}`.
   - **Action:** Either relocate `tools.py` validation/interfaces under `swarm_common/` or copy `child3_action` into the `orchestrator` image build stage before running `docker compose build orchestrator`.
2. **Fix TLS Key Permissions (`0600`) for Non-Root Container UIDs ([deploy/make_certs.sh](deploy/make_certs.sh)):**
   - `make_certs.sh` sets `chmod 600` on `*.key` owned by the host user, whereas `Dockerfile.python`/`child1`/`child2` run as `UID 10001` (`USER swarm`) and `eclipse-mosquitto:2.0` drops to `UID 1883` (`mosquitto`).
   - **Action:** Assign host ownership or shared-group read permissions (`0440` with matching GIDs or per-service cert volume staging) so containers can read their respective `/certs/<role>.key` without granting cross-service key access or `0644`.
3. **Verify Live PostgreSQL 16 & Live Mosquitto 2.0 Enforcement:**
   - Boot only `broker` and `postgres` in staging first (`docker compose -f deploy/docker-compose.yml up -d broker postgres`).
   - Verify PostgreSQL role isolation by connecting as `swarm_child3` and confirming `SELECT` succeeds on `catalog`/`orders`, `INSERT` succeeds on `events`/`alerts`, and `UPDATE orders` is **denied** by PostgreSQL.
   - Verify Mosquitto rejects anonymous clients, clients without valid CA-signed client certs, and cross-role topic publishes (`deploy/mosquitto/acl`).
4. **Provision Camera Source & Bootstrap `ollama-child3` Before Starting Swarm Workers:**
   - Do not start `camera` under `docker-compose.yml` unless an attached `/dev/video0` device or RTSP URL is configured in `rules.yaml`; on macOS/Windows laptop Docker dev, use `-f deploy/docker-compose.laptop.yml` and run `.venv/bin/python -m camera.capture --source 0` on the host.
   - Populate `/opt/swarm/models/child3/<version>/` with the real GGUF + [Modelfile](child3_action/Modelfile) and run `ollama create child3-qwen35-2b -f /models/Modelfile` inside a writable Ollama volume before starting `child3`, or keep `SWARM_C3_BACKEND=policy` in laptop override mode.
5. **Rebuild & Validate Jetson L4T Containers & Models on Actual Hardware:**
   - Update [Dockerfile.child1](deploy/docker/Dockerfile.child1) and [Dockerfile.child2](deploy/docker/Dockerfile.child2) on JetPack 6 (`r36.3.0`, Ubuntu 22.04) so Python 3.12 toolchain and L4T `onnxruntime-gpu` / TensorRT wheels resolve without CPU wheel overwrites.
   - Train real camera models (`requirements-train.txt` on the 48 GB GPU server), export ONNX + calibrate Child 2 `< 1%` FPR on real validation crops, lock hashes via `.venv/bin/python deploy/verify_models.py --update`, and benchmark `< 1 s` e2e latency on Jetson.

---

## 4. Safe Security Hardening Checklist (Credentials, Certificates & Firewall)

> [!WARNING]
> **NEVER deploy using repository-committed dev secrets or certificates.**  
> `change_me_local_only` appears in [deploy/postgres/init.sql](deploy/postgres/init.sql) and as fallback defaults in [deploy/docker-compose.yml](deploy/docker-compose.yml). Repository certificates under `deploy/certs/` are development fixtures only.

1. **Rotate Database Passwords Before First Init:**
   - Set strong `POSTGRES_ADMIN_PASSWORD` and `POSTGRES_CHILD3_PASSWORD` environment variables before starting PostgreSQL for the first time, AND update the `swarm_child3` role password inside `deploy/postgres/init.sql` (or alter it via `ALTER ROLE swarm_child3 WITH PASSWORD '...'` on initialized volumes).
2. **Generate Fresh Production mTLS PKI Outside Git:**
   - Delete or regenerate `deploy/certs/` via `./deploy/make_certs.sh /etc/swarm/certs` (excluded from Git).
   - For multi-host Jetson (`10.42.0.20`) ↔ GPU server (`10.42.0.10`) deployments, extend `subjectAltName` in [make_certs.sh](deploy/make_certs.sh#L25) to include the GPU server's LAN IP/DNS name so strict `check_hostname = True` succeeds over TLS.
3. **Lock Down Isolated VLAN Firewall (Edge & GPU Hosts):**
   - Run [deploy/firewall/setup_ufw.sh](deploy/firewall/setup_ufw.sh) as root on Ubuntu/JetPack hosts (`sudo ./deploy/firewall/setup_ufw.sh edge` and `gpu`), then confirm outbound internet requests (`curl https://example.com`) fail inside containers and hosts.
4. **Verify Model Hashes & Container Supply Chain:**
   - Scan built images offline (e.g., `trivy`) before transferring them over the private VLAN.
   - Run `python deploy/verify_models.py` after copying `/opt/swarm/models/...` to verify SHA-256 sums match [deploy/models.lock](deploy/models.lock).

---

## 5. Shadow Mode Promotion & One-Command Rollback

1. **Verify Gate & Hash Lock:** Confirm `make test-all` passes (`Overall Gate: PASS`, `Regression Gate: PASS`) and `deploy/models.lock` reflects the promoted model hash.
2. **Shadow Soak (>= 1 Hour):** Start the orchestrator with `--shadow` (`python -m orchestrator.pipeline --shadow`) so live predictions and latency write to `traces` (`shadow_mode=1`) without modifying `events` or `orders`.
3. **Independent Rollback:** To revert one child container version without restarting sibling children:
   ```bash
   ./deploy/rollback.sh child2 child2-dinov2s-v1
   ```
   `rollback.sh` verifies `/opt/swarm/models/<service>/<version>` exists, pins the version tag in `deploy/.env.versions`, and runs `docker compose up -d --no-deps <service>` when Docker is active.
