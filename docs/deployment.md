# Deployment guide

Status on 2026-12-20:
- **Laptop, plain Python:** works.
- **Laptop, Docker Compose:** works, checked live by `./deploy/smoke_test.sh` (report in
  [docker_smoke_test.md](../eval/reports/docker_smoke_test.md)).
- **Jetson / GPU server:** not run; we have no such hardware.

| Environment | Status | What runs |
|---|---|---|
| Laptop CPU, Python venv | Verified (macOS arm64, 8 GB) | Unit tests, eval suite, review dashboard, in-memory bus + SQLite |
| Laptop, Docker Compose (base + laptop override) | Verified (Docker 29.8.2 / Compose v5.5 on OrbStack) | Mosquitto 2.0 with mTLS + ACL, Postgres 16, camera replay, Child 1/2/3, orchestrator |
| Jetson Orin NX + GPU server | Not run | Base `docker-compose.yml` is written for it; L4T images, TensorRT and a real camera are untested |

## 1. Python on the laptop

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r eval/requirements.txt -r camera/requirements.txt -r mother/requirements.txt \
  -r child1_perception/requirements.txt -r child2_matching/requirements.txt \
  -r child3_action/requirements.txt -r orchestrator/requirements.txt -r review/requirements.txt

.venv/bin/ruff check .
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/pytest -q
.venv/bin/python deploy/verify_models.py
make test-all                                   # writes eval/reports/<date>.md
PYTHONPATH=. .venv/bin/streamlit run review/app.py --server.port 8501   # dashboard + "Model Demo" tab
```

## 2. Docker Compose on the laptop

```bash
make certs          # once: dev CA + one cert per role under deploy/certs/ (git-ignored)
make up-laptop      # copies the 30 held-out photos to runtime/replay/, builds, starts
make logs           # orchestrator log: one line per decided frame
make down
```

Or run the whole check in one go: `make smoke` (add `C3_LLM=1` for the LoRA Child 3 through Ollama, `KEEP_UP=1` to
leave the stack running). The script waits until the orchestrator has 90 traces (30 photos × 3 frames), then:
- queries Postgres for actions, events, escalations and order changes;
- confirms that no container can reach the internet;
- confirms that the broker refuses a client without a certificate.

How the stack is wired:
- **Network:** every service sits only on `swarm_isolated` (`internal: true`), so nothing has a route out.
  Consequence: Docker does not publish ports for such containers, so the dashboard at `127.0.0.1:8501` is
  **not** reachable from the host. Run `review/app.py` on the host instead.
- **Certificates:** `volume-init` runs once. It copies each role's certificate and key into its own sub-directory of
  `certs_vol`, owned by the UID that role runs as, with the key at `0400`. Each service mounts only its own
  sub-directory.
- **Database:** Postgres runs `01_init.sql` (schema and least-privilege roles) and `02_distill_catalog.sql`
  (the 12 catalogue parts and their 12 purchase orders).
- **Camera:** Docker on macOS cannot open the webcam, so the laptop camera service replays `runtime/replay/`
  (`SWARM_CAMERA_SOURCE`). On the Jetson it reads `/dev/video0`.
- **Child 3:** `SWARM_C3_BACKEND=policy` by default. With `SWARM_C3_BACKEND=ollama` and `--profile llm`,
  `ollama-child3` imports `models/child3/child3-smollm2-135m-lora-v2/fused_hf` (create it with `make child3-gguf`)
  as model `child3`.
- **CPU threads:** `SWARM_ORT_THREADS=2` limits ONNX Runtime threads in Children 1 and 2. Without it, both containers
  spun on every core, and on an 8 GB laptop 5 of 30 photos timed out in Child 2.

## 3. Before a real deployment

1. **Secrets:** `change_me_local_only` is the dev default in `01_init.sql` and in Compose. Set
   `POSTGRES_ADMIN_PASSWORD` and `POSTGRES_CHILD3_PASSWORD`, and update the role passwords, before the first boot.
2. **Certificates:** make fresh certificates outside git (`./deploy/make_certs.sh /etc/swarm/certs`). Add the GPU
   server's LAN name to `subjectAltName` if the broker runs there.
3. **Firewall:** run `sudo ./deploy/firewall/setup_ufw.sh edge` (or `gpu`) on the hosts, then check that
   `curl https://example.com` fails.
4. **Image scan:** see [TRIVY_SCAN_REPORT.md](../deploy/security/TRIVY_SCAN_REPORT.md).
5. **Model hashes:** run `python deploy/verify_models.py` after copying `/opt/swarm/models/...` across.
6. **Jetson:** rebuild `Dockerfile.child1` and `Dockerfile.child2` on JetPack 6 with the L4T `onnxruntime-gpu`
   wheel, then measure latency on the device. None of this has been done.

## 4. Shadow mode and rollback

1. `make test-all` must show `Overall Gate: PASS`, and `deploy/models.lock` must hold the new hashes.
2. Shadow soak (one hour or more): `python -m orchestrator.pipeline --shadow` writes traces with `shadow_mode=1` and
   never touches `events` or `orders`.
3. Roll one child back without touching the others: `./deploy/rollback.sh child2 child2-dinov2s-v1`. This pins the
   version in `deploy/.env.versions` and runs `docker compose up -d --no-deps child2`.
