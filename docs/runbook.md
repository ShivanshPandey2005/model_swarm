# Swarm Operations Runbook

## 1. Local Laptop Setup & Verification

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r eval/requirements.txt -r child1_perception/requirements.txt -r child2_matching/requirements.txt -r child3_action/requirements.txt -r orchestrator/requirements.txt -r review/requirements.txt

make certs
make data
make models
make golden
make test-all
```

Reports are written to `eval/reports/<YYYY-MM-DD>.md`.

## 2. Running With Docker Compose

Generate mTLS certificates first (`./deploy/make_certs.sh deploy/certs`), verify checksums (`python deploy/verify_models.py`), then start:

- **Target Jetson Orin NX**: `make up` (requires `/opt/swarm/models/<child>/<version>/` populated and `setup_ufw.sh` applied).
- **Laptop CPU dev**: `make up-laptop` (on macOS/Windows, run `python -m camera.capture` natively outside Docker).
- **Escalation UI**: `streamlit run review/app.py` (default `http://127.0.0.1:8501`).

## 3. Shadow Mode & Rollback

Before promoting a retrained child:
1. Run `make test-all` and verify the regression check passes against the prior report.
2. Verify `deploy/models.lock` hashes (`python deploy/verify_models.py --update`).
3. Run orchestrator in shadow mode (`python -m orchestrator.pipeline --shadow`) for 1 hour so decisions log to `traces` without mutating `events`.
4. To roll back a single child without touching the rest:

```bash
./deploy/rollback.sh child2 child2-dinov2s-v1
```

## 4. Troubleshooting Degraded Mode

- `status: degraded` in `swarm/health`: check which child missed its 2 s heartbeat in `orchestrator` logs or `/health`, inspect container status, and confirm mTLS certs in `deploy/certs/` match ACL CNs.
- Escalation spike above 5%: inspect open items in `review/app.py`, resolve them into `data/feedback/`, and retrain the failing child on the GPU server.

## 5. Reproducing Experimental MLX Student Distillation & Offline Demo

Run the distillation pipeline in order (Metal GPU required for Steps 1–2; Steps 3–4 run purely on offline CPU ONNX Runtime + FAISS + SQLite):

```bash
# 1. Generate automated candidate dataset separation (preserves 7 verified files & blocks held-out test)
.venv/bin/python -m mother.distill_phase1_audit

# 2. Extract Qwen3-VL-2B teacher vision features (89 train + 11 val) and train MLX students
.venv/bin/python -m child2_matching.distill_mlx --mode extract
.venv/bin/python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42

# 3. Evaluate on untouched 30-image held-out test split
.venv/bin/python -m eval.distill_eval

# 4. Run the 4 reproducible offline demo & failure scenarios
.venv/bin/python scripts/demo_distill.py
```
