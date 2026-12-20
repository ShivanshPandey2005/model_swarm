# Smart camera model swarm

An offline camera system for a receiving bench. It sees a part, works out whether it is in the catalogue and which
purchase order it belongs to, then logs it, raises an alert, or hands it to a person.

The swarm has one vision-language **parent** used offline as a teacher, and three small **children** that run on a
laptop CPU. All messages are JSON schemas on an mTLS MQTT bus, and a plain-Python orchestrator holds the rules.

```
camera ─▶ Child 1 detect ─▶ Child 2 recognise ─▶ orchestrator ─▶ Child 3 decide ─▶ orchestrator ─▶ Postgres
           YOLO26n           DINOv2-s + FAISS     (rules, whitelist,   policy or         executes only
           2.6M params       21.8M params          thresholds)          SmolLM2-135M      whitelisted tools
                                                         │              + LoRA
                                                         └─▶ escalation queue ─▶ human review ─▶ new training data
parent (offline teacher): Qwen3-VL-2B, 2.13B params — labelled the data, distilled into Child 2
```

Full diagram: [docs/architecture.md](docs/architecture.md).

## Results (30 held-out photos)

| | Parent | Child 1 | Child 2 | Child 3 |
|---|---|---|---|---|
| Model | Qwen3-VL-2B 4-bit | YOLO26n | DINOv2-small, distilled | policy (default) / SmolLM2-135M + LoRA |
| Params (vs parent) | 2.13B | 2.57M (827x fewer) | 21.8M (97x fewer) | 0 / 134.5M (15.8x fewer) |
| Quality | known 0.708, unknown rejected 0.500 | mAP@0.5 0.345 | known 0.708, unknown rejected **0.833** | LoRA: action agrees with policy 100% (600 synthetic + 16 real) |
| Latency | 12.6 s (GPU) | 14 ms (CPU) | 21 ms (CPU) | < 1 ms / 0.7-1.3 s |

Whole pipeline:
- **Unknown objects:** 6 of 6 escalated.
- **Safety:** 0 forbidden tool calls; 0 outbound network attempts.
- **Docker** (MQTT mTLS + Postgres): p50 646 ms, 0 timeouts.
- **INT8 Child 1:** 2.9x smaller with the head kept in FP32; mAP 0.297.

The honest version, including where it fails, is in [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md).

## Deliverables

| Asked for | Where |
|---|---|
| Evaluation report (2-4 pages) | [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) · [PDF](docs/EVALUATION_REPORT.pdf) |
| Architecture diagram | [docs/architecture.md](docs/architecture.md), [docs/runtime-architecture.md](docs/runtime-architecture.md) |
| Docker Compose | [deploy/docker-compose.yml](deploy/docker-compose.yml) + [laptop override](deploy/docker-compose.laptop.yml); live run in [eval/reports/docker_smoke_test.md](eval/reports/docker_smoke_test.md) |
| Demo video (normal, low-confidence, unknown, failure) | [docs/demo/demo.mp4](docs/demo/demo.mp4), [shot list](docs/demo-script.md) |
| 3-month plan, and what we would not ship | [docs/next-90-days.md](docs/next-90-days.md) |
| Datasets and licences | [docs/licenses.md](docs/licenses.md) |
| Model cards | `models/child*/*/MODEL_CARD.md` · [Child 3 LoRA](models/child3/child3-smollm2-135m-lora-v2/MODEL_CARD.md) |
| Known limitations | [docs/known-limitations.md](docs/known-limitations.md) |

## Quickstart

Python 3.12 on macOS or Linux, 8 GB RAM. Everything runs offline after install.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r eval/requirements.txt -r camera/requirements.txt -r mother/requirements.txt \
  -r child1_perception/requirements.txt -r child2_matching/requirements.txt \
  -r child3_action/requirements.txt -r orchestrator/requirements.txt -r review/requirements.txt

ruff check . && HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 pytest -q    # lint + 93 tests
make test-all                                                # full eval -> eval/reports/<date>.md

# Try it: pick a held-out photo, watch it go through the swarm and change the order table
PYTHONPATH=. streamlit run review/app.py --server.port 8501     # "Model Demo" tab; Input: test photo or webcam snapshot
```

### Docker Compose

```bash
make up-laptop      # certificates, 30 test photos for camera replay, build, start
make logs           # one line per decision
make smoke          # full check -> eval/reports/docker_smoke_test.md   (C3_LLM=1 for the LoRA Child 3)
make down
```

Details, including the Jetson layout and secrets, are in [docs/deployment.md](docs/deployment.md).

### Re-training

| Child | Command | Hardware |
|---|---|---|
| Parent labels | `python -m mother.distill_phase1_audit`, then human review in `review/distill_app.py` (:8502) | Apple Silicon (MLX) |
| Child 1 | `python child1_perception/train.py --splits-dir data/distill/splits --epochs 15 --imgsz 320 ...`; INT8: `python -m eval.child1_int8` | any CPU |
| Child 2 | `python -m child2_matching.distill_mlx --mode both --epochs 10 --seed 42 --use-verified-manifest` | Apple Silicon |
| Child 3 | `make child3-data child3-train child3-real child3-eval child3-gguf` | Apple Silicon |

## Repository

- `camera/`, `child1_perception/`, `child2_matching/`, `child3_action/`, `orchestrator/`, `mother/`: one directory
  per service.
- `contracts/`: the JSON schemas between them.
- `swarm_common/`: the bus, database and shared helpers.
- `review/`: the human review dashboards.
- `eval/`: every benchmark; dated reports go to `eval/reports/`.
- `deploy/`: Compose, Dockerfiles, certificates, Postgres init, firewall and rollback.
- `docs/archive/`: earlier status reports and submission drafts, kept for history.

## AI assistants used

Code, debugging, tests and documents were written with help from Antigravity, ChatGPT and Claude Code. Every
training run, evaluation and test reported here was run on this machine, and the numbers come from files in
`eval/reports/`.
