PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
PYTEST ?= .venv/bin/pytest

.PHONY: lint unit data models golden test-all certs replay-set up up-laptop smoke down logs \
	child3-data child3-train child3-real child3-eval child3-gguf

lint:
	$(RUFF) check .

unit:
	$(PYTEST)

data:
	$(PYTHON) data/prepare_dataset.py --synthesize-bench
	$(PYTHON) child3_action/gen_data.py --out-dir data/child3 --count 3200

models:
	$(PYTHON) child1_perception/train.py --laptop-baseline
	$(PYTHON) child2_matching/build_index.py

golden:
	$(PYTHON) eval/build_golden.py

test-all:
	HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 $(PYTHON) -m eval.run_all

certs:
	./deploy/make_certs.sh deploy/certs

# Copy the 30 held-out test photos the laptop camera container replays (Docker on macOS has no webcam).
replay-set:
	$(PYTHON) -c "import json,shutil,pathlib; d=pathlib.Path('runtime/replay'); d.mkdir(parents=True,exist_ok=True); [shutil.copy2(r['image_path'], d) for r in json.load(open('data/distill/splits/test.json'))]"

up:
	docker compose -f deploy/docker-compose.yml up -d

COMPOSE_LAPTOP = docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.laptop.yml

up-laptop: replay-set
	@test -f deploy/certs/ca.crt || ./deploy/make_certs.sh deploy/certs
	$(COMPOSE_LAPTOP) up -d --build

# Boot the laptop stack, replay the 30 test photos, check DB/egress/mTLS, write eval/reports/docker_smoke_test.md.
# C3_LLM=1 also starts Ollama and uses the LoRA Child 3.
smoke:
	./deploy/smoke_test.sh

logs:
	$(COMPOSE_LAPTOP) logs -f orchestrator

down:
	$(COMPOSE_LAPTOP) --profile llm --profile mother down

# Child 3 (decide) LoRA pipeline: data -> train (MLX, Apple Silicon) -> real-photo requests -> eval -> GGUF.
child3-data:
	$(PYTHON) -m child3_action.gen_lora_data

child3-train:
	HF_HUB_OFFLINE=1 .venv/bin/mlx_lm.lora -c child3_action/lora_config.yaml

child3-real:
	HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE $(PYTHON) -m eval.child3_real_requests

child3-eval:
	HF_HUB_OFFLINE=1 $(PYTHON) -m eval.child3_lora_eval --similarity-threshold 0 --out eval/reports/child3_lora_eval.json
	HF_HUB_OFFLINE=1 $(PYTHON) -m eval.child3_lora_eval --test-split data/child3_real_requests/test.jsonl \
		--rules orchestrator/rules_distill.yaml --out eval/reports/child3_lora_eval_real.json

child3-gguf:
	./child3_action/export_gguf.sh
