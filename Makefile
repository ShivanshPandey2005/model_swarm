PYTHON ?= .venv/bin/python
RUFF ?= .venv/bin/ruff
PYTEST ?= .venv/bin/pytest

.PHONY: lint unit data models golden test-all certs up up-laptop down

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

up:
	docker compose -f deploy/docker-compose.yml up -d

up-laptop:
	docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.laptop.yml up -d

down:
	docker compose -f deploy/docker-compose.yml down
