# Decision Log

- **2026-12-15 | Child 1 detector licensing (`YOLO26n` vs `RF-DETR`)**: Kept `YOLO26n` as default training target in `child1_perception/train.py` with `--family rf_detr` flag; switch before shipping externally until Ultralytics AGPL-3.0 is settled with James.
- **2026-12-15 | Child 2 matching (`DINOv2-small + FAISS` vs classifier head)**: Chose fine-tuned ONNX encoder + `IndexFlatIP` with calibrated `< 1%` FPR cutoff so new catalog parts need only reference crops, not a retrain.
- **2026-12-16 | Laptop CPU verification baselines**: Added lightweight ONNX saliency (`child1-bench-v1`) and 32-dim centered opponent/radial ONNX encoder (`child2-dinov2s-v1`) alongside GPU training scripts so ONNX Runtime + FAISS run on an 8 GB Mac without GPU hardware.
- **2026-12-16 | Database parity (`psycopg 3` + SQLite)**: Kept SQLite parity inside `SwarmDatabase` for zero-daemon CI/unit tests while targeting `deploy/postgres/init.sql` (`swarm_child3` least-privilege role) in Docker Compose.
- **2026-12-16 | Child 3 laptop fallback (`SWARM_C3_BACKEND`)**: Added deterministic `policy` mode behind `Child3Reasoner` for headless CI when `ollama` is offline; production Compose fixes `SWARM_C3_BACKEND=ollama` and `temperature 0`.
