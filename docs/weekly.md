# Build & Milestone Log

## Phase Status

- **Phase 0 (Setup)**: Repo layout, Ruff/Pytest CI, mTLS cert generator, Mosquitto ACLs, Postgres least-privilege schema, and `models.lock` implemented.
- **Phase 1 (Data & Distillation)**: Multi-session bench dataset (`data/splits/`), Mother Ollama pre-labeling + pair check scripts, and 3,200 validated Child 3 tool-calling traces generated (`15%` escalate).
- **Phase 2 (Children 1 & 2)**: YOLO26/RF-DETR + DINOv2/FAISS GPU training scripts implemented; CPU ONNX + FAISS baselines built and evaluated on frozen test split.
- **Phase 3 (Child 3)**: 5 typed DB tools (`tools.py`), LoRA + GGUF `Q4_K_M` Modelfile pipeline, and prompt-injection/DB-outage safe reasoner verified.
- **Phase 4 (Orchestrator & Integration)**: Hub-and-spoke pipeline (`rules.yaml`, 3-frame persistence buffer, scene dedup, retry-once, 2 s watchdog, shadow mode) and 20-session + 200-clip golden replay verified.
- **Phase 5 (Hardening & Field Trial)**: Security, ACL, malformed/oversized, and memory stability checks pass locally; Jetson Orin NX latency (`< 1 s`), 8-hour hardware soak, and 2 live shifts remain pending target hardware.
