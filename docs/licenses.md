# Model and Tool Licenses

Reviewed in week 1 before training or shipping. Any commercial device shipment requires resolving the Ultralytics AGPL-3.0 entry with James or switching `child1_perception` to RF-DETR (`Apache 2.0`).

## Models

| Role | Model / Alternative | License | Redistribution / Distillation Notes |
| --- | --- | --- | --- |
| Mother | `Qwen3-VL` (32B) | Apache 2.0 | Verify exact Ollama tag license on pull; permits distilling outputs into students |
| Mother (alt) | `Gemma 4` | Gemma Terms of Use | Check synthetic data / output clauses before use |
| Child 1 | `YOLO26n` / `YOLO26s` (Ultralytics) | AGPL-3.0 | Requires enterprise license if shipped commercially; swap to RF-DETR if unresolved |
| Child 1 (alt) | `RF-DETR small` | Apache 2.0 | Drop-in replacement behind `c1_result` contract |
| Child 2 | `DINOv2-small` / `SigLIP2-base` | Apache 2.0 | Safe for edge weights and FAISS embeddings |
| Child 3 | `Qwen3.5` (2B / 4B) | Apache 2.0 | Permitted for LoRA fine-tuning and Q4_K_M GGUF export |
| Child 3 (alt) | `IBM Granite 4.2 3B` / `SmolLM3-3B` | Apache 2.0 | Backup candidates if Qwen3.5 misses latency or accuracy bars |

## Core and Optional Tooling

| Stage | Tool | License | Need |
| --- | --- | --- | --- |
| Mother | Ollama | MIT | Core |
| Mother | vLLM | Apache 2.0 | Optional |
| Capture | OpenCV | Apache 2.0 | Core |
| Capture | FFmpeg | LGPL | Core |
| Data | imagehash, DVC, Label Studio, FiftyOne | BSD / Apache 2.0 | Core |
| Data | CVAT, Grounding DINO / YOLOE-26 | MIT / Apache 2.0 / AGPL-3.0 | Optional |
| Training | PyTorch, timm, pytorch-metric-learning, FAISS, Unsloth, llama.cpp | BSD / Apache 2.0 / MIT | Core |
| Training | Hugging Face TRL & PEFT | Apache 2.0 | Optional |
| Tracking | MLflow | Apache 2.0 | Core |
| Inference | ONNX Runtime, TensorRT & JetPack | MIT / NVIDIA free | Core |
| Inference | OpenVINO | Apache 2.0 | Optional |
| Swarm | Python 3.12, Pydantic, jsonschema, Mosquitto, paho-mqtt, PyYAML | PSF / MIT / EPL-EDL | Core |
| Database & UI | PostgreSQL 16, psycopg 3, Streamlit | PostgreSQL / LGPL / Apache 2.0 | Core |
| Dev & Sec | Git, Gitea, uv, ruff, pytest, Docker, step-ca/OpenSSL, nftables/ufw, Trivy | MIT / Apache 2.0 / GPL | Core |
| Testing & Obs | Hypothesis, Prometheus & Grafana | MPL 2.0 / Apache 2.0 / AGPL-3.0 | Optional |
