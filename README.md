# Smart Camera Model Swarm

Offline hub-and-spoke smart camera pipeline built around three containerized single-job models (`child1_perception`, `child2_matching`, `child3_action`), an off-device `mother` teacher (`Qwen3-VL` via Ollama), and a deterministic Python `orchestrator` over an mTLS Mosquitto MQTT bus.

## Architecture

- **Camera (`camera/`)**: Captures frames (`cv2.VideoCapture` / RTSP / session replay), scores motion, writes frame paths to shared storage, and publishes `swarm/frames`.
- **Child 1 (`child1_perception/`)**: YOLO26n / RF-DETR detector (ONNX Runtime / TensorRT FP16) locating items and writing crops (`crop_ref`).
- **Child 2 (`child2_matching/`)**: DINOv2-small / SigLIP2 metric encoder + FAISS cosine index mapping crops to catalog IDs (`4471-B`, etc.) or `"unknown"`.
- **Child 3 (`child3_action/`)**: LoRA-tuned `Qwen3.5 2B/4B` (`GGUF Q4_K_M`, `temperature 0`) reading catalog/orders through typed parameterized tools and proposing `log_event`, `raise_alert`, or `escalate`.
- **Orchestrator (`orchestrator/`)**: Pure Python state machine enforcing `contracts/*.schema.json`, `orchestrator/rules.yaml`, 3-frame persistence for `0.5–0.7` confidence, scene object tracking, retry-once + escalation routing, and 2 s child heartbeat watchdogs.
- **Review (`review/`)**: Streamlit escalation queue saving human resolutions to `data/feedback/`.

## Quick Verification

```bash
make certs
make data
make models
make golden
make test-all
```

See [docs/runbook.md](docs/runbook.md) for Docker Compose (target Jetson and laptop CPU dev), shadow mode, and one-command rollback (`deploy/rollback.sh`).
