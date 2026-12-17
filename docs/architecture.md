# Model Swarm Architecture

Smart Camera Model Swarm separates perception, metric catalog matching, transactional business reasoning, and human escalation across single-purpose worker services coordinated over validated JSON topic contracts by a deterministic Python orchestrator.

---

## System Overview (Parent Knowledge Distillation + Offline Edge Runtime)

```mermaid
flowchart TB
    subgraph OfflineTraining["1. Self-Hosted Parent VLM & Student Distillation (Offline Prep)"]
        OI["Open Images V7 Subset<br/>(150 CC-BY 2.0 photos; 104 train / 15 val / 30 test)<br/>+ Webcam Capture CLI (camera/capture_dataset.py)"]
        PAR["Self-Hosted Parent VLM<br/>mlx-community/Qwen3-VL-2B-Instruct-4bit<br/>(2.13B params, 1699.49 MiB, mlx-vlm Metal GPU)"]
        REV_DS["Human Audit UI (review/distill_app.py :8502)<br/>5 accepted, 1 hand-corrected, 1 rejected, 143 pending"]
        KD_C1["Child 1 CPU Detector Training<br/>ultralytics YOLO26n (15 epochs @ 320px)<br/>child1-yolo26n-oi-v1 (2.57M params, 9.23 MiB ONNX, AGPL-3.0)"]
        KD_C2["Child 2 MLX Distillation<br/>dinov2-small cosine + contrastive KD (10 epochs Metal)<br/>child2-student-dinov2s-mlx-v1 (21.82M params, 83.25 MiB ONNX + FAISS)"]

        OI --> PAR --> REV_DS
        REV_DS -->|"104 train / 15 val (test=30 isolated)"| KD_C1
        REV_DS -->|"89 candidate train / 11 val (test=30 isolated)"| KD_C2
    end

    subgraph Runtime["2. Offline Inference Swarm (Zero Outbound Network Calls)"]
        CAM["Camera Service<br/>(camera/capture.py: RTSP / webcam / image path)<br/>Motion threshold >= 0.05"]
        ORCH["Deterministic Orchestrator<br/>(orchestrator/pipeline.py + rules_distill.yaml)<br/>3-frame persistence, 2s watchdog, dedup, PO tx"]
        C1["Child 1 Perception<br/>ONNX Runtime CPU (child1-yolo26n-oi-v1)<br/>bbox + crop_ref (mean 25.02 ms)"]
        C2["Child 2 Matching<br/>ONNX Runtime CPU + FAISS FlatIP<br/>(child2-student-dinov2s-mlx-v1, thr=0.8689, mean 39.29 ms)"]
        C3["Child 3 Action Reasoner<br/>Deterministic policy engine (NOT distilled / NOT LoRA-tuned)<br/>Pydantic JSON + allowlist validate_tool_call() (0.015 ms)"]
        DB[("SQLite / PostgreSQL 16<br/>catalog, orders, events, alerts,<br/>escalations, traces")]
        MOTH["Mother Escalation Service<br/>(mother/service.py + review/app.py :8501)<br/>Human Queue -> data/feedback/"]

        CAM -->|"swarm/frames (Draft2020-12 JSON <= 256 KiB)"| ORCH
        ORCH <-->|"swarm/c1/request & result"| C1
        ORCH <-->|"swarm/c2/request & result"| C2
        ORCH <-->|"swarm/c3/request & result"| C3
        ORCH -->|"Parameterized SQL / tx PO updates"| DB
        C3 -.->|"Read-only catalog/order queries"| DB
        ORCH -->|"Unknown / low-conf / failure -> swarm/escalations"| MOTH
        MOTH -->|"Escalation state + operator resolution"| DB
    end

    KD_C1 -.->|"FP32 ONNX op17"| C1
    KD_C2 -.->|"FP32 ONNX op17 + FAISS index"| C2
```

---

## Core Design Choices & Data Flow

1. **Hub-and-Spoke Orchestration:** Children (`child1_perception`, `child2_matching`, `child3_action`) never message one another directly. Every message flows through `SwarmOrchestrator` over `InMemorySwarmBus` (dev/eval) or ACL-enforced MQTT (`Mosquitto` in `deploy/`), allowing schema validation (`contracts/validator.py`), retry-once handling, 2-second child watchdog detection, and full per-trace auditability (`traces` table).
2. **Modular Children vs. Monolithic VLM:** The self-hosted `Qwen3-VL-2B` parent averages `12.60 s/image` on Apple Silicon Metal GPU and cannot meet sub-second camera throughput on CPU. Splitting perception (`YOLO26n`, `25.02 ms` mean CPU) and open-set similarity lookup (`DINOv2-small` ONNX + FAISS `IndexFlatIP`, `39.29 ms` mean CPU) achieves `35.53 ms` p50 (`79.70 ms` p95) end-to-end CPU latency with offline-only execution and deterministic tool safety.
3. **Closed-World Safeguards & Escalation:**
   - Child 2 normalizes L2 embeddings before FAISS inner product (`IndexFlatIP`) and rejects matches below `similarity_threshold = 0.8689` (configured identically in `models/child2/child2-student-dinov2s-mlx-v1/metadata.json` and `orchestrator/rules_distill.yaml`) as `"unknown"`.
   - Child 3 currently runs `backend="policy"` (explicitly **not** LoRA-tuned) using strict Pydantic schema checks (`_DecisionModel`) and whitelisted tools (`log_event`, `flag_alert`, `escalate_to_mother`) validated by `child3_action/tools.py:validate_tool_call()`. Unrecognized objects, ambiguous POs, or database disconnects always escalate cleanly to Mother.
4. **Offline Enforcement & Artifact Integrity:** Both `deploy/verify_models.py` (SHA-256 `models.lock` verification) and `eval/failure_tests.py:test_offline_runtime_no_network_calls()` guard against silent external network calls or unverified weight mutation at inference time.
