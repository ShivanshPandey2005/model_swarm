# Architecture: parent, children, orchestrator, data flow

One self-hosted parent model labels the data. A person checks every label. Three small children each learn one job
from those labels, and a deterministic orchestrator chains the children at run time over JSON messages. At run time
nothing calls the parent or the internet.

```mermaid
flowchart TB
    subgraph Offline["1 · Offline: the parent teaches (Apple Silicon, run once)"]
        OI["Open Images V7: 150 photos<br/>12 catalogue classes + not-in-catalogue objects<br/>(CC BY 4.0 labels, CC BY 2.0 images)"]
        PAR["PARENT: Qwen3-VL-2B-Instruct (4-bit MLX)<br/>2.13B params · 1699 MiB · 12.6 s per image<br/>→ boxes, part name, description"]
        HUM["Human check of every parent label<br/>review/distill_app.py<br/>51 accepted · 96 corrected · 3 rejected"]
        SPL["Splits by image: 102 train / 15 val / 30 test<br/>(test = 24 catalogue + 6 unknown, never trained on)"]
        T1["Train Child 1: fine-tune YOLO26n on the verified boxes<br/>(Ultralytics, CPU, 15 epochs at 320 px)"]
        T2["Train Child 2: distil DINOv2-small towards parent embeddings<br/>(MLX, block 11 + head) → FAISS index of train crops"]
        T3["Train Child 3: LoRA on SmolLM2-135M-Instruct<br/>(MLX, 4,000 policy-labelled decisions on random catalogues)"]
        OI --> PAR --> HUM --> SPL
        SPL --> T1
        SPL --> T2
        T3
    end

    subgraph Runtime["2 · Run time: the swarm (laptop CPU, no network)"]
        CAM["Camera<br/>webcam / RTSP / still-image replay"]
        ORCH["ORCHESTRATOR (Python, rules_distill.yaml)<br/>motion gate · Child 1 persistence · 2 s timeouts<br/>similarity threshold · tool whitelist · DB transaction"]
        C1["CHILD 1 · See<br/>YOLO26n ONNX · 2.57M params · 9.7 MB<br/>image → boxes + crops · ~11 ms"]
        C2["CHILD 2 · Recognise<br/>DINOv2-s student ONNX + FAISS · 21.8M params<br/>crop → part ID + similarity · ~31 ms"]
        C3["CHILD 3 · Decide<br/>policy (default) or LoRA SmolLM2-135M<br/>part ID + DB lookups → log / alert / escalate"]
        DB[("SQLite or Postgres 16<br/>catalogue · orders · events<br/>alerts · escalations · traces")]
        HQ["Fallback: human queue<br/>review/app.py :8501<br/>(optional: parent describes the crop)"]

        CAM -->|"swarm/frames {frame_ref, motion_score}"| ORCH
        ORCH -->|"c1/request → c1/result {bbox, confidence, crop_ref}"| C1
        ORCH -->|"c2/request → c2/result {catalog_id, similarity}"| C2
        ORCH -->|"c3/request → c3/result {action, tool_calls, confidence}"| C3
        C3 -.->|"read-only SELECT"| DB
        ORCH -->|"validated tool call, one transaction"| DB
        ORCH -->|"low confidence · unknown · timeout · rejected call<br/>swarm/escalations"| HQ
    end

    T1 -.->|"FP32 ONNX"| C1
    T2 -.->|"ONNX + index.faiss"| C2
    T3 -.->|"LoRA adapter (MLX) / fused GGUF (Ollama)"| C3
```

## Data flow for one frame

1. **Camera** writes the frame to the shared `frames` volume and publishes only a reference
   (`swarm/frames`, [contracts/frame_event.schema.json](../contracts/frame_event.schema.json)). Images never travel over MQTT.
2. **Orchestrator** drops frames without motion. It then asks **Child 1** for boxes. A box below 0.50 confidence is
   ignored. A box between 0.50 and 0.70 must be seen in 3 consecutive frames before it is used.
3. **Child 2** embeds each crop and looks it up in the FAISS index. A match below the calibrated similarity threshold
   (0.3935, set on the validation split) becomes `unknown`.
4. **Child 3** is called only for parts that are new in the scene. An `unknown` part, or a database failure, is
   escalated without calling any model. Otherwise Child 3 reads the catalogue and open orders and proposes one decision
   as JSON ([contracts/c3_result.schema.json](../contracts/c3_result.schema.json)).
5. The **orchestrator** re-validates the decision against the tool whitelist in `rules_distill.yaml`. It then executes
   the decision in one database transaction (log the receipt and update the order, or raise an alert). If the decision
   is rejected, the orchestrator escalates instead. Every frame writes a `traces` row with all three child messages.

## Safety and fallback

| Trigger | What happens instead of acting |
|---|---|
| Child 1 confidence 0.50-0.70 | wait for 3 consecutive frames |
| Child 2 similarity < 0.3935 | part treated as `unknown` → escalation to the human queue |
| Child 3 confidence or schema failure, forbidden tool, injected instruction in DB text | escalation (decision is never executed) |
| A child request times out (2 s) | that frame is escalated, not acted on |
| A child sends no heartbeat for > 2 s | `degraded` health, one critical alert, frame references kept for replay |
| Database unavailable | escalation; no partial writes (transaction) |

## Deployment

`make up-laptop` runs the swarm with Docker Compose: Mosquitto with mTLS and per-role ACLs, Postgres 16, camera,
Child 1, Child 2, Child 3 and the orchestrator. All containers share one `internal: true` network, so they have no
route to the internet. `deploy/smoke_test.sh` checks that. The LoRA Child 3 runs inside Compose via Ollama
(`--profile llm`, GGUF from `make child3-gguf`). On the Mac it can also run through MLX in the dashboard.

Message schemas: [contracts/](../contracts/). Detailed runtime behaviour: [runtime-architecture.md](runtime-architecture.md).
