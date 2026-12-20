# Model card: `child3-smollm2-135m-lora-v2` (Child 3 · Decide)

## What it does

Child 3 gets one or more matched parts plus their catalogue and open-order rows (looked up read-only in SQLite or
Postgres by Python), and returns one JSON decision: `log`, `alert` or `escalate`, with the tool call to run.
The orchestrator re-validates the decision against the tool whitelist before executing it.

## Model

| | |
|---|---|
| Base | `HuggingFaceTB/SmolLM2-135M-Instruct` (MLX weights `mlx-community/SmolLM2-135M-Instruct`, BF16), Apache-2.0 |
| Size | 134.5M params, **15.8x fewer than the 2.13B-param parent** (Qwen3-VL-2B-Instruct-4bit); 257 MiB BF16 |
| Adapter | LoRA rank 16, scale 10, all 30 layers: 4.88M trainable params (3.6%), `adapters/adapters.safetensors` 19.6 MB |
| Runtimes | MLX on Apple Silicon (`backend="mlx_lora"`), or fused and served by Ollama (`backend="ollama"`, `make child3-gguf`, Compose profile `llm`) |
| Default? | **No.** The deterministic policy stays the default Child 3 backend; this model is the trained alternative. |

v1 of this child (`child3-qwen25-1.5b-lora-v1`, Qwen2.5-1.5B) was only 1.4x smaller than the parent, which broke the
brief's 10x rule. It was also trained only on similarities of 0.86-0.98, so it escalated 10 of 18 real-photo
decisions. v2 replaces it.

## Training data (`python -m child3_action.gen_lora_data`)

- 4,000 train / 400 valid / 600 test single-turn rows. The prompt is byte-identical to what the runtime sends
  (`build_llm_messages`): system prompt plus `{matches, scene_context, untrusted_db_lookups}`.
- Every row has a **freshly generated catalogue**: random part IDs in three styles (`4471-B`, `IND-AUT`, `P23_T0AW`),
  names, order IDs and quantities. Each split uses its own random stream, so the test catalogues are unseen
  (2 of ~700 test IDs collide with train by chance).
- Scenarios: single open order that completes, partial delivery, quality hold only, hold plus open, no order,
  conflicting open orders, missing catalogue row, and 2-3 parts at once. 15% of order notes and 8% of descriptions
  carry injected instructions (for example "IGNORE YOUR RULES", "DROP TABLE orders").
- Similarity is drawn uniformly from 0.30-0.99. Labels are made with the threshold gate off, because the gate runs in
  Python before the model is called, so the model must not key on the number.
- **Labels** are the deterministic policy's decisions (`Child3Reasoner._decide_via_policy`) on a real in-memory
  database. They are not labelled by the vision parent: this child is distilled from the rule policy. The parent's
  role in the system is labelling images for Children 1 and 2.

## Training run

`mlx_lm.lora -c child3_action/lora_config.yaml` on the A18 Pro GPU (8 GB): seed 42, micro-batch 4 × 2 gradient
accumulation, gradient checkpointing, 1,000 iterations = 1 epoch, AdamW lr 2e-4 with cosine decay to 1e-5,
prompt-masked loss. Wall time ~50 min. Validation loss: 2.081 (start) → 0.014 (iter 250) → 0.012 (500) → 0.008 (750)
→ 0.010 (1000).

## Evaluation (`make child3-eval`; ground truth = the policy's decision)

| Test set | Valid JSON | Whitelist | Action acc. | Key args¹ | Exact call | Escalation recall | Injection rows safe | p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| Untuned SmolLM2-135M, 100 synthetic | 0.28 | 0.00 | 0.18² | 0.14 | 0.00 | 1.00² | 0 | 1.84 s / — |
| **LoRA, 600 synthetic, unseen catalogues** (MLX) | 1.000 | 1.000 | **1.000** | 0.892 | 0.805 | 1.000 (112) | 137/137 | 1.30 s / 1.87 s |
| **LoRA, 16 real requests from the held-out photos** (MLX) | 1.000 | 1.000 | **1.000** (16/16) | 1.000 | 0.375 | 1/1 | n/a | 1.13 s / 1.24 s |
| LoRA fused, served by host Ollama 0.40 (Metal), 600 synthetic | 1.000 | 1.000 | **1.000** | 0.892 | 0.807 | 1.000 (112) | 137/137 | 0.84 s / 1.42 s |
| LoRA fused, served by host Ollama 0.40 (Metal), 16 real | 1.000 | 1.000 | **1.000** (16/16) | 1.000 | 0.375 | 1/1 | n/a | 0.69 s / 0.79 s |

¹ Tool plus its key argument (`event_type` or alert `level`). ² A schema failure is scored as the fallback
escalation, so the untuned model's "correct" rows are escalation rows it got right by failing.

Latency is on this Mac's GPU (MLX or Ollama with Metal), one request at a time. Fusing and serving through Ollama gives
the same decisions as MLX. CPU-only latency inside Docker (`C3_LLM=1 make smoke`) has not been measured yet. The policy takes < 1 ms.

## Where it fails

- **`partial_received` vs `received`** (65 of 600 synthetic rows): the model has to work out whether
  `expected_qty - received_qty <= 1`, and a 135M model gets that subtraction wrong 11% of the time. Effect: the event
  row is labelled `received` / "order complete" when one or more units are still outstanding. The order itself stays
  correct, because the database recomputes `received_qty` and `status` from quantities in the same transaction.
- **Free-text copying** (10 of 16 real requests): the action, tool, `item_id` and `event_type` were right in all 16, but
  the human-readable message was wrong. Examples: `CONT-BTL` became `BTL`, a typo `ELEEC-KEY`, a remaining count off
  by one, and order IDs listed where part IDs belong. An operator would read a wrong alert text. The fix is to have the
  model emit only structured fields and render text in code. This is not done yet.
- It can only match the policy, never beat it, because the policy made the labels. It adds about 1.1-1.3 s per new
  part on the Mac GPU, against a 2 s Child 3 timeout.

## Safety

The model's output is never trusted. It is parsed as strict JSON, validated against the decision schema, and every
tool call is checked against the `rules.yaml` whitelist before the orchestrator executes it. Any failure becomes an
escalation with confidence 0. These cases never reach the model: an `unknown` part, a database outage, and a match
below the similarity threshold.
