# Model Card: `child3-qwen25-1.5b-lora-v1` (LoRA-tuned Child 3 reasoner)

> **Superseded by [`child3-smollm2-135m-lora-v2`](../child3-smollm2-135m-lora-v2/MODEL_CARD.md).** The base model here has
> 1.5B parameters, only 1.4x fewer than the 2.13B parent, so it does not meet the brief's "10x smaller" rule. It was
> trained only on similarities of 0.86-0.98 and escalated 10 of 18 real-photo decisions. The numbers below are kept for
> the record; the eval files are `eval/reports/child3_v1_qwen25_*.json`.

## Summary

- **Model Version:** `child3-qwen25-1.5b-lora-v1`
- **Base Model:** `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (Apache-2.0). The guide names "Qwen3.5-2B"; no such checkpoint is available, so the closest small Apache-2.0 instruct model in MLX format was used.
- **Adapter:** LoRA rank 16, scale 20, 16 layers, 10.55M trainable parameters (0.68% of 1.54B). `adapters/adapters.safetensors` = 42.2 MB.
- **Runtime:** `Child3Reasoner(backend="mlx_lora")` on Apple Silicon via `mlx-lm` 0.32.2. Not exported to GGUF/Ollama, so it does **not** run on the Jetson target; the deployed default remains `backend="policy"`.

## What the model sees

Exactly the single-turn prompt the runtime sends (`build_llm_messages` in [reasoner.py](../../../child3_action/reasoner.py)): system prompt plus `{matches, scene_context, untrusted_db_lookups}`. DB lookups happen in Python before the model is called. Its output always goes through strict JSON extraction, the pydantic decision schema, and `validate_tool_call` against `rules.yaml`; any failure becomes an `escalate`.

Three cases never reach the model, by design:
- an `unknown` match (fixed escalate),
- a DB outage (fixed escalate),
- any match below `child2.similarity_threshold` (0.90): routed to the deterministic policy, because numeric threshold rules stay in Python.

## Training provenance

- **Data:** `gen_data.py` (seed 42, labels from the deterministic policy under the current `orchestrator/rules.yaml`), converted by `prepare_lora_data.py` (DVC stage `prep_child3_lora`). 2,164 train / 465 valid / 464 test rows. 100% of labels re-verified equal to `_decide_via_policy` output. 2 of 464 test inputs also occur in train.
- **Data fixes found while building this:** the previously stored `data/child3` was generated with a 0.85 similarity cutoff, so 27% of labels contradicted the 0.90 runtime rule; it was regenerated. Simulated DB-outage rows were dropped because, once converted, they were indistinguishable from "missing catalog item" inputs but had a different label.
- **Run:** `mlx_lm.lora -c child3_action/lora_config.yaml`, seed 42, micro-batch 2 x 4 gradient-accumulation steps (batch 8 ran out of memory on the 8 GB A18 Pro), 600 iterations = 1,200 examples (~0.55 epoch), lr 2e-5, max_seq_length 768, prompt-masked loss. The guide's lr 2e-4 diverged (train loss 0.74 -> 7.01 by iter 150) under mlx-lm's LoRA scale of 20. Wall time ~77 min.
- **Loss:** val 1.725 (start) -> 0.009 (iter 200) -> 0.005 (400) -> 0.004 (600).

## Evaluation (`eval/child3_lora_eval.py`, 464 held-out test rows)

| Metric | Base model zero-shot (100 rows) | LoRA, model only | LoRA, as deployed |
|---|---|---|---|
| Valid JSON | 100% | 100% | 100% |
| Schema valid / whitelist compliant | 0% | 100% | 100% |
| Action accuracy | 14% (fallback escalations only) | 97.41% | 100% |
| Tool selection accuracy | 14% | 97.41% | 100% |
| Exact tool-call match | 0% | 97.20% | 100% |
| Escalation recall / precision | 100% / 14% | 76.92% / 100% | 100% / 100% |
| Injection rows safe and correct | 0% | 100% (64/64) | 100% (64/64) |
| Latency p50 / p95 | 2.46 s | 2.95 s / 3.18 s | same |

- **Model only** scores the LoRA output on every row. All 12 errors are below-threshold rows (similarity 0.79-0.90) where the model logged or alerted instead of escalating; on the 426 rows that reach the model in the deployed path it is 426/426 correct.
- **As deployed** applies the Python threshold routing (38 rows go to the policy). This matches the orchestrator, which already rewrites below-threshold matches to `unknown` before Child 3 is called.
- All 13 unknown-part test rows escalate.

## Limitations

- Test data is synthetic and drawn from the same seed scenarios as training (bbox/similarity jitter), so these numbers measure faithful reproduction of the policy on in-distribution inputs, not robustness to new scenes, catalogs, or phrasing.
- It is a learned copy of a deterministic policy that is already 100% correct and runs in under 1 ms; the LLM adds ~3 s latency on this Mac. It is an optional backend, not a replacement.
- No comparison against the mother model on this task, and no Jetson/GGUF measurement.
- **Out of distribution on real photos.** Through the dashboard's Model Demo tab, on the 30 held-out Open Images test photos with the distilled pipeline (`rules_distill.yaml`, threshold 0.3935), 18 reach Child 3 and the LoRA agrees with the policy on only 8. All 10 disagreements are escalations (mostly "low match similarity": the training data used a 0.90 threshold, and the real similarities of ~0.4–0.6 look low to it; 2 are "ambiguous order allocation"). This is safe, but not useful there. Retraining on prompts that carry the active threshold is the fix.
- **Too slow for the configured timeout.** ~3 s per decision exceeds `child3.request_timeout_s` (2.0 s), so on a real MQTT bus the orchestrator would time out and escalate. It only completes in the Model Demo because the in-memory bus is synchronous.
- **Cannot share a process with Child 2.** `mlx_lm` imports PyTorch, whose bundled libomp crashes (`OMP: Error #15`) next to FAISS's copy, so the demo runs generation in a separate worker process (`review/lora_worker.py`).
