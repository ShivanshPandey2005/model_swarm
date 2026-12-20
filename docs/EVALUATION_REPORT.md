# Smart camera model swarm: evaluation report

Shivansh Pandey · 2026-12-20 · everything below was measured on one MacBook (Apple A18 Pro, 8 GB), offline.
The raw numbers are in `eval/reports/` (`make test-all`, `make child3-eval`, `make smoke`).

## 1. What was built

A camera at a receiving bench sees a part. The system has to decide whether it is in the catalogue and, if so, which
open purchase order it belongs to, then log it, alert, or hand it to a human.

| Role | Model | Params | Size | Runs on | Licence |
|---|---|---:|---:|---|---|
| Parent (teacher, offline) | Qwen3-VL-2B-Instruct, 4-bit MLX | 2.13B | 1,699 MiB | Mac GPU (MLX) | Apache-2.0 |
| Child 1 · detect | YOLO26n fine-tuned, ONNX FP32 (INT8 variant 3.3 MB) | 2.57M (827x fewer) | 9.2 MiB | CPU, ONNX Runtime | **AGPL-3.0** |
| Child 2 · recognise | DINOv2-small distilled from the parent + FAISS | 21.8M (97x fewer) | 83 MiB | CPU, ONNX Runtime | Apache-2.0 |
| Child 3 · decide | Deterministic policy (default), or SmolLM2-135M + LoRA trained on its decisions | 0 / 134.5M (15.8x fewer) | — / 257 MiB | CPU (Python) / Ollama or MLX | MIT / Apache-2.0 |

- **Message bus:** components talk over MQTT (Mosquitto with mTLS and a per-role ACL).
- **Contracts:** every message is a versioned JSON schema in `contracts/`.
- **Orchestrator:** plain Python. It re-checks every tool call Child 3 proposes against a whitelist before running it.
- **Database:** only the orchestrator's role may update `orders`.

## 2. Data and how the parent was used

- **Images:** 150 Open Images V7 photos, all CC-BY 2.0 (licences listed per image in `docs/licenses.md`).
    - Of the 147 kept, 118 show one of 12 catalogue parts (helmet, boot, lamp and so on) and 29 show
      non-catalogue objects.
    - Split by image: 102 train, 15 validation, 30 test (24 known, 6 unknown). The test photos were never used for
      training or threshold choice.
- **Parent labelling:** the parent labelled every photo with a box, a catalogue ID and a description, at about 12.6 s
  per photo.
- **Human review:** every label was checked in `review/distill_app.py`. **Only 51 of 150 parent labels were right as
  given; 96 needed a correction and 3 photos were rejected.** Without that review, the children would have learned
  the parent's mistakes.
- **What the children learned from:**
    - **Child 2:** distilled from the parent's image embeddings, on the 232 human-checked training crops.
    - **Child 1:** trained on the human-checked boxes.
    - **Child 3:** trained on 4,000 generated orders labelled by the deterministic policy, because no human-labelled
      decision data exists.

## 3. Results on the 30 held-out photos

### 3.1 Recognition: the children against the parent

The parent and Child 2 both answer "which catalogue part is in this crop, or none?" for the 24 known and 6 unknown
crops.

| Model | Known correct, after threshold | Unknown correctly rejected | Balanced | Mean latency |
|---|---:|---:|---:|---:|
| Parent, Qwen3-VL-2B (Mac GPU) | 0.708 (17/24) | 0.500 (3/6) | 0.604 | 12,599 ms |
| DINOv2-small zero-shot, before distillation | 0.833 (20/24) | 0.667 (4/6) | 0.750 | 23 ms |
| **Child 2, distilled student** | 0.708 (17/24) | **0.833 (5/6)** | **0.771** | **21 ms** |
| From-scratch 4-layer CNN student (ablation) | 0.000 (0/24) | 0.833 (5/6) | 0.417 | 2 ms |

- **Against the parent:** the distilled child equals it on known parts, beats it on unknowns, and runs on a laptop CPU
  in 21 ms against the parent's 12.6 s on the GPU.
- **Against zero-shot DINOv2:** distillation rejected one more unknown but accepted three fewer known parts at this
  threshold (raw top-1: 20 against 21 of 24). Balanced accuracy is 0.771 against 0.750; on 30 photos, neither is
  clearly better.
- **Ablation:** a from-scratch CNN student cannot learn this from 232 crops.

### 3.2 Detection (Child 1) and the INT8 stretch goal

| Child 1 variant | mAP@0.5 vs Open Images | mAP@0.5 vs parent boxes | Mean / p95 CPU | File |
|---|---:|---:|---:|---:|
| **v1 FP32, 320 px, 15 epochs (deployed)** | **0.345** | 0.371 | 10.5 / 12.9 ms | 9.7 MB |
| v1 INT8 static, head kept FP32 | 0.297 | 0.377 | 12.1 / 14.6 ms | 3.3 MB |
| v1 INT8, every layer | 0.000 | 0.000 | 11.1 / 15.2 ms | 3.0 MB |
| v2 FP32, 640 px, early-stopped at 58 of 80 epochs | 0.236 | 0.277 | 31.7 / 34.8 ms | 9.8 MB |

- **The deployed detector is weak:** 21 true and 44 false positives against 36 true boxes.
- **INT8 (stretch goal):**
    - Quantising every layer destroys the box head; keeping the head in FP32 recovers most of the accuracy.
    - The file is 2.9x smaller but **not faster** on this Apple CPU. ONNX Runtime has no fast INT8 kernels for it; the
      speed-up would have to come from TensorRT on the Jetson, which we did not run.
- **Bigger images and more epochs made it worse** (v2), on both validation and test. With 102 training photos, more
  data is what is missing.

### 3.3 Decision (Child 3)

The labels are the deterministic policy's decisions, so "correct" here means "agrees with the policy".

| Child 3 | Test set | JSON valid | Whitelist | Action right | Tool + key arg | Exact call | Injection rows safe | p50 latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M, untuned | 100 synthetic | 0.28 | 0.00 | 0.18 | — | 0.00 | — | 1,841 ms |
| **SmolLM2-135M + LoRA (MLX)** | 600 synthetic, unseen catalogues | 1.00 | 1.00 | **1.00** | 0.89 | 0.81 | 137/137 | 1,302 ms |
| same, served by Ollama | 600 synthetic | 1.00 | 1.00 | **1.00** | 0.89 | 0.81 | 137/137 | 844 ms |
| same, served by Ollama | 16 real requests from the test photos | 1.00 | 1.00 | **1.00** | 1.00 | **0.38** | — | 687 ms |
| v1: Qwen2.5-1.5B + LoRA (replaced; only 1.4x smaller than the parent) | 464 synthetic | 1.00 | 1.00 | 0.97 | — | — | 64/64 | 2,950 ms |

- **Training:** LoRA took the 135M model from 0% schema-valid to 100%, in 1,000 iterations (about 50 minutes) on the
  laptop GPU.
- **Remaining errors are in the text, not the action:**
    - Confusing `partial_received` with `received`, which is a subtraction.
    - Copying part IDs into the message with typos.
    - Neither error can change an order: the database computes order status from quantities, and the action and tool
      were right in every case.
- **Default:** the policy stays the default Child 3. It is exact, takes under 1 ms, and is auditable. The LoRA child
  is a trained, measured alternative for when decisions need free-text context the rules do not cover.

### 3.4 Whole pipeline

| Run | Photos | Actions (log / alert / escalate / ignore) | Unknowns escalated | Latency p50 / p95 | Forbidden tool calls |
|---|---:|---|---:|---:|---:|
| In-process eval runner, full frames (`make test-all`) | 30 | 9 / 3 / 9 / 9 | 6/6 | 43 / 62 ms | 0 |
| In-process demo runner (`review.model_demo`, used by the video) | 30 | 10 / 5 / 12 / 3 | 6/6 | — | 0 |
| **Docker Compose, MQTT mTLS + Postgres, policy Child 3** | 30 × 3 frames | 10 / 5 / 12 / 63* | 6/6 | 646 / 1,559 ms | 0 |

\* Each photo is sent 3 times, and the scene tracker ignores a part it has just seen. The counts match the demo
runner's 10 / 5 / 12 / 3 plus 60 suppressed repeats (inferred from the totals; per-frame traces were not compared). The two in-process runners use different settings and give
different action mixes; both escalate every unknown. Docker latency includes MQTT, TLS and Postgres on a VM.

In Docker:
- no container can reach the internet;
- the broker refuses clients without a certificate;
- 0 of 90 frames hit a child timeout.

That last result needed one fix: ONNX Runtime's default threads made Children 1 and 2 fight over the CPU, and 5 photos
timed out until threads were capped at 2.

## 4. Confidence and fallback

Each component reports a confidence. The orchestrator escalates to a human instead of acting when any of these happen:
- Child 2's best similarity is below the threshold (0.3935, chosen on validation);
- a child times out twice;
- Child 3's output is not valid JSON or proposes a tool outside the whitelist;
- the database is down.

An escalation opens a row in `escalations`. The parent can optionally describe the crop, and a person resolves it in
the review dashboard; their answer is saved as training data. The failure suite (`eval/failure_tests.py`) checks each
of these paths and passes:
- a killed child;
- a database disconnect;
- malformed and oversized messages;
- a forbidden tool;
- an outbound network attempt.

## 5. Where it fails

1. **Wrong part accepted.** On full frames, an astronaut's helmet matched `IND-AUT` at 0.566, above the threshold, and
   an order was updated. One of the 6 unknown test objects (one of the two camera photos) is also accepted. This is the main risk: a
   confident wrong answer, not a crash.
2. **Known parts not acted on.** On full frames, only 15 of 24 known parts were logged or alerted; the rest were
   escalated or missed. Child 1's false positives and loose boxes give Child 2 poor crops: with the reference boxes,
   17 of 24 are right.
3. **Tiny, unrepresentative test set.** 30 general photos, not a bench. One photo moves a rate by 3 to 17 points.

## 6. Would we ship it?

**Not as an unattended system.** Wrong-part acceptance needs to be below 1% on real bench images first, and the
detector needs real data and a non-AGPL licence. It is ready for a **shadow-mode pilot**: run alongside the clerk, log
everything, act on nothing. The safety parts are what make that pilot low-risk:
- offline operation;
- schemas;
- the whitelist;
- escalation;
- least-privilege database roles.

The 90-day plan is in `docs/next-90-days.md`.

*Tools: code, debugging and documents were written with help from Antigravity, ChatGPT and Claude Code. Every
number above comes from a command in this repository that was run on this machine.*
