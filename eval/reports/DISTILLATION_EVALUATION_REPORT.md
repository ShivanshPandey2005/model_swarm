# Knowledge Distillation Held-Out Test & Comparison Report

**Generated:** `2026-12-17T16:04:17.782284+00:00`  
**Target Host Tested:** Apple Silicon (`arm64`, 8 GB Unified Memory, CPU offline inference)  
**Evaluation Scope Disclosure:** `AUTOMATED CANDIDATE / OPEN IMAGES REFERENCE EVALUATION — NOT FULL HUMAN-VERIFIED GROUND TRUTH (143 items pending human review; 1/30 held-out test image human-accepted).`

---

## 1. Parent Data Curation, Hardware Trade-Offs & Dataset Provenance

### 1.1 Parent Model Selection & Grounding Diagnostics
- **Evaluated Options & Honest Failures on 8 GB Unified Memory:**
  1. Ollama `qwen3-vl:2b`: incompatible/crashed on local Ollama `0.40.21`.
  2. Ollama `granite3.2-vision:2b`: `99–180 s`/image with poor bounding-box grounding (rejected).
  3. **Selected Parent:** `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`2,127,532,032` params, `1,782,040,921` bytes = `1699.49 MiB`, `Apache-2.0`) executed self-hosted via `mlx-vlm 0.8.5` (Metal GPU, strict JSON schema with `maxItems=3` and containment duplicate suppression).

### 1.2 Dataset Source, Licenses & Anti-Leakage Splits
- **Dataset:** `Open Images V7 Validation Subset (Real Photographs)` (`CC BY 4.0 (Google Research)`, image licenses `https://creativecommons.org/licenses/by/2.0/` for all `150` images — no NC/ND).
- **Classes & Splits (`70% / 10% / 20%`):** `12` industrial-style catalog categories (`10` images each) + `3` unknown out-of-catalog categories (`Camera`, `Clock`, `Coffee cup`; `10` images each) -> `105` train / `15` val / `30` isolated held-out test (`24` known, `6` unknown), `0` overlapping ImageIDs, URLs, or cross-split perceptual hashes.
- **Human Verification Status:** `5` accepted, `1` corrected, `1` rejected (`143` pending human review in `review/distill_app.py`; `ready_for_student_training=False`). Experimental student training used `89` automated candidate `train` records (`195` crops) and `11` `val` records (`29` crops).

---

## 2. Parent vs. Students Model Inventory & Sizes

| Role | Model | Runtime | Parameters | Model Bytes | Param Reduction | Size Reduction |
|---|---|---|---:|---:|---:|---:|
| **Parent VLM** | `mlx-community/Qwen3-VL-2B-Instruct-4bit` | `mlx-vlm 0.8.5` (Metal GPU) | 2,127,532,032 | 1699.49 MiB | 1.0x | 1.0x |
| **Child 1 Student (`YOLO26n`)** | `child1-yolo26n-oi-v1` (`yolo_onnx`, `AGPL-3.0`) | Offline ORT CPU | 2,572,280 | 9.23 MiB | **827.1x** | **184.09x** |
| **Child 2 Primary Student** | `child2-student-dinov2s-mlx-v1` (`dinov2-small` KD in MLX, `Apache-2.0`) | Offline ORT CPU + FAISS | 21,818,624 | 83.25 MiB | **97.51x** | **20.41x** |
| **Child 2 From-Scratch Ablation** | `child2-student-scratch-mlx-v1` (4-Conv GELU in MLX, `Apache-2.0`) | Offline ORT CPU + FAISS | 257,792 | 0.99 MiB | **8252.9x** | **1724.92x** |
| **Child 3 Action Engine** | `policy` deterministic fallback (`child3_action/reasoner.py`, NOT LoRA-tuned) | Offline Python + SQLite | 0 (rule engine) | — | — | — |

### Quantization Comparison (Child 2 FP32 vs. Dynamic INT8 ONNX on Validation)
- **Measured Parity:** `fp32_vs_int8_onnx_min_cosine = 0.865933`, FP32 val balanced acc = `0.8619` vs. INT8 val balanced acc = `0.8286` (`known@thr`: `0.8667` -> `0.8`). Retained **`fp32`** ONNX (`83.25 MiB`, already `20.41x` smaller than parent) to avoid quantization accuracy drop. *(Child 1 `yolo26n` is exported as FP32 ONNX opset 17 without INT8 calibration on this small 150-image dataset.)*

---

## 3. Held-Out Test Set Results (`30` Untouched Test Images — `24` Known / `6` Unknown)

### Benchmark A: Child 1 Perception vs. Parent & Open Images Reference Boxes

| Child 1 Target Reference | GT Boxes | Predictions | TP / FP / FN | Precision | Recall | `mAP@0.5` | Mean / p95 Latency |
|---|---:|---:|---|---:|---:|---:|---:|
| **Parent VLM Boxes (`raw_parent_labels_mlx_v2`)** | 70 | 50 | 29 / 21 / 41 | 0.5800 | 0.4143 | **0.3446** | 47.49 / 76.33 ms |
| **Open Images V7 Reference Boxes** | 36 | 50 | 20 / 30 / 16 | 0.4000 | 0.5556 | **0.3391** | 47.49 / 76.33 ms |

### Benchmark B: Child 2 Recognition vs. Parent on `30` Held-Out Test Images (Open Images Primary Boxes)

| Model | Raw Top-1 Known | At-Thr Known Acc | Unknown Reject Acc | Unknown FPR | Sim Gap (`k - u`) | Mean / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Parent (`Qwen3-VL-2B-4bit`, GPU)** | 0.7083 (`any=0.7917`) | 0.7083 | 0.5000 | 0.5000 | — | 12598.54 / 14830.82 ms |
| **Zero-Shot DINOv2-small (Before KD, CPU)** | 0.8750 | 0.8333 | 0.6667 | 0.3333 | 0.2771 | 52.92 / 65.31 ms |
| **From-Scratch CNN Student (MLX KD, CPU)** | 0.2500 | 0.0417 | 1.0000 | 0.0000 | 0.0528 | 3.77 / 7.85 ms |
| **Distilled DINOv2-small Student (MLX KD, CPU)** | **0.8333** | **0.7917** | **0.6667** | **0.3333** | **0.2188** | **60.94 / 73.36 ms** |

#### Why the Distilled Student (`0.8333` Raw Top-1) Trails Zero-Shot `dinov2-small` (`0.8750`)
- On a `24`-sample known test split, `0.8333` (`20/24`) versus `0.8750` (`21/24`) is a single held-out image (`IND-AUT` `0/2` vs `1/2`). Because training used only `104` non-rejected training photos (`89` candidate images / `195` crops across `12` classes — `5–12` examples per class, mostly automated pseudo-labels with `7` human decisions total) and kept ViT blocks `0–10` frozen while updating only block `11` plus a lightweight 2-layer head (`2.27M` of `21.82M` params), fitting to sparse noisy views slightly over-specialized rare high-variance shapes (`IND-AUT`) compared with plain `dinov2-small`'s broad ImageNet/LVD-142M prior. With `500+` human-verified images per class, hard-negative unknown pairs (`unknown:Camera` vs `ELEC-HDP`), cosine-decayed augmentation, and additional unfrozen upper transformer blocks, fine-tuning would surpass zero-shot while pushing unknown FPR below `1%`.

### Benchmark C: `26` Clean AI-Audited Held-Out Candidate Crops (`candidate_heldout_test_eval.json`, Pseudo-Labels)

- **Distilled DINOv2 Student (`threshold=0.8689`):** `known_total=32`, `raw_known_top1=0.8438`, `at_thr_known_acc=0.7500`, `unknown_total=23`, `unknown_reject_acc=0.6522`, `sim_gap=0.1788`

---

## 4. Per-Class Held-Out Breakdown (`child2-student-dinov2s-mlx-v1` on `30` OI Images)

| Catalog ID / Unknown Category | Held-Out Top-1 / Rejection Acc |
|---|---:|
| `CONT-BOX` (known raw top-1) | 1.0000 |
| `CONT-BTL` (known raw top-1) | 0.5000 |
| `ELEC-HDP` (known raw top-1) | 1.0000 |
| `ELEC-KEY` (known raw top-1) | 1.0000 |
| `ELEC-PHN` (known raw top-1) | 1.0000 |
| `EQP-LMP` (known raw top-1) | 1.0000 |
| `IND-AUT` (known raw top-1) | 0.0000 |
| `IND-TIR` (known raw top-1) | 0.5000 |
| `IND-WHL` (known raw top-1) | 1.0000 |
| `PPE-BOT` (known raw top-1) | 1.0000 |
| `PPE-HLM` (known raw top-1) | 1.0000 |
| `STAT-PEN` (known raw top-1) | 1.0000 |
| `unknown:Camera` (unknown rejection @ `thr=0.8689`) | 0.0000 |
| `unknown:Clock` (unknown rejection @ `thr=0.8689`) | 1.0000 |
| `unknown:Coffee cup` (unknown rejection @ `thr=0.8689`) | 1.0000 |

## 5. Offline End-to-End Orchestrator & Resource Benchmarks (`InMemorySwarmBus` + `SQLite`)

- **Standalone Offline Student Runtime Peak CPU RSS:** `95.8 MB -> 229.84 MB` (`+134.04 MB` delta) | **Benchmark Suite Multi-Model Peak RSS:** `778.59 MB` | **Child 2 Training Peak Metal GPU Memory:** `1.0968 GB`
- **Localized End-to-End (OI Box -> Child 2 Student -> Child 3 -> SQLite/Mother):** actions=`{'escalate': 9, 'log': 10, 'alert': 11}`, known_matched=`19/24`, unknown_escalated=`4/6`, Child 2 `p50/p95=59.17/74.07 ms`, Child 3 `p50=0.09 ms`, E2E `p50/p95=63.09/78.62 ms` (well below `300 ms` CPU target).
- **Full-Frame with Trained `child1-yolo26n-oi-v1` (`30` cluttered Open Images photos):** actions=`{'ignore': 17, 'log': 7, 'alert': 2, 'escalate': 4}`, known_c2_exact=`8/24`, unknown_safe=`5/6`, Child 1 `p50/p95=32.65/80.42 ms`, Child 2 `p50/p95=57.12/94.19 ms`, E2E `p50/p95=84.81/142.16 ms`.

## 6. Failure & Edge Scenario Checks

- `corrupted_zero_byte_image`: **PASS** — Raises FileNotFoundError cleanly without crash/DB write
- `missing_student_model_fails_loudly`: **PASS** — Raises FileNotFoundError instead of fabricated outputs
- `invalid_tool_prediction_rejected`: **PASS** — validate_tool_call raises RuleViolationError
- `low_confidence_blank_crop_escalates`: **PASS** — match={'bbox': [0.0, 0.0, 64.0, 64.0], 'catalog_id': 'unknown', 'similarity': 0.686}, child3_action=escalate

---

## 7. Failure Analysis, What We Would Not Ship Yet & 3-Month Roadmap

### Where It Fails Today
1. **Child 1 Small-Dataset / CPU Time-Box Constraint (`mAP@0.5` = 0.3446 vs. parent, 0.3391 vs. OI ref):** Trained on `104` CPU images at `320 px` for `15` epochs; recall (`0.4143` vs. parent, `0.5556` vs. OI) and false positives on cluttered scenes (`21` FP vs. parent boxes) degrade full-frame downstream recognition when crops include background context.
2. **Domain Overlap (`unknown:Camera` -> `ELEC-HDP`) & Low-Shot `IND-AUT`:** Both held-out `Camera` images exceeded `0.8689` cosine similarity against electronics embeddings (`0.0000` rejection), and `IND-AUT` scored `0.0000` raw top-1 (vs. `+1` sample on zero-shot `dinov2-small`, `0.8750` vs. `0.8333`) due to high visual diversity at 5–12 shots.
3. **Un-distilled Child 3 LLM & Pseudo-Label Boundary:** Child 3 runs deterministic `policy` logic (NOT LoRA-tuned; Ollama `0.40.21` is installed but stopped), and `143` training/audit items remain awaiting human sign-off (`1` hand-corrected).

### What We Would Not Ship Yet
- Any weights trained before completing all `143` human reviews (`training_readiness_report.json` `BLOCKED`).
- A `15`-epoch `104`-image `YOLO26n` detector (`AGPL-3.0` commercial license restriction unless switched to `RF-DETR` `Apache-2.0`) or `unknown:Camera` handling without hard-negative gallery mining.
- Development Postgres credentials (`change_me_local_only`) or the unverified Docker/Jetson deployment configurations documented in `KNOWN_LIMITATIONS.md`.

### What We Would Do With 3 More Months
1. Complete human audit via `review/distill_app.py` (with `--use-verified-manifest`), collect `5,000+` real workbench camera frames under varied lighting/occlusion with DVC versioning, and replace automated pseudo-labels.
2. Train an Apache-2.0 `RF-DETR` (or commercially licensed `YOLO`) detector at `640 px` for `50–100` epochs on GPU hardware + calibrate static INT8 TensorRT/ONNX quantization.
3. Fine-tune a compact `0.5B–3B` `Qwen3.5` LoRA GGUF model for Child 3 on tool-calling JSON + hard negatives, and harden multi-container Compose (`child3_action` COPY fix, non-root mTLS keys), PostgreSQL 16, live Mosquitto, and an 8-hour Jetson Orin NX soak test.

### AI Coding Assistants Used
- Developed with coding and documentation assistance from **Antigravity** and **ChatGPT**; all training, evaluation, and verification commands were executed and verified locally.
