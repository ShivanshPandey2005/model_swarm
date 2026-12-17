# Knowledge Distillation Held-Out Test & Comparison Report

**Generated:** `2026-12-17T15:02:12.357488+00:00`  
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
| **Child 1 Baseline** | `child1-bench-v1` (`saliency_onnx`, untrained) | Offline ORT CPU | — | 0.58 KiB | — | >10,000x |
| **Child 2 Primary Student** | `child2-student-dinov2s-mlx-v1` (`dinov2-small` KD in MLX, `Apache-2.0`) | Offline ORT CPU + FAISS | 21,818,624 | 83.25 MiB | **97.51x** | **20.41x** |
| **Child 2 From-Scratch Ablation** | `child2-student-scratch-mlx-v1` (4-Conv GELU in MLX, `Apache-2.0`) | Offline ORT CPU + FAISS | 257,792 | 0.99 MiB | **8252.9x** | **1724.92x** |
| **Child 3 Action Engine** | `policy` deterministic fallback (`child3_action/reasoner.py`) | Offline Python + SQLite | 0 (rule engine) | — | — | — |

### Quantization Comparison (Child 2 FP32 vs. Dynamic INT8 ONNX on Validation)
- **Measured Parity:** `fp32_vs_int8_onnx_min_cosine = 0.865933`, FP32 val balanced acc = `0.8619` vs. INT8 val balanced acc = `0.8286` (`known@thr`: `0.8667` -> `0.8`). Retained **`fp32`** ONNX (`83.25 MiB`, already `20.41x` smaller than parent) to avoid quantization accuracy drop. *(Child 1 INT8 quantization awaits trained YOLO/RF-DETR weights.)*

---

## 3. Held-Out Test Set Results (`30` Untouched Test Images — `24` Known / `6` Unknown)

### Benchmark A: Child 1 Perception vs. Parent & Open Images Reference Boxes

| Child 1 Target Reference | GT Boxes | Predictions | TP / FP / FN | Precision | Recall | `mAP@0.5` | Mean / p95 Latency |
|---|---:|---:|---|---:|---:|---:|---:|
| **Parent VLM Boxes (`raw_parent_labels_mlx_v2`)** | 70 | 53 | 24 / 29 / 46 | 0.4528 | 0.3429 | **0.2303** | 13.87 / 21.75 ms |
| **Open Images V7 Reference Boxes** | 36 | 53 | 12 / 41 / 24 | 0.2264 | 0.3333 | **0.1376** | 13.87 / 21.75 ms |

### Benchmark B: Child 2 Recognition vs. Parent on `30` Held-Out Test Images (Open Images Primary Boxes)

| Model | Raw Top-1 Known | At-Thr Known Acc | Unknown Reject Acc | Unknown FPR | Sim Gap (`k - u`) | Mean / p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Parent (`Qwen3-VL-2B-4bit`, GPU)** | 0.7083 (`any=0.7917`) | 0.7083 | 0.5000 | 0.5000 | — | 12598.54 / 14830.82 ms |
| **Repo Baseline (`bench_onnx` LDA+SVD, CPU)** | 0.2500 | 0.0417 | 1.0000 | 0.0000 | -0.0495 | 3.03 / 6.18 ms |
| **Zero-Shot DINOv2-small (Before KD, CPU)** | 0.8750 | 0.8333 | 0.6667 | 0.3333 | 0.2771 | 38.1 / 68.85 ms |
| **From-Scratch CNN Student (MLX KD, CPU)** | 0.2500 | 0.0417 | 1.0000 | 0.0000 | 0.0528 | 2.93 / 5.71 ms |
| **Distilled DINOv2-small Student (MLX KD, CPU)** | **0.8333** | **0.7917** | **0.6667** | **0.3333** | **0.2188** | **31.01 / 34.69 ms** |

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

- **Standalone Offline Student Runtime Peak CPU RSS:** `97.36 MB -> 223.31 MB` (`+125.95 MB` delta) | **Benchmark Suite Multi-Model Peak RSS:** `985.44 MB` | **Training Peak Metal GPU Memory:** `1.0968 GB`
- **Localized End-to-End (OI Box -> Child 2 Student -> Child 3 -> SQLite/Mother):** actions=`{'escalate': 9, 'log': 10, 'alert': 11}`, known_matched=`19/24`, unknown_escalated=`4/6`, Child 2 `p50/p95=31.98/36.19 ms`, Child 3 `p50=0.07 ms`, E2E `p50/p95=34.79/39.57 ms` (well below `300 ms` CPU target).
- **Full-Frame with `saliency.onnx` Child 1 Baseline (`30` cluttered Open Images photos):** actions=`{'escalate': 13, 'log': 10, 'alert': 5, 'ignore': 2}`, Child 1 `p50/p95=13.84/21.08 ms`, Child 2 `p50/p95=40.5/132.62 ms`, E2E `p50/p95=61.35/153.85 ms`.

## 6. Failure & Edge Scenario Checks

- `corrupted_zero_byte_image`: **PASS** — Raises FileNotFoundError cleanly without crash/DB write
- `missing_student_model_fails_loudly`: **PASS** — Raises FileNotFoundError instead of fabricated outputs
- `invalid_tool_prediction_rejected`: **PASS** — validate_tool_call raises RuleViolationError
- `low_confidence_blank_crop_escalates`: **PASS** — match={'bbox': [0.0, 0.0, 64.0, 64.0], 'catalog_id': 'unknown', 'similarity': 0.686}, child3_action=escalate

---

## 7. Failure Analysis, What We Would Not Ship Yet & 3-Month Roadmap

### Where It Fails Today
1. **Child 1 Saliency Bottleneck on Real Cluttered Scenes:** `saliency.onnx` was designed for uniform desk corners (`mAP@0.5 = 0.2303` vs. parent boxes, `0.1376` vs. Open Images boxes) and over-segments background contours (`29` FP detections across `30` cluttered photos).
2. **Domain Overlap (`unknown:Camera` -> `ELEC-HDP`) & Low-Shot `IND-AUT`:** Both held-out `Camera` images exceeded `0.8689` cosine similarity against electronics embeddings (`0.0000` rejection), and `IND-AUT` scored `0.0000` raw top-1 (vs. `+1` sample on zero-shot `dinov2-small`, `0.8750` vs. `0.8333`) due to high visual diversity at 5–12 shots.
3. **Untrained Child 3 LLM & Pseudo-Label Boundary:** Child 3 runs deterministic `policy` logic rather than fine-tuned `Qwen3.5` LoRA, and `143` training/audit items remain awaiting human sign-off.

### What We Would Not Ship Yet
- Any weights trained before completing all `143` human reviews (`training_readiness_report.json` `BLOCKED`).
- `saliency.onnx` on uncontrolled cluttered camera feeds, or `unknown:Camera` categories without hard-negative gallery mining.
- Development Postgres credentials (`change_me_local_only`) or the unverified Docker/Jetson deployment configurations documented in `KNOWN_LIMITATIONS.md`.

### What We Would Do With 3 More Months
1. Complete human audit via `review/distill_app.py` (with `--use-verified-manifest`), then collect `5,000+` real workbench camera frames under varied lighting/occlusion with DVC versioning.
2. Train an Apache-2.0 `RF-DETR` or enterprise-licensed `YOLO26n` detector for Child 1 on GPU hardware + calibrate static INT8 TensorRT/ONNX quantization.
3. Fine-tune a compact `0.5B–3B` `Qwen3.5` LoRA GGUF model for Child 3 on tool-calling JSON + hard negatives, and harden multi-container Compose (`child3_action` COPY fix, non-root mTLS keys), PostgreSQL 16, live Mosquitto, and an 8-hour Jetson Orin NX soak test.

### AI Coding Assistants Used
- Developed with coding and documentation assistance from **Antigravity** and **ChatGPT**; all training, evaluation, and verification commands were executed and verified locally.
