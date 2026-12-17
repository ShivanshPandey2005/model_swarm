# 5-Minute Live Demonstration Shot List

> **Disclosure Note:** Live demonstration uses the offline Apple Silicon CPU runtime with `child1-yolo26n-oi-v1` (trained 15 CPU epochs on `102` human-verified train Open Images photos) and `child2-student-dinov2s-mlx-v1` (Run 2 re-trained on `150/150` human-verified labels: `51` accepted, `96` corrected, `3` rejected, `0` pending). Child 3 uses the deterministic offline `policy` engine (`NOT` LoRA-tuned; Ollama `0.40.21` stopped).

---

## Shot 1 (0:00 – 0:45) — Environment, Offline Lock & Model Sizes

**Terminal 1 (`~/Downloads/model_swarm`):**
```bash
export HF_HUB_OFFLINE=1 YOLO_OFFLINE=1
.venv/bin/python deploy/verify_models.py
ls -lh models/child1/child1-yolo26n-oi-v1/model.onnx models/child2/child2-student-dinov2s-mlx-v1/encoder.onnx
```
- **What to point out:**
  - `verify_models.py` verifies `models.lock` SHA-256 integrity (`0` mismatches).
  - Child 1 `YOLO26n` (`9.23 MiB`, `2.57M` params -> `827.1x` smaller than parent parameters; `AGPL-3.0`) and Child 2 `DINOv2-small` student (`83.25 MiB`, `21.82M` params -> `20.41x` smaller disk footprint than the `1699.49 MiB` `Qwen3-VL-2B` parent).
  - Offline environment variables (`HF_HUB_OFFLINE=1 YOLO_OFFLINE=1`) enforce zero cloud calls.

---

## Shot 2 (0:45 – 2:15) — Normal Known Part, Unknown Part & Low-Confidence Escalation (`scripts/demo_distill.py`)

**Terminal 1:**
```bash
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python scripts/demo_distill.py
```
- **What to point out in JSON stdout:**
  1. **`1_normal_known_part` (`1b6dc7e27f160fc5`, `PPE-HLM`):** Distilled student matches `PPE-HLM` with similarity `0.4607 >= 0.3935` (`protos` cutoff), Child 3 issues whitelisted `log_event`, and Orchestrator updates SQLite order `PO-DISTILL-HLM-1` transactionally to `status="complete"`, `received_qty=1`.
  2. **`2_unknown_part` (`7049936bc7534a2c`, Coffee cup):** Held-out out-of-catalog object falls below `0.3935`, maps to `catalog_id="unknown"`, routes to `escalate_to_mother`, and increments `open_escalations=1` in SQLite.
  3. **`3_low_confidence_fallback`:** Blank 64x64 uniform grey image scores `0.2628 < 0.3935`, forcing safe `"escalate"` instead of a hallucinated match (`escalations_total=2`).

---

## Shot 3 (2:15 – 3:15) — Failure Modes & Offline Network Guard

- **Already shown in `4_failure_cases` of `demo_distill.py`, plus run live failure & security checks:**
```bash
HF_HUB_OFFLINE=1 YOLO_OFFLINE=1 .venv/bin/python -m eval.failure_tests
```
- **What to point out:**
  - `corrupted_zero_byte_image`: `Child1Detector(child1-yolo26n-oi-v1)` raises `FileNotFoundError` cleanly without writing partial database rows.
  - `invalid_tool_prediction_rejected`: `validate_tool_call({"tool": "exec_sql", ...})` raises `RuleViolationError` (strict Pydantic + allowlist enforcement, SQL injection immune).
  - `child_kill_and_recovery` & `db_disconnect_escalates`: Orchestrator enters degraded mode within 2 s on silent child heartbeats and forces escalation when SQLite disconnects.
  - `offline_runtime_no_network_calls`: Socket connect interception verifies `outbound_attempts = 0` during a full real-model inference frame.

---

## Shot 4 (3:15 – 4:15) — Human-in-the-Loop Dataset & Escalation UIs (`review/`)

**Terminal 2:**
```bash
.venv/bin/streamlit run review/app.py --server.port 8501
```
**Terminal 3:**
```bash
.venv/bin/streamlit run review/distill_app.py --server.port 8502
```
- **Browser (`http://127.0.0.1:8501` & `http://127.0.0.1:8502`):**
  - Show `review/app.py` (`:8501`): Escalation Queue -> inspect `crop_ref` + full `c1`/`c2`/`c3` Trace JSON -> resolve into `data/feedback/*.json`.
  - Show `review/distill_app.py` (`:8502` or `:8503`): All `150` items completed (`51` accepted, `96` corrected by hand, `3` rejected, `0` pending; `ready_for_student_training: true`) with `30` held-out test images isolated.

---

## Shot 5 (4:15 – 5:00) — Honest Evaluation Summary (`eval/reports/2026-12-17.md`)

**Terminal 1:**
```bash
cat eval/reports/2026-12-17.md
```
- **Close honestly:** Highlight Run 1 vs. Run 2 held-out numbers (`Child 1 YOLO26n mAP@0.5 = 0.3454` vs OI ref @ `19.89 ms` mean; `Child 2 DINOv2-small` `0.8333` raw top-1 / `0.7083` @ `0.3935` / `0.8333` unknown reject @ `30.83 ms` mean; full-frame E2E `58.92 ms` p50 / `91.10 ms` p95 with `1.0000` unknown safe escalation), explicitly note remaining failure modes (`unknown:Camera=0.5000`, `IND-TIR=0.0000`, cluttered Child 1 scenes, un-distilled Child 3 policy), and summarize the 90-day path in `docs/next-90-days.md`.
