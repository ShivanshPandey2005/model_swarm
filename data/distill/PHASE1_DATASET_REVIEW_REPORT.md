# Phase 1 — Automated Dataset Review & Candidate Readiness Report

Generated: `2026-12-17T13:15:22.713269+00:00`

> [!IMPORTANT]
> **Human Verification Gate Preserved:** Human-verified training readiness remains **`BLOCKED`** (`accepted=5, corrected=1, rejected=1, pending_review=143`). Automated candidate labels in `automated_candidate_labels/` and `candidate_training_manifest.json` are **strictly labeled as automated AI candidates — NOT human-verified labels**.

## 1. Automated Quality Processing Summary (143 Pending + 7 Preserved Human)

- **Existing human-verified preserved unchanged:** `7` (`3323983aac1288dd` clean `corrected`; `576dd429db946393` `rejected`; **`5` earlier `accepted` items flagged for human discrepancy re-review**)
- **Pending records processed:** `143`
- **Reliable candidate `train` set (pending clean):** `89`
- **Reliable candidate `val` set (pending clean):** `11`
- **Held-out `test` split isolated (clean test eval records):** `26` clean + `3` manual + `1` preserved human = `30` total (`0` leaked to training)
- **Manual-only priority queue:** `22` total (`5` pre-existing human discrepancy notes, `4` off-domain/corrupt `SUGGEST_REJECT`, `13` ambiguous `NEEDS_MANUAL_INSPECTION` / quality-gate items)

### Parent Label Issues Detected Automatically Across Source Dataset

- `known_class_on_unknown_source`: `16` images
- `low_ref_alignment`: `21` images
- `missing_expected_catalog_id`: `20` images
- `zero_or_tiny_conf_ghost`: `7` images

### Image Signal Flags Detected (`cv2` decode / dims / luma / sharpness)

- `blurry_or_low_detail`: `4` images
- `low_resolution`: `10` images
- `very_dark_image`: `2` images

## 2. Category Coverage Across Clean Candidate Train/Val Splits

| Category | Total | Candidate Train | Candidate Val | Clean Human Train/Val | Isolated Test | Manual / Rejected |
|---|---:|---:|---:|---:|---:|---:|
| `IND-AUT:Auto part` | 10 | 3 | 1 | 0 | 2 | 4 |
| `IND-TIR:Tire` | 10 | 7 | 1 | 0 | 2 | 0 |
| `IND-WHL:Wheel` | 10 | 7 | 0 | 0 | 2 | 1 |
| `unknown:Camera` | 10 | 2 | 0 | 1 | 1 | 0 |
| `CONT-BOX:Box` | 10 | 6 | 1 | 0 | 2 | 1 |
| `CONT-BTL:Bottle` | 10 | 7 | 0 | 0 | 2 | 1 |
| `ELEC-HDP:Headphones` | 10 | 7 | 1 | 0 | 1 | 1 |
| `ELEC-KEY:Computer keyboard` | 10 | 7 | 1 | 0 | 2 | 0 |
| `ELEC-PHN:Mobile phone` | 10 | 6 | 1 | 0 | 2 | 1 |
| `EQP-LMP:Lamp` | 10 | 7 | 1 | 0 | 1 | 1 |
| `PPE-BOT:Boot` | 10 | 7 | 0 | 0 | 2 | 1 |
| `PPE-HLM:Helmet` | 10 | 5 | 1 | 0 | 2 | 2 |
| `STAT-PEN:Pen` | 10 | 7 | 1 | 0 | 2 | 0 |
| `unknown:Clock` | 10 | 4 | 1 | 0 | 1 | 4 |
| `unknown:Coffee cup` | 10 | 7 | 1 | 0 | 2 | 0 |

## 3. Can a Sufficiently Clean Dataset Be Created Without Claiming Human Verification?

- **Answer:** **YES (candidate-only, NOT human-verified): 89 train + 11 val automated candidate records + 1 clean human record cover all 15 source categories in train (0 zero-train categories). Notice categories missing candidate_val due to manual rulings or early human accepts: ['IND-WHL:Wheel', 'unknown:Camera', 'CONT-BTL:Bottle', 'PPE-BOT:Boot'].**
- **Strict Boundary:** Any student model trained on `candidate_training_manifest.json` MUST be reported as trained on *automated AI candidate + 1 clean human-verified label* until human sign-off completes the remaining `143` items.

## 4. Prioritized Manual Review Queue (Human Judgment Required)

| Priority | Batch | Image ID | Split | Category | Reason | Details |
|---:|---:|---|---|---|---|---|
| P1 | B4 | `35e49214017c6b2e` | `train` | `unknown:Camera` | `existing_human_decision_discrepancy` | Saved as accepted ['PPE-BOT', 'unknown', 'unknown'], whereas AI audit suggested CORRECT -> ['unknown', 'unknow |
| P1 | B4 | `63f17327065b052c` | `train` | `unknown:Camera` | `existing_human_decision_discrepancy` | Saved as accepted ['ELEC-PHN', 'unknown'], whereas AI audit suggested CORRECT -> ['unknown', 'unknown']. |
| P1 | B4 | `9151418a44240085` | `train` | `unknown:Camera` | `existing_human_decision_discrepancy` | Saved as accepted ['CONT-BOX', 'unknown', 'unknown'], whereas AI audit suggested CORRECT -> ['unknown', 'unkno |
| P1 | B4 | `fc446fa0a49e1ae1` | `val` | `unknown:Camera` | `existing_human_decision_discrepancy` | Saved as accepted ['ELEC-HDP'], whereas AI audit suggested CORRECT -> ['unknown']. |
| P1 | B4 | `e094bd19a8cef8a8` | `test` | `unknown:Camera` | `existing_human_decision_discrepancy` | Saved as accepted ['ELEC-PHN', 'unknown', 'unknown'], whereas AI audit suggested CORRECT -> ['unknown', 'unkno |
| P2 | B1 | `48b248b79058099b` | `train` | `IND-AUT:Auto part` | `corrupted_or_offdomain_reject_candidate` | Photo of vinyl LP record on turntable; OI [147.8,0.6,459.6,55.8] is tiny turntable arm hardware; parent tagged |
| P2 | B1 | `968de9af03d2b759` | `train` | `IND-AUT:Auto part` | `corrupted_or_offdomain_reject_candidate` | Dark street flower kiosk banner ('Розы... 24 часа') with dim black rear car corner ([27.9,389.2,159.9,461.4]); |
| P2 | B1 | `c75dc9a0a71f5bf5` | `train` | `IND-AUT:Auto part` | `corrupted_or_offdomain_reject_candidate` | Low-res (320x240) junkyard photo with multiple wrecked cars; parent boxed whole rear wreck (IND-AUT, IoU 0.244 |
| P2 | B12 | `9f4c0e5471672b86` | `train` | `PPE-HLM:Helmet` | `corrupted_or_offdomain_reject_candidate` | Photo shows a vintage red 3-button dome computer mouse beside a white Teletype keyboard — NO helmet exists. OI |
| P3 | B1 | `34361cfff1fe1bc1` | `train` | `IND-AUT:Auto part` | `ambiguous_manual_inspection` | Two red fire extinguishers (CONT-BTL + 1 dup suppressed, actually unknown) + black cast-iron flanged valve (pi |
| P3 | B3 | `b7653358d9112031` | `val` | `IND-WHL:Wheel` | `ambiguous_manual_inspection` | Google+ social webpage screenshot of Ferrari 458 Speciale with UI header/buttons; rear wheel (IND-WHL, IoU 0.6 |
| P3 | B5 | `98ba97deb0feb657` | `train` | `CONT-BOX:Box` | `ambiguous_manual_inspection` | Museum white-covered rectangular plinth (OI Box, VLM 'mattress' CONT-BOX IoU 0.7842) + false IND-TIR radiator  |
| P3 | B6 | `77153a3efa75f4a4` | `val` | `CONT-BTL:Bottle` | `ambiguous_manual_inspection` | Macro metal screw-top oil paint tube (OI labeled Bottle, VLM 'paint bottle' CONT-BTL IoU 0.9613); tube vs bott |
| P3 | B7 | `ea1f6d8b3ad4a5dd` | `test` | `ELEC-HDP:Headphones` | `ambiguous_manual_inspection` | Birthday cake ('Happy Birthday Mano!') with fondant headphones, fondant Hennessy bottle, fondant eyeglasses; p |
| P3 | B9 | `a19ea8b9aa84053f` | `train` | `ELEC-PHN:Mobile phone` | `ambiguous_manual_inspection` | Photo shows an Amazon Kindle Fire tablet in a folio case (parent explicitly predicted part_name='tablet' mappe |
| P3 | B10 | `19c9b309c8709868` | `test` | `EQP-LMP:Lamp` | `automated_quality_gate_failed` | Outdoor burning wood fire pit under mesh dome; noisy OI dataset mislabeled it Lamp (EQP-LMP), while parent det |
| P3 | B11 | `f8f2ccd1466b7238` | `val` | `PPE-BOT:Boot` | `ambiguous_manual_inspection` | Overhead close-up of a low-cut brown leather dress Oxford shoe (cuff covers ankle); OI labeled it Boot [210.8, |
| P3 | B12 | `a483bc16bb58bc08` | `train` | `PPE-HLM:Helmet` | `ambiguous_manual_inspection` | Promotional giant fiberglass sculpture wearing an oversized red baseball cap (not a safety/protective helmet); |
| P3 | B14 | `7f7d7a46972c4668` | `train` | `unknown:Clock` | `automated_quality_gate_failed` | Two-sided concrete clock tower and dials all correctly labeled unknown (out-of-catalog; flags=[]). |
| P3 | B14 | `9f5120f3993bba7a` | `train` | `unknown:Clock` | `automated_quality_gate_failed` | Antique mahogany grandfather clock ([170.4, 66.6, 298.1, 595.8]) and pendulum both correctly labeled unknown ( |
| P3 | B14 | `b819103d6933da36` | `train` | `unknown:Clock` | `automated_quality_gate_failed` | Red painted Swedish grandfather clock ([199.7, 25.6, 355.7, 633.0]), wooden floor, and wall all correctly clas |
| P3 | B14 | `289082c48549ab9d` | `test` | `unknown:Clock` | `automated_quality_gate_failed` | Openwork brass pocket watch ([0.0, 43.5, 463.4, 605.4]) and chain correctly labeled unknown (IoU 0.4894 reflec |
