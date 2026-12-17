# Phase 3 Prioritized Human-Review & Quality-Audit Report

Generated: `2026-12-17T13:15:21.961452+00:00`

> [!IMPORTANT]
> **Training Lock Enforced:** `accepted = 5`, `corrected = 1`, `rejected = 1`, `pending_review = 143`. Unverified parent predictions and the held-out `test` split (`30` images) are strictly isolated from student training (`verified_count = 5`).

## 1. Training Readiness Summary

- **Ready for Student Training:** `False`
- **Total Queued Items:** `150` (`130` flagged first, `20` clean candidates after)
- **High-Risk Categories Highlighted First:** `IND-AUT:Auto part`, `IND-TIR:Tire`, `IND-WHL:Wheel`, `unknown:Camera`
- **Leakage / Isolation Check:** unverified in training manifest = `0`, held-out `test` in training manifest = `0`

### Per-Split Counts

| Split | Total | Accepted | Corrected | Rejected | Pending Review | Training Isolation |
|---|---:|---:|---:|---:|---:|---|
| `train` | 105 | 3 | 1 | 1 | 100 | Eligible once human-verified |
| `val` | 15 | 1 | 0 | 0 | 14 | Eligible once human-verified |
| `test` | 30 | 1 | 0 | 0 | 29 | ISOLATED (held-out eval only) |

### Grouped by Category (High-Risk Categories First)

| Category | Risk Tier | Total | Flagged | Clean | Accepted | Corrected | Rejected | Pending | Key Audit Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `IND-AUT:Auto part` | **HIGH-RISK** | 10 | 8 | 2 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=3, cross_class_containment_warning=4, duplicate_same_class_suppressed=2, false_unknown_on_known_source=2, subpart_contained_same_class_suppressed=2` |
| `IND-TIR:Tire` | **HIGH-RISK** | 10 | 10 | 0 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=9, cross_class_containment_warning=8, duplicate_same_class_suppressed=1, subpart_contained_same_class_suppressed=2` |
| `IND-WHL:Wheel` | **HIGH-RISK** | 10 | 10 | 0 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=1, cross_class_containment_warning=9, duplicate_same_class_suppressed=1, top1_differs_from_source_target=9` |
| `unknown:Camera` | **HIGH-RISK** | 10 | 9 | 1 | 5 | 1 | 1 | 3 | `cross_class_containment_warning=5, false_known_on_unknown_source=9, subpart_contained_same_class_suppressed=3` |
| `CONT-BOX:Box` | standard | 10 | 10 | 0 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=7, duplicate_same_class_suppressed=5, low_confidence=2` |
| `CONT-BTL:Bottle` | standard | 10 | 8 | 2 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=1, cross_class_containment_warning=4, duplicate_same_class_suppressed=4, subpart_contained_same_class_suppressed=1` |
| `ELEC-HDP:Headphones` | standard | 10 | 10 | 0 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=4, duplicate_same_class_suppressed=2, low_confidence=1, subpart_contained_same_class_suppressed=5, top1_differs_from_source_target=1` |
| `ELEC-KEY:Computer keyboard` | standard | 10 | 9 | 1 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=1, cross_class_containment_warning=4, duplicate_same_class_suppressed=5, subpart_contained_same_class_suppressed=1` |
| `ELEC-PHN:Mobile phone` | standard | 10 | 9 | 1 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=3, duplicate_same_class_suppressed=5, low_confidence=1, subpart_contained_same_class_suppressed=2` |
| `EQP-LMP:Lamp` | standard | 10 | 8 | 2 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=1, cross_class_containment_warning=3, duplicate_same_class_suppressed=1, subpart_contained_same_class_suppressed=4` |
| `PPE-BOT:Boot` | standard | 10 | 9 | 1 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=7, low_confidence=3, subpart_contained_same_class_suppressed=4` |
| `PPE-HLM:Helmet` | standard | 10 | 10 | 0 | 0 | 0 | 0 | 10 | `catalog_id_mismatch_vs_source=1, cross_class_containment_warning=5, duplicate_same_class_suppressed=3, subpart_contained_same_class_suppressed=2` |
| `STAT-PEN:Pen` | standard | 10 | 9 | 1 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=3, duplicate_same_class_suppressed=5, false_unknown_on_known_source=1, top1_differs_from_source_target=1` |
| `unknown:Clock` | standard | 10 | 5 | 5 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=1, duplicate_same_class_suppressed=2, false_known_on_unknown_source=3` |
| `unknown:Coffee cup` | standard | 10 | 6 | 4 | 0 | 0 | 0 | 10 | `cross_class_containment_warning=2, duplicate_same_class_suppressed=3, false_known_on_unknown_source=4` |

### Grouped by Audit Reason

| Audit Flag | Total Images | High-Risk Category Images |
|---|---:|---:|
| `false_known_on_unknown_source` | 16 | 9 |
| `false_unknown_on_known_source` | 3 | 2 |
| `catalog_id_mismatch_vs_source` | 17 | 13 |
| `top1_differs_from_source_target` | 11 | 9 |
| `low_confidence` | 7 | 0 |
| `duplicate_same_class_suppressed` | 39 | 4 |
| `subpart_contained_same_class_suppressed` | 26 | 7 |
| `cross_class_containment_warning` | 69 | 26 |

---

## 2. Prioritized Item-by-Item Queue (`130` Flagged First, Then `20` Clean)

### #1 [FLAGGED | HIGH-RISK] `63f17327065b052c` — `unknown:Camera` (`split=train`, `status=accepted`)
- **Original Image:** [63f17327065b052c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/63f17327065b052c.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[26.7, 16.1, 631.7, 320.1]]`, `best_ref_iou=0.9815`
- **Parent Predictions (kept):** `ELEC-PHN` (camera, conf=`0.98`, bbox_px=`[29.4, 16.7, 634.2, 322.6]`, ref_iou=`0.9815`); `unknown` (camera lens hood, conf=`0.97`, bbox_px=`[29.4, 50.1, 158.7, 322.6]`, ref_iou=`0.1895`)
- **Duplicate/Sub-part Suppressions:** `lens` (ELEC-PHN, reason=`subpart_contained_same_class`, parent=`camera`, IoU=`0.3129`, containment=`1.0`, bbox_px=`[137.0, 76.6, 391.0, 304.5]`)
- **Containment Warnings:** `camera lens hood` (unknown) overlaps `camera` (ELEC-PHN) containment=`1.0`

### #2 [FLAGGED | HIGH-RISK] `e094bd19a8cef8a8` — `unknown:Camera` (`split=test`, `status=accepted`)
- **Original Image:** [e094bd19a8cef8a8.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e094bd19a8cef8a8.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[286.8, 160.3, 576.0, 503.1]]`, `best_ref_iou=0.9102`
- **Parent Predictions (kept):** `ELEC-PHN` (camera, conf=`0.95`, bbox_px=`[288.6, 163.8, 585.0, 487.0]`, ref_iou=`0.9102`); `unknown` (strap, conf=`0.95`, bbox_px=`[138.9, 45.4, 320.0, 426.2]`, ref_iou=`0.0554`); `unknown` (wooden table, conf=`0.98`, bbox_px=`[0.0, 0.0, 640.0, 640.0]`, ref_iou=`0.242`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `camera` (ELEC-PHN) overlaps `wooden table` (unknown) containment=`1.0`

### #3 [FLAGGED | HIGH-RISK] `3323983aac1288dd` — `unknown:Camera` (`split=train`, `status=corrected`)
- **Original Image:** [3323983aac1288dd.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/3323983aac1288dd.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[85.9, 42.2, 614.7, 389.5]]`, `best_ref_iou=0.9798`
- **Parent Predictions (kept):** `EQP-LMP` (camera, conf=`0.98`, bbox_px=`[86.4, 43.7, 613.8, 394.2]`, ref_iou=`0.9798`); `unknown` (strap, conf=`0.97`, bbox_px=`[0.0, 104.9, 125.4, 426.7]`, ref_iou=`0.0528`)
- **Duplicate/Sub-part Suppressions:** `lens` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`camera`, IoU=`0.5032`, containment=`1.0`, bbox_px=`[265.0, 127.5, 613.8, 394.2]`)

### #4 [FLAGGED | HIGH-RISK] `35e49214017c6b2e` — `unknown:Camera` (`split=train`, `status=accepted`)
- **Original Image:** [35e49214017c6b2e.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/35e49214017c6b2e.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[56.9, 37.0, 485.7, 640.0]]`, `best_ref_iou=0.9121`
- **Parent Predictions (kept):** `PPE-BOT` (Polaroid Electric Eye camera, conf=`0.98`, bbox_px=`[60.5, 43.5, 489.1, 602.2]`, ref_iou=`0.9121`); `unknown` (camera lens, conf=`0.98`, bbox_px=`[288.9, 335.4, 382.9, 435.8]`, ref_iou=`0.0365`); `unknown` (camera handle, conf=`0.98`, bbox_px=`[143.9, 43.5, 397.2, 109.4]`, ref_iou=`0.0646`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `camera handle` (unknown) overlaps `Polaroid Electric Eye camera` (PPE-BOT) containment=`1.0`; `camera lens` (unknown) overlaps `Polaroid Electric Eye camera` (PPE-BOT) containment=`1.0`

### #5 [FLAGGED | HIGH-RISK] `576dd429db946393` — `unknown:Camera` (`split=train`, `status=rejected`)
- **Original Image:** [576dd429db946393.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/576dd429db946393.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[63.2, 54.1, 560.5, 434.1]]`, `best_ref_iou=0.9676`
- **Parent Predictions (kept):** `PPE-BOT` (Polaroid camera, conf=`0.98`, bbox_px=`[65.9, 51.3, 565.8, 437.8]`, ref_iou=`0.9676`); `unknown` (camera strap, conf=`0.97`, bbox_px=`[65.9, 229.4, 192.0, 319.0]`, ref_iou=`0.0598`); `unknown` (camera lens, conf=`0.96`, bbox_px=`[391.0, 277.3, 497.9, 345.4]`, ref_iou=`0.0385`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `camera strap` (unknown) overlaps `Polaroid camera` (PPE-BOT) containment=`1.0`; `camera lens` (unknown) overlaps `Polaroid camera` (PPE-BOT) containment=`1.0`

### #6 [FLAGGED | HIGH-RISK] `9151418a44240085` — `unknown:Camera` (`split=train`, `status=accepted`)
- **Original Image:** [9151418a44240085.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9151418a44240085.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[160.7, 39.2, 472.1, 387.1]]`, `best_ref_iou=0.5805`
- **Parent Predictions (kept):** `CONT-BOX` (GoPro action camera, conf=`0.98`, bbox_px=`[193.9, 45.7, 476.2, 273.7]`, ref_iou=`0.5805`); `unknown` (GoPro mounting arm, conf=`0.97`, bbox_px=`[163.8, 273.7, 412.2, 384.7]`, ref_iou=`0.2545`); `unknown` (GoPro camera lens, conf=`0.96`, bbox_px=`[316.2, 88.4, 476.2, 273.7]`, ref_iou=`0.2648`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `GoPro camera lens` (unknown) overlaps `GoPro action camera` (CONT-BOX) containment=`1.0`

### #7 [FLAGGED | HIGH-RISK] `fc446fa0a49e1ae1` — `unknown:Camera` (`split=val`, `status=accepted`)
- **Original Image:** [fc446fa0a49e1ae1.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fc446fa0a49e1ae1.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[19.4, 18.9, 621.1, 394.9]]`, `best_ref_iou=0.9807`
- **Parent Predictions (kept):** `ELEC-HDP` (camera, conf=`0.98`, bbox_px=`[27.5, 19.1, 623.4, 394.3]`, ref_iou=`0.9807`)
- **Duplicate/Sub-part Suppressions:** `camera body` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`camera`, IoU=`0.591`, containment=`1.0`, bbox_px=`[237.4, 19.1, 623.4, 361.4]`); `lens` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`camera`, IoU=`0.3581`, containment=`1.0`, bbox_px=`[73.0, 95.0, 391.0, 346.8]`)

### #8 [FLAGGED | HIGH-RISK] `a3f411c71003a34a` — `unknown:Camera` (`split=test`, `status=pending_review`)
- **Original Image:** [a3f411c71003a34a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a3f411c71003a34a.jpg)
- **Audit Flags:** `['false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[131.6, 222.6, 479.8, 568.5]]`, `best_ref_iou=0.9519`
- **Parent Predictions (kept):** `ELEC-PHN` (camera, conf=`0.95`, bbox_px=`[132.5, 235.5, 480.0, 565.8]`, ref_iou=`0.9519`); `unknown` (camera strap, conf=`0.95`, bbox_px=`[59.5, 0.0, 227.5, 245.8]`, ref_iou=`0.0139`); `unknown` (shirt, conf=`0.95`, bbox_px=`[0.0, 0.0, 293.3, 640.0]`, ref_iou=`0.2218`)
- **Duplicate/Sub-part Suppressions:** none

### #9 [FLAGGED | HIGH-RISK] `c96cd764e844b97a` — `unknown:Camera` (`split=train`, `status=pending_review`)
- **Original Image:** [c96cd764e844b97a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c96cd764e844b97a.jpg)
- **Audit Flags:** `['false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[152.4, 163.6, 529.1, 584.0]]`, `best_ref_iou=0.8651`
- **Parent Predictions (kept):** `ELEC-PHN` (camera, conf=`0.98`, bbox_px=`[151.8, 167.7, 577.7, 577.7]`, ref_iou=`0.8651`); `unknown` (blue origami crane, conf=`0.97`, bbox_px=`[59.4, 9.2, 357.4, 326.8]`, ref_iou=`0.1524`); `unknown` (wires, conf=`0.96`, bbox_px=`[0.0, 6.7, 388.0, 167.7]`, ref_iou=`0.0044`)
- **Duplicate/Sub-part Suppressions:** none

### #10 [FLAGGED | HIGH-RISK] `48b248b79058099b` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [48b248b79058099b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/48b248b79058099b.jpg)
- **Audit Flags:** `['false_unknown_on_known_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[147.8, 0.6, 459.6, 55.8]]`, `best_ref_iou=0.0751`
- **Parent Predictions (kept):** `unknown` (vinyl record, conf=`0.95`, bbox_px=`[0.0, 0.0, 612.0, 612.0]`, ref_iou=`0.046`); `unknown` (vinyl record label, conf=`0.95`, bbox_px=`[0.0, 211.1, 501.2, 612.0]`, ref_iou=`0.0`); `unknown` (vinyl record surface, conf=`0.95`, bbox_px=`[0.0, 0.0, 612.0, 374.5]`, ref_iou=`0.0751`)
- **Duplicate/Sub-part Suppressions:** none

### #11 [FLAGGED | HIGH-RISK] `968de9af03d2b759` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [968de9af03d2b759.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/968de9af03d2b759.jpg)
- **Audit Flags:** `['false_unknown_on_known_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[27.9, 389.2, 159.9, 461.4]]`, `best_ref_iou=0.3714`
- **Parent Predictions (kept):** `unknown` (sign, conf=`0.95`, bbox_px=`[116.9, 28.2, 239.3, 156.7]`, ref_iou=`0.0`); `unknown` (banner, conf=`0.95`, bbox_px=`[53.2, 187.3, 488.4, 388.0]`, ref_iou=`0.0`); `unknown` (car, conf=`0.95`, bbox_px=`[19.0, 296.2, 161.6, 455.3]`, ref_iou=`0.3714`)
- **Duplicate/Sub-part Suppressions:** none

### #12 [FLAGGED | HIGH-RISK] `483ac6e281e1ece5` — `IND-AUT:Auto part` (`split=test`, `status=pending_review`)
- **Original Image:** [483ac6e281e1ece5.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/483ac6e281e1ece5.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[274.7, 105.4, 437.8, 402.5]]`, `best_ref_iou=0.6791`
- **Parent Predictions (kept):** `EQP-LMP` (jet engine, conf=`0.95`, bbox_px=`[267.2, 77.8, 480.0, 413.1]`, ref_iou=`0.6791`); `unknown` (aircraft, conf=`0.95`, bbox_px=`[0.0, 0.0, 800.0, 533.0]`, ref_iou=`0.1136`)
- **Duplicate/Sub-part Suppressions:** `airplane` (unknown, reason=`duplicate_same_class`, parent=`aircraft`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 800.0, 533.0]`)
- **Containment Warnings:** `jet engine` (EQP-LMP) overlaps `aircraft` (unknown) containment=`1.0`

### #13 [FLAGGED | HIGH-RISK] `379af54f8557b9ae` — `IND-TIR:Tire` (`split=test`, `status=pending_review`)
- **Original Image:** [379af54f8557b9ae.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/379af54f8557b9ae.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[410.3, 322.6, 471.6, 444.1]]`, `best_ref_iou=0.0536`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[36.6, 130.4, 477.2, 445.6]`, ref_iou=`0.0536`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[36.6, 394.2, 105.7, 445.6]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `license plate` (IND-AUT, reason=`subpart_contained_same_class`, parent=`car`, IoU=`0.0359`, containment=`1.0`, bbox_px=`[193.2, 346.8, 298.4, 394.2]`)
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #14 [FLAGGED | HIGH-RISK] `3cfc5e66bcda493f` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [3cfc5e66bcda493f.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/3cfc5e66bcda493f.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[308.6, 285.0, 413.2, 379.5]]`, `best_ref_iou=0.7737`
- **Parent Predictions (kept):** `CONT-BOX` (stroller, conf=`0.95`, bbox_px=`[189.4, 174.7, 501.8, 374.9]`, ref_iou=`0.1492`); `IND-WHL` (tire, conf=`0.95`, bbox_px=`[303.4, 283.7, 431.4, 374.9]`, ref_iou=`0.7737`)
- **Duplicate/Sub-part Suppressions:** `wheel` (IND-WHL, reason=`duplicate_same_class`, parent=`tire`, IoU=`1.0`, containment=`1.0`, bbox_px=`[303.4, 283.7, 431.4, 374.9]`)
- **Containment Warnings:** `tire` (IND-WHL) overlaps `stroller` (CONT-BOX) containment=`1.0`; `wheel` (IND-WHL) overlaps `stroller` (CONT-BOX) containment=`1.0`

### #15 [FLAGGED | HIGH-RISK] `34361cfff1fe1bc1` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [34361cfff1fe1bc1.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/34361cfff1fe1bc1.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[368.3, 0.0, 763.0, 476.8]]`, `best_ref_iou=0.9813`
- **Parent Predictions (kept):** `CONT-BTL` (fire extinguisher, conf=`0.98`, bbox_px=`[26.7, 1.0, 348.7, 507.0]`, ref_iou=`0.0`); `IND-WHL` (pipe fitting, conf=`0.98`, bbox_px=`[364.7, 0.0, 763.0, 481.5]`, ref_iou=`0.9813`)
- **Duplicate/Sub-part Suppressions:** `fire extinguisher` (CONT-BTL, reason=`subpart_contained_same_class`, parent=`fire extinguisher`, IoU=`0.4622`, containment=`0.9628`, bbox_px=`[190.8, 1.0, 354.8, 486.6]`)

### #16 [FLAGGED | HIGH-RISK] `f12e65d5291fc8ab` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [f12e65d5291fc8ab.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f12e65d5291fc8ab.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[139.5, 24.2, 866.2, 735.0]]`, `best_ref_iou=0.8215`
- **Parent Predictions (kept):** `ELEC-HDP` (Kenwood car audio system, conf=`0.95`, bbox_px=`[193.0, 67.0, 807.4, 471.8]`, ref_iou=`0.4815`); `unknown` (Car interior dashboard, conf=`0.95`, bbox_px=`[0.0, 0.0, 960.0, 736.0]`, ref_iou=`0.7311`); `unknown` (Car airbag control panel, conf=`0.95`, bbox_px=`[193.0, 0.7, 807.4, 736.0]`, ref_iou=`0.8215`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Kenwood car audio system` (ELEC-HDP) overlaps `Car interior dashboard` (unknown) containment=`1.0`; `Kenwood car audio system` (ELEC-HDP) overlaps `Car airbag control panel` (unknown) containment=`1.0`

### #17 [FLAGGED | HIGH-RISK] `423cba4a904f4ccc` — `IND-TIR:Tire` (`split=test`, `status=pending_review`)
- **Original Image:** [423cba4a904f4ccc.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/423cba4a904f4ccc.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[207.8, 389.8, 400.9, 531.0]]`, `best_ref_iou=0.909`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[0.0, 37.8, 710.4, 533.0]`, ref_iou=`0.0775`); `IND-AUT` (motorcycle, conf=`0.97`, bbox_px=`[569.6, 24.5, 777.6, 195.6]`, ref_iou=`0.0`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[219.2, 389.6, 404.8, 533.0]`, ref_iou=`0.909`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #18 [FLAGGED | HIGH-RISK] `5581a1b7d2f0f2b4` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [5581a1b7d2f0f2b4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/5581a1b7d2f0f2b4.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[427.9, 363.8, 523.6, 473.7]]`, `best_ref_iou=0.8805`
- **Parent Predictions (kept):** `IND-AUT` (Audi car, conf=`0.98`, bbox_px=`[87.5, 213.0, 526.9, 476.1]`, ref_iou=`0.091`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[421.1, 359.9, 523.9, 476.1]`, ref_iou=`0.8805`); `unknown` (license plate, conf=`0.97`, bbox_px=`[253.4, 371.5, 343.3, 414.9]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `Audi car` (IND-AUT) containment=`1.0`; `license plate` (unknown) overlaps `Audi car` (IND-AUT) containment=`1.0`

### #19 [FLAGGED | HIGH-RISK] `c4b4aad15b0d20b6` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [c4b4aad15b0d20b6.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c4b4aad15b0d20b6.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[33.6, 414.0, 177.4, 608.7]]`, `best_ref_iou=0.066`
- **Parent Predictions (kept):** `IND-AUT` (Ford truck, conf=`0.98`, bbox_px=`[38.4, 55.1, 768.0, 615.5]`, ref_iou=`0.066`)
- **Duplicate/Sub-part Suppressions:** `bumper` (IND-AUT, reason=`subpart_contained_same_class`, parent=`Ford truck`, IoU=`0.2145`, containment=`1.0`, bbox_px=`[38.4, 403.0, 768.0, 523.2]`); `headlight` (IND-AUT, reason=`subpart_contained_same_class`, parent=`Ford truck`, IoU=`0.0317`, containment=`1.0`, bbox_px=`[61.6, 227.1, 195.2, 324.0]`)

### #20 [FLAGGED | HIGH-RISK] `cb7aec859a4c0c52` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [cb7aec859a4c0c52.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/cb7aec859a4c0c52.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[212.5, 345.5, 329.4, 504.1]]`, `best_ref_iou=0.6351`
- **Parent Predictions (kept):** `IND-AUT` (SUV, conf=`0.98`, bbox_px=`[86.4, 156.2, 609.3, 497.3]`, ref_iou=`0.0991`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[92.2, 312.3, 137.0, 393.0]`, ref_iou=`0.0`); `IND-WHL` (tire, conf=`0.96`, bbox_px=`[205.4, 361.0, 303.4, 497.3]`, ref_iou=`0.6351`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `tire` (IND-WHL) overlaps `SUV` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `SUV` (IND-AUT) containment=`1.0`

### #21 [FLAGGED | HIGH-RISK] `e145ce78ff504edb` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [e145ce78ff504edb.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e145ce78ff504edb.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[225.1, 378.3, 412.8, 569.6], [518.9, 280.5, 633.2, 417.5]]`, `best_ref_iou=0.9782`
- **Parent Predictions (kept):** `IND-AUT` (truck, conf=`0.98`, bbox_px=`[0.0, 71.0, 634.9, 574.7]`, ref_iou=`0.1123`); `IND-WHL` (tire, conf=`0.97`, bbox_px=`[222.7, 378.9, 413.4, 570.2]`, ref_iou=`0.9782`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[519.7, 280.3, 632.3, 413.4]`, ref_iou=`0.9543`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `tire` (IND-WHL) overlaps `truck` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `truck` (IND-AUT) containment=`1.0`

### #22 [FLAGGED | HIGH-RISK] `614b2fa406f95777` — `IND-TIR:Tire` (`split=val`, `status=pending_review`)
- **Original Image:** [614b2fa406f95777.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/614b2fa406f95777.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[20.9, 244.3, 95.0, 351.1], [238.6, 245.9, 325.8, 382.5]]`, `best_ref_iou=0.8636`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[0.0, 70.2, 436.0, 381.5]`, ref_iou=`0.0871`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[227.2, 237.2, 310.0, 381.5]`, ref_iou=`0.6829`); `IND-WHL` (wheel, conf=`0.96`, bbox_px=`[17.9, 249.0, 92.0, 353.6]`, ref_iou=`0.8636`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #23 [FLAGGED | HIGH-RISK] `0403980601a6ee5b` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [0403980601a6ee5b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/0403980601a6ee5b.jpg)
- **Audit Flags:** `['catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[177.5, 287.5, 302.5, 417.4]]`, `best_ref_iou=0.0879`
- **Parent Predictions (kept):** `IND-AUT` (Hummer SUV, conf=`0.98`, bbox_px=`[44.6, 111.8, 639.4, 414.2]`, ref_iou=`0.0879`); `IND-AUT` (sign, conf=`0.96`, bbox_px=`[286.6, 79.9, 416.2, 123.7]`, ref_iou=`0.0`); `unknown` (drain, conf=`0.97`, bbox_px=`[455.0, 456.8, 581.0, 486.5]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #24 [FLAGGED | HIGH-RISK] `77a054a7d143f763` — `IND-WHL:Wheel` (`split=test`, `status=pending_review`)
- **Original Image:** [77a054a7d143f763.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/77a054a7d143f763.jpg)
- **Audit Flags:** `['catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[513.8, 280.8, 599.9, 387.8]]`, `best_ref_iou=0.1195`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[279.7, 185.6, 640.0, 399.6]`, ref_iou=`0.1195`); `IND-AUT` (car, conf=`0.97`, bbox_px=`[0.0, 208.4, 279.7, 399.6]`, ref_iou=`0.0`); `unknown` (triangle, conf=`0.99`, bbox_px=`[131.8, 0.0, 437.1, 273.2]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #25 [FLAGGED | HIGH-RISK] `63ce521169bbfbff` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [63ce521169bbfbff.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/63ce521169bbfbff.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[88.3, 203.7, 151.9, 269.7]]`, `best_ref_iou=0.0867`
- **Parent Predictions (kept):** `IND-AUT` (Audi concept car, conf=`0.98`, bbox_px=`[88.8, 108.2, 376.8, 274.9]`, ref_iou=`0.0867`); `IND-WHL` (Wheel, conf=`0.97`, bbox_px=`[291.5, 185.7, 376.8, 274.9]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `Front wheel` (IND-WHL, reason=`duplicate_same_class`, parent=`Wheel`, IoU=`1.0`, containment=`1.0`, bbox_px=`[291.5, 185.7, 376.8, 274.9]`)
- **Containment Warnings:** `Wheel` (IND-WHL) overlaps `Audi concept car` (IND-AUT) containment=`1.0`; `Front wheel` (IND-WHL) overlaps `Audi concept car` (IND-AUT) containment=`1.0`

### #26 [FLAGGED | HIGH-RISK] `674e9f7974913cdd` — `IND-WHL:Wheel` (`split=test`, `status=pending_review`)
- **Original Image:** [674e9f7974913cdd.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/674e9f7974913cdd.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[110.0, 215.0, 176.9, 375.9]]`, `best_ref_iou=0.9128`
- **Parent Predictions (kept):** `IND-AUT` (Toyota Corolla, conf=`0.98`, bbox_px=`[55.7, 26.8, 577.3, 376.4]`, ref_iou=`0.059`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[109.4, 217.6, 172.8, 376.4]`, ref_iou=`0.9128`); `IND-TIR` (tire, conf=`0.96`, bbox_px=`[109.4, 217.6, 172.8, 376.4]`, ref_iou=`0.9128`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `Toyota Corolla` (IND-AUT) containment=`1.0`; `tire` (IND-TIR) overlaps `Toyota Corolla` (IND-AUT) containment=`1.0`; `tire` (IND-TIR) overlaps `wheel` (IND-WHL) containment=`1.0`

### #27 [FLAGGED | HIGH-RISK] `1b5e5603ab49b166` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [1b5e5603ab49b166.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/1b5e5603ab49b166.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[193.9, 150.2, 248.5, 224.4]]`, `best_ref_iou=0.7207`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[50.8, 83.1, 364.4, 215.7]`, ref_iou=`0.085`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[190.8, 147.3, 256.4, 215.7]`, ref_iou=`0.7207`); `unknown` (platform, conf=`0.96`, bbox_px=`[0.0, 171.3, 400.0, 299.7]`, ref_iou=`0.0552`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #28 [FLAGGED | HIGH-RISK] `4e7f4119d1e0c7ca` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [4e7f4119d1e0c7ca.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/4e7f4119d1e0c7ca.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[252.4, 245.1, 336.0, 357.3]]`, `best_ref_iou=0.7316`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[112.6, 137.2, 533.8, 376.0]`, ref_iou=`0.0933`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[242.6, 225.6, 333.4, 359.2]`, ref_iou=`0.7316`); `IND-WHL` (tire, conf=`0.96`, bbox_px=`[112.6, 225.6, 192.0, 312.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`; `tire` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #29 [FLAGGED | HIGH-RISK] `72b7a8f287f4616c` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [72b7a8f287f4616c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/72b7a8f287f4616c.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[551.4, 311.3, 667.9, 423.6]]`, `best_ref_iou=0.8439`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[51.2, 178.8, 745.6, 414.6]`, ref_iou=`0.073`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[115.2, 315.0, 240.0, 414.6]`, ref_iou=`0.0`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[550.4, 315.0, 673.6, 414.6]`, ref_iou=`0.8439`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #30 [FLAGGED | HIGH-RISK] `c650ff8d3e8e75b3` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [c650ff8d3e8e75b3.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c650ff8d3e8e75b3.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[232.4, 169.9, 295.6, 266.8]]`, `best_ref_iou=0.7423`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[0.0, 50.9, 452.5, 271.4]`, ref_iou=`0.0614`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[235.6, 157.6, 301.7, 271.4]`, ref_iou=`0.7423`); `IND-TIR` (tire, conf=`0.96`, bbox_px=`[301.7, 157.6, 396.4, 271.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `tire` (IND-TIR) overlaps `car` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #31 [FLAGGED | HIGH-RISK] `c773ec0bbbcf23e4` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [c773ec0bbbcf23e4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c773ec0bbbcf23e4.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[219.0, 212.0, 282.7, 289.2]]`, `best_ref_iou=0.9168`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[37.0, 62.2, 472.0, 287.6]`, ref_iou=`0.0491`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[222.0, 211.5, 282.0, 287.6]`, ref_iou=`0.9168`); `IND-TIR` (tire, conf=`0.96`, bbox_px=`[410.5, 137.6, 455.5, 195.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`; `tire` (IND-TIR) overlaps `car` (IND-AUT) containment=`1.0`

### #32 [FLAGGED | HIGH-RISK] `fc763fea6826d8d0` — `IND-WHL:Wheel` (`split=train`, `status=pending_review`)
- **Original Image:** [fc763fea6826d8d0.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fc763fea6826d8d0.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[187.8, 204.6, 281.3, 323.7]]`, `best_ref_iou=0.7146`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[89.4, 60.4, 546.2, 327.8]`, ref_iou=`0.0912`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[173.1, 195.4, 273.1, 327.8]`, ref_iou=`0.7146`); `IND-TIR` (tire, conf=`0.96`, bbox_px=`[173.1, 195.4, 273.1, 327.8]`, ref_iou=`0.7146`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`; `tire` (IND-TIR) overlaps `car` (IND-AUT) containment=`1.0`; `tire` (IND-TIR) overlaps `wheel` (IND-WHL) containment=`1.0`

### #33 [FLAGGED | HIGH-RISK] `b7653358d9112031` — `IND-WHL:Wheel` (`split=val`, `status=pending_review`)
- **Original Image:** [b7653358d9112031.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b7653358d9112031.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=IND-WHL`, `class_name=Wheel`, `is_unknown=False`, `reference_boxes_px=[[22.1, 103.3, 68.9, 182.8], [195.8, 118.4, 256.4, 212.5]]`, `best_ref_iou=0.6238`
- **Parent Predictions (kept):** `IND-AUT` (Ferrari 458 Speciale, conf=`0.98`, bbox_px=`[15.5, 32.5, 483.0, 217.1]`, ref_iou=`0.0661`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[14.5, 105.8, 85.5, 179.0]`, ref_iou=`0.6238`); `IND-TIR` (tire, conf=`0.96`, bbox_px=`[85.5, 120.4, 155.5, 179.0]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `Ferrari 458 Speciale` (IND-AUT) containment=`0.9859`; `tire` (IND-TIR) overlaps `Ferrari 458 Speciale` (IND-AUT) containment=`1.0`

### #34 [FLAGGED | HIGH-RISK] `85f7b5e14866c5e0` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [85f7b5e14866c5e0.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/85f7b5e14866c5e0.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[170.7, 64.3, 455.9, 155.5], [198.2, 182.7, 433.2, 268.4], [201.7, 305.2, 433.7, 343.3]]`, `best_ref_iou=0.2055`
- **Parent Predictions (kept):** `IND-AUT` (GMC truck, conf=`0.98`, bbox_px=`[119.7, 64.7, 509.0, 388.1]`, ref_iou=`0.2055`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[119.7, 334.3, 509.0, 388.1]`, ref_iou=`0.0754`)
- **Duplicate/Sub-part Suppressions:** `tire` (IND-WHL, reason=`duplicate_same_class`, parent=`wheel`, IoU=`1.0`, containment=`1.0`, bbox_px=`[119.7, 334.3, 509.0, 388.1]`)
- **Containment Warnings:** `wheel` (IND-WHL) overlaps `GMC truck` (IND-AUT) containment=`1.0`; `tire` (IND-WHL) overlaps `GMC truck` (IND-AUT) containment=`1.0`

### #35 [FLAGGED | HIGH-RISK] `c75dc9a0a71f5bf5` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [c75dc9a0a71f5bf5.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c75dc9a0a71f5bf5.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[93.0, 137.4, 194.3, 211.0], [235.0, 142.1, 270.0, 222.5], [263.2, 141.1, 296.6, 213.6]]`, `best_ref_iou=0.2449`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.95`, bbox_px=`[78.1, 113.8, 319.7, 239.8]`, ref_iou=`0.2449`); `IND-AUT` (car, conf=`0.95`, bbox_px=`[0.0, 136.1, 54.7, 170.6]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `car` (IND-AUT, reason=`subpart_contained_same_class`, parent=`car`, IoU=`0.1845`, containment=`1.0`, bbox_px=`[116.5, 120.0, 227.5, 170.6]`)

### #36 [FLAGGED | HIGH-RISK] `d657b9e208b3cfe9` — `IND-AUT:Auto part` (`split=val`, `status=pending_review`)
- **Original Image:** [d657b9e208b3cfe9.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/d657b9e208b3cfe9.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[92.5, 433.1, 439.8, 501.4], [511.0, 85.8, 585.2, 362.6]]`, `best_ref_iou=0.0883`
- **Parent Predictions (kept):** `IND-AUT` (car, conf=`0.98`, bbox_px=`[91.2, 68.4, 630.4, 566.4]`, ref_iou=`0.0883`); `IND-WHL` (wheel, conf=`0.97`, bbox_px=`[579.2, 308.4, 622.4, 407.4]`, ref_iou=`0.0133`); `unknown` (license plate, conf=`0.96`, bbox_px=`[156.8, 374.4, 273.6, 437.4]`, ref_iou=`0.0164`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `license plate` (unknown) overlaps `car` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `car` (IND-AUT) containment=`1.0`

### #37 [FLAGGED | HIGH-RISK] `2dc9ad95b73a80eb` — `IND-TIR:Tire` (`split=train`, `status=pending_review`)
- **Original Image:** [2dc9ad95b73a80eb.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/2dc9ad95b73a80eb.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=IND-TIR`, `class_name=Tire`, `is_unknown=False`, `reference_boxes_px=[[112.1, 385.2, 364.6, 580.7], [130.8, 258.7, 368.7, 453.4]]`, `best_ref_iou=0.9702`
- **Parent Predictions (kept):** `IND-TIR` (Tire, conf=`0.95`, bbox_px=`[128.8, 260.5, 369.8, 455.0]`, ref_iou=`0.9702`); `IND-TIR` (Tire, conf=`0.95`, bbox_px=`[117.3, 388.5, 365.5, 580.5]`, ref_iou=`0.9585`); `unknown` (Wooden structure, conf=`0.95`, bbox_px=`[0.0, 0.0, 428.0, 499.8]`, ref_iou=`0.2165`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Tire` (IND-TIR) overlaps `Wooden structure` (unknown) containment=`1.0`

### #38 [FLAGGED | standard] `c49f4937d73bee74` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [c49f4937d73bee74.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c49f4937d73bee74.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[104.0, 366.3, 349.6, 611.5]]`, `best_ref_iou=0.9358`
- **Parent Predictions (kept):** `ELEC-HDP` (digital timer, conf=`0.95`, bbox_px=`[104.2, 370.6, 351.8, 602.2]`, ref_iou=`0.9358`); `unknown` (teapot, conf=`0.95`, bbox_px=`[0.0, 0.0, 360.4, 435.8]`, ref_iou=`0.0853`); `unknown` (white table, conf=`0.95`, bbox_px=`[0.0, 346.2, 427.0, 640.0]`, ref_iou=`0.48`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `digital timer` (ELEC-HDP) overlaps `white table` (unknown) containment=`1.0`

### #39 [FLAGGED | standard] `dcdbabe52cb921f4` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [dcdbabe52cb921f4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/dcdbabe52cb921f4.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[28.8, 182.2, 441.1, 555.1]]`, `best_ref_iou=0.8271`
- **Parent Predictions (kept):** `CONT-BTL` (mug, conf=`0.98`, bbox_px=`[29.4, 181.8, 443.2, 629.8]`, ref_iou=`0.8271`); `unknown` (steam, conf=`0.98`, bbox_px=`[210.9, 93.4, 255.4, 169.0]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `cup` (CONT-BTL, reason=`duplicate_same_class`, parent=`mug`, IoU=`1.0`, containment=`1.0`, bbox_px=`[29.4, 181.8, 443.2, 629.8]`)

### #40 [FLAGGED | standard] `f9cdfed65387417e` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [f9cdfed65387417e.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f9cdfed65387417e.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[70.5, 59.5, 611.2, 568.3]]`, `best_ref_iou=0.9867`
- **Parent Predictions (kept):** `CONT-BTL` (coffee mug, conf=`0.98`, bbox_px=`[71.6, 63.0, 612.0, 569.8]`, ref_iou=`0.9867`); `unknown` (coffee beans, conf=`0.97`, bbox_px=`[139.5, 284.0, 366.6, 415.5]`, ref_iou=`0.1086`); `unknown` (dark container, conf=`0.96`, bbox_px=`[0.0, 0.0, 222.8, 228.9]`, ref_iou=`0.0859`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `coffee beans` (unknown) overlaps `coffee mug` (CONT-BTL) containment=`1.0`

### #41 [FLAGGED | standard] `eaf012d10410e430` — `unknown:Coffee cup` (`split=val`, `status=pending_review`)
- **Original Image:** [eaf012d10410e430.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/eaf012d10410e430.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[0.6, 38.5, 590.9, 624.2]]`, `best_ref_iou=0.9711`
- **Parent Predictions (kept):** `CONT-BTL` (coffee cup, conf=`0.98`, bbox_px=`[0.0, 39.0, 592.0, 639.4]`, ref_iou=`0.9711`); `unknown` (saucer, conf=`0.96`, bbox_px=`[0.0, 314.2, 613.8, 640.0]`, ref_iou=`0.5045`); `unknown` (spoon, conf=`0.95`, bbox_px=`[169.0, 378.2, 576.6, 640.0]`, ref_iou=`0.2847`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `saucer` (unknown) overlaps `coffee cup` (CONT-BTL) containment=`0.9627`; `spoon` (unknown) overlaps `coffee cup` (CONT-BTL) containment=`0.9977`

### #42 [FLAGGED | standard] `fef54ede1354f96b` — `unknown:Clock` (`split=test`, `status=pending_review`)
- **Original Image:** [fef54ede1354f96b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fef54ede1354f96b.jpg)
- **Audit Flags:** `['false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[313.8, 110.8, 410.8, 220.0]]`, `best_ref_iou=0.7536`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.95`, bbox_px=`[98.2, 124.2, 231.8, 391.0]`, ref_iou=`0.0`); `EQP-LMP` (Clock, conf=`0.95`, bbox_px=`[302.6, 124.2, 407.8, 222.7]`, ref_iou=`0.7536`); `unknown` (Cabinet, conf=`0.95`, bbox_px=`[0.0, 384.6, 292.2, 640.0]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #43 [FLAGGED | standard] `e181b78f7deee9e6` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [e181b78f7deee9e6.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e181b78f7deee9e6.jpg)
- **Audit Flags:** `['false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[187.3, 0.0, 329.5, 132.6]]`, `best_ref_iou=0.9013`
- **Parent Predictions (kept):** `ELEC-PHN` (audio terminal unit, conf=`0.95`, bbox_px=`[112.3, 309.8, 307.7, 615.0]`, ref_iou=`0.0`); `ELEC-PHN` (blue box, conf=`0.95`, bbox_px=`[319.7, 111.4, 374.9, 233.0]`, ref_iou=`0.0082`); `EQP-LMP` (circular gauge, conf=`0.95`, bbox_px=`[179.5, 0.0, 326.9, 137.0]`, ref_iou=`0.9013`)
- **Duplicate/Sub-part Suppressions:** none

### #44 [FLAGGED | standard] `a358a9eb26b043d3` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [a358a9eb26b043d3.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a358a9eb26b043d3.jpg)
- **Audit Flags:** `['false_known_on_unknown_source']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[22.6, 35.7, 466.3, 439.9]]`, `best_ref_iou=0.9783`
- **Parent Predictions (kept):** `CONT-BOX` (cup, conf=`0.95`, bbox_px=`[25.1, 33.0, 469.4, 438.8]`, ref_iou=`0.9783`); `CONT-BOX` (saucer, conf=`0.92`, bbox_px=`[306.0, 151.8, 592.4, 519.0]`, ref_iou=`0.1938`); `unknown` (sugar packet, conf=`0.98`, bbox_px=`[23.3, 325.6, 151.8, 482.3]`, ref_iou=`0.0795`)
- **Duplicate/Sub-part Suppressions:** none

### #45 [FLAGGED | standard] `2791837e97168d29` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [2791837e97168d29.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/2791837e97168d29.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'false_unknown_on_known_source']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[593.1, 345.3, 700.0, 465.0]]`, `best_ref_iou=0.9353`
- **Parent Predictions (kept):** `unknown` (black container, conf=`0.95`, bbox_px=`[0.0, 5.1, 700.0, 464.5]`, ref_iou=`0.0396`); `unknown` (pen, conf=`0.95`, bbox_px=`[589.4, 348.8, 700.0, 464.5]`, ref_iou=`0.9353`)
- **Duplicate/Sub-part Suppressions:** `meat` (unknown, reason=`duplicate_same_class`, parent=`black container`, IoU=`0.6947`, containment=`1.0`, bbox_px=`[7.7, 77.2, 590.1, 460.8]`)

### #46 [FLAGGED | standard] `ba246c102bf13a92` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [ba246c102bf13a92.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/ba246c102bf13a92.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.1, 14.8, 482.0, 261.8]]`, `best_ref_iou=0.9319`
- **Parent Predictions (kept):** `PPE-HLM` (knitted beanie, conf=`0.98`, bbox_px=`[10.1, 62.1, 470.9, 521.0]`, ref_iou=`0.3859`); `ELEC-HDP` (laptop keyboard, conf=`0.97`, bbox_px=`[0.0, 45.4, 482.0, 265.0]`, ref_iou=`0.8648`); `unknown` (laptop, conf=`0.96`, bbox_px=`[0.0, 0.0, 482.0, 265.0]`, ref_iou=`0.9319`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `laptop keyboard` (ELEC-HDP) overlaps `knitted beanie` (PPE-HLM) containment=`0.8833`; `laptop keyboard` (ELEC-HDP) overlaps `laptop` (unknown) containment=`1.0`

### #47 [FLAGGED | standard] `19c9b309c8709868` — `EQP-LMP:Lamp` (`split=test`, `status=pending_review`)
- **Original Image:** [19c9b309c8709868.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/19c9b309c8709868.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[37.3, 88.8, 616.8, 554.5]]`, `best_ref_iou=0.6445`
- **Parent Predictions (kept):** `IND-AUT` (fire pit, conf=`0.95`, bbox_px=`[39.0, 88.3, 605.4, 396.2]`, ref_iou=`0.6445`); `unknown` (fire, conf=`0.95`, bbox_px=`[172.8, 142.1, 391.0, 316.2]`, ref_iou=`0.1408`); `unknown` (fire pit base, conf=`0.95`, bbox_px=`[137.0, 365.4, 521.0, 557.4]`, ref_iou=`0.268`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `fire` (unknown) overlaps `fire pit` (IND-AUT) containment=`1.0`

### #48 [FLAGGED | standard] `00a36f96e31731c4` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [00a36f96e31731c4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/00a36f96e31731c4.jpg)
- **Audit Flags:** `['catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[827.6, 306.1, 904.0, 592.3]]`, `best_ref_iou=0.0`
- **Parent Predictions (kept):** `ELEC-PHN` (laptop, conf=`0.95`, bbox_px=`[140.2, 382.3, 359.0, 567.4]`, ref_iou=`0.0`); `ELEC-PHN` (tablet, conf=`0.95`, bbox_px=`[349.4, 418.3, 534.7, 574.6]`, ref_iou=`0.0`); `ELEC-HDP` (computer monitor, conf=`0.95`, bbox_px=`[317.8, 158.4, 682.6, 502.6]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #49 [FLAGGED | standard] `9f4c0e5471672b86` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [9f4c0e5471672b86.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9f4c0e5471672b86.jpg)
- **Audit Flags:** `['catalog_id_mismatch_vs_source']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[192.7, 170.3, 691.3, 527.3]]`, `best_ref_iou=0.9816`
- **Parent Predictions (kept):** `ELEC-HDP` (red mouse, conf=`0.95`, bbox_px=`[191.0, 168.5, 695.0, 526.3]`, ref_iou=`0.9816`); `ELEC-KEY` (white keyboard, conf=`0.92`, bbox_px=`[499.2, 29.5, 960.0, 223.9]`, ref_iou=`0.04`); `unknown` (white cable, conf=`0.98`, bbox_px=`[448.3, 10.1, 733.4, 411.1]`, ref_iou=`0.2503`)
- **Duplicate/Sub-part Suppressions:** none

### #50 [FLAGGED | standard] `ea1f6d8b3ad4a5dd` — `ELEC-HDP:Headphones` (`split=test`, `status=pending_review`)
- **Original Image:** [ea1f6d8b3ad4a5dd.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/ea1f6d8b3ad4a5dd.jpg)
- **Audit Flags:** `['top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[36.6, 29.5, 299.3, 203.7]]`, `best_ref_iou=0.8472`
- **Parent Predictions (kept):** `CONT-BTL` (Hennessy bottle cake, conf=`0.98`, bbox_px=`[7.0, 91.7, 365.4, 479.5]`, ref_iou=`0.1894`); `ELEC-HDP` (headphones, conf=`0.97`, bbox_px=`[38.4, 26.9, 327.0, 211.7]`, ref_iou=`0.8472`); `ELEC-HDP` (glasses, conf=`0.96`, bbox_px=`[391.0, 170.9, 597.8, 307.7]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #51 [FLAGGED | standard] `e7bf630c163e9cbe` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [e7bf630c163e9cbe.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e7bf630c163e9cbe.jpg)
- **Audit Flags:** `['top1_differs_from_source_target']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[378.3, 148.8, 640.0, 241.7]]`, `best_ref_iou=0.9328`
- **Parent Predictions (kept):** `ELEC-PHN` (wooden mouse, conf=`0.98`, bbox_px=`[50.6, 254.7, 568.3, 570.2]`, ref_iou=`0.0`); `STAT-PEN` (pen, conf=`0.97`, bbox_px=`[381.4, 152.3, 640.0, 240.0]`, ref_iou=`0.9328`); `unknown` (paper house, conf=`0.96`, bbox_px=`[106.2, 0.0, 309.8, 213.8]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #52 [FLAGGED | standard] `7d19c6655ae82c10` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [7d19c6655ae82c10.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/7d19c6655ae82c10.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[20.8, 42.6, 542.3, 568.2]]`, `best_ref_iou=0.9768`
- **Parent Predictions (kept):** `CONT-BOX` (CONT-BOX, conf=`0.95`, bbox_px=`[23.7, 43.5, 542.7, 559.4]`, ref_iou=`0.9754`); `unknown` (unknown, conf=`0.0`, bbox_px=`[18.6, 43.5, 542.7, 559.4]`, ref_iou=`0.9768`)
- **Duplicate/Sub-part Suppressions:** `unknown` (unknown, reason=`duplicate_same_class`, parent=`unknown`, IoU=`1.0`, containment=`1.0`, bbox_px=`[18.6, 43.5, 542.7, 559.4]`)
- **Containment Warnings:** `CONT-BOX` (CONT-BOX) overlaps `unknown` (unknown) containment=`1.0`

### #53 [FLAGGED | standard] `7a18cc3a0bb314fe` — `CONT-BOX:Box` (`split=val`, `status=pending_review`)
- **Original Image:** [7a18cc3a0bb314fe.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/7a18cc3a0bb314fe.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[3.9, 0.0, 150.5, 448.6], [151.1, 0.0, 413.5, 449.8]]`, `best_ref_iou=0.9572`
- **Parent Predictions (kept):** `CONT-BOX` (container, conf=`0.98`, bbox_px=`[141.2, 0.0, 414.0, 452.0]`, ref_iou=`0.9572`); `CONT-BOX` (container, conf=`0.98`, bbox_px=`[0.0, 118.0, 145.3, 452.0]`, ref_iou=`0.6921`); `unknown` (unknown, conf=`0.02`, bbox_px=`[141.2, 0.0, 414.0, 452.0]`, ref_iou=`0.9572`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `container` (CONT-BOX) containment=`1.0`

### #54 [FLAGGED | standard] `25d9787f2ccde077` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [25d9787f2ccde077.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/25d9787f2ccde077.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[52.8, 21.8, 585.1, 466.5]]`, `best_ref_iou=0.9237`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[70.4, 30.7, 589.4, 474.7]`, ref_iou=`0.9237`); `unknown` (laptop, conf=`0.0`, bbox_px=`[0.0, 0.0, 195.8, 480.0]`, ref_iou=`0.2381`)
- **Duplicate/Sub-part Suppressions:** `laptop` (unknown, reason=`duplicate_same_class`, parent=`laptop`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 195.8, 480.0]`)

### #55 [FLAGGED | standard] `c55c4cc3caf27f42` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [c55c4cc3caf27f42.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/c55c4cc3caf27f42.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[69.7, 72.8, 293.5, 547.6], [305.9, 69.7, 530.4, 544.6]]`, `best_ref_iou=0.9654`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[307.1, 72.7, 533.7, 548.9]`, ref_iou=`0.9654`); `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[74.5, 72.7, 299.3, 548.9]`, ref_iou=`0.9511`); `unknown` (unknown, conf=`0.0`, bbox_px=`[74.5, 72.7, 299.3, 548.9]`, ref_iou=`0.9511`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `Mobile phone (handheld_device)` (ELEC-PHN) containment=`1.0`

### #56 [FLAGGED | standard] `507352fd8f8977ed` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [507352fd8f8977ed.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/507352fd8f8977ed.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[68.9, 39.5, 257.4, 329.5]]`, `best_ref_iou=0.8434`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[66.8, 38.5, 230.7, 330.7]`, ref_iou=`0.8434`); `unknown` (laptop, conf=`0.0`, bbox_px=`[123.4, 40.7, 153.2, 77.4]`, ref_iou=`0.02`); `unknown` (camera, conf=`0.0`, bbox_px=`[198.5, 40.7, 221.7, 77.4]`, ref_iou=`0.0156`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `laptop` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`; `camera` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`

### #57 [FLAGGED | standard] `8160e2de243b12ba` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [8160e2de243b12ba.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/8160e2de243b12ba.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[50.1, 42.9, 234.4, 466.3], [237.2, 55.9, 426.8, 463.4]]`, `best_ref_iou=0.9719`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[59.5, 44.0, 233.0, 466.0]`, ref_iou=`0.9383`); `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[237.0, 55.5, 423.0, 466.0]`, ref_iou=`0.9719`); `unknown` (unknown, conf=`0.02`, bbox_px=`[59.5, 44.0, 233.0, 466.0]`, ref_iou=`0.9383`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`

### #58 [FLAGGED | standard] `fba69ae4a9e30375` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [fba69ae4a9e30375.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fba69ae4a9e30375.jpg)
- **Audit Flags:** `['cross_class_containment_warning', 'low_confidence']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[10.2, 87.1, 381.4, 392.9], [273.2, 42.6, 582.6, 278.0]]`, `best_ref_iou=0.9761`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.95`, bbox_px=`[268.3, 43.4, 583.7, 277.6]`, ref_iou=`0.9761`); `PPE-BOT` (boot, conf=`0.95`, bbox_px=`[14.3, 84.0, 381.4, 391.1]`, ref_iou=`0.9734`); `unknown` (unknown, conf=`0.0`, bbox_px=`[268.3, 43.4, 583.7, 277.6]`, ref_iou=`0.9761`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`

### #59 [FLAGGED | standard] `9a52929f906f2729` — `CONT-BOX:Box` (`split=test`, `status=pending_review`)
- **Original Image:** [9a52929f906f2729.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9a52929f906f2729.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[31.0, 26.0, 561.8, 509.3]]`, `best_ref_iou=0.9928`
- **Parent Predictions (kept):** `CONT-BOX` (CONT-BOX, conf=`0.98`, bbox_px=`[31.2, 26.9, 563.7, 508.6]`, ref_iou=`0.9928`); `unknown` (unknown, conf=`0.97`, bbox_px=`[37.3, 6.7, 612.0, 596.7]`, ref_iou=`0.7409`)
- **Duplicate/Sub-part Suppressions:** `unknown` (unknown, reason=`duplicate_same_class`, parent=`unknown`, IoU=`1.0`, containment=`1.0`, bbox_px=`[37.3, 6.7, 612.0, 596.7]`)
- **Containment Warnings:** `CONT-BOX` (CONT-BOX) overlaps `unknown` (unknown) containment=`0.9885`

### #60 [FLAGGED | standard] `53fb8eeae13923c0` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [53fb8eeae13923c0.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/53fb8eeae13923c0.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[0.0, 193.6, 507.7, 746.1]]`, `best_ref_iou=0.5745`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.98`, bbox_px=`[36.8, 0.0, 413.1, 768.8]`, ref_iou=`0.5745`)
- **Duplicate/Sub-part Suppressions:** `Bottle (container)` (CONT-BTL, reason=`duplicate_same_class`, parent=`Bottle (container)`, IoU=`1.0`, containment=`1.0`, bbox_px=`[36.8, 0.0, 413.1, 768.8]`); `Label` (CONT-BTL, reason=`subpart_contained_same_class`, parent=`Bottle (container)`, IoU=`0.5889`, containment=`1.0`, bbox_px=`[53.3, 149.6, 402.4, 637.6]`)

### #61 [FLAGGED | standard] `9bd3e32a2337f9bc` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [9bd3e32a2337f9bc.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9bd3e32a2337f9bc.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[157.3, 20.2, 453.7, 588.7]]`, `best_ref_iou=0.9505`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.98`, bbox_px=`[159.7, 25.1, 462.7, 591.2]`, ref_iou=`0.9505`); `unknown` (unknown, conf=`0.98`, bbox_px=`[159.7, 25.1, 462.7, 591.2]`, ref_iou=`0.9505`)
- **Duplicate/Sub-part Suppressions:** `unknown` (unknown, reason=`duplicate_same_class`, parent=`unknown`, IoU=`1.0`, containment=`1.0`, bbox_px=`[159.7, 25.1, 462.7, 591.2]`)
- **Containment Warnings:** `unknown` (unknown) overlaps `Bottle (container)` (CONT-BTL) containment=`1.0`; `unknown` (unknown) overlaps `Bottle (container)` (CONT-BTL) containment=`1.0`

### #62 [FLAGGED | standard] `0908dd33cf950266` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [0908dd33cf950266.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/0908dd33cf950266.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[191.4, 38.3, 581.6, 320.5]]`, `best_ref_iou=0.9829`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[189.4, 37.6, 585.0, 320.2]`, ref_iou=`0.9829`); `unknown` (glass, conf=`0.97`, bbox_px=`[0.0, 0.0, 640.0, 427.0]`, ref_iou=`0.4029`)
- **Duplicate/Sub-part Suppressions:** `laptop` (unknown, reason=`duplicate_same_class`, parent=`glass`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 640.0, 427.0]`)
- **Containment Warnings:** `headphones` (ELEC-HDP) overlaps `glass` (unknown) containment=`1.0`

### #63 [FLAGGED | standard] `6c3cd6ad51dd1715` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [6c3cd6ad51dd1715.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/6c3cd6ad51dd1715.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[208.8, 51.8, 467.8, 292.1]]`, `best_ref_iou=0.9439`
- **Parent Predictions (kept):** `PPE-HLM` (Helmet, conf=`0.95`, bbox_px=`[206.6, 53.4, 473.8, 287.2]`, ref_iou=`0.9439`); `IND-AUT` (Racing car, conf=`0.95`, bbox_px=`[0.0, 0.0, 560.0, 371.0]`, ref_iou=`0.2996`)
- **Duplicate/Sub-part Suppressions:** `F1 helmet` (PPE-HLM, reason=`duplicate_same_class`, parent=`Helmet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[206.6, 53.4, 473.8, 287.2]`)
- **Containment Warnings:** `Helmet` (PPE-HLM) overlaps `Racing car` (IND-AUT) containment=`1.0`; `F1 helmet` (PPE-HLM) overlaps `Racing car` (IND-AUT) containment=`1.0`

### #64 [FLAGGED | standard] `2a3ab4239291c1f8` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [2a3ab4239291c1f8.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/2a3ab4239291c1f8.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[419.6, 303.6, 625.2, 628.9]]`, `best_ref_iou=0.9672`
- **Parent Predictions (kept):** `CONT-BOX` (PANDORA gift bag, conf=`0.98`, bbox_px=`[7.0, 0.0, 524.2, 568.3]`, ref_iou=`0.0831`); `CONT-BOX` (PANDORA jewelry box, conf=`0.97`, bbox_px=`[419.8, 305.9, 629.8, 627.8]`, ref_iou=`0.9672`)
- **Duplicate/Sub-part Suppressions:** `PANDORA gift bag` (CONT-BOX, reason=`duplicate_same_class`, parent=`PANDORA gift bag`, IoU=`1.0`, containment=`1.0`, bbox_px=`[7.0, 0.0, 524.2, 568.3]`)

### #65 [FLAGGED | standard] `eb816b440550f451` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [eb816b440550f451.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/eb816b440550f451.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[125.3, 12.6, 627.8, 446.3]]`, `best_ref_iou=0.9874`
- **Parent Predictions (kept):** `CONT-BOX` (wooden box, conf=`0.98`, bbox_px=`[126.3, 13.9, 631.0, 446.9]`, ref_iou=`0.9874`)
- **Duplicate/Sub-part Suppressions:** `wooden box` (CONT-BOX, reason=`duplicate_same_class`, parent=`wooden box`, IoU=`1.0`, containment=`1.0`, bbox_px=`[126.3, 13.9, 631.0, 446.9]`); `wooden box` (CONT-BOX, reason=`duplicate_same_class`, parent=`wooden box`, IoU=`1.0`, containment=`1.0`, bbox_px=`[126.3, 13.9, 631.0, 446.9]`)

### #66 [FLAGGED | standard] `fa4d75b0728a87cc` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [fa4d75b0728a87cc.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fa4d75b0728a87cc.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[158.6, 139.5, 659.0, 424.8]]`, `best_ref_iou=0.9916`
- **Parent Predictions (kept):** `CONT-BOX` (wooden box, conf=`0.98`, bbox_px=`[159.2, 140.4, 660.0, 424.2]`, ref_iou=`0.9916`); `unknown` (white pedestal, conf=`0.95`, bbox_px=`[37.6, 338.4, 764.0, 600.0]`, ref_iou=`0.1493`)
- **Duplicate/Sub-part Suppressions:** `wooden box` (CONT-BOX, reason=`duplicate_same_class`, parent=`wooden box`, IoU=`1.0`, containment=`1.0`, bbox_px=`[159.2, 140.4, 660.0, 424.2]`)

### #67 [FLAGGED | standard] `487815c82c579830` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [487815c82c579830.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/487815c82c579830.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[418.4, 23.2, 557.7, 528.4]]`, `best_ref_iou=0.9571`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.95`, bbox_px=`[417.6, 25.6, 562.4, 528.7]`, ref_iou=`0.9571`); `unknown` (Glass, conf=`0.95`, bbox_px=`[593.6, 115.1, 710.4, 422.1]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `Bottle (container)` (CONT-BTL, reason=`duplicate_same_class`, parent=`Bottle (container)`, IoU=`1.0`, containment=`1.0`, bbox_px=`[417.6, 25.6, 562.4, 528.7]`)

### #68 [FLAGGED | standard] `7b2089013aedb3c2` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [7b2089013aedb3c2.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/7b2089013aedb3c2.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[48.9, 0.0, 355.1, 599.9]]`, `best_ref_iou=0.9895`
- **Parent Predictions (kept):** `CONT-BTL` (bottle, conf=`0.98`, bbox_px=`[49.6, 0.0, 357.6, 600.0]`, ref_iou=`0.9895`); `unknown` (rose, conf=`0.97`, bbox_px=`[433.9, 248.4, 497.8, 320.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `glass` (CONT-BTL, reason=`duplicate_same_class`, parent=`bottle`, IoU=`1.0`, containment=`1.0`, bbox_px=`[49.6, 0.0, 357.6, 600.0]`)

### #69 [FLAGGED | standard] `14be91e9e9170798` — `ELEC-KEY:Computer keyboard` (`split=test`, `status=pending_review`)
- **Original Image:** [14be91e9e9170798.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/14be91e9e9170798.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.0, 77.3, 640.0, 479.8]]`, `best_ref_iou=0.8353`
- **Parent Predictions (kept):** `ELEC-KEY` (laptop, conf=`0.97`, bbox_px=`[0.0, 0.0, 640.0, 478.1]`, ref_iou=`0.8353`)
- **Duplicate/Sub-part Suppressions:** `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`laptop`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 640.0, 478.1]`); `computer keyboard` (ELEC-KEY, reason=`duplicate_same_class`, parent=`laptop`, IoU=`0.8354`, containment=`1.0`, bbox_px=`[0.0, 78.7, 640.0, 478.1]`)

### #70 [FLAGGED | standard] `a7e5d2727af4299d` — `ELEC-KEY:Computer keyboard` (`split=test`, `status=pending_review`)
- **Original Image:** [a7e5d2727af4299d.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a7e5d2727af4299d.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[340.7, 252.2, 624.6, 317.7]]`, `best_ref_iou=0.0474`
- **Parent Predictions (kept):** `ELEC-KEY` (laptop, conf=`0.98`, bbox_px=`[0.0, 0.0, 528.0, 478.0]`, ref_iou=`0.0474`)
- **Duplicate/Sub-part Suppressions:** `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`laptop`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 528.0, 478.0]`); `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`laptop`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 528.0, 478.0]`)

### #71 [FLAGGED | standard] `1735d6aa0d62cb00` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [1735d6aa0d62cb00.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/1735d6aa0d62cb00.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.1, 133.0, 640.0, 423.8]]`, `best_ref_iou=0.9896`
- **Parent Predictions (kept):** `ELEC-KEY` (computer keyboard, conf=`0.98`, bbox_px=`[0.0, 132.0, 640.0, 425.8]`, ref_iou=`0.9896`); `ELEC-KEY` (monitor, conf=`0.97`, bbox_px=`[91.5, 0.0, 640.0, 134.9]`, ref_iou=`0.004`)
- **Duplicate/Sub-part Suppressions:** `keyboard` (ELEC-KEY, reason=`duplicate_same_class`, parent=`computer keyboard`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 132.0, 640.0, 425.8]`)

### #72 [FLAGGED | standard] `d0f4244d04835dc4` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [d0f4244d04835dc4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/d0f4244d04835dc4.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[117.3, 184.7, 585.5, 386.1]]`, `best_ref_iou=0.2115`
- **Parent Predictions (kept):** `ELEC-KEY` (MacBook Pro, conf=`0.98`, bbox_px=`[0.0, 0.0, 600.0, 283.2]`, ref_iou=`0.2115`)
- **Duplicate/Sub-part Suppressions:** `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`MacBook Pro`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 600.0, 283.2]`); `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`MacBook Pro`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 0.0, 600.0, 283.2]`)

### #73 [FLAGGED | standard] `defb4911c2df3880` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [defb4911c2df3880.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/defb4911c2df3880.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.0, 64.9, 640.0, 479.8]]`, `best_ref_iou=0.9888`
- **Parent Predictions (kept):** `ELEC-KEY` (computer keyboard, conf=`0.98`, bbox_px=`[0.0, 61.9, 640.0, 478.1]`, ref_iou=`0.9888`)
- **Duplicate/Sub-part Suppressions:** `keyboard` (ELEC-KEY, reason=`duplicate_same_class`, parent=`computer keyboard`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 61.9, 640.0, 478.1]`); `laptop` (ELEC-KEY, reason=`duplicate_same_class`, parent=`computer keyboard`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 61.9, 640.0, 478.1]`)

### #74 [FLAGGED | standard] `3d2580d59f499cce` — `ELEC-PHN:Mobile phone` (`split=test`, `status=pending_review`)
- **Original Image:** [3d2580d59f499cce.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/3d2580d59f499cce.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[11.6, 18.8, 289.4, 598.6], [313.7, 16.2, 594.9, 598.2]]`, `best_ref_iou=0.9788`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[312.7, 14.7, 596.1, 604.7]`, ref_iou=`0.9788`); `ELEC-PHN` (iPhone, conf=`0.98`, bbox_px=`[14.7, 14.7, 294.4, 604.7]`, ref_iou=`0.9547`)
- **Duplicate/Sub-part Suppressions:** `iPhone` (ELEC-PHN, reason=`duplicate_same_class`, parent=`Mobile phone (handheld_device)`, IoU=`1.0`, containment=`1.0`, bbox_px=`[312.7, 14.7, 596.1, 604.7]`)

### #75 [FLAGGED | standard] `808a6b0e7b762db5` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [808a6b0e7b762db5.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/808a6b0e7b762db5.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[163.7, 26.4, 448.3, 479.2]]`, `best_ref_iou=0.9806`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[163.8, 30.7, 450.6, 480.0]`, ref_iou=`0.9806`); `unknown` (Hand, conf=`0.97`, bbox_px=`[186.2, 0.0, 303.4, 48.0]`, ref_iou=`0.0192`)
- **Duplicate/Sub-part Suppressions:** `Laptop` (unknown, reason=`duplicate_same_class`, parent=`Hand`, IoU=`1.0`, containment=`1.0`, bbox_px=`[186.2, 0.0, 303.4, 48.0]`)

### #76 [FLAGGED | standard] `a19ea8b9aa84053f` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [a19ea8b9aa84053f.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a19ea8b9aa84053f.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[279.2, 37.3, 545.7, 451.8], [308.0, 72.3, 507.8, 416.3]]`, `best_ref_iou=0.808`
- **Parent Predictions (kept):** `ELEC-PHN` (tablet, conf=`0.98`, bbox_px=`[277.8, 54.1, 512.0, 415.2]`, ref_iou=`0.808`); `unknown` (case, conf=`0.97`, bbox_px=`[55.7, 34.5, 305.3, 452.5]`, ref_iou=`0.053`)
- **Duplicate/Sub-part Suppressions:** `tablet` (ELEC-PHN, reason=`duplicate_same_class`, parent=`tablet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[277.8, 54.1, 512.0, 415.2]`)

### #77 [FLAGGED | standard] `de2cc2501157a173` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [de2cc2501157a173.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/de2cc2501157a173.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[178.7, 28.5, 432.3, 479.3]]`, `best_ref_iou=0.8258`
- **Parent Predictions (kept):** `ELEC-PHN` (Workshop equipment, conf=`0.98`, bbox_px=`[129.9, 33.6, 431.4, 478.1]`, ref_iou=`0.8258`)
- **Duplicate/Sub-part Suppressions:** `Workshop equipment` (ELEC-PHN, reason=`duplicate_same_class`, parent=`Workshop equipment`, IoU=`1.0`, containment=`1.0`, bbox_px=`[129.9, 33.6, 431.4, 478.1]`); `Mobile phone (handheld_device)` (ELEC-PHN, reason=`duplicate_same_class`, parent=`Workshop equipment`, IoU=`0.8027`, containment=`1.0`, bbox_px=`[189.4, 33.6, 431.4, 478.1]`)

### #78 [FLAGGED | standard] `21b65b2f5e02521c` — `ELEC-PHN:Mobile phone` (`split=val`, `status=pending_review`)
- **Original Image:** [21b65b2f5e02521c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/21b65b2f5e02521c.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[253.0, 12.1, 541.2, 280.7]]`, `best_ref_iou=0.6999`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[242.1, 29.7, 548.5, 226.4]`, ref_iou=`0.6999`); `unknown` (Suction cup mount, conf=`0.95`, bbox_px=`[0.0, 56.2, 225.6, 257.2]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `Workshop equipment` (ELEC-PHN, reason=`duplicate_same_class`, parent=`Mobile phone (handheld_device)`, IoU=`1.0`, containment=`1.0`, bbox_px=`[242.1, 29.7, 548.5, 226.4]`)

### #79 [FLAGGED | standard] `9fbfc457317811cf` — `EQP-LMP:Lamp` (`split=test`, `status=pending_review`)
- **Original Image:** [9fbfc457317811cf.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9fbfc457317811cf.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[52.2, 27.1, 614.0, 719.0]]`, `best_ref_iou=0.6477`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.98`, bbox_px=`[117.7, 28.1, 598.6, 551.6]`, ref_iou=`0.6477`)
- **Duplicate/Sub-part Suppressions:** `Lamp base` (EQP-LMP, reason=`duplicate_same_class`, parent=`Lamp`, IoU=`1.0`, containment=`1.0`, bbox_px=`[117.7, 28.1, 598.6, 551.6]`); `Lamp shade` (EQP-LMP, reason=`duplicate_same_class`, parent=`Lamp`, IoU=`1.0`, containment=`1.0`, bbox_px=`[117.7, 28.1, 598.6, 551.6]`)

### #80 [FLAGGED | standard] `1e7a2453967150f4` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [1e7a2453967150f4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/1e7a2453967150f4.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[25.4, 29.1, 692.2, 960.0]]`, `best_ref_iou=0.9759`
- **Parent Predictions (kept):** `PPE-HLM` (Helmet, conf=`0.98`, bbox_px=`[31.7, 29.8, 695.5, 951.4]`, ref_iou=`0.9759`)
- **Duplicate/Sub-part Suppressions:** `Helmet` (PPE-HLM, reason=`duplicate_same_class`, parent=`Helmet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[31.7, 29.8, 695.5, 951.4]`); `Helmet` (PPE-HLM, reason=`duplicate_same_class`, parent=`Helmet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[31.7, 29.8, 695.5, 951.4]`)

### #81 [FLAGGED | standard] `a483bc16bb58bc08` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [a483bc16bb58bc08.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a483bc16bb58bc08.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[50.9, 61.1, 822.4, 751.8]]`, `best_ref_iou=0.8697`
- **Parent Predictions (kept):** `PPE-HLM` (helmet, conf=`0.98`, bbox_px=`[34.5, 58.6, 823.5, 835.2]`, ref_iou=`0.8697`)
- **Duplicate/Sub-part Suppressions:** `helmet` (PPE-HLM, reason=`duplicate_same_class`, parent=`helmet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[34.5, 58.6, 823.5, 835.2]`); `helmet` (PPE-HLM, reason=`duplicate_same_class`, parent=`helmet`, IoU=`1.0`, containment=`1.0`, bbox_px=`[34.5, 58.6, 823.5, 835.2]`)

### #82 [FLAGGED | standard] `e80757ce12a8b6f7` — `STAT-PEN:Pen` (`split=test`, `status=pending_review`)
- **Original Image:** [e80757ce12a8b6f7.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e80757ce12a8b6f7.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[89.6, 63.6, 960.0, 588.4]]`, `best_ref_iou=0.9899`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[93.1, 65.5, 960.0, 589.7]`, ref_iou=`0.9899`)
- **Duplicate/Sub-part Suppressions:** `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[93.1, 65.5, 960.0, 589.7]`); `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[93.1, 65.5, 960.0, 589.7]`)

### #83 [FLAGGED | standard] `6347108949f5cbe2` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [6347108949f5cbe2.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/6347108949f5cbe2.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[102.9, 117.4, 608.8, 235.8]]`, `best_ref_iou=0.9696`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[107.5, 118.5, 608.0, 237.1]`, ref_iou=`0.9696`); `ELEC-PHN` (remote control, conf=`0.97`, bbox_px=`[6.4, 203.2, 608.0, 475.1]`, ref_iou=`0.0795`)
- **Duplicate/Sub-part Suppressions:** `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[107.5, 118.5, 608.0, 237.1]`)

### #84 [FLAGGED | standard] `8fa208a996978dc6` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [8fa208a996978dc6.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/8fa208a996978dc6.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[20.2, 57.5, 316.6, 353.9]]`, `best_ref_iou=0.4099`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[28.2, 31.2, 575.9, 407.6]`, ref_iou=`0.4099`)
- **Duplicate/Sub-part Suppressions:** `pencil` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[28.2, 31.2, 575.9, 407.6]`); `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[28.2, 31.2, 575.9, 407.6]`)

### #85 [FLAGGED | standard] `a4057b0f894f18e1` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [a4057b0f894f18e1.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a4057b0f894f18e1.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[273.1, 51.5, 325.8, 542.0]]`, `best_ref_iou=0.8477`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[268.8, 49.8, 330.6, 540.6]`, ref_iou=`0.8477`)
- **Duplicate/Sub-part Suppressions:** `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[268.8, 49.8, 330.6, 540.6]`); `pen` (STAT-PEN, reason=`duplicate_same_class`, parent=`pen`, IoU=`1.0`, containment=`1.0`, bbox_px=`[268.8, 49.8, 330.6, 540.6]`)

### #86 [FLAGGED | standard] `289082c48549ab9d` — `unknown:Clock` (`split=test`, `status=pending_review`)
- **Original Image:** [289082c48549ab9d.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/289082c48549ab9d.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[43.0, 186.6, 407.6, 536.1]]`, `best_ref_iou=0.4894`
- **Parent Predictions (kept):** `unknown` (pocket watch, conf=`0.98`, bbox_px=`[0.0, 43.5, 463.4, 605.4]`, ref_iou=`0.4894`); `unknown` (chain, conf=`0.97`, bbox_px=`[297.0, 50.6, 640.0, 640.0]`, ref_iou=`0.1329`)
- **Duplicate/Sub-part Suppressions:** `pocket watch` (unknown, reason=`duplicate_same_class`, parent=`pocket watch`, IoU=`1.0`, containment=`1.0`, bbox_px=`[0.0, 43.5, 463.4, 605.4]`)

### #87 [FLAGGED | standard] `9f5120f3993bba7a` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [9f5120f3993bba7a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9f5120f3993bba7a.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[196.4, 84.0, 286.4, 178.7]]`, `best_ref_iou=0.1261`
- **Parent Predictions (kept):** `unknown` (grandfather clock, conf=`0.98`, bbox_px=`[170.4, 66.6, 298.1, 595.8]`, ref_iou=`0.1261`); `unknown` (pendulum, conf=`0.98`, bbox_px=`[213.1, 220.2, 259.7, 397.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** `wooden case` (unknown, reason=`duplicate_same_class`, parent=`grandfather clock`, IoU=`1.0`, containment=`1.0`, bbox_px=`[170.4, 66.6, 298.1, 595.8]`)

### #88 [FLAGGED | standard] `7049936bc7534a2c` — `unknown:Coffee cup` (`split=test`, `status=pending_review`)
- **Original Image:** [7049936bc7534a2c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/7049936bc7534a2c.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[19.7, 152.8, 495.9, 640.0]]`, `best_ref_iou=0.9803`
- **Parent Predictions (kept):** `unknown` (coffee cup, conf=`0.95`, bbox_px=`[19.8, 149.8, 501.8, 639.4]`, ref_iou=`0.9803`); `unknown` (bag, conf=`0.98`, bbox_px=`[320.0, 0.0, 640.0, 265.0]`, ref_iou=`0.0664`)
- **Duplicate/Sub-part Suppressions:** `saucer` (unknown, reason=`duplicate_same_class`, parent=`coffee cup`, IoU=`0.6935`, containment=`0.9015`, bbox_px=`[0.0, 272.0, 533.8, 640.0]`)

### #89 [FLAGGED | standard] `9c14f9bf3d3f68de` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [9c14f9bf3d3f68de.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/9c14f9bf3d3f68de.jpg)
- **Audit Flags:** `['duplicate_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[42.1, 23.2, 572.7, 549.0]]`, `best_ref_iou=0.8165`
- **Parent Predictions (kept):** `unknown` (latte art, conf=`0.97`, bbox_px=`[69.8, 45.3, 555.1, 514.7]`, ref_iou=`0.8165`); `unknown` (metal table, conf=`0.99`, bbox_px=`[0.0, 0.0, 612.0, 612.0]`, ref_iou=`0.7449`)
- **Duplicate/Sub-part Suppressions:** `coffee cup` (unknown, reason=`duplicate_same_class`, parent=`metal table`, IoU=`0.7508`, containment=`1.0`, bbox_px=`[45.3, 26.9, 577.7, 555.1]`)

### #90 [FLAGGED | standard] `d7d770f170f8f333` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [d7d770f170f8f333.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/d7d770f170f8f333.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[32.8, 23.6, 569.0, 402.6]]`, `best_ref_iou=0.9915`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[35.8, 23.0, 568.3, 402.6]`, ref_iou=`0.9915`); `unknown` (laptop, conf=`0.96`, bbox_px=`[426.2, 81.4, 504.3, 176.4]`, ref_iou=`0.0365`)
- **Duplicate/Sub-part Suppressions:** `microphone` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.0287`, containment=`1.0`, bbox_px=`[505.6, 110.8, 568.3, 203.2]`)
- **Containment Warnings:** `laptop` (unknown) overlaps `headphones` (ELEC-HDP) containment=`1.0`

### #91 [FLAGGED | standard] `d38e1365450ab89e` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [d38e1365450ab89e.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/d38e1365450ab89e.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.0, 33.0, 640.0, 197.3]]`, `best_ref_iou=0.3423`
- **Parent Predictions (kept):** `ELEC-KEY` (laptop, conf=`0.95`, bbox_px=`[0.0, 0.0, 640.0, 480.0]`, ref_iou=`0.3423`); `unknown` (USB cable, conf=`0.95`, bbox_px=`[0.0, 0.0, 195.8, 83.5]`, ref_iou=`0.0886`)
- **Duplicate/Sub-part Suppressions:** `computer keyboard` (ELEC-KEY, reason=`subpart_contained_same_class`, parent=`laptop`, IoU=`0.2071`, containment=`1.0`, bbox_px=`[213.8, 30.7, 640.0, 180.0]`)
- **Containment Warnings:** `USB cable` (unknown) overlaps `laptop` (ELEC-KEY) containment=`1.0`

### #92 [FLAGGED | standard] `043f3655deab6e7c` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [043f3655deab6e7c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/043f3655deab6e7c.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[296.4, 41.1, 661.0, 600.4]]`, `best_ref_iou=0.9693`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[294.7, 45.9, 663.4, 594.0]`, ref_iou=`0.9693`); `unknown` (Hand, conf=`0.97`, bbox_px=`[18.2, 130.2, 695.0, 637.4]`, ref_iou=`0.4562`)
- **Duplicate/Sub-part Suppressions:** `Screen` (ELEC-PHN, reason=`subpart_contained_same_class`, parent=`Mobile phone (handheld_device)`, IoU=`0.551`, containment=`1.0`, bbox_px=`[311.0, 120.6, 605.8, 498.3]`)
- **Containment Warnings:** `Mobile phone (handheld_device)` (ELEC-PHN) overlaps `Hand` (unknown) containment=`0.8462`; `Screen` (ELEC-PHN) overlaps `Hand` (unknown) containment=`0.9746`

### #93 [FLAGGED | standard] `8f9d070358325f77` — `PPE-BOT:Boot` (`split=test`, `status=pending_review`)
- **Original Image:** [8f9d070358325f77.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/8f9d070358325f77.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[22.7, 35.9, 564.1, 594.5], [73.6, 13.0, 589.3, 417.0]]`, `best_ref_iou=0.8908`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[41.0, 19.0, 590.0, 591.2]`, ref_iou=`0.8908`); `unknown` (stool, conf=`0.97`, bbox_px=`[64.9, 394.1, 596.1, 612.0]`, ref_iou=`0.3145`)
- **Duplicate/Sub-part Suppressions:** `boot` (PPE-BOT, reason=`subpart_contained_same_class`, parent=`boot`, IoU=`0.4333`, containment=`1.0`, bbox_px=`[211.8, 47.7, 590.0, 407.6]`)
- **Containment Warnings:** `stool` (unknown) overlaps `boot` (PPE-BOT) containment=`0.8942`

### #94 [FLAGGED | standard] `f8f2ccd1466b7238` — `PPE-BOT:Boot` (`split=val`, `status=pending_review`)
- **Original Image:** [f8f2ccd1466b7238.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f8f2ccd1466b7238.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed', 'cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[210.8, 51.4, 748.1, 539.9]]`, `best_ref_iou=0.5854`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.95`, bbox_px=`[311.0, 54.5, 627.8, 539.5]`, ref_iou=`0.5854`); `unknown` (floor, conf=`0.95`, bbox_px=`[0.0, 0.0, 960.0, 540.0]`, ref_iou=`0.5063`)
- **Duplicate/Sub-part Suppressions:** `sock` (PPE-BOT, reason=`subpart_contained_same_class`, parent=`boot`, IoU=`0.1884`, containment=`1.0`, bbox_px=`[372.5, 54.5, 627.8, 167.9]`)
- **Containment Warnings:** `boot` (PPE-BOT) overlaps `floor` (unknown) containment=`1.0`; `sock` (PPE-BOT) overlaps `floor` (unknown) containment=`1.0`

### #95 [FLAGGED | standard] `1eeda2f2e8f31933` — `ELEC-HDP:Headphones` (`split=test`, `status=pending_review`)
- **Original Image:** [1eeda2f2e8f31933.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/1eeda2f2e8f31933.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[0.2, 31.8, 602.0, 474.0]]`, `best_ref_iou=0.5596`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[64.0, 48.3, 415.4, 472.1]`, ref_iou=`0.5596`); `ELEC-HDP` (earphone, conf=`0.97`, bbox_px=`[434.6, 136.5, 602.9, 473.5]`, ref_iou=`0.2117`)
- **Duplicate/Sub-part Suppressions:** `earphone` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.3209`, containment=`0.9959`, bbox_px=`[154.2, 132.2, 295.0, 473.5]`)

### #96 [FLAGGED | standard] `8e95a33ddc1c093d` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [8e95a33ddc1c093d.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/8e95a33ddc1c093d.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[60.5, 71.2, 640.0, 425.9]]`, `best_ref_iou=0.9823`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[65.9, 74.1, 640.0, 426.0]`, ref_iou=`0.9823`)
- **Duplicate/Sub-part Suppressions:** `headphone` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.3837`, containment=`1.0`, bbox_px=`[137.0, 74.1, 440.3, 329.7]`); `headphone` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.2516`, containment=`0.9838`, bbox_px=`[440.3, 69.9, 640.0, 329.7]`)

### #97 [FLAGGED | standard] `b4c3b7b7d76b2bf2` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [b4c3b7b7d76b2bf2.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b4c3b7b7d76b2bf2.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[0.0, 0.0, 640.0, 376.6]]`, `best_ref_iou=0.6667`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[64.6, 67.7, 589.4, 373.9]`, ref_iou=`0.6667`); `ELEC-HDP` (speaker, conf=`0.96`, bbox_px=`[0.0, 35.5, 177.9, 277.9]`, ref_iou=`0.1789`)
- **Duplicate/Sub-part Suppressions:** `speaker` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.561`, containment=`1.0`, bbox_px=`[295.0, 67.7, 589.4, 373.9]`)

### #98 [FLAGGED | standard] `db46e0a40b88e6ec` — `ELEC-HDP:Headphones` (`split=val`, `status=pending_review`)
- **Original Image:** [db46e0a40b88e6ec.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/db46e0a40b88e6ec.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[38.4, 33.6, 640.0, 377.8]]`, `best_ref_iou=0.6683`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[39.7, 33.1, 450.6, 370.7]`, ref_iou=`0.6683`); `unknown` (cable, conf=`0.98`, bbox_px=`[316.2, 239.5, 640.0, 346.8]`, ref_iou=`0.1678`)
- **Duplicate/Sub-part Suppressions:** `microphone` (ELEC-HDP, reason=`subpart_contained_same_class`, parent=`headphones`, IoU=`0.0648`, containment=`1.0`, bbox_px=`[39.7, 96.8, 137.0, 189.2]`)

### #99 [FLAGGED | standard] `cdd09c6c115ca5be` — `ELEC-PHN:Mobile phone` (`split=test`, `status=pending_review`)
- **Original Image:** [cdd09c6c115ca5be.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/cdd09c6c115ca5be.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[176.6, 72.3, 485.4, 179.0]]`, `best_ref_iou=0.9488`
- **Parent Predictions (kept):** `ELEC-PHN` (projector, conf=`0.98`, bbox_px=`[64.6, 219.5, 585.0, 474.2]`, ref_iou=`0.0`); `ELEC-PHN` (mobile phone, conf=`0.97`, bbox_px=`[178.6, 73.0, 487.0, 175.4]`, ref_iou=`0.9488`)
- **Duplicate/Sub-part Suppressions:** `projector light` (ELEC-PHN, reason=`subpart_contained_same_class`, parent=`projector`, IoU=`0.0533`, containment=`1.0`, bbox_px=`[303.4, 378.2, 377.0, 474.2]`)

### #100 [FLAGGED | standard] `4ef724f847299f70` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [4ef724f847299f70.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/4ef724f847299f70.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[97.6, 108.8, 557.3, 903.7]]`, `best_ref_iou=0.9752`
- **Parent Predictions (kept):** `EQP-LMP` (lamp, conf=`0.98`, bbox_px=`[100.6, 112.3, 563.7, 903.4]`, ref_iou=`0.9752`)
- **Duplicate/Sub-part Suppressions:** `lampshade` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`lamp`, IoU=`0.6007`, containment=`1.0`, bbox_px=`[100.6, 164.2, 563.7, 639.4]`); `teapot` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`lamp`, IoU=`0.2358`, containment=`1.0`, bbox_px=`[150.9, 615.4, 450.9, 903.4]`)

### #101 [FLAGGED | standard] `a65e9ea046327e8c` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [a65e9ea046327e8c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/a65e9ea046327e8c.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[15.4, 17.8, 183.0, 313.6]]`, `best_ref_iou=0.9366`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.98`, bbox_px=`[10.8, 20.3, 188.2, 313.4]`, ref_iou=`0.9366`); `unknown` (wooden post, conf=`0.97`, bbox_px=`[0.0, 133.5, 20.4, 296.7]`, ref_iou=`0.0157`)
- **Duplicate/Sub-part Suppressions:** `lampshade` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`Lamp`, IoU=`0.3978`, containment=`1.0`, bbox_px=`[10.8, 20.3, 188.2, 136.9]`)

### #102 [FLAGGED | standard] `aaca2745929bc274` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [aaca2745929bc274.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/aaca2745929bc274.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[3.9, 20.2, 528.9, 780.9]]`, `best_ref_iou=0.9793`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.98`, bbox_px=`[9.0, 21.6, 532.8, 782.4]`, ref_iou=`0.9793`); `unknown` (Table, conf=`0.95`, bbox_px=`[0.0, 592.8, 600.0, 800.0]`, ref_iou=`0.2324`)
- **Duplicate/Sub-part Suppressions:** `Lamp base` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`Lamp`, IoU=`0.1854`, containment=`1.0`, bbox_px=`[135.0, 503.2, 399.6, 782.4]`)

### #103 [FLAGGED | standard] `b1b39e439466ed24` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [b1b39e439466ed24.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b1b39e439466ed24.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[72.1, 24.9, 266.9, 318.0]]`, `best_ref_iou=0.4485`
- **Parent Predictions (kept):** `EQP-LMP` (Light fixture, conf=`0.95`, bbox_px=`[4.7, 3.5, 259.1, 203.8]`, ref_iou=`0.4485`); `unknown` (Towel, conf=`0.95`, bbox_px=`[72.5, 203.8, 173.0, 318.0]`, ref_iou=`0.201`)
- **Duplicate/Sub-part Suppressions:** `Lamp (lighting_inspection)` (EQP-LMP, reason=`subpart_contained_same_class`, parent=`Light fixture`, IoU=`0.4992`, containment=`0.9717`, bbox_px=`[114.9, 24.8, 263.3, 203.8]`)

### #104 [FLAGGED | standard] `45c8bbdeeeb8560c` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [45c8bbdeeeb8560c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/45c8bbdeeeb8560c.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[61.1, 39.9, 578.5, 562.9]]`, `best_ref_iou=0.9832`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[63.6, 41.4, 581.6, 564.6]`, ref_iou=`0.9832`)
- **Duplicate/Sub-part Suppressions:** `wedge heel` (PPE-BOT, reason=`subpart_contained_same_class`, parent=`boot`, IoU=`0.5585`, containment=`1.0`, bbox_px=`[66.8, 270.6, 581.6, 564.6]`); `lacing` (PPE-BOT, reason=`subpart_contained_same_class`, parent=`boot`, IoU=`0.2303`, containment=`1.0`, bbox_px=`[238.4, 80.4, 415.6, 432.6]`)

### #105 [FLAGGED | standard] `f0461d834f38999c` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [f0461d834f38999c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f0461d834f38999c.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[0.3, 66.5, 268.8, 514.7], [40.4, 64.9, 511.8, 611.9]]`, `best_ref_iou=0.9751`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[43.5, 65.9, 516.5, 615.7]`, ref_iou=`0.9751`); `unknown` (wooden surface, conf=`0.97`, bbox_px=`[0.0, 233.0, 640.0, 639.4]`, ref_iou=`0.5264`)
- **Duplicate/Sub-part Suppressions:** `boot` (PPE-BOT, reason=`subpart_contained_same_class`, parent=`boot`, IoU=`0.3534`, containment=`0.8323`, bbox_px=`[0.0, 64.0, 265.0, 512.6]`)

### #106 [FLAGGED | standard] `1b6dc7e27f160fc5` — `PPE-HLM:Helmet` (`split=test`, `status=pending_review`)
- **Original Image:** [1b6dc7e27f160fc5.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/1b6dc7e27f160fc5.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[123.5, 39.1, 854.2, 639.0]]`, `best_ref_iou=0.9564`
- **Parent Predictions (kept):** `PPE-HLM` (helmet, conf=`0.98`, bbox_px=`[128.6, 41.2, 855.4, 619.9]`, ref_iou=`0.9564`); `unknown` (table, conf=`0.97`, bbox_px=`[0.0, 413.4, 960.0, 642.4]`, ref_iou=`0.3341`)
- **Duplicate/Sub-part Suppressions:** `helmet mouthpiece` (PPE-HLM, reason=`subpart_contained_same_class`, parent=`helmet`, IoU=`0.1511`, containment=`0.9049`, bbox_px=`[553.9, 405.7, 855.4, 642.4]`)

### #107 [FLAGGED | standard] `afd7b94fad92003a` — `PPE-HLM:Helmet` (`split=test`, `status=pending_review`)
- **Original Image:** [afd7b94fad92003a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/afd7b94fad92003a.jpg)
- **Audit Flags:** `['subpart_contained_same_class_suppressed']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[314.3, 29.7, 698.5, 483.9]]`, `best_ref_iou=0.2952`
- **Parent Predictions (kept):** `PPE-HLM` (astronaut suit, conf=`0.95`, bbox_px=`[0.0, 19.7, 960.0, 635.4]`, ref_iou=`0.2952`)
- **Duplicate/Sub-part Suppressions:** `helmet (safety_gear)` (PPE-HLM, reason=`subpart_contained_same_class`, parent=`astronaut suit`, IoU=`0.182`, containment=`1.0`, bbox_px=`[287.0, 185.1, 639.4, 490.4]`); `astronaut glove` (PPE-HLM, reason=`subpart_contained_same_class`, parent=`astronaut suit`, IoU=`0.0914`, containment=`1.0`, bbox_px=`[767.0, 355.5, 960.0, 635.4]`)

### #108 [FLAGGED | standard] `beafcc5909c27004` — `CONT-BOX:Box` (`split=test`, `status=pending_review`)
- **Original Image:** [beafcc5909c27004.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/beafcc5909c27004.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[0.0, 34.3, 421.2, 631.2], [0.0, 13.0, 92.2, 495.1]]`, `best_ref_iou=0.8199`
- **Parent Predictions (kept):** `CONT-BOX` (CONT-BOX, conf=`0.98`, bbox_px=`[0.0, 0.6, 480.0, 639.4]`, ref_iou=`0.8199`); `unknown` (unknown, conf=`0.97`, bbox_px=`[53.3, 125.4, 234.2, 371.8]`, ref_iou=`0.1773`); `unknown` (unknown, conf=`0.96`, bbox_px=`[319.7, 96.6, 419.5, 368.0]`, ref_iou=`0.1077`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `CONT-BOX` (CONT-BOX) containment=`1.0`; `unknown` (unknown) overlaps `CONT-BOX` (CONT-BOX) containment=`1.0`

### #109 [FLAGGED | standard] `0c9c9ebe5c9aff0b` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [0c9c9ebe5c9aff0b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/0c9c9ebe5c9aff0b.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[58.0, 30.7, 918.9, 539.6]]`, `best_ref_iou=0.9797`
- **Parent Predictions (kept):** `CONT-BOX` (MacBook box, conf=`0.98`, bbox_px=`[61.4, 34.6, 923.5, 537.8]`, ref_iou=`0.9797`); `unknown` (knife, conf=`0.97`, bbox_px=`[760.3, 410.9, 960.0, 494.6]`, ref_iou=`0.0301`); `unknown` (plastic bag, conf=`0.96`, bbox_px=`[183.4, 0.0, 461.8, 92.3]`, ref_iou=`0.0384`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `knife` (unknown) overlaps `MacBook box` (CONT-BOX) containment=`0.8172`

### #110 [FLAGGED | standard] `5563f792d702bdbd` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [5563f792d702bdbd.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/5563f792d702bdbd.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[7.5, 11.6, 572.2, 486.2]]`, `best_ref_iou=0.9832`
- **Parent Predictions (kept):** `CONT-BOX` (Carl's Jr. box, conf=`0.98`, bbox_px=`[8.9, 15.6, 574.8, 486.9]`, ref_iou=`0.9832`); `unknown` (handle, conf=`0.97`, bbox_px=`[176.1, 69.6, 408.2, 133.1]`, ref_iou=`0.055`); `unknown` (star logo, conf=`0.96`, bbox_px=`[342.7, 269.1, 520.0, 375.0]`, ref_iou=`0.0701`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `star logo` (unknown) overlaps `Carl's Jr. box` (CONT-BOX) containment=`1.0`; `handle` (unknown) overlaps `Carl's Jr. box` (CONT-BOX) containment=`1.0`

### #111 [FLAGGED | standard] `98ba97deb0feb657` — `CONT-BOX:Box` (`split=train`, `status=pending_review`)
- **Original Image:** [98ba97deb0feb657.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/98ba97deb0feb657.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BOX`, `class_name=Box`, `is_unknown=False`, `reference_boxes_px=[[16.5, 177.0, 935.3, 719.6]]`, `best_ref_iou=0.7842`
- **Parent Predictions (kept):** `CONT-BOX` (mattress, conf=`0.98`, bbox_px=`[19.2, 177.8, 937.9, 605.5]`, ref_iou=`0.7842`); `IND-TIR` (radiator, conf=`0.97`, bbox_px=`[0.0, 62.6, 660.5, 271.4]`, ref_iou=`0.1056`); `EQP-LMP` (faucet, conf=`0.96`, bbox_px=`[390.7, 118.1, 490.6, 199.4]`, ref_iou=`0.0044`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `faucet` (EQP-LMP) overlaps `radiator` (IND-TIR) containment=`1.0`

### #112 [FLAGGED | standard] `b0b4407a9ec06def` — `CONT-BTL:Bottle` (`split=test`, `status=pending_review`)
- **Original Image:** [b0b4407a9ec06def.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b0b4407a9ec06def.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[227.7, 0.0, 423.5, 638.1]]`, `best_ref_iou=0.983`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.98`, bbox_px=`[227.8, 0.0, 426.2, 640.0]`, ref_iou=`0.983`); `unknown` (Hand, conf=`0.97`, bbox_px=`[0.0, 189.4, 263.0, 640.0]`, ref_iou=`0.0696`); `unknown` (Beer label, conf=`0.96`, bbox_px=`[248.3, 297.0, 416.6, 576.0]`, ref_iou=`0.3758`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Beer label` (unknown) overlaps `Bottle (container)` (CONT-BTL) containment=`1.0`

### #113 [FLAGGED | standard] `874f0a9275b8ed9b` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [874f0a9275b8ed9b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/874f0a9275b8ed9b.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[281.5, 2.2, 658.0, 207.7]]`, `best_ref_iou=0.955`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.98`, bbox_px=`[279.6, 9.6, 658.0, 206.8]`, ref_iou=`0.955`); `CONT-BTL` (Glass (wine glass), conf=`0.97`, bbox_px=`[135.5, 62.5, 336.2, 368.9]`, ref_iou=`0.0607`); `unknown` (Red fabric background, conf=`0.98`, bbox_px=`[0.0, 0.0, 658.0, 370.0]`, ref_iou=`0.3178`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Bottle (container)` (CONT-BTL) overlaps `Red fabric background` (unknown) containment=`1.0`; `Glass (wine glass)` (CONT-BTL) overlaps `Red fabric background` (unknown) containment=`1.0`

### #114 [FLAGGED | standard] `77153a3efa75f4a4` — `CONT-BTL:Bottle` (`split=val`, `status=pending_review`)
- **Original Image:** [77153a3efa75f4a4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/77153a3efa75f4a4.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[12.2, 51.1, 360.3, 331.7]]`, `best_ref_iou=0.9613`
- **Parent Predictions (kept):** `CONT-BTL` (paint bottle, conf=`0.98`, bbox_px=`[14.5, 53.0, 365.5, 334.9]`, ref_iou=`0.9613`); `unknown` (paint, conf=`0.97`, bbox_px=`[237.0, 116.6, 365.5, 257.9]`, ref_iou=`0.177`); `unknown` (white surface, conf=`0.96`, bbox_px=`[0.0, 0.0, 500.0, 381.0]`, ref_iou=`0.5127`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `paint bottle` (CONT-BTL) overlaps `white surface` (unknown) containment=`1.0`; `paint` (unknown) overlaps `paint bottle` (CONT-BTL) containment=`1.0`

### #115 [FLAGGED | standard] `47376812f3fd3aa4` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [47376812f3fd3aa4.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/47376812f3fd3aa4.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[0.2, 0.0, 503.1, 381.2]]`, `best_ref_iou=0.7456`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[74.9, 43.5, 501.8, 378.3]`, ref_iou=`0.7456`); `unknown` (wooden table, conf=`0.95`, bbox_px=`[0.0, 0.0, 640.0, 426.0]`, ref_iou=`0.7031`); `unknown` (Sony logo, conf=`0.99`, bbox_px=`[272.6, 147.0, 320.0, 272.6]`, ref_iou=`0.0311`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `headphones` (ELEC-HDP) overlaps `wooden table` (unknown) containment=`1.0`; `Sony logo` (unknown) overlaps `headphones` (ELEC-HDP) containment=`1.0`

### #116 [FLAGGED | standard] `63f967b2b0da649d` — `ELEC-HDP:Headphones` (`split=train`, `status=pending_review`)
- **Original Image:** [63f967b2b0da649d.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/63f967b2b0da649d.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-HDP`, `class_name=Headphones`, `is_unknown=False`, `reference_boxes_px=[[0.3, 42.2, 628.8, 401.8]]`, `best_ref_iou=0.986`
- **Parent Predictions (kept):** `ELEC-HDP` (headphones, conf=`0.98`, bbox_px=`[0.0, 42.2, 632.3, 398.9]`, ref_iou=`0.986`); `unknown` (remote control, conf=`0.96`, bbox_px=`[222.7, 0.0, 373.8, 57.6]`, ref_iou=`0.01`); `unknown` (wooden table, conf=`0.95`, bbox_px=`[0.0, 0.0, 640.0, 480.0]`, ref_iou=`0.7357`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `headphones` (ELEC-HDP) overlaps `wooden table` (unknown) containment=`1.0`

### #117 [FLAGGED | standard] `ed4fcc1defe53f54` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [ed4fcc1defe53f54.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/ed4fcc1defe53f54.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[118.4, 134.9, 428.6, 221.3]]`, `best_ref_iou=0.9397`
- **Parent Predictions (kept):** `ELEC-KEY` (computer keyboard, conf=`0.98`, bbox_px=`[121.0, 133.1, 432.5, 219.5]`, ref_iou=`0.9397`); `unknown` (table, conf=`0.97`, bbox_px=`[0.0, 115.8, 480.0, 640.0]`, ref_iou=`0.1065`); `unknown` (monitor, conf=`0.96`, bbox_px=`[0.0, 0.0, 261.1, 141.4]`, ref_iou=`0.0148`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `computer keyboard` (ELEC-KEY) overlaps `table` (unknown) containment=`1.0`

### #118 [FLAGGED | standard] `f5f77d3a50ea6e21` — `ELEC-KEY:Computer keyboard` (`split=train`, `status=pending_review`)
- **Original Image:** [f5f77d3a50ea6e21.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f5f77d3a50ea6e21.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[33.7, 321.1, 371.3, 399.5]]`, `best_ref_iou=0.9423`
- **Parent Predictions (kept):** `ELEC-KEY` (computer keyboard, conf=`0.95`, bbox_px=`[32.6, 317.8, 373.8, 398.9]`, ref_iou=`0.9423`); `ELEC-KEY` (monitor, conf=`0.95`, bbox_px=`[178.6, 58.6, 449.3, 261.1]`, ref_iou=`0.0`); `unknown` (desk, conf=`0.95`, bbox_px=`[18.6, 261.1, 549.8, 478.1]`, ref_iou=`0.2296`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `computer keyboard` (ELEC-KEY) overlaps `desk` (unknown) containment=`1.0`

### #119 [FLAGGED | standard] `5c3b156a7de138d8` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [5c3b156a7de138d8.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/5c3b156a7de138d8.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[17.0, 10.2, 76.1, 491.9], [81.3, 11.5, 329.3, 493.2], [333.5, 9.7, 585.3, 492.7]]`, `best_ref_iou=0.8999`
- **Parent Predictions (kept):** `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[87.6, 9.6, 347.4, 490.4]`, ref_iou=`0.8999`); `ELEC-PHN` (Mobile phone (handheld_device), conf=`0.98`, bbox_px=`[347.4, 9.6, 600.0, 490.4]`, ref_iou=`0.8885`); `unknown` (Battery, conf=`0.98`, bbox_px=`[246.6, 100.1, 276.6, 124.7]`, ref_iou=`0.0062`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Battery` (unknown) overlaps `Mobile phone (handheld_device)` (ELEC-PHN) containment=`1.0`

### #120 [FLAGGED | standard] `48942b0a3a3665e8` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [48942b0a3a3665e8.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/48942b0a3a3665e8.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[139.0, 21.2, 849.4, 720.0]]`, `best_ref_iou=0.9077`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.98`, bbox_px=`[142.1, 72.7, 839.0, 719.3]`, ref_iou=`0.9077`); `unknown` (Chain, conf=`0.97`, bbox_px=`[0.0, 0.0, 960.0, 475.9]`, ref_iou=`0.5125`); `unknown` (Light source, conf=`0.96`, bbox_px=`[400.3, 279.4, 564.5, 439.9]`, ref_iou=`0.0531`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Light source` (unknown) overlaps `Lamp` (EQP-LMP) containment=`1.0`

### #121 [FLAGGED | standard] `743dbcab02a9971e` — `EQP-LMP:Lamp` (`split=val`, `status=pending_review`)
- **Original Image:** [743dbcab02a9971e.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/743dbcab02a9971e.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[94.9, 198.6, 224.0, 382.7], [157.1, 281.8, 289.0, 472.9], [226.0, 452.4, 327.7, 587.9]]`, `best_ref_iou=0.9294`
- **Parent Predictions (kept):** `EQP-LMP` (lamp, conf=`0.95`, bbox_px=`[94.9, 31.6, 325.0, 588.4]`, ref_iou=`0.1967`); `CONT-BTL` (sugar container, conf=`0.95`, bbox_px=`[94.9, 194.7, 229.7, 384.4]`, ref_iou=`0.9294`); `CONT-BTL` (sugar container, conf=`0.95`, bbox_px=`[155.3, 287.7, 285.5, 471.8]`, ref_iou=`0.9256`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `sugar container` (CONT-BTL) overlaps `lamp` (EQP-LMP) containment=`1.0`; `sugar container` (CONT-BTL) overlaps `lamp` (EQP-LMP) containment=`1.0`

### #122 [FLAGGED | standard] `5c39c04c7c73675a` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [5c39c04c7c73675a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/5c39c04c7c73675a.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[39.3, 94.2, 341.6, 887.5], [313.2, 100.1, 823.5, 834.0]]`, `best_ref_iou=0.9723`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.95`, bbox_px=`[319.2, 97.9, 824.9, 841.9]`, ref_iou=`0.9723`); `PPE-BOT` (boot, conf=`0.95`, bbox_px=`[43.6, 95.0, 345.3, 889.9]`, ref_iou=`0.97`); `unknown` (unknown, conf=`0.95`, bbox_px=`[319.2, 97.9, 824.9, 841.9]`, ref_iou=`0.9723`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `unknown` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`

### #123 [FLAGGED | standard] `830d22f98dce3247` — `PPE-BOT:Boot` (`split=train`, `status=pending_review`)
- **Original Image:** [830d22f98dce3247.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/830d22f98dce3247.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[16.3, 12.1, 448.8, 271.2]]`, `best_ref_iou=0.9506`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[18.6, 9.4, 452.2, 264.2]`, ref_iou=`0.9506`); `unknown` (lacing, conf=`0.97`, bbox_px=`[122.6, 42.6, 322.8, 163.4]`, ref_iou=`0.2158`); `unknown` (sole, conf=`0.96`, bbox_px=`[18.6, 201.1, 452.2, 264.2]`, ref_iou=`0.2418`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `sole` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`; `lacing` (unknown) overlaps `boot` (PPE-BOT) containment=`1.0`

### #124 [FLAGGED | standard] `2a3e96c1172e4420` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [2a3e96c1172e4420.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/2a3e96c1172e4420.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[322.6, 166.8, 433.6, 281.7]]`, `best_ref_iou=0.8865`
- **Parent Predictions (kept):** `PPE-HLM` (helmet, conf=`0.95`, bbox_px=`[318.7, 171.5, 436.5, 284.2]`, ref_iou=`0.8865`); `IND-AUT` (go-kart, conf=`0.94`, bbox_px=`[23.7, 53.1, 565.8, 524.2]`, ref_iou=`0.0499`); `IND-WHL` (wheel, conf=`0.92`, bbox_px=`[266.9, 318.7, 327.0, 409.6]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `helmet` (PPE-HLM) overlaps `go-kart` (IND-AUT) containment=`1.0`; `wheel` (IND-WHL) overlaps `go-kart` (IND-AUT) containment=`1.0`

### #125 [FLAGGED | standard] `56ec4d5373b21e92` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [56ec4d5373b21e92.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/56ec4d5373b21e92.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[0.0, 83.9, 227.8, 346.3]]`, `best_ref_iou=0.9475`
- **Parent Predictions (kept):** `PPE-HLM` (helmet, conf=`0.95`, bbox_px=`[0.0, 83.5, 229.0, 359.0]`, ref_iou=`0.9475`); `IND-AUT` (Vespa scooter, conf=`0.98`, bbox_px=`[0.0, 10.6, 638.0, 960.0]`, ref_iou=`0.0987`); `unknown` (Vespa logo, conf=`0.99`, bbox_px=`[195.9, 333.1, 398.1, 483.8]`, ref_iou=`0.0047`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `helmet` (PPE-HLM) overlaps `Vespa scooter` (IND-AUT) containment=`1.0`; `Vespa logo` (unknown) overlaps `Vespa scooter` (IND-AUT) containment=`1.0`

### #126 [FLAGGED | standard] `95ec6e282332c1dc` — `PPE-HLM:Helmet` (`split=train`, `status=pending_review`)
- **Original Image:** [95ec6e282332c1dc.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/95ec6e282332c1dc.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[16.7, 101.3, 616.3, 890.0]]`, `best_ref_iou=0.953`
- **Parent Predictions (kept):** `PPE-HLM` (diving helmet, conf=`0.98`, bbox_px=`[0.0, 106.6, 622.1, 893.8]`, ref_iou=`0.953`); `unknown` (rope, conf=`0.97`, bbox_px=`[314.2, 0.0, 474.2, 154.6]`, ref_iou=`0.0174`); `unknown` (lanyard, conf=`0.97`, bbox_px=`[314.2, 106.6, 474.2, 154.6]`, ref_iou=`0.0162`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `lanyard` (unknown) overlaps `diving helmet` (PPE-HLM) containment=`1.0`

### #127 [FLAGGED | standard] `88fd58f50a5a813a` — `PPE-HLM:Helmet` (`split=val`, `status=pending_review`)
- **Original Image:** [88fd58f50a5a813a.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/88fd58f50a5a813a.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=PPE-HLM`, `class_name=Helmet`, `is_unknown=False`, `reference_boxes_px=[[49.1, 30.5, 630.5, 903.6]]`, `best_ref_iou=0.9863`
- **Parent Predictions (kept):** `PPE-HLM` (Helmet, conf=`0.98`, bbox_px=`[50.8, 32.6, 635.3, 903.4]`, ref_iou=`0.9863`); `unknown` (Headband, conf=`0.98`, bbox_px=`[306.7, 538.6, 392.9, 615.4]`, ref_iou=`0.013`); `unknown` (Display stand, conf=`0.98`, bbox_px=`[296.4, 615.4, 392.9, 959.0]`, ref_iou=`0.0542`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Display stand` (unknown) overlaps `Helmet` (PPE-HLM) containment=`0.8382`; `Headband` (unknown) overlaps `Helmet` (PPE-HLM) containment=`1.0`

### #128 [FLAGGED | standard] `f44cdd2942011550` — `STAT-PEN:Pen` (`split=test`, `status=pending_review`)
- **Original Image:** [f44cdd2942011550.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f44cdd2942011550.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[224.1, 79.7, 575.9, 612.0]]`, `best_ref_iou=0.9903`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[222.8, 80.2, 574.1, 612.0]`, ref_iou=`0.9903`); `unknown` (clip, conf=`0.97`, bbox_px=`[61.8, 23.3, 126.1, 224.6]`, ref_iou=`0.0`); `unknown` (paper, conf=`0.96`, bbox_px=`[0.0, 14.7, 612.0, 612.0]`, ref_iou=`0.5123`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `pen` (STAT-PEN) overlaps `paper` (unknown) containment=`1.0`

### #129 [FLAGGED | standard] `702dc4764e530967` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [702dc4764e530967.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/702dc4764e530967.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[127.8, 257.9, 267.1, 884.3], [423.0, 268.1, 719.9, 863.0]]`, `best_ref_iou=0.9851`
- **Parent Predictions (kept):** `STAT-PEN` (Gel Ink Refill, conf=`0.95`, bbox_px=`[118.1, 250.6, 288.7, 889.9]`, ref_iou=`0.8001`); `STAT-PEN` (Pen, conf=`0.95`, bbox_px=`[425.5, 269.8, 720.0, 865.0]`, ref_iou=`0.9851`); `CONT-BOX` (Packaging, conf=`0.98`, bbox_px=`[0.0, 0.0, 605.5, 960.0]`, ref_iou=`0.1672`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `Gel Ink Refill` (STAT-PEN) overlaps `Packaging` (CONT-BOX) containment=`1.0`

### #130 [FLAGGED | standard] `fb60a6daca838873` — `STAT-PEN:Pen` (`split=val`, `status=pending_review`)
- **Original Image:** [fb60a6daca838873.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/fb60a6daca838873.jpg)
- **Audit Flags:** `['cross_class_containment_warning']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[573.5, 300.1, 746.0, 467.8]]`, `best_ref_iou=0.5719`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.98`, bbox_px=`[570.2, 281.8, 743.0, 409.6]`, ref_iou=`0.5719`); `unknown` (business model canvas, conf=`0.97`, bbox_px=`[27.8, 68.4, 960.0, 638.4]`, ref_iou=`0.0544`); `unknown` (hand, conf=`0.97`, bbox_px=`[576.0, 281.8, 743.0, 409.6]`, ref_iou=`0.5717`)
- **Duplicate/Sub-part Suppressions:** none
- **Containment Warnings:** `pen` (STAT-PEN) overlaps `business model canvas` (unknown) containment=`1.0`; `hand` (unknown) overlaps `pen` (STAT-PEN) containment=`1.0`

### #131 [CLEAN | HIGH-RISK] `ad63304a8d6f9628` — `IND-AUT:Auto part` (`split=test`, `status=pending_review`)
- **Original Image:** [ad63304a8d6f9628.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/ad63304a8d6f9628.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[79.2, 106.4, 193.6, 225.8]]`, `best_ref_iou=0.7934`
- **Parent Predictions (kept):** `IND-AUT` (steering wheel, conf=`0.95`, bbox_px=`[71.5, 107.2, 200.0, 212.2]`, ref_iou=`0.7934`); `IND-AUT` (dashboard, conf=`0.94`, bbox_px=`[145.5, 107.2, 437.5, 212.2]`, ref_iou=`0.1286`); `IND-AUT` (seat, conf=`0.92`, bbox_px=`[14.5, 272.7, 499.0, 331.0]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #132 [CLEAN | HIGH-RISK] `0022e32008e479cb` — `IND-AUT:Auto part` (`split=train`, `status=pending_review`)
- **Original Image:** [0022e32008e479cb.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/0022e32008e479cb.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=IND-AUT`, `class_name=Auto part`, `is_unknown=False`, `reference_boxes_px=[[0.0, 18.3, 955.6, 461.0], [34.1, 276.5, 567.7, 307.8], [316.0, 294.5, 888.4, 520.6]]`, `best_ref_iou=0.9547`
- **Parent Predictions (kept):** `IND-AUT` (windshield wiper, conf=`0.98`, bbox_px=`[39.4, 281.2, 894.7, 525.8]`, ref_iou=`0.6186`); `IND-AUT` (windshield, conf=`0.97`, bbox_px=`[0.0, 0.0, 960.0, 461.6]`, ref_iou=`0.9547`); `IND-AUT` (car hood, conf=`0.96`, bbox_px=`[0.0, 461.6, 960.0, 642.0]`, ref_iou=`0.1256`)
- **Duplicate/Sub-part Suppressions:** none

### #133 [CLEAN | HIGH-RISK] `f286d9d21ea84aac` — `unknown:Camera` (`split=train`, `status=pending_review`)
- **Original Image:** [f286d9d21ea84aac.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f286d9d21ea84aac.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Camera`, `is_unknown=True`, `reference_boxes_px=[[0.0, 208.6, 334.1, 612.0], [16.7, 85.2, 318.6, 268.7], [307.6, 108.5, 612.0, 405.1]]`, `best_ref_iou=0.9788`
- **Parent Predictions (kept):** `unknown` (camera, conf=`0.95`, bbox_px=`[0.0, 82.0, 612.0, 612.0]`, ref_iou=`0.4155`); `unknown` (camera, conf=`0.95`, bbox_px=`[306.0, 110.8, 612.0, 407.6]`, ref_iou=`0.9788`); `unknown` (camera, conf=`0.95`, bbox_px=`[0.0, 209.3, 306.0, 612.0]`, ref_iou=`0.9143`)
- **Duplicate/Sub-part Suppressions:** none

### #134 [CLEAN | standard] `300deb052677b547` — `CONT-BTL:Bottle` (`split=test`, `status=pending_review`)
- **Original Image:** [300deb052677b547.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/300deb052677b547.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[127.4, 27.1, 174.4, 231.5], [168.4, 10.3, 216.1, 216.7], [184.5, 35.2, 231.5, 243.0]]`, `best_ref_iou=0.6982`
- **Parent Predictions (kept):** `CONT-BTL` (Bottle (container), conf=`0.95`, bbox_px=`[112.3, 21.3, 179.9, 235.0]`, ref_iou=`0.665`); `CONT-BTL` (Bottle (container), conf=`0.95`, bbox_px=`[178.1, 32.0, 242.5, 235.0]`, ref_iou=`0.6982`); `unknown` (glass, conf=`0.95`, bbox_px=`[242.5, 92.4, 352.0, 287.7]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #135 [CLEAN | standard] `e11dfeb7dbf842fd` — `CONT-BTL:Bottle` (`split=train`, `status=pending_review`)
- **Original Image:** [e11dfeb7dbf842fd.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e11dfeb7dbf842fd.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=CONT-BTL`, `class_name=Bottle`, `is_unknown=False`, `reference_boxes_px=[[295.4, 8.5, 473.9, 672.3]]`, `best_ref_iou=0.9391`
- **Parent Predictions (kept):** `CONT-BTL` (bottle, conf=`0.95`, bbox_px=`[287.3, 11.2, 476.5, 672.8]`, ref_iou=`0.9391`); `unknown` (glass, conf=`0.95`, bbox_px=`[301.9, 352.8, 499.4, 781.6]`, ref_iou=`0.3708`); `unknown` (glass, conf=`0.95`, bbox_px=`[64.3, 320.8, 240.8, 744.8]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #136 [CLEAN | standard] `e918ca45aa73171c` — `ELEC-KEY:Computer keyboard` (`split=val`, `status=pending_review`)
- **Original Image:** [e918ca45aa73171c.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e918ca45aa73171c.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-KEY`, `class_name=Computer keyboard`, `is_unknown=False`, `reference_boxes_px=[[0.0, 44.5, 640.0, 386.7]]`, `best_ref_iou=0.9565`
- **Parent Predictions (kept):** `ELEC-KEY` (computer keyboard, conf=`0.98`, bbox_px=`[0.0, 53.0, 640.0, 380.3]`, ref_iou=`0.9565`); `unknown` (desk, conf=`0.95`, bbox_px=`[0.0, 380.3, 640.0, 482.0]`, ref_iou=`0.0146`); `unknown` (paper, conf=`0.98`, bbox_px=`[432.0, 0.0, 640.0, 48.2]`, ref_iou=`0.0034`)
- **Duplicate/Sub-part Suppressions:** none

### #137 [CLEAN | standard] `f8687bab62acc83e` — `ELEC-PHN:Mobile phone` (`split=train`, `status=pending_review`)
- **Original Image:** [f8687bab62acc83e.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f8687bab62acc83e.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=ELEC-PHN`, `class_name=Mobile phone`, `is_unknown=False`, `reference_boxes_px=[[73.2, 82.5, 267.4, 416.8], [261.5, 75.7, 435.4, 379.5], [432.3, 74.4, 605.9, 358.2]]`, `best_ref_iou=0.9779`
- **Parent Predictions (kept):** `ELEC-PHN` (electronic device, conf=`0.95`, bbox_px=`[73.0, 79.7, 265.0, 416.6]`, ref_iou=`0.9779`); `ELEC-PHN` (electronic device, conf=`0.95`, bbox_px=`[258.6, 79.7, 440.3, 374.9]`, ref_iou=`0.9311`); `ELEC-PHN` (electronic device, conf=`0.95`, bbox_px=`[431.4, 73.0, 604.2, 349.9]`, ref_iou=`0.9518`)
- **Duplicate/Sub-part Suppressions:** none

### #138 [CLEAN | standard] `891eb3db70a678e8` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [891eb3db70a678e8.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/891eb3db70a678e8.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[56.9, 42.7, 569.1, 827.8]]`, `best_ref_iou=0.9707`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.95`, bbox_px=`[59.1, 45.1, 575.2, 836.2]`, ref_iou=`0.9707`); `unknown` (Book, conf=`0.95`, bbox_px=`[336.0, 478.1, 672.0, 759.4]`, ref_iou=`0.1521`); `unknown` (Eyeglasses, conf=`0.95`, bbox_px=`[96.8, 792.0, 291.6, 959.0]`, ref_iou=`0.0163`)
- **Duplicate/Sub-part Suppressions:** none

### #139 [CLEAN | standard] `90cb3140198a4085` — `EQP-LMP:Lamp` (`split=train`, `status=pending_review`)
- **Original Image:** [90cb3140198a4085.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/90cb3140198a4085.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=EQP-LMP`, `class_name=Lamp`, `is_unknown=False`, `reference_boxes_px=[[308.9, 34.4, 678.5, 867.5]]`, `best_ref_iou=0.9836`
- **Parent Predictions (kept):** `EQP-LMP` (Lamp, conf=`0.95`, bbox_px=`[307.2, 39.4, 678.7, 863.0]`, ref_iou=`0.9836`); `unknown` (Scissors, conf=`0.95`, bbox_px=`[736.3, 673.0, 822.7, 769.0]`, ref_iou=`0.0`); `unknown` (Cup, conf=`0.95`, bbox_px=`[672.0, 759.4, 797.8, 928.3]`, ref_iou=`0.0021`)
- **Duplicate/Sub-part Suppressions:** none

### #140 [CLEAN | standard] `f701a087f507f731` — `PPE-BOT:Boot` (`split=test`, `status=pending_review`)
- **Original Image:** [f701a087f507f731.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f701a087f507f731.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=PPE-BOT`, `class_name=Boot`, `is_unknown=False`, `reference_boxes_px=[[60.8, 99.6, 457.5, 448.5], [289.6, 50.0, 588.5, 354.5]]`, `best_ref_iou=0.7954`
- **Parent Predictions (kept):** `PPE-BOT` (boot, conf=`0.98`, bbox_px=`[65.3, 57.1, 497.3, 451.7]`, ref_iou=`0.7954`); `CONT-BOX` (box, conf=`0.97`, bbox_px=`[0.0, 0.0, 309.8, 240.0]`, ref_iou=`0.1966`); `PPE-BOT` (boot, conf=`0.97`, bbox_px=`[365.4, 53.3, 593.3, 336.5]`, ref_iou=`0.684`)
- **Duplicate/Sub-part Suppressions:** none

### #141 [CLEAN | standard] `0765e6dc62dcca57` — `STAT-PEN:Pen` (`split=train`, `status=pending_review`)
- **Original Image:** [0765e6dc62dcca57.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/0765e6dc62dcca57.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=STAT-PEN`, `class_name=Pen`, `is_unknown=False`, `reference_boxes_px=[[307.9, 209.3, 362.2, 700.0]]`, `best_ref_iou=0.6876`
- **Parent Predictions (kept):** `STAT-PEN` (pen, conf=`0.95`, bbox_px=`[297.0, 208.7, 375.3, 703.6]`, ref_iou=`0.6876`); `STAT-PEN` (pen, conf=`0.95`, bbox_px=`[447.3, 0.0, 519.3, 689.4]`, ref_iou=`0.0`); `STAT-PEN` (pen, conf=`0.95`, bbox_px=`[606.6, 109.3, 717.3, 689.4]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #142 [CLEAN | standard] `097d056ffa82fced` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [097d056ffa82fced.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/097d056ffa82fced.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[227.2, 209.6, 387.3, 291.5]]`, `best_ref_iou=0.9108`
- **Parent Predictions (kept):** `unknown` (clock, conf=`0.95`, bbox_px=`[224.6, 206.0, 391.0, 290.5]`, ref_iou=`0.9108`); `unknown` (tower, conf=`0.95`, bbox_px=`[78.7, 4.7, 542.7, 426.7]`, ref_iou=`0.067`); `unknown` (weather vane, conf=`0.95`, bbox_px=`[280.3, 0.0, 320.0, 62.5]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #143 [CLEAN | standard] `7f7d7a46972c4668` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [7f7d7a46972c4668.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/7f7d7a46972c4668.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[302.8, 33.9, 459.1, 235.1]]`, `best_ref_iou=0.2944`
- **Parent Predictions (kept):** `unknown` (clock tower, conf=`0.95`, bbox_px=`[160.6, 10.3, 512.6, 348.2]`, ref_iou=`0.2644`); `unknown` (clock face, conf=`0.95`, bbox_px=`[217.0, 115.8, 410.2, 228.5]`, ref_iou=`0.2944`); `unknown` (metal railing, conf=`0.95`, bbox_px=`[121.0, 255.1, 546.6, 396.8]`, ref_iou=`0.0`)
- **Duplicate/Sub-part Suppressions:** none

### #144 [CLEAN | standard] `b819103d6933da36` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [b819103d6933da36.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b819103d6933da36.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[223.8, 66.4, 334.2, 189.4]]`, `best_ref_iou=0.1433`
- **Parent Predictions (kept):** `unknown` (grandfather clock, conf=`0.98`, bbox_px=`[199.7, 25.6, 355.7, 633.0]`, ref_iou=`0.1433`); `unknown` (wooden floor, conf=`0.97`, bbox_px=`[0.0, 596.5, 480.0, 640.0]`, ref_iou=`0.0`); `unknown` (wall, conf=`0.96`, bbox_px=`[0.0, 16.6, 479.0, 605.4]`, ref_iou=`0.0481`)
- **Duplicate/Sub-part Suppressions:** none

### #145 [CLEAN | standard] `e0abb2f40723b9d6` — `unknown:Clock` (`split=train`, `status=pending_review`)
- **Original Image:** [e0abb2f40723b9d6.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/e0abb2f40723b9d6.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[0.1, 3.8, 362.2, 373.4]]`, `best_ref_iou=0.7202`
- **Parent Predictions (kept):** `unknown` (clock, conf=`0.95`, bbox_px=`[0.0, 81.6, 347.5, 359.1]`, ref_iou=`0.7202`); `unknown` (control panel, conf=`0.95`, bbox_px=`[347.5, 81.6, 640.0, 359.1]`, ref_iou=`0.0193`); `unknown` (frigidaire appliance, conf=`0.95`, bbox_px=`[0.0, 0.0, 640.0, 359.1]`, ref_iou=`0.5475`)
- **Duplicate/Sub-part Suppressions:** none

### #146 [CLEAN | standard] `b4c2dc20a767b75d` — `unknown:Clock` (`split=val`, `status=pending_review`)
- **Original Image:** [b4c2dc20a767b75d.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/b4c2dc20a767b75d.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Clock`, `is_unknown=True`, `reference_boxes_px=[[170.6, 343.4, 273.3, 425.1]]`, `best_ref_iou=0.873`
- **Parent Predictions (kept):** `unknown` (clock tower, conf=`0.98`, bbox_px=`[84.2, 72.3, 365.1, 640.0]`, ref_iou=`0.0526`); `unknown` (moon, conf=`0.97`, bbox_px=`[102.4, 120.3, 118.6, 137.0]`, ref_iou=`0.0`); `unknown` (clock face, conf=`0.96`, bbox_px=`[166.2, 337.9, 273.7, 423.0]`, ref_iou=`0.873`)
- **Duplicate/Sub-part Suppressions:** none

### #147 [CLEAN | standard] `f65bae4da0211211` — `unknown:Coffee cup` (`split=test`, `status=pending_review`)
- **Original Image:** [f65bae4da0211211.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/f65bae4da0211211.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[245.0, 312.8, 449.7, 476.2]]`, `best_ref_iou=0.8563`
- **Parent Predictions (kept):** `unknown` (teacup, conf=`0.95`, bbox_px=`[239.4, 329.0, 447.4, 478.7]`, ref_iou=`0.8563`); `unknown` (saucer, conf=`0.94`, bbox_px=`[183.0, 399.4, 455.0, 524.2]`, ref_iou=`0.3042`); `unknown` (plant, conf=`0.98`, bbox_px=`[119.0, 49.9, 435.8, 348.2]`, ref_iou=`0.0557`)
- **Duplicate/Sub-part Suppressions:** none

### #148 [CLEAN | standard] `116cb9c709ca88e7` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [116cb9c709ca88e7.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/116cb9c709ca88e7.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[140.8, 72.9, 555.6, 406.6], [582.6, 71.7, 639.4, 367.3]]`, `best_ref_iou=0.9709`
- **Parent Predictions (kept):** `unknown` (coffee mug, conf=`0.95`, bbox_px=`[139.5, 71.6, 559.4, 402.1]`, ref_iou=`0.9709`); `unknown` (coffee, conf=`0.95`, bbox_px=`[163.8, 85.2, 510.7, 319.5]`, ref_iou=`0.5872`); `unknown` (cup, conf=`0.95`, bbox_px=`[576.6, 74.5, 640.0, 425.6]`, ref_iou=`0.7418`)
- **Duplicate/Sub-part Suppressions:** none

### #149 [CLEAN | standard] `286de7c921469cec` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [286de7c921469cec.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/286de7c921469cec.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[0.2, 310.2, 625.1, 640.0], [332.2, 201.6, 606.7, 384.3]]`, `best_ref_iou=0.991`
- **Parent Predictions (kept):** `unknown` (coffee cup, conf=`0.95`, bbox_px=`[0.0, 309.8, 629.8, 640.0]`, ref_iou=`0.991`); `unknown` (coffee cup, conf=`0.95`, bbox_px=`[330.2, 201.0, 609.3, 384.6]`, ref_iou=`0.9787`); `unknown` (mobile phone, conf=`0.95`, bbox_px=`[510.7, 171.5, 640.0, 216.3]`, ref_iou=`0.0259`)
- **Duplicate/Sub-part Suppressions:** none

### #150 [CLEAN | standard] `536d4d20aa48fb9b` — `unknown:Coffee cup` (`split=train`, `status=pending_review`)
- **Original Image:** [536d4d20aa48fb9b.jpg](file:///Users/shivanshpandey/Downloads/model_swarm/data/distill/images/536d4d20aa48fb9b.jpg)
- **Audit Flags:** `['clean']`
- **Open Images Reference Annotation:** `catalog_id=unknown`, `class_name=Coffee cup`, `is_unknown=True`, `reference_boxes_px=[[79.4, 181.3, 349.5, 402.5]]`, `best_ref_iou=0.9718`
- **Parent Predictions (kept):** `unknown` (coffee cup, conf=`0.95`, bbox_px=`[82.6, 181.1, 350.7, 400.0]`, ref_iou=`0.9718`); `unknown` (glass of water, conf=`0.95`, bbox_px=`[410.9, 74.9, 625.9, 394.9]`, ref_iou=`0.0`); `unknown` (saucer, conf=`0.95`, bbox_px=`[15.4, 184.3, 391.0, 517.8]`, ref_iou=`0.4675`)
- **Duplicate/Sub-part Suppressions:** none

