# Model, Dataset & Dependency Licenses

## Models

| Component | Model / Package | Artifact Path | License | Notes & Commercial Conditions |
|---|---|---|---|---|
| **Parent VLM (Offline Annotation)** | `mlx-community/Qwen3-VL-2B-Instruct-4bit` (`Qwen3-VL-2B`) | Hugging Face local MLX cache | **Apache-2.0** | Self-hosted locally via `mlx-vlm 0.8.5` for training data labeling only; never called at inference runtime. |
| **Child 1 Detector (Trained CPU)** | **Ultralytics YOLO26n** (`yolo26n.pt` -> FP32 ONNX) | `models/child1/child1-yolo26n-oi-v1/model.onnx` | **AGPL-3.0 unless licensed** | **WARNING:** Ultralytics YOLO is dual-licensed under **AGPL-3.0** or a paid Ultralytics Commercial License. Must obtain commercial licensing or replace with Apache-2.0 **RF-DETR** before proprietary closed-source production distribution. |
| **Child 1 Test Fixture (Stub)** | Minimal ONNX saliency fixture | `models/child1/child1-bench-v1/saliency.onnx` | MIT (repo) | 593-byte unit-test/lock fixture only; excluded from evaluation metrics. |
| **Child 2 Primary Student** | `facebook/dinov2-small` (`21.82M` params, MLX KD -> ONNX) | `models/child2/child2-student-dinov2s-mlx-v1/encoder.onnx` | **Apache-2.0** | Fine-tuned on local Metal GPU; exported to FP32 ONNX opset 17 for CPU/ORT inference. |
| **Child 2 Ablation Student** | 4-Conv GELU CNN (trained from scratch) | `models/child2/child2-student-scratch-mlx-v1/encoder.onnx` | **MIT** (repo code) | Comparison baseline for KD ablation; excluded from active inference config. |
| **Child 2 Test Fixture** | 6-channel Fisher LDA+SVD ONNX | `models/child2/child2-dinov2s-v1/encoder.onnx` | MIT (repo) | Legacy fixture for unit-test & `models.lock` compatibility; excluded from evaluation metrics. |
| **Child 3 Action Engine** | Deterministic Python policy + SQLite (`backend="policy"`) | `child3_action/reasoner.py` | **MIT** (repo) | **NOT** LoRA-tuned. Optional `Qwen3.5` harness (`Apache-2.0`) is unused at runtime. |
| **Alternative Child 1 (Target)** | RF-DETR (Roboflow) | `child1_perception/train.py` (`--backend rfdetr`) | **Apache-2.0** | Recommended permissive replacement for `YOLO26n` for closed-source commercial deployment. |

---

## Datasets

| Dataset | Location | Annotations / Metadata License | Per-Image License Verification | Privacy / Usage |
|---|---|---|---|---|
| **Open Images V7 Validation Subset (`150` photos)** | `data/distill/images/*.jpg`, `data/distill/dataset_manifest.json`, `data/distill/splits/` | **CC BY 4.0** (Google Research) | Every selected image individually verified permissive **`https://creativecommons.org/licenses/by/2.0/`** (`0` `NC` or `ND` images included). | Used for train/val/test evaluation (`104/15/30`); zero personal/private data. |
| **Catalog Metadata** | `data/catalog/parts_catalog.json`, `data/catalog/distill_catalog.json` | **MIT** (repo authorship) | Original project fixture data (`18` catalog SKUs + open POs). | No external copyrighted catalog data. |

---

## Core Runtime Libraries

- **ONNX Runtime** (`MIT`), **FAISS** (`MIT`), **PyTorch / torchvision** (`BSD-3-Clause`), **Ultralytics** (`AGPL-3.0`), **MLX / mlx-vlm** (`MIT`), **OpenCV (`opencv-python-headless`)** (`Apache-2.0`), **Streamlit** (`Apache-2.0`), **Pydantic / jsonschema** (`MIT`), **Eclipse Mosquitto** (`EPL-2.0` / `EDL-1.0`), **PostgreSQL** (`PostgreSQL License`).
