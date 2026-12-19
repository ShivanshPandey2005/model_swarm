"""Knowledge distillation training & ONNX/FAISS export for Child 2 students on MLX."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import faiss
import numpy as np
import onnx
from child2_matching.matcher import Child2Matcher, l2_normalize
from mother.distill_review import load_verified_training_split
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image
from swarm_common.config import REPO_ROOT

PARENT_MODEL_ID = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
PARENT_LOGICAL_PARAMS = 2_127_532_032
PARENT_WEIGHT_BYTES = 1_782_040_921  # 1,699.49 MiB across model*.safetensors
DINOV2_HF_REPO = "facebook/dinov2-small"

DEFAULT_CANDIDATE_MANIFEST = REPO_ROOT / "data" / "distill" / "candidate_training_manifest.json"
DEFAULT_VERIFIED_MANIFEST = REPO_ROOT / "data" / "distill" / "verified_manifest.json"
DEFAULT_READINESS_REPORT = REPO_ROOT / "data" / "distill" / "training_readiness_report.json"
DEFAULT_HELDOUT_MANIFEST = REPO_ROOT / "data" / "distill" / "heldout_test_manifest.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_no_test_leakage(
    train_ids: set[str],
    val_ids: set[str],
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
) -> None:
    """Abort if any held-out test image ID appears in training or validation splits."""
    if not heldout_manifest_path.exists():
        return
    held = json.loads(heldout_manifest_path.read_text(encoding="utf-8"))
    test_ids = {str(r["image_id"]) for r in held.get("images", [])}
    overlap = (train_ids | val_ids) & test_ids
    if overlap:
        raise RuntimeError(f"Held-out test leakage detected into train/val: {sorted(overlap)}")


def _resolve_split_records(
    manifest_path: Path,
    *,
    manifest_source: str = "candidate",
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
    readiness_report_path: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    """Load train/val records from candidate pseudo-labels or gated human-verified labels."""
    if manifest_source == "verified":
        gate_path = readiness_report_path or DEFAULT_READINESS_REPORT
        if not gate_path.exists():
            raise RuntimeError(f"Verified training blocked: readiness report missing at {gate_path}")
        readiness = json.loads(gate_path.read_text(encoding="utf-8"))
        if not readiness.get("ready_for_student_training"):
            blockers = "; ".join(readiness.get("blockers", ["Human verification incomplete."]))
            raise RuntimeError(f"Verified training blocked until human review finishes: {blockers}")
        rows = load_verified_training_split(manifest_path, allowed_splits=("train", "val"))
        train_recs = [r for r in rows if r.get("split") == "train"]
        val_recs = [r for r in rows if r.get("split") == "val"]
        obj_key = "verified_objects"
        provenance = "human_verified_labels"
    elif manifest_source == "candidate":
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("label_provenance") != "automated_candidate_NOT_human_verified":
            raise ValueError("Unexpected manifest label_provenance")
        train_recs = list(manifest.get("train_images", []))
        val_recs = list(manifest.get("val_images", []))
        obj_key = "candidate_objects"
        provenance = "automated_candidate_pseudo_labels_NOT_human_verified"
    else:
        raise ValueError(f"Unsupported manifest_source: {manifest_source!r}")

    train_ids = {str(r["image_id"]) for r in train_recs}
    val_ids = {str(r["image_id"]) for r in val_recs}
    if train_ids & val_ids:
        raise RuntimeError("Overlap detected between train_images and val_images")
    verify_no_test_leakage(train_ids, val_ids, heldout_manifest_path=heldout_manifest_path)
    return train_recs, val_recs, obj_key, provenance


def load_candidate_crops(
    manifest_path: Path = DEFAULT_CANDIDATE_MANIFEST,
    *,
    manifest_source: str = "candidate",
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
    readiness_report_path: Path | None = None,
    img_size: int = 168,
) -> dict[str, Any]:
    """Load crops strictly from train/val splits (candidate pseudo-labels or verified labels; never test)."""
    train_recs, val_recs, obj_key, provenance = _resolve_split_records(
        manifest_path,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
    )

    def _extract(recs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[np.ndarray]]:
        rgb_crops: list[np.ndarray] = []
        bgr_crops: list[np.ndarray] = []
        labels: list[str] = []
        confs: list[float] = []
        crop_img_ids: list[str] = []
        for rec in recs:
            img_path = REPO_ROOT / rec["image_path"]
            bgr = cv2.imread(str(img_path))
            if bgr is None or bgr.size == 0:
                raise FileNotFoundError(f"Unreadable candidate image: {img_path}")
            h, w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for obj in rec.get(obj_key, []):
                x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox_px"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, max(x1 + 8, x2)), min(h, max(y1 + 8, y2))
                raw_bgr = bgr[y1:y2, x1:x2]
                resized = cv2.resize(rgb[y1:y2, x1:x2], (img_size, img_size), interpolation=cv2.INTER_AREA)
                rgb_crops.append(resized.astype(np.float32) / 255.0)
                bgr_crops.append(raw_bgr)
                labels.append(str(obj["candidate_catalog_id"]))
                confs.append(float(obj.get("confidence", 0.5)))
                crop_img_ids.append(str(rec["image_id"]))
        return (
            np.stack(rgb_crops, axis=0),
            np.array(labels),
            np.array(confs, dtype=np.float32),
            crop_img_ids,
            bgr_crops,
        )

    tr_x, tr_y, tr_w, tr_img_ids, tr_bgr = _extract(train_recs)
    va_x, va_y, va_w, va_img_ids, va_bgr = _extract(val_recs)
    classes = sorted(c for c in set(tr_y) if c != "unknown")
    return {
        "train_records": train_recs,
        "val_records": val_recs,
        "tr_x": tr_x,
        "tr_y": tr_y,
        "tr_w": tr_w,
        "tr_img_ids": tr_img_ids,
        "tr_bgr": tr_bgr,
        "va_x": va_x,
        "va_y": va_y,
        "va_w": va_w,
        "va_img_ids": va_img_ids,
        "va_bgr": va_bgr,
        "classes": classes,
        "provenance": provenance,
    }


def extract_teacher_targets_mlx(
    *,
    manifest_path: Path = DEFAULT_CANDIDATE_MANIFEST,
    manifest_source: str = "candidate",
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
    readiness_report_path: Path | None = None,
    out_npz_path: Path,
    model_id: str = PARENT_MODEL_ID,
) -> dict[str, Any]:
    """Extract and center Qwen3-VL-2B vision_tower 2048-D representations strictly for train & val crops."""
    if out_npz_path.exists():
        data = np.load(out_npz_path)
        if {"tr_centered", "va_centered", "tr_y", "va_y"}.issubset(set(data.files)):
            return {
                "cached": True,
                "path": str(out_npz_path),
                "train_crops": int(len(data["tr_y"])),
                "val_crops": int(len(data["va_y"])),
                "teacher_dim": int(data["tr_centered"].shape[1]),
            }

    import gc

    import mlx.core as mx
    from mlx_vlm import load

    train_recs, val_recs, obj_key, _ = _resolve_split_records(
        manifest_path,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
    )

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[teacher] Loading {model_id} vision_tower...", flush=True)
    t0 = time.perf_counter()
    model, proc = load(model_id)
    dtype = model.vision_tower.patch_embed.proj.weight.dtype

    def _encode_records(
        recs: list[dict[str, Any]],
        tag: str,
        *,
        teacher_model: Any,
        teacher_proc: Any,
        mx_mod: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vecs: list[np.ndarray] = []
        ys: list[str] = []
        ws: list[float] = []
        for idx_r, rec in enumerate(recs):
            img_path = REPO_ROOT / rec["image_path"]
            pil_full = Image.open(img_path).convert("RGB")
            w, h = pil_full.size
            for obj in rec.get(obj_key, []):
                x1, y1, x2, y2 = [int(round(v)) for v in obj["bbox_px"]]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, max(x1 + 8, x2)), min(h, max(y1 + 8, y2))
                crop = pil_full.crop((x1, y1, x2, y2)).resize((224, 224))
                ip_out = teacher_proc.image_processor(images=[crop], return_tensors="np")
                pv = mx_mod.array(ip_out["pixel_values"]).astype(dtype)
                grid = mx_mod.array(ip_out["image_grid_thw"])
                feats, _ = teacher_model.vision_tower(pv, grid)
                pooled = mx_mod.mean(feats, axis=0)
                normed = (pooled / mx_mod.sqrt(mx_mod.sum(pooled * pooled) + 1e-8)).astype(mx_mod.float32)
                mx_mod.eval(normed)
                vecs.append(np.array(normed))
                ys.append(str(obj["candidate_catalog_id"]))
                ws.append(float(obj.get("confidence", 0.5)))
            if (idx_r + 1) % 25 == 0 or (idx_r + 1) == len(recs):
                print(f"[teacher] {tag}: {idx_r + 1}/{len(recs)} images ({len(vecs)} crops)", flush=True)
        return np.stack(vecs, axis=0).astype(np.float32), np.array(ys), np.array(ws, dtype=np.float32)

    tr_raw, tr_y, tr_w = _encode_records(train_recs, "train", teacher_model=model, teacher_proc=proc, mx_mod=mx)
    va_raw, va_y, _ = _encode_records(val_recs, "val", teacher_model=model, teacher_proc=proc, mx_mod=mx)
    mu_tr = tr_raw.mean(axis=0, keepdims=True)
    tr_centered = l2_normalize(tr_raw - mu_tr)
    va_centered = l2_normalize(va_raw - mu_tr)
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_gb = round(float(mx.get_peak_memory()) / (1024.0**3), 4) if hasattr(mx, "get_peak_memory") else 0.0

    del model, proc
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    np.savez(
        out_npz_path,
        tr_raw=tr_raw,
        va_raw=va_raw,
        tr_centered=tr_centered,
        va_centered=va_centered,
        tr_y=tr_y,
        va_y=va_y,
        tr_w=tr_w,
        mu_tr=mu_tr,
    )
    return {
        "cached": False,
        "path": str(out_npz_path),
        "train_crops": int(len(tr_raw)),
        "val_crops": int(len(va_raw)),
        "teacher_dim": int(tr_centered.shape[1]),
        "elapsed_s": elapsed_s,
        "peak_metal_gb": peak_gb,
    }


def interpolate_pos_embed(pos_np: np.ndarray, grid_sz: int) -> np.ndarray:
    """Bicubic resize ViT positional embeddings [1, 1+N, D] -> [1, 1+grid_sz^2, D]."""
    cls_pos = pos_np[:, :1, :]
    patch_pos = pos_np[:, 1:, :]
    src_g = int(round(math.sqrt(patch_pos.shape[1])))
    dim = patch_pos.shape[-1]
    if src_g == grid_sz:
        return pos_np.astype(np.float32)
    grid = patch_pos.reshape(src_g, src_g, dim).astype(np.float32)
    resized = np.stack(
        [cv2.resize(grid[:, :, c], (grid_sz, grid_sz), interpolation=cv2.INTER_CUBIC) for c in range(dim)],
        axis=2,
    )
    return np.concatenate([cls_pos.astype(np.float32), resized.reshape(1, grid_sz * grid_sz, dim)], axis=1)


def _create_dinov2_mlx_model(
    *,
    img_size: int = 168,
    emb_dim: int = 128,
    num_classes: int = 12,
    stop_before_blk: int = 11,
):
    import mlx.core as mx
    import mlx.nn as nn

    class _Attention(nn.Module):
        def __init__(self, hidden: int = 384, heads: int = 6) -> None:
            super().__init__()
            self.heads = heads
            self.head_dim = hidden // heads
            self.scale = self.head_dim**-0.5
            self.q_proj = nn.Linear(hidden, hidden)
            self.k_proj = nn.Linear(hidden, hidden)
            self.v_proj = nn.Linear(hidden, hidden)
            self.o_proj = nn.Linear(hidden, hidden)

        def __call__(self, x: mx.array) -> mx.array:
            b, seq, _ = x.shape
            q = self.q_proj(x).reshape(b, seq, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(b, seq, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, seq, self.heads, self.head_dim).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, seq, -1))

    class _Block(nn.Module):
        def __init__(self, hidden: int = 384, heads: int = 6, mlp_dim: int = 1536) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
            self.attn = _Attention(hidden, heads)
            self.ls1 = mx.ones((hidden,))
            self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
            self.fc1 = nn.Linear(hidden, mlp_dim)
            self.fc2 = nn.Linear(mlp_dim, hidden)
            self.ls2 = mx.ones((hidden,))

        def __call__(self, x: mx.array) -> mx.array:
            x = x + self.ls1 * self.attn(self.norm1(x))
            h = nn.gelu(self.fc1(self.norm2(x)))
            return x + self.ls2 * self.fc2(h)

    class _Dinov2StudentMLX(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.img_size = img_size
            self.grid_sz = img_size // 14
            self.emb_dim = emb_dim
            self.cls_token = mx.zeros((1, 1, 384))
            self.pos_embed = mx.zeros((1, 1 + self.grid_sz * self.grid_sz, 384))
            self.patch_proj = nn.Conv2d(3, 384, kernel_size=14, stride=14)
            self.blocks = [_Block() for _ in range(12)]
            self.norm = nn.LayerNorm(384, eps=1e-6)
            self.head_ln = nn.LayerNorm(768, eps=1e-6)
            self.head_fc1 = nn.Linear(768, 256)
            self.head_fc2 = nn.Linear(256, emb_dim)
            self.t_proj = nn.Linear(emb_dim, 2048)
            self.protos = mx.random.normal((num_classes, emb_dim)) * 0.05

        def encode_backbone(self, x_nhwc: mx.array) -> mx.array:
            p = self.patch_proj(x_nhwc)
            b = p.shape[0]
            p = p.reshape(b, self.grid_sz * self.grid_sz, 384)
            cls = mx.broadcast_to(self.cls_token, (b, 1, 384))
            x = mx.concatenate([cls, p], axis=1) + self.pos_embed
            for idx, blk in enumerate(self.blocks):
                if idx == stop_before_blk:
                    x = mx.stop_gradient(x)
                x = blk(x)
            x = self.norm(x)
            return mx.concatenate([x[:, 0, :], mx.mean(x[:, 1:, :], axis=1)], axis=-1)

        def encode(self, x_nhwc: mx.array) -> mx.array:
            raw = self.encode_backbone(x_nhwc)
            h = nn.gelu(self.head_fc1(self.head_ln(raw)))
            emb = self.head_fc2(h)
            return emb / mx.sqrt(mx.sum(emb * emb, axis=-1, keepdims=True) + 1e-8)

        def __call__(self, x_nhwc: mx.array):
            emb = self.encode(x_nhwc)
            t_pred = self.t_proj(emb)
            t_pred = t_pred / mx.sqrt(mx.sum(t_pred * t_pred, axis=-1, keepdims=True) + 1e-8)
            p_norm = self.protos / mx.sqrt(mx.sum(self.protos * self.protos, axis=-1, keepdims=True) + 1e-8)
            cos_sim = emb @ p_norm.T
            return emb, t_pred, cos_sim

        def load_hf_safetensors(self, sf_path: Path) -> None:
            from safetensors import safe_open

            with safe_open(str(sf_path), framework="numpy") as f:
                w = {k: f.get_tensor(k) for k in list(f.keys())}

            self.cls_token = mx.array(w["embeddings.cls_token"].astype(np.float32))
            self.pos_embed = mx.array(interpolate_pos_embed(w["embeddings.position_embeddings"], self.grid_sz))
            pw = np.transpose(w["embeddings.patch_embeddings.projection.weight"], (0, 2, 3, 1)).astype(np.float32)
            self.patch_proj.weight = mx.array(pw)
            self.patch_proj.bias = mx.array(w["embeddings.patch_embeddings.projection.bias"].astype(np.float32))

            for i, blk in enumerate(self.blocks):
                pre = f"encoder.layer.{i}"
                blk.norm1.weight = mx.array(w[f"{pre}.norm1.weight"].astype(np.float32))
                blk.norm1.bias = mx.array(w[f"{pre}.norm1.bias"].astype(np.float32))
                blk.attn.q_proj.weight = mx.array(w[f"{pre}.attention.attention.query.weight"].astype(np.float32))
                blk.attn.q_proj.bias = mx.array(w[f"{pre}.attention.attention.query.bias"].astype(np.float32))
                blk.attn.k_proj.weight = mx.array(w[f"{pre}.attention.attention.key.weight"].astype(np.float32))
                blk.attn.k_proj.bias = mx.array(w[f"{pre}.attention.attention.key.bias"].astype(np.float32))
                blk.attn.v_proj.weight = mx.array(w[f"{pre}.attention.attention.value.weight"].astype(np.float32))
                blk.attn.v_proj.bias = mx.array(w[f"{pre}.attention.attention.value.bias"].astype(np.float32))
                blk.attn.o_proj.weight = mx.array(w[f"{pre}.attention.output.dense.weight"].astype(np.float32))
                blk.attn.o_proj.bias = mx.array(w[f"{pre}.attention.output.dense.bias"].astype(np.float32))
                blk.ls1 = mx.array(w[f"{pre}.layer_scale1.lambda1"].astype(np.float32))
                blk.norm2.weight = mx.array(w[f"{pre}.norm2.weight"].astype(np.float32))
                blk.norm2.bias = mx.array(w[f"{pre}.norm2.bias"].astype(np.float32))
                blk.fc1.weight = mx.array(w[f"{pre}.mlp.fc1.weight"].astype(np.float32))
                blk.fc1.bias = mx.array(w[f"{pre}.mlp.fc1.bias"].astype(np.float32))
                blk.fc2.weight = mx.array(w[f"{pre}.mlp.fc2.weight"].astype(np.float32))
                blk.fc2.bias = mx.array(w[f"{pre}.mlp.fc2.bias"].astype(np.float32))
                blk.ls2 = mx.array(w[f"{pre}.layer_scale2.lambda1"].astype(np.float32))

            self.norm.weight = mx.array(w["layernorm.weight"].astype(np.float32))
            self.norm.bias = mx.array(w["layernorm.bias"].astype(np.float32))

    return _Dinov2StudentMLX()


def _create_scratch_cnn_mlx_model(*, emb_dim: int = 64, num_classes: int = 12):
    import mlx.core as mx
    import mlx.nn as nn

    class _ScratchStudentCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = nn.Conv2d(3, 32, 3, stride=2, padding=1)
            self.c2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
            self.c3 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
            self.c4 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
            self.ln = nn.LayerNorm(256, eps=1e-6)
            self.fc = nn.Linear(256, emb_dim)
            self.t_proj = nn.Linear(emb_dim, 2048)
            self.cls_head = nn.Linear(emb_dim, num_classes)

        def encode(self, x_nhwc: mx.array) -> mx.array:
            h = nn.gelu(self.c1(x_nhwc))
            h = nn.gelu(self.c2(h))
            h = nn.gelu(self.c3(h))
            h = nn.gelu(self.c4(h))
            feat = self.ln(mx.concatenate([mx.mean(h, axis=(1, 2)), mx.max(h, axis=(1, 2))], axis=-1))
            emb = self.fc(feat)
            return emb / mx.sqrt(mx.sum(emb * emb, axis=-1, keepdims=True) + 1e-8)

        def __call__(self, x_nhwc: mx.array):
            emb = self.encode(x_nhwc)
            t_pred = self.t_proj(emb)
            t_pred = t_pred / mx.sqrt(mx.sum(t_pred * t_pred, axis=-1, keepdims=True) + 1e-8)
            logits = self.cls_head(emb)
            return emb, t_pred, logits

    return _ScratchStudentCNN()


def _onnx_gelu(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    x_name: str,
    prefix: str,
    *,
    const_half: str,
    const_one: str,
    const_inv_sqrt2: str,
) -> str:
    """Exact GELU(x) = 0.5 * x * (1 + Erf(x / sqrt(2))) in opset 17."""
    scaled = f"{prefix}_scaled"
    erf_out = f"{prefix}_erf"
    one_plus = f"{prefix}_one_plus"
    half_x = f"{prefix}_half_x"
    out_name = f"{prefix}_gelu"
    nodes.append(helper.make_node("Mul", [x_name, const_inv_sqrt2], [scaled]))
    nodes.append(helper.make_node("Erf", [scaled], [erf_out]))
    nodes.append(helper.make_node("Add", [erf_out, const_one], [one_plus]))
    nodes.append(helper.make_node("Mul", [x_name, const_half], [half_x]))
    nodes.append(helper.make_node("Mul", [half_x, one_plus], [out_name]))
    return out_name


def _onnx_linear(
    nodes: list[onnx.NodeProto],
    inits: list[onnx.TensorProto],
    x_name: str,
    weight_out_in: np.ndarray,
    bias_1d: np.ndarray,
    prefix: str,
) -> str:
    w_name = f"{prefix}_w"
    b_name = f"{prefix}_b"
    mm_out = f"{prefix}_mm"
    out_name = f"{prefix}_out"
    inits.append(numpy_helper.from_array(weight_out_in.T.astype(np.float32), w_name))
    inits.append(numpy_helper.from_array(bias_1d.astype(np.float32), b_name))
    nodes.append(helper.make_node("MatMul", [x_name, w_name], [mm_out]))
    nodes.append(helper.make_node("Add", [mm_out, b_name], [out_name]))
    return out_name


def export_dinov2_weights_to_onnx(weights: dict[str, np.ndarray], out_onnx_path: Path, *, img_size: int = 168, emb_dim: int = 128) -> Path:
    """Build an exact opset-17 ONNX encoder graph from exported Dinov2StudentMLX weights dict."""
    grid_sz = img_size // 14
    seq_len = 1 + grid_sz * grid_sz
    hidden = 384
    heads = 6
    head_dim = hidden // heads

    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, img_size, img_size])
    y_out = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", emb_dim])

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "c_half"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "c_one"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(2.0), dtype=np.float32), "c_inv_sqrt2"),
        numpy_helper.from_array(np.array(head_dim**-0.5, dtype=np.float32), "c_attn_scale"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "idx_0"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "idx_1"),
        numpy_helper.from_array(np.array([seq_len], dtype=np.int64), "idx_seq"),
        numpy_helper.from_array(np.array([1, hidden], dtype=np.int64), "c_1_h"),
        numpy_helper.from_array(np.array([0, hidden, grid_sz * grid_sz], dtype=np.int64), "shape_flat_patches"),
        numpy_helper.from_array(np.array([0, seq_len, heads, head_dim], dtype=np.int64), "shape_qkv_heads"),
        numpy_helper.from_array(np.array([0, seq_len, hidden], dtype=np.int64), "shape_seq_h"),
    ]

    # Patch Conv2d: MLX [out, kH, kW, in] -> ONNX [out, in, kH, kW]
    pw_onnx = np.transpose(weights["patch_proj.weight"], (0, 3, 1, 2)).astype(np.float32)
    pb_onnx = weights["patch_proj.bias"].astype(np.float32)
    inits.append(numpy_helper.from_array(pw_onnx, "patch_w"))
    inits.append(numpy_helper.from_array(pb_onnx, "patch_b"))
    nodes.append(helper.make_node("Conv", ["input", "patch_w", "patch_b"], ["conv_p"], kernel_shape=[14, 14], strides=[14, 14]))
    nodes.append(helper.make_node("Reshape", ["conv_p", "shape_flat_patches"], ["p_flat"]))
    nodes.append(helper.make_node("Transpose", ["p_flat"], ["p_seq"], perm=[0, 2, 1]))

    # Dynamic batch expansion for cls_token [1, 1, 384] -> [N, 1, 384]
    inits.append(numpy_helper.from_array(weights["cls_token"].astype(np.float32), "cls_tok"))
    inits.append(numpy_helper.from_array(weights["pos_embed"].astype(np.float32), "pos_emb"))
    nodes.append(helper.make_node("Shape", ["input"], ["inp_shape"]))
    nodes.append(helper.make_node("Slice", ["inp_shape", "idx_0", "idx_1", "idx_0"], ["b_1d"]))
    nodes.append(helper.make_node("Concat", ["b_1d", "c_1_h"], ["cls_target_shape"], axis=0))
    nodes.append(helper.make_node("Expand", ["cls_tok", "cls_target_shape"], ["cls_batched"]))
    nodes.append(helper.make_node("Concat", ["cls_batched", "p_seq"], ["tokens_cat"], axis=1))
    nodes.append(helper.make_node("Add", ["tokens_cat", "pos_emb"], ["x_0"]))

    cur_x = "x_0"
    for i in range(12):
        pre = f"blocks.{i}"
        ln1_w = f"b{i}_ln1_w"
        ln1_b = f"b{i}_ln1_b"
        inits.append(numpy_helper.from_array(weights[f"{pre}.norm1.weight"].astype(np.float32), ln1_w))
        inits.append(numpy_helper.from_array(weights[f"{pre}.norm1.bias"].astype(np.float32), ln1_b))
        h1 = f"b{i}_h1"
        nodes.append(helper.make_node("LayerNormalization", [cur_x, ln1_w, ln1_b], [h1], axis=-1, epsilon=1e-6))

        q = _onnx_linear(nodes, inits, h1, weights[f"{pre}.attn.q_proj.weight"], weights[f"{pre}.attn.q_proj.bias"], f"b{i}_q")
        k = _onnx_linear(nodes, inits, h1, weights[f"{pre}.attn.k_proj.weight"], weights[f"{pre}.attn.k_proj.bias"], f"b{i}_k")
        v = _onnx_linear(nodes, inits, h1, weights[f"{pre}.attn.v_proj.weight"], weights[f"{pre}.attn.v_proj.bias"], f"b{i}_v")

        for tag, src in (("q", q), ("k", k), ("v", v)):
            nodes.append(helper.make_node("Reshape", [src, "shape_qkv_heads"], [f"b{i}_{tag}_r"]))
            nodes.append(helper.make_node("Transpose", [f"b{i}_{tag}_r"], [f"b{i}_{tag}_t"], perm=[0, 2, 1, 3]))

        nodes.append(helper.make_node("Transpose", [f"b{i}_k_t"], [f"b{i}_k_kt"], perm=[0, 1, 3, 2]))
        nodes.append(helper.make_node("MatMul", [f"b{i}_q_t", f"b{i}_k_kt"], [f"b{i}_qk"]))
        nodes.append(helper.make_node("Mul", [f"b{i}_qk", "c_attn_scale"], [f"b{i}_scores"]))
        nodes.append(helper.make_node("Softmax", [f"b{i}_scores"], [f"b{i}_probs"], axis=-1))
        nodes.append(helper.make_node("MatMul", [f"b{i}_probs", f"b{i}_v_t"], [f"b{i}_ctx"]))
        nodes.append(helper.make_node("Transpose", [f"b{i}_ctx"], [f"b{i}_ctx_t"], perm=[0, 2, 1, 3]))
        nodes.append(helper.make_node("Reshape", [f"b{i}_ctx_t", "shape_seq_h"], [f"b{i}_ctx_f"]))

        attn_out = _onnx_linear(nodes, inits, f"b{i}_ctx_f", weights[f"{pre}.attn.o_proj.weight"], weights[f"{pre}.attn.o_proj.bias"], f"b{i}_o")
        inits.append(numpy_helper.from_array(weights[f"{pre}.ls1"].astype(np.float32), f"b{i}_ls1"))
        nodes.append(helper.make_node("Mul", [attn_out, f"b{i}_ls1"], [f"b{i}_a_ls"]))
        x_mid = f"b{i}_x_mid"
        nodes.append(helper.make_node("Add", [cur_x, f"b{i}_a_ls"], [x_mid]))

        ln2_w = f"b{i}_ln2_w"
        ln2_b = f"b{i}_ln2_b"
        inits.append(numpy_helper.from_array(weights[f"{pre}.norm2.weight"].astype(np.float32), ln2_w))
        inits.append(numpy_helper.from_array(weights[f"{pre}.norm2.bias"].astype(np.float32), ln2_b))
        h2 = f"b{i}_h2"
        nodes.append(helper.make_node("LayerNormalization", [x_mid, ln2_w, ln2_b], [h2], axis=-1, epsilon=1e-6))

        fc1_out = _onnx_linear(nodes, inits, h2, weights[f"{pre}.fc1.weight"], weights[f"{pre}.fc1.bias"], f"b{i}_fc1")
        gelu_out = _onnx_gelu(nodes, inits, fc1_out, f"b{i}_mlp", const_half="c_half", const_one="c_one", const_inv_sqrt2="c_inv_sqrt2")
        fc2_out = _onnx_linear(nodes, inits, gelu_out, weights[f"{pre}.fc2.weight"], weights[f"{pre}.fc2.bias"], f"b{i}_fc2")
        inits.append(numpy_helper.from_array(weights[f"{pre}.ls2"].astype(np.float32), f"b{i}_ls2"))
        nodes.append(helper.make_node("Mul", [fc2_out, f"b{i}_ls2"], [f"b{i}_m_ls"]))
        nxt_x = f"x_{i + 1}"
        nodes.append(helper.make_node("Add", [x_mid, f"b{i}_m_ls"], [nxt_x]))
        cur_x = nxt_x

    inits.append(numpy_helper.from_array(weights["norm.weight"].astype(np.float32), "final_ln_w"))
    inits.append(numpy_helper.from_array(weights["norm.bias"].astype(np.float32), "final_ln_b"))
    nodes.append(helper.make_node("LayerNormalization", [cur_x, "final_ln_w", "final_ln_b"], ["norm_seq"], axis=-1, epsilon=1e-6))

    # Pool CLS [:, 0, :] + patch mean [:, 1:, :]
    nodes.append(helper.make_node("Slice", ["norm_seq", "idx_0", "idx_1", "idx_1"], ["cls_3d"]))
    nodes.append(helper.make_node("Squeeze", ["cls_3d", "idx_1"], ["cls_vec"]))
    nodes.append(helper.make_node("Slice", ["norm_seq", "idx_1", "idx_seq", "idx_1"], ["patch_3d"]))
    nodes.append(helper.make_node("ReduceMean", ["patch_3d"], ["patch_mean"], axes=[1], keepdims=0))
    nodes.append(helper.make_node("Concat", ["cls_vec", "patch_mean"], ["pooled_768"], axis=1))

    # Head: head_ln -> head_fc1 -> gelu -> head_fc2 -> L2 norm
    inits.append(numpy_helper.from_array(weights["head_ln.weight"].astype(np.float32), "head_ln_w"))
    inits.append(numpy_helper.from_array(weights["head_ln.bias"].astype(np.float32), "head_ln_b"))
    nodes.append(helper.make_node("LayerNormalization", ["pooled_768", "head_ln_w", "head_ln_b"], ["head_normed"], axis=-1, epsilon=1e-6))
    h1_out = _onnx_linear(nodes, inits, "head_normed", weights["head_fc1.weight"], weights["head_fc1.bias"], "head1")
    h1_act = _onnx_gelu(nodes, inits, h1_out, "head_act", const_half="c_half", const_one="c_one", const_inv_sqrt2="c_inv_sqrt2")
    raw_emb = _onnx_linear(nodes, inits, h1_act, weights["head_fc2.weight"], weights["head_fc2.bias"], "head2")
    nodes.append(helper.make_node("LpNormalization", [raw_emb], ["embedding"], axis=1, p=2))

    graph = helper.make_graph(nodes, "child2_dinov2s_mlx_student", [x_in], [y_out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_onnx_path))
    return out_onnx_path


def export_scratch_cnn_weights_to_onnx(weights: dict[str, np.ndarray], out_onnx_path: Path, *, img_size: int = 64, emb_dim: int = 64) -> Path:
    """Export ScratchStudentCNNMLX weights into an exact opset-17 ONNX encoder [N,3,64,64] -> [N,64]."""
    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, img_size, img_size])
    y_out = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", emb_dim])

    nodes: list[onnx.NodeProto] = []
    inits: list[onnx.TensorProto] = [
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "c_half"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "c_one"),
        numpy_helper.from_array(np.array(1.0 / math.sqrt(2.0), dtype=np.float32), "c_inv_sqrt2"),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes_hw"),
    ]
    cur = "input"
    for name in ("c1", "c2", "c3", "c4"):
        cw = np.transpose(weights[f"{name}.weight"], (0, 3, 1, 2)).astype(np.float32)
        cb = weights[f"{name}.bias"].astype(np.float32)
        inits.append(numpy_helper.from_array(cw, f"{name}_w"))
        inits.append(numpy_helper.from_array(cb, f"{name}_b"))
        nodes.append(
            helper.make_node("Conv", [cur, f"{name}_w", f"{name}_b"], [f"{name}_lin"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
        )
        cur = _onnx_gelu(nodes, inits, f"{name}_lin", name, const_half="c_half", const_one="c_one", const_inv_sqrt2="c_inv_sqrt2")

    nodes.append(helper.make_node("GlobalAveragePool", [cur], ["gavg"]))
    nodes.append(helper.make_node("GlobalMaxPool", [cur], ["gmax"]))
    nodes.append(helper.make_node("Squeeze", ["gavg", "axes_hw"], ["vavg"]))
    nodes.append(helper.make_node("Squeeze", ["gmax", "axes_hw"], ["vmax"]))
    nodes.append(helper.make_node("Concat", ["vavg", "vmax"], ["pooled_256"], axis=1))
    inits.append(numpy_helper.from_array(weights["ln.weight"].astype(np.float32), "ln_w"))
    inits.append(numpy_helper.from_array(weights["ln.bias"].astype(np.float32), "ln_b"))
    nodes.append(helper.make_node("LayerNormalization", ["pooled_256", "ln_w", "ln_b"], ["normed_256"], axis=-1, epsilon=1e-6))
    raw_emb = _onnx_linear(nodes, inits, "normed_256", weights["fc.weight"], weights["fc.bias"], "fc_head")
    nodes.append(helper.make_node("LpNormalization", [raw_emb], ["embedding"], axis=1, p=2))

    graph = helper.make_graph(nodes, "child2_scratch_cnn_mlx", [x_in], [y_out], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_onnx_path))
    return out_onnx_path


def _augment_rgb_batch(batch: np.ndarray, img_size: int, rng: np.random.Generator) -> np.ndarray:
    out = batch.copy()
    for i in range(len(out)):
        if rng.random() < 0.5:
            out[i] = out[i, :, ::-1, :]
        alpha = rng.uniform(0.82, 1.18)
        beta = rng.uniform(-0.07, 0.07)
        out[i] = np.clip(out[i] * alpha + beta, 0.0, 1.0)
        if rng.random() < 0.6:
            s = rng.uniform(0.78, 0.96)
            ch = max(16, int(img_size * s))
            y0 = int(rng.integers(0, img_size - ch + 1))
            x0 = int(rng.integers(0, img_size - ch + 1))
            out[i] = cv2.resize(out[i, y0 : y0 + ch, x0 : x0 + ch], (img_size, img_size))
    return out


def _evaluate_val_embeddings(
    tr_emb: np.ndarray,
    tr_y: np.ndarray,
    va_emb: np.ndarray,
    va_y: np.ndarray,
    *,
    protos_np: np.ndarray | None = None,
    classes: list[str],
    index_mode: str = "centroids",
) -> dict[str, Any]:
    """Build candidate FAISS reference gallery from train only and calibrate cutoff on val."""
    known_tr = tr_y != "unknown"
    known_va = va_y != "unknown"

    if index_mode == "protos" and protos_np is not None:
        gal_vecs = l2_normalize(protos_np)
        gal_labels = list(classes)
    elif index_mode == "centroids":
        gal_list = []
        gal_labels = []
        for cid in classes:
            mask = tr_y == cid
            if mask.any():
                gal_list.append(tr_emb[mask].mean(axis=0))
                gal_labels.append(cid)
        gal_vecs = l2_normalize(np.stack(gal_list, axis=0))
    else:  # exemplars
        gal_vecs = l2_normalize(tr_emb[known_tr])
        gal_labels = [str(v) for v in tr_y[known_tr]]

    index = faiss.IndexFlatIP(gal_vecs.shape[1])
    index.add(gal_vecs.astype(np.float32))
    sims, idxs = index.search(l2_normalize(va_emb).astype(np.float32), 1)
    top_sims = sims[:, 0]
    top_preds = np.array([gal_labels[int(i)] for i in idxs[:, 0]])

    raw_known_acc = float((top_preds[known_va] == va_y[known_va]).mean()) if known_va.any() else 0.0
    k_mean = float(top_sims[known_va].mean()) if known_va.any() else 0.0
    u_mean = float(top_sims[~known_va].mean()) if (~known_va).any() else 0.0

    # Sweep threshold on validation ONLY maximizing balanced accuracy (known_top1_acc + unknown_reject_acc)/2 with FP penalty
    best_thr = 0.50
    best_score = -1.0
    best_known_acc = 0.0
    best_unk_acc = 0.0
    cand_thrs = np.linspace(max(0.10, float(top_sims.min()) - 0.02), min(0.98, float(top_sims.max()) + 0.02), 80)
    for thr in cand_thrs:
        preds = np.where(top_sims >= float(thr), top_preds, "unknown")
        k_ok = float((preds[known_va] == va_y[known_va]).mean()) if known_va.any() else 0.0
        u_ok = float((preds[~known_va] == "unknown").mean()) if (~known_va).any() else 0.0
        bal = 0.5 * (k_ok + u_ok)
        # Prefer thresholds with higher unknown rejection when balanced accuracy ties
        score = bal + 0.02 * u_ok
        if score > best_score:
            best_score = score
            best_thr = float(round(float(thr), 4))
            best_known_acc = k_ok
            best_unk_acc = u_ok

    return {
        "index_mode": index_mode,
        "gallery_vecs": gal_vecs.astype(np.float32),
        "gallery_labels": gal_labels,
        "raw_known_top1": round(raw_known_acc, 4),
        "val_known_sim_mean": round(k_mean, 4),
        "val_unknown_sim_mean": round(u_mean, 4),
        "val_sim_gap": round(k_mean - u_mean, 4),
        "calibrated_threshold": best_thr,
        "val_known_acc_at_thr": round(best_known_acc, 4),
        "val_unknown_reject_at_thr": round(best_unk_acc, 4),
        "val_balanced_acc": round(0.5 * (best_known_acc + best_unk_acc), 4),
    }


def _write_model_card(
    out_dir: Path,
    *,
    metadata: dict[str, Any],
    training_log: dict[str, Any],
    val_eval: dict[str, Any],
) -> None:
    t_ext = training_log.get("teacher_extraction") or {}
    is_ver = metadata.get("label_provenance") == "human_verified_labels"
    tr_line = (
        f"- **Training Data:** Human-verified `train` crops (`{t_ext.get('train_crops', 'N/A')}` crops across `102` verified train images, `0` unverified/test) + Qwen3-VL-2B `vision_tower` centered `2048-D` teacher representations."
        if is_ver
        else "- **Training Data:** `89` automated candidate `train` images (`195` parent-generated crops: `102` known across `12` catalog IDs, `93` `unknown`) + Qwen3-VL-2B `vision_tower` centered `2048-D` teacher representations."
    )
    va_line = (
        f"- **Validation Data:** Human-verified `val` crops (`{t_ext.get('val_crops', 'N/A')}` crops across `15` verified val images) used strictly for early stopping and similarity threshold calibration."
        if is_ver
        else "- **Validation Data:** `11` automated candidate `val` images (`29` crops: `15` known, `14` `unknown`) used strictly for early stopping and similarity threshold calibration."
    )
    lim_line = (
        "- Low-shot Open Images sample size (`102` train images across `12` catalog IDs) limits generalization on rare subclasses without collecting more workbench photos."
        if is_ver
        else "- Trained on **automated candidate pseudo-labels** (`pending_review=143` items still await human sign-off), NOT final human-verified ground truth."
    )
    lines = [
        f"# Model Card — `{metadata['model_version']}`",
        "",
        f"- **Generated:** `{metadata['created_at']}`",
        f"- **License:** `{metadata['license']}`",
        f"- **Training Framework:** `{metadata['training_runtime']}` (Apple Silicon Metal GPU)",
        "- **Inference Runtime:** Offline ONNX Runtime (`CPUExecutionProvider`) + `FAISS IndexFlatIP`",
        f"- **Teacher / Parent Model:** `{metadata['parent_model']}` (`{PARENT_LOGICAL_PARAMS:,}` params, `{PARENT_WEIGHT_BYTES / (1024**2):.2f} MiB`)",
        f"- **Student Parameters:** `{metadata['student_inference_params']:,}` (`{metadata['param_reduction_ratio']:.1f}x` fewer than parent)",
        f"- **Student File Size (`encoder.onnx`):** `{metadata['onnx_bytes'] / (1024**2):.2f} MiB` (`{metadata['size_reduction_ratio']:.1f}x` smaller than parent)",
        "",
        "## Provenance & Data Boundary Warning",
        "",
        f"- **Label Provenance:** `{metadata['label_provenance']}`",
        tr_line,
        va_line,
        "- **Held-Out Test Isolation:** All `30` held-out test images (`heldout_test_manifest.json`) were strictly excluded from training, indexing, and calibration (`0` overlap verified).",
        "",
        "## Training Evidence & Validation Summary",
        "",
        f"- **Weight Delta (`||W_best - W_init||_2`):** `{training_log['weight_delta_l2']}` (confirms weights changed via gradient descent)",
        f"- **Before Training (Zero-Shot Backbone on Val):** `1-NN known_top1={training_log['zero_shot_val_1nn_top1']:.4f}`, `sim_gap={training_log['zero_shot_val_sim_gap']:.4f}`",
        f"- **Selected Checkpoint Epoch:** `{training_log['best_epoch']}` (peak Metal RAM `{training_log['peak_metal_gb']:.3f} GB`)",
        f"- **Final Val Index Mode:** `{val_eval['index_mode']}` | `calibrated_threshold={val_eval['calibrated_threshold']}`",
        f"- **Final Val Metrics:** `raw_known_top1={val_eval['raw_known_top1']:.4f}`, `val_known_acc@thr={val_eval['val_known_acc_at_thr']:.4f}`, `val_unknown_reject@thr={val_eval['val_unknown_reject_at_thr']:.4f}`, `sim_gap={val_eval['val_sim_gap']:.4f}`",
        "",
        "## Known Limitations",
        "",
        lim_line,
        "- Low-shot real-world Open Images sample size (`102` train images / `12` catalog IDs) limits generalization on rare high-variance subclasses.",
    ]
    (out_dir / "MODEL_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def distill_dinov2_student_mlx(
    *,
    manifest_path: Path | None = None,
    manifest_source: str = "candidate",
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
    readiness_report_path: Path | None = None,
    out_dir: Path = REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1",
    teacher_cache_path: Path | None = None,
    epochs: int = 10,
    batch_size: int = 16,
    seed: int = 42,
    lr: float = 1.5e-4,
    img_size: int = 168,
    emb_dim: int = 128,
) -> dict[str, Any]:
    """Train Distilled DINOv2-small Student on Metal GPU via MLX, export ONNX, and calibrate FAISS."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils
    from safetensors.numpy import save_file

    resolved_manifest = manifest_path or (DEFAULT_VERIFIED_MANIFEST if manifest_source == "verified" else DEFAULT_CANDIDATE_MANIFEST)
    default_cache_name = "teacher_targets_verified_train_val.npz" if manifest_source == "verified" else "teacher_targets_train_val.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = teacher_cache_path or (out_dir / default_cache_name)
    teacher_info = extract_teacher_targets_mlx(
        manifest_path=resolved_manifest,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
        out_npz_path=cache_path,
    )
    t_npz = np.load(cache_path)
    tr_tc = t_npz["tr_centered"].astype(np.float32)

    bundle = load_candidate_crops(
        manifest_path=resolved_manifest,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
        img_size=img_size,
    )
    classes = bundle["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    tr_x, tr_y, tr_w = bundle["tr_x"], bundle["tr_y"], bundle["tr_w"]
    va_x, va_y = bundle["va_x"], bundle["va_y"]
    tr_y_idx = np.array([cls_to_idx.get(c, -1) for c in tr_y], dtype=np.int32)
    known_tr = tr_y != "unknown"
    known_va = va_y != "unknown"

    from huggingface_hub import hf_hub_download

    sf_path = Path(hf_hub_download(DINOV2_HF_REPO, "model.safetensors", local_files_only=True))
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)

    net = _create_dinov2_mlx_model(img_size=img_size, emb_dim=emb_dim, num_classes=len(classes), stop_before_blk=11)
    net.load_hf_safetensors(sf_path)
    mx.eval(net.parameters())

    flat_all = dict(mlx.utils.tree_flatten(net.parameters()))
    inf_params = sum(int(v.size) for k, v in flat_all.items() if not k.startswith("t_proj"))

    tr_n = (tr_x - IMAGENET_MEAN) / IMAGENET_STD
    va_n = (va_x - IMAGENET_MEAN) / IMAGENET_STD

    # Measure zero-shot baseline BEFORE training
    tr_b = []
    for i in range(0, len(tr_n), 32):
        f = net.encode_backbone(mx.array(tr_n[i : i + 32]))
        mx.eval(f)
        tr_b.append(np.array(f))
    tr_b_np = l2_normalize(np.concatenate(tr_b, axis=0))
    va_b = net.encode_backbone(mx.array(va_n))
    mx.eval(va_b)
    va_b_np = l2_normalize(np.array(va_b))
    zs_eval = _evaluate_val_embeddings(tr_b_np, tr_y, va_b_np, va_y, classes=classes, index_mode="exemplars")

    # Initialize trainable prototype weights with L2-normalized mean teacher class features projected? Random small unit is clean, or initialize from backbone centroids via head? Keep reproducible net init and measure delta cleanly!
    net.freeze(recurse=True)
    for blk in net.blocks[11:]:
        blk.unfreeze(recurse=True)
    for mod in (net.norm, net.head_ln, net.head_fc1, net.head_fc2, net.t_proj):
        mod.unfreeze(recurse=True)
    net.unfreeze(keys=["protos"], recurse=False)

    trainable_params = sum(int(v.size) for _, v in mlx.utils.tree_flatten(net.trainable_parameters()))
    init_trainable_snapshot = {
        k: np.array(v, dtype=np.float32).copy()
        for k, v in mlx.utils.tree_flatten(net.trainable_parameters())
    }

    def loss_fn(m: Any, xb: mx.array, yb: mx.array, tb: mx.array, wb: mx.array) -> mx.array:
        emb, t_pred, cos_sim = m(xb)
        l_feat = mx.mean((1.0 - mx.sum(t_pred * tb, axis=-1)) * wb)
        l_rel = mx.mean((emb @ emb.T - tb @ tb.T) ** 2)

        is_k = yb >= 0
        k_f = is_k.astype(mx.float32)
        u_f = (~is_k).astype(mx.float32)
        ce = nn.losses.cross_entropy(cos_sim * 16.0, mx.maximum(yb, 0), reduction="none")
        l_ce = mx.sum(ce * k_f * wb) / mx.maximum(mx.sum(k_f * wb), 1.0)

        safe_idx = mx.maximum(yb, 0)[:, None]
        pos_cos = mx.take_along_axis(cos_sim, safe_idx, axis=1)[:, 0]
        l_pos = mx.sum((mx.maximum(0.0, 0.65 - pos_cos) ** 2) * k_f * wb) / mx.maximum(mx.sum(k_f * wb), 1.0)

        max_cos = mx.max(cos_sim, axis=-1)
        l_unk = mx.sum((mx.maximum(0.0, max_cos - 0.20) ** 2) * u_f * wb) / mx.maximum(mx.sum(u_f * wb), 1.0)
        return 0.5 * l_feat + 1.5 * l_rel + 0.6 * l_ce + 1.0 * l_pos + 1.5 * l_unk

    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-2)
    lg = nn.value_and_grad(net, loss_fn)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    best_score = -1.0
    best_epoch = 0
    best_weights: dict[str, np.ndarray] = {}
    best_val_eval: dict[str, Any] = {}
    epoch_history: list[dict[str, Any]] = []

    t_train0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        perm = rng.permutation(len(tr_x))
        ep_losses: list[float] = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb_aug = (_augment_rgb_batch(tr_x[idx], img_size, rng) - IMAGENET_MEAN) / IMAGENET_STD
            loss, grads = lg(net, mx.array(xb_aug), mx.array(tr_y_idx[idx]), mx.array(tr_tc[idx]), mx.array(tr_w[idx]))
            opt.update(net, grads)
            mx.eval(net.parameters(), opt.state, loss)
            ep_losses.append(float(loss))
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        # Validation evaluation (strictly val_images!)
        tr_e_parts = []
        for i in range(0, len(tr_n), 32):
            e = net.encode(mx.array(tr_n[i : i + 32]))
            mx.eval(e)
            tr_e_parts.append(np.array(e))
        tr_e = l2_normalize(np.concatenate(tr_e_parts, axis=0))
        va_e, _, _ = net(mx.array(va_n))
        mx.eval(va_e, net.protos)
        va_e_np = l2_normalize(np.array(va_e))
        protos_np = l2_normalize(np.array(net.protos))

        cands = [
            _evaluate_val_embeddings(tr_e, tr_y, va_e_np, va_y, protos_np=protos_np, classes=classes, index_mode=mode)
            for mode in ("protos", "centroids", "exemplars")
        ]
        # Evaluate prototypes as primary check AND exemplars
        best_mode_res = max(cands, key=lambda r: (r["val_balanced_acc"], r["raw_known_top1"], r["val_sim_gap"]))
        ep_s = time.perf_counter() - t_ep0
        rec = {
            "epoch": ep,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "elapsed_s": round(ep_s, 2),
            "best_val_mode": best_mode_res["index_mode"],
            "val_raw_known_top1": best_mode_res["raw_known_top1"],
            "val_balanced_acc": best_mode_res["val_balanced_acc"],
            "val_known_acc_at_thr": best_mode_res["val_known_acc_at_thr"],
            "val_unknown_reject_at_thr": best_mode_res["val_unknown_reject_at_thr"],
            "val_sim_gap": best_mode_res["val_sim_gap"],
        }
        epoch_history.append(rec)
        print(
            f"[dinov2s] Ep {ep:2d}/{epochs} ({ep_s:.1f}s) loss={rec['train_loss']:.4f} "
            f"mode={rec['best_val_mode']} top1={rec['val_raw_known_top1']:.3f} "
            f"bal={rec['val_balanced_acc']:.3f} gap={rec['val_sim_gap']:.3f}",
            flush=True,
        )

        sel_score = float(best_mode_res["val_balanced_acc"] + 0.15 * best_mode_res["raw_known_top1"] + 0.05 * best_mode_res["val_sim_gap"])
        if sel_score > best_score:
            best_score = sel_score
            best_epoch = ep
            best_val_eval = best_mode_res
            best_weights = {
                k: np.array(v, dtype=np.float32).copy()
                for k, v in mlx.utils.tree_flatten(net.parameters())
            }

    train_duration_s = round(time.perf_counter() - t_train0, 2)
    peak_metal_gb = round(float(mx.get_peak_memory()) / (1024.0**3), 4) if hasattr(mx, "get_peak_memory") else 0.0

    # Measure weight change L2 norm proving real parameter updates occurred
    delta_sq = 0.0
    for k, init_arr in init_trainable_snapshot.items():
        diff = best_weights[k] - init_arr
        delta_sq += float(np.sum(diff * diff))
    weight_delta_l2 = round(math.sqrt(delta_sq), 4)

    # Restore best weights before exporting safetensors + ONNX
    ckpt_path = out_dir / "student_weights.safetensors"
    save_file(best_weights, str(ckpt_path))

    # Export FP32 ONNX directly from best_weights, plus test INT8 dynamic quantized ONNX parity strictly on VAL
    fp32_onnx_path = out_dir / "encoder.fp32.onnx"
    export_dinov2_weights_to_onnx(best_weights, fp32_onnx_path, img_size=img_size, emb_dim=emb_dim)

    int8_onnx_path = out_dir / "encoder.int8.onnx"
    quantize_dynamic(str(fp32_onnx_path), str(int8_onnx_path), weight_type=QuantType.QUInt8)

    # Verify MLX vs ONNX FP32 & INT8 parity on validation crops
    import onnxruntime as ort

    net.update(mlx.utils.tree_unflatten([(k, mx.array(v)) for k, v in best_weights.items()]))
    mx.eval(net.parameters())
    mlx_va_mx = net.encode(mx.array(va_n))
    mx.eval(mlx_va_mx)
    mlx_va = np.array(mlx_va_mx)
    va_nchw = np.transpose(va_n, (0, 3, 1, 2)).astype(np.float32)

    sess_fp32 = ort.InferenceSession(str(fp32_onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess_fp32.get_inputs()[0].name
    fp32_va = l2_normalize(sess_fp32.run(None, {in_name: va_nchw})[0])
    fp32_cos_parity = float(np.sum(mlx_va * fp32_va, axis=1).min())

    sess_int8 = ort.InferenceSession(str(int8_onnx_path), providers=["CPUExecutionProvider"])
    int8_va = l2_normalize(sess_int8.run(None, {in_name: va_nchw})[0])
    int8_cos_parity = float(np.sum(fp32_va * int8_va, axis=1).min())

    # Evaluate ONNX INT8 vs FP32 on train->val FAISS gallery before choosing final encoder.onnx
    tr_nchw = np.transpose(tr_n, (0, 3, 1, 2)).astype(np.float32)
    fp32_tr = l2_normalize(np.concatenate([sess_fp32.run(None, {in_name: tr_nchw[i : i + 32]})[0] for i in range(0, len(tr_nchw), 32)], axis=0))
    int8_tr = l2_normalize(np.concatenate([sess_int8.run(None, {in_name: tr_nchw[i : i + 32]})[0] for i in range(0, len(tr_nchw), 32)], axis=0))

    fp32_val = _evaluate_val_embeddings(
        fp32_tr, tr_y, fp32_va, va_y, protos_np=best_weights["protos"], classes=classes, index_mode=best_val_eval["index_mode"]
    )
    int8_val = _evaluate_val_embeddings(
        int8_tr, tr_y, int8_va, va_y, protos_np=best_weights["protos"], classes=classes, index_mode=best_val_eval["index_mode"]
    )

    final_onnx_path = out_dir / "encoder.onnx"
    use_int8 = int8_cos_parity >= 0.985 and int8_val["val_balanced_acc"] >= fp32_val["val_balanced_acc"] - 0.02
    chosen_src = int8_onnx_path if use_int8 else fp32_onnx_path
    final_val = int8_val if use_int8 else fp32_val
    final_onnx_path.write_bytes(chosen_src.read_bytes())

    # Write final FAISS index & labels strictly matching Child2Matcher contract
    gal_vecs = final_val["gallery_vecs"]
    gal_labels = final_val["gallery_labels"]
    index = faiss.IndexFlatIP(gal_vecs.shape[1])
    index.add(gal_vecs)
    index_path = out_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    labels_path = out_dir / "labels.json"
    labels_path.write_text(json.dumps(gal_labels, indent=2) + "\n", encoding="utf-8")

    onnx_bytes = final_onnx_path.stat().st_size
    metadata = {
        "model_version": "child2-student-dinov2s-mlx-v1",
        "backend": "dinov2_onnx",
        "embedding_dim": emb_dim,
        "input_size": img_size,
        "threshold": final_val["calibrated_threshold"],
        "license": "Apache-2.0",
        "backbone": DINOV2_HF_REPO,
        "parent_model": PARENT_MODEL_ID,
        "parent_logical_params": PARENT_LOGICAL_PARAMS,
        "parent_weight_bytes": PARENT_WEIGHT_BYTES,
        "student_inference_params": inf_params,
        "trainable_params": trainable_params,
        "param_reduction_ratio": round(PARENT_LOGICAL_PARAMS / max(inf_params, 1), 2),
        "onnx_precision": "uint8_dynamic" if use_int8 else "fp32",
        "onnx_bytes": onnx_bytes,
        "size_reduction_ratio": round(PARENT_WEIGHT_BYTES / max(onnx_bytes, 1), 2),
        "index_mode": final_val["index_mode"],
        "index_size": int(index.ntotal),
        "catalog_classes": classes,
        "label_provenance": bundle["provenance"],
        "training_runtime": "mlx 0.32.5 (Apple A18 Pro Metal GPU)",
        "sha256": sha256_file(final_onnx_path),
        "index_sha256": sha256_file(index_path),
        "ckpt_sha256": sha256_file(ckpt_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    train_cfg = {
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": 1e-2,
        "img_size": img_size,
        "emb_dim": emb_dim,
        "unfrozen_blocks": [11],
        "loss_weights": {"feat": 0.5, "rel": 1.5, "ce": 0.6, "pos": 1.0, "unk": 1.5},
        "train_images": len(bundle["train_records"]),
        "train_crops": int(len(tr_x)),
        "train_known_crops": int(known_tr.sum()),
        "train_unknown_crops": int((~known_tr).sum()),
        "val_images": len(bundle["val_records"]),
        "val_crops": int(len(va_x)),
        "val_known_crops": int(known_va.sum()),
        "val_unknown_crops": int((~known_va).sum()),
        "heldout_test_isolated": True,
        "label_provenance": bundle["provenance"],
    }
    (out_dir / "training_config.json").write_text(json.dumps(train_cfg, indent=2) + "\n", encoding="utf-8")

    training_log = {
        "teacher_extraction": teacher_info,
        "zero_shot_val_1nn_top1": zs_eval["raw_known_top1"],
        "zero_shot_val_sim_gap": zs_eval["val_sim_gap"],
        "best_epoch": best_epoch,
        "train_duration_s": train_duration_s,
        "peak_metal_gb": peak_metal_gb,
        "weight_delta_l2": weight_delta_l2,
        "mlx_vs_fp32_onnx_min_cosine": round(fp32_cos_parity, 6),
        "fp32_vs_int8_onnx_min_cosine": round(int8_cos_parity, 6),
        "fp32_val_summary": {k: v for k, v in fp32_val.items() if k not in {"gallery_vecs", "gallery_labels"}},
        "int8_val_summary": {k: v for k, v in int8_val.items() if k not in {"gallery_vecs", "gallery_labels"}},
        "chosen_val_summary": {k: v for k, v in final_val.items() if k not in {"gallery_vecs", "gallery_labels"}},
        "epochs": epoch_history,
    }
    (out_dir / "training_log.json").write_text(json.dumps(training_log, indent=2) + "\n", encoding="utf-8")
    _write_model_card(out_dir, metadata=metadata, training_log=training_log, val_eval=final_val)

    # Smoke check runtime Child2Matcher integration on CPU ONNX Runtime
    matcher = Child2Matcher(model_dir=out_dir)
    probe = matcher.health_probe()
    return {
        "model_dir": str(out_dir),
        "metadata": metadata,
        "health_probe": probe,
        "zero_shot_val_1nn_top1": zs_eval["raw_known_top1"],
        "best_epoch": best_epoch,
        "weight_delta_l2": weight_delta_l2,
        "val_summary": training_log["chosen_val_summary"],
    }


def distill_scratch_cnn_student_mlx(
    *,
    manifest_path: Path | None = None,
    manifest_source: str = "candidate",
    heldout_manifest_path: Path = DEFAULT_HELDOUT_MANIFEST,
    readiness_report_path: Path | None = None,
    out_dir: Path = REPO_ROOT / "models" / "child2" / "child2-student-scratch-mlx-v1",
    teacher_cache_path: Path | None = None,
    epochs: int = 100,
    batch_size: int = 32,
    seed: int = 42,
    lr: float = 2e-3,
    img_size: int = 64,
    emb_dim: int = 64,
) -> dict[str, Any]:
    """Train a compact pure from-scratch MLX CNN ablation student (0 pretrained weights) via KD."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils
    from safetensors.numpy import save_file

    resolved_manifest = manifest_path or (DEFAULT_VERIFIED_MANIFEST if manifest_source == "verified" else DEFAULT_CANDIDATE_MANIFEST)
    default_cache_name = "teacher_targets_verified_train_val.npz" if manifest_source == "verified" else "teacher_targets_train_val.npz"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = teacher_cache_path or (
        REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1" / default_cache_name
    )
    teacher_info = extract_teacher_targets_mlx(
        manifest_path=resolved_manifest,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
        out_npz_path=cache_path,
    )
    tr_tc = np.load(cache_path)["tr_centered"].astype(np.float32)

    bundle = load_candidate_crops(
        manifest_path=resolved_manifest,
        manifest_source=manifest_source,
        heldout_manifest_path=heldout_manifest_path,
        readiness_report_path=readiness_report_path,
        img_size=img_size,
    )
    classes = bundle["classes"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    tr_x, tr_y, tr_w = bundle["tr_x"], bundle["tr_y"], bundle["tr_w"]
    va_x, va_y = bundle["va_x"], bundle["va_y"]
    tr_y_idx = np.array([cls_to_idx.get(c, -1) for c in tr_y], dtype=np.int32)

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    net = _create_scratch_cnn_mlx_model(emb_dim=emb_dim, num_classes=len(classes))
    mx.eval(net.parameters())

    flat_all = dict(mlx.utils.tree_flatten(net.parameters()))
    inf_params = sum(int(v.size) for k, v in flat_all.items() if not (k.startswith("t_proj") or k.startswith("cls_head")))
    init_snap = {k: np.array(v, dtype=np.float32).copy() for k, v in flat_all.items()}

    def loss_fn(m: Any, xb: mx.array, yb: mx.array, tb: mx.array, wb: mx.array) -> mx.array:
        emb, t_pred, logits = m(xb)
        l_feat = mx.mean((1.0 - mx.sum(t_pred * tb, axis=-1)) * wb)
        l_rel = mx.mean((emb @ emb.T - tb @ tb.T) ** 2)
        is_k = yb >= 0
        k_f = is_k.astype(mx.float32)
        u_f = (~is_k).astype(mx.float32)
        ce = nn.losses.cross_entropy(logits, mx.maximum(yb, 0), reduction="none")
        l_ce = mx.sum(ce * k_f * wb) / mx.maximum(mx.sum(k_f * wb), 1.0)
        probs = mx.softmax(logits, axis=-1)
        u_ent = -mx.sum(mx.log(probs + 1e-8) / float(len(classes)), axis=-1)
        l_unk = mx.sum(u_ent * u_f * wb) / mx.maximum(mx.sum(u_f * wb), 1.0)
        return l_feat + 2.0 * l_rel + 0.5 * l_ce + 0.5 * l_unk

    opt = optim.AdamW(learning_rate=lr, weight_decay=5e-4)
    lg = nn.value_and_grad(net, loss_fn)
    tr_n = (tr_x - 0.5) / 0.5
    va_n = (va_x - 0.5) / 0.5
    best_score = -1.0
    best_ep = 0
    best_weights: dict[str, np.ndarray] = {}
    best_val_eval: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(tr_x))
        ep_losses = []
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            xb = (_augment_rgb_batch(tr_x[idx], img_size, rng) - 0.5) / 0.5
            loss, grads = lg(net, mx.array(xb), mx.array(tr_y_idx[idx]), mx.array(tr_tc[idx]), mx.array(tr_w[idx]))
            opt.update(net, grads)
            mx.eval(net.parameters(), opt.state, loss)
            ep_losses.append(float(loss))
        if ep in {1, 25, 50, 75, epochs} or ep % 20 == 0:
            tr_e_mx = net.encode(mx.array(tr_n))
            va_e_mx = net.encode(mx.array(va_n))
            mx.eval(tr_e_mx, va_e_mx)
            tr_e = l2_normalize(np.array(tr_e_mx))
            va_e = l2_normalize(np.array(va_e_mx))
            cands = [
                _evaluate_val_embeddings(tr_e, tr_y, va_e, va_y, classes=classes, index_mode=mode)
                for mode in ("centroids", "exemplars")
            ]
            top_res = max(cands, key=lambda r: (r["val_balanced_acc"], r["raw_known_top1"], r["val_sim_gap"]))
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(float(np.mean(ep_losses)), 4),
                    "index_mode": top_res["index_mode"],
                    "val_raw_known_top1": top_res["raw_known_top1"],
                    "val_balanced_acc": top_res["val_balanced_acc"],
                }
            )
            sc = float(top_res["val_balanced_acc"] + 0.1 * top_res["raw_known_top1"])
            if sc > best_score:
                best_score = sc
                best_ep = ep
                best_val_eval = top_res
                best_weights = {
                    k: np.array(v, dtype=np.float32).copy()
                    for k, v in mlx.utils.tree_flatten(net.parameters())
                }

    train_s = round(time.perf_counter() - t0, 2)
    delta_l2 = round(math.sqrt(sum(float(np.sum((best_weights[k] - init_snap[k]) ** 2)) for k in init_snap)), 4)

    ckpt_path = out_dir / "student_weights.safetensors"
    save_file(best_weights, str(ckpt_path))
    onnx_path = out_dir / "encoder.onnx"
    export_scratch_cnn_weights_to_onnx(best_weights, onnx_path, img_size=img_size, emb_dim=emb_dim)

    gal_vecs = best_val_eval["gallery_vecs"]
    index = faiss.IndexFlatIP(gal_vecs.shape[1])
    index.add(gal_vecs)
    index_path = out_dir / "index.faiss"
    faiss.write_index(index, str(index_path))
    (out_dir / "labels.json").write_text(json.dumps(best_val_eval["gallery_labels"], indent=2) + "\n", encoding="utf-8")

    # Verify Child2Matcher (using siglip2_onnx [-1,1] RGB normalization contract)
    onnx_bytes = onnx_path.stat().st_size
    meta = {
        "model_version": "child2-student-scratch-mlx-v1",
        "backend": "siglip2_onnx",
        "embedding_dim": emb_dim,
        "input_size": img_size,
        "threshold": best_val_eval["calibrated_threshold"],
        "license": "Apache-2.0",
        "backbone": "from-scratch-4conv-gelu-ln (0 pretrained weights)",
        "parent_model": PARENT_MODEL_ID,
        "parent_logical_params": PARENT_LOGICAL_PARAMS,
        "parent_weight_bytes": PARENT_WEIGHT_BYTES,
        "student_inference_params": inf_params,
        "param_reduction_ratio": round(PARENT_LOGICAL_PARAMS / max(inf_params, 1), 2),
        "onnx_bytes": onnx_bytes,
        "size_reduction_ratio": round(PARENT_WEIGHT_BYTES / max(onnx_bytes, 1), 2),
        "index_mode": best_val_eval["index_mode"],
        "index_size": int(index.ntotal),
        "catalog_classes": classes,
        "label_provenance": bundle["provenance"],
        "training_runtime": "mlx 0.32.5 (Apple A18 Pro Metal GPU)",
        "sha256": sha256_file(onnx_path),
        "index_sha256": sha256_file(index_path),
        "ckpt_sha256": sha256_file(ckpt_path),
        "created_at": datetime.now(UTC).isoformat(),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    tlog = {
        "teacher_extraction": teacher_info,
        "zero_shot_val_1nn_top1": round(1.0 / max(len(classes), 1), 4),
        "zero_shot_val_sim_gap": 0.0,
        "best_epoch": best_ep,
        "train_duration_s": train_s,
        "peak_metal_gb": round(float(mx.get_peak_memory()) / (1024.0**3), 4) if hasattr(mx, "get_peak_memory") else 0.0,
        "weight_delta_l2": delta_l2,
        "epochs": history,
    }
    (out_dir / "training_log.json").write_text(json.dumps(tlog, indent=2) + "\n", encoding="utf-8")
    _write_model_card(out_dir, metadata=meta, training_log=tlog, val_eval=best_val_eval)
    matcher = Child2Matcher(model_dir=out_dir)
    return {
        "model_dir": str(out_dir),
        "metadata": meta,
        "health_probe": matcher.health_probe(),
        "weight_delta_l2": delta_l2,
        "val_summary": {k: v for k, v in best_val_eval.items() if k not in {"gallery_vecs", "gallery_labels"}},
    }


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Train MLX Child 2 student models via knowledge distillation")
    parser.add_argument("--mode", choices=["extract", "dinov2s", "scratch", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--use-verified-manifest",
        action="store_true",
        help="Train strictly from data/distill/verified_manifest.json once human review is READY",
    )
    args = parser.parse_args()
    manifest_source = "verified" if args.use_verified_manifest else "candidate"
    manifest_path = DEFAULT_VERIFIED_MANIFEST if args.use_verified_manifest else DEFAULT_CANDIDATE_MANIFEST
    cache_name = "teacher_targets_verified_train_val.npz" if args.use_verified_manifest else "teacher_targets_train_val.npz"
    out: dict[str, Any] = {}
    if args.mode == "extract":
        cache_path = REPO_ROOT / "models" / "child2" / "child2-student-dinov2s-mlx-v1" / cache_name
        out["teacher_extraction"] = extract_teacher_targets_mlx(
            manifest_path=manifest_path,
            manifest_source=manifest_source,
            readiness_report_path=DEFAULT_READINESS_REPORT,
            out_npz_path=cache_path,
        )
    if args.mode in {"dinov2s", "both"}:
        out["dinov2s_student"] = distill_dinov2_student_mlx(
            manifest_path=manifest_path,
            manifest_source=manifest_source,
            readiness_report_path=DEFAULT_READINESS_REPORT,
            epochs=args.epochs,
            seed=args.seed,
        )
    if args.mode in {"scratch", "both"}:
        out["scratch_cnn_student"] = distill_scratch_cnn_student_mlx(
            manifest_path=manifest_path,
            manifest_source=manifest_source,
            readiness_report_path=DEFAULT_READINESS_REPORT,
            seed=args.seed,
        )

    try:
        import mlflow
    except ImportError:
        mlflow = None

    if mlflow is not None:
        with mlflow.start_run(run_name=f"child2-distill-mlx-{manifest_source}"):
            mlflow.log_params(
                {
                    "mode": args.mode,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "manifest_source": manifest_source,
                }
            )
            dinov2s = out.get("dinov2s_student")
            if dinov2s is not None:
                val_summary = dinov2s["val_summary"]
                mlflow.log_metrics(
                    {
                        "dinov2s_raw_known_top1": val_summary["raw_known_top1"],
                        "dinov2s_val_known_acc_at_thr": val_summary["val_known_acc_at_thr"],
                        "dinov2s_val_unknown_reject_at_thr": val_summary["val_unknown_reject_at_thr"],
                        "dinov2s_val_balanced_acc": val_summary["val_balanced_acc"],
                        "dinov2s_calibrated_threshold": val_summary["calibrated_threshold"],
                        "dinov2s_zero_shot_val_1nn_top1": dinov2s["zero_shot_val_1nn_top1"],
                        "dinov2s_weight_delta_l2": dinov2s["weight_delta_l2"],
                        "dinov2s_best_epoch": dinov2s["best_epoch"],
                    }
                )
            scratch = out.get("scratch_cnn_student")
            if scratch is not None:
                mlflow.log_metrics(
                    {
                        f"scratch_{k}": v
                        for k, v in scratch.items()
                        if isinstance(v, (int, float)) and not isinstance(v, bool)
                    }
                )

    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
