"""Child 2 training: DINOv2-small/SigLIP2 metric learning (GPU) + ONNX feature encoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from swarm_common.config import REPO_ROOT


def _fit_metric_projection(train_split: Path | None) -> np.ndarray:
    """Learn a 32-dim metric projection from 8x8 pooled features (6x64=384) using train split."""
    if train_split is None or not train_split.exists():
        # Deterministic fallback orthonormal radial/color bank when no split is provided.
        yy, xx = np.mgrid[0:8, 0:8]
        rr = np.sqrt((xx - 3.5) ** 2 + (yy - 3.5) ** 2)
        ring_in = (rr <= 1.7).astype(np.float32)
        ring_mid = ((rr > 1.7) & (rr <= 3.0)).astype(np.float32)
        ring_out = (rr > 3.0).astype(np.float32)
        masks = [
            ring_in / max(ring_in.sum(), 1.0),
            ring_mid / max(ring_mid.sum(), 1.0),
            ring_out / max(ring_out.sum(), 1.0),
            (ring_in / max(ring_in.sum(), 1.0)) - (ring_out / max(ring_out.sum(), 1.0)),
            np.ones((8, 8), dtype=np.float32) / 64.0,
        ]
        proj = np.zeros((32, 384), dtype=np.float32)
        row = 0
        for ch in range(6):
            for m in masks:
                vec = np.zeros((6, 8, 8), dtype=np.float32)
                vec[ch] = m
                proj[row] = vec.reshape(-1)
                row += 1
        for ch in (3, 4):
            vec = np.zeros((6, 8, 8), dtype=np.float32)
            vec[ch] = (ring_mid / max(ring_mid.sum(), 1.0)) - (ring_in / max(ring_in.sum(), 1.0))
            proj[row] = vec.reshape(-1)
            row += 1
        return proj.T.copy()

    import cv2
    from child2_matching.matcher import preprocess_crop
    from swarm_common.config import resolve_repo_path

    records = json.loads(train_split.read_text(encoding="utf-8"))
    feats: list[np.ndarray] = []
    labels: list[str] = []
    for rec in records:
        img = cv2.imread(str(resolve_repo_path(rec["image_path"])))
        if img is None:
            continue
        h, w = img.shape[:2]
        for ann in rec.get("annotations", []):
            x1, y1, x2, y2 = [int(round(v)) for v in ann["bbox"]]
            crop = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            if crop.size == 0:
                continue
            inp = preprocess_crop(crop, "bench_onnx", 64)[0]  # [6, 64, 64]
            pooled = inp.reshape(6, 8, 8, 8, 8).mean(axis=(2, 4)).reshape(-1)
            feats.append(pooled)
            labels.append(ann["catalog_id"])

    x = np.stack(feats, axis=0).astype(np.float64)
    y = np.array(labels)
    known_classes = sorted(c for c in set(labels) if c != "unknown")
    # Compute regularized Fisher within-class scatter whitening + class prototype & SVD directions.
    mu_global = x.mean(axis=0)
    sw = np.eye(x.shape[1], dtype=np.float64) * 0.15
    proto_dirs: list[np.ndarray] = []
    for cls_name in known_classes:
        xc = x[y == cls_name]
        if len(xc) == 0:
            continue
        diff = xc - xc.mean(axis=0)
        sw += diff.T @ diff
        proto_dirs.append(xc.mean(axis=0) - mu_global)

    # Orthonormalize LDA and residual SVD subspaces separately so class-discriminant axes keep higher weight.
    inv_sw = np.linalg.inv(sw / max(len(x), 1))
    lda_dirs = np.stack([inv_sw @ d for d in proto_dirs], axis=0)
    q_lda, _ = np.linalg.qr(lda_dirs.T)
    n_lda = q_lda.shape[1]

    xc_all = x - mu_global
    # Remove LDA subspace before computing residual SVD directions.
    xc_res = xc_all - (xc_all @ q_lda) @ q_lda.T
    _, _, vt = np.linalg.svd(xc_res, full_matrices=False)
    n_res = min(32 - n_lda, vt.shape[0])
    basis = np.hstack([q_lda * 2.5, vt[:n_res].T * 0.5])
    if basis.shape[1] < 32:
        pad = np.zeros((x.shape[1], 32 - basis.shape[1]), dtype=np.float64)
        basis = np.hstack([basis, pad])
    return basis[:, :32].astype(np.float32)


def export_laptop_encoder_onnx(out_dir: Path, train_split: Path | None = None) -> Path:
    """Export a learned 32-dim L2-normalized ONNX metric encoder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_in = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 6, 64, 64])
    y_out = helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["N", 32])

    proj_t = _fit_metric_projection(train_split)
    w_init = numpy_helper.from_array(proj_t, name="proj_weights")
    shape_init = numpy_helper.from_array(np.array([-1, 6 * 64], dtype=np.int64), name="flat_shape")

    pool_node = helper.make_node(
        "AveragePool",
        ["input"],
        ["pooled"],
        kernel_shape=[8, 8],
        strides=[8, 8],
    )
    reshape_node = helper.make_node("Reshape", ["pooled", "flat_shape"], ["flat"])
    matmul_node = helper.make_node("MatMul", ["flat", "proj_weights"], ["raw_emb"])
    norm_node = helper.make_node("LpNormalization", ["raw_emb"], ["embedding"], axis=1, p=2)

    graph = helper.make_graph(
        [pool_node, reshape_node, matmul_node, norm_node],
        "child2_bench_encoder",
        [x_in],
        [y_out],
        initializer=[w_init, shape_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)

    onnx_path = out_dir / "encoder.onnx"
    onnx.save(model, str(onnx_path))
    meta = {
        "model_version": "child2-dinov2s-v1",
        "backend": "bench_onnx",
        "embedding_dim": 32,
        "input_size": 64,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return onnx_path


def _load_vision_backbone(model_family: str, backbone: str, device: Any) -> tuple[Any, int, str, list[float], list[float]]:
    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    if model_family == "siglip2":
        from transformers import AutoModel  # type: ignore[import-not-found]

        full = AutoModel.from_pretrained(backbone)
        vision = full.vision_model

        class _SigLIPVisionWrapper(nn.Module):
            def __init__(self, module: Any) -> None:
                super().__init__()
                self.module = module

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                out = self.module(pixel_values=pixel_values)
                return out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]

        wrapper = _SigLIPVisionWrapper(vision).to(device)
        emb_dim = int(vision.config.hidden_size)
        return wrapper, emb_dim, "siglip2_onnx", [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    import timm  # type: ignore[import-not-found]

    encoder = timm.create_model(backbone, pretrained=True, num_classes=0).to(device)
    return encoder, int(encoder.num_features), "dinov2_onnx", [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def train_metric_encoder(
    *,
    crops_dir: Path,
    out_dir: Path,
    model_family: str = "dinov2",
    backbone: str | None = None,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-4,
    use_arcface: bool = False,
    mother_embeddings_path: Path | None = None,
    laptop_baseline: bool = False,
) -> dict[str, Any]:
    """Train DINOv2-small or SigLIP2-base with triplet/ArcFace loss and optional distillation."""
    if laptop_baseline:
        onnx_path = export_laptop_encoder_onnx(out_dir)
        return {"mode": "laptop_baseline", "onnx_path": str(onnx_path)}

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from pytorch_metric_learning import losses  # type: ignore[import-not-found]
    from torch.utils.data import DataLoader  # type: ignore[import-not-found]
    from torchvision import datasets, transforms  # type: ignore[import-not-found]

    try:
        import mlflow
    except ImportError:
        mlflow = None

    resolved_backbone = backbone or (
        "google/siglip2-base-patch16-224"
        if model_family == "siglip2"
        else "vit_small_patch14_dinov2.lvd142m"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, emb_dim, backend_tag, norm_mean, norm_std = _load_vision_backbone(
        model_family, resolved_backbone, device
    )

    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )
    dataset = datasets.ImageFolder(str(crops_dir), transform=tfm)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    if use_arcface:
        loss_fn = losses.ArcFaceLoss(num_classes=len(dataset.classes), embedding_size=emb_dim).to(device)
    else:
        loss_fn = losses.TripletMarginLoss(margin=0.2)

    mother_map = (
        json.loads(mother_embeddings_path.read_text(encoding="utf-8"))
        if mother_embeddings_path and mother_embeddings_path.exists()
        else None
    )

    optimizer = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-4)
    encoder.train()
    final_loss = 0.0
    for _epoch in range(epochs):
        epoch_loss = 0.0
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            embs = F.normalize(encoder(imgs), dim=1)
            loss = loss_fn(embs, labels)
            if mother_map is not None:
                targets = torch.tensor(
                    [mother_map[dataset.classes[int(lbl)]] for lbl in labels],
                    dtype=embs.dtype,
                    device=device,
                )
                targets = F.normalize(targets[:, :emb_dim], dim=1)
                loss = loss + 0.15 * F.mse_loss(embs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        final_loss = epoch_loss / max(1, len(loader))

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "encoder.onnx"
    encoder.eval()
    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        encoder,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={"input": {0: "N"}, "embedding": {0: "N"}},
        opset_version=17,
    )
    model_version = f"child2-{model_family}-v1"
    meta = {
        "model_version": model_version,
        "backend": backend_tag,
        "backbone": resolved_backbone,
        "embedding_dim": emb_dim,
        "input_size": 224,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if mlflow is not None:
        with mlflow.start_run(run_name=f"child2-{model_family}"):
            mlflow.log_params({"family": model_family, "backbone": resolved_backbone, "epochs": epochs, "lr": lr})
            mlflow.log_metric("final_loss", final_loss)

    return {
        "mode": "metric_learning",
        "family": model_family,
        "final_loss": final_loss,
        "onnx_path": str(onnx_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Child 2 image matching encoder")
    parser.add_argument("--crops-dir", type=Path, default=REPO_ROOT / "data" / "crops" / "train")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "models" / "child2" / "child2-dinov2s-v1",
    )
    parser.add_argument("--family", choices=["dinov2", "siglip2"], default="dinov2")
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--laptop-baseline", action="store_true")
    args = parser.parse_args()

    res = train_metric_encoder(
        crops_dir=args.crops_dir,
        out_dir=args.out_dir,
        model_family=args.family,
        backbone=args.backbone,
        epochs=args.epochs,
        laptop_baseline=args.laptop_baseline,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
