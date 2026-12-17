"""Build Child 2 FAISS index (5-20 refs/item) and calibrate <1% false-match threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import faiss
import numpy as np
import onnxruntime as ort
from child2_matching.matcher import l2_normalize, preprocess_crop
from child2_matching.train import export_laptop_encoder_onnx
from data.prepare_dataset import synthesize_bench_dataset
from deploy.verify_models import verify_lock
from mother.match_pairs import extract_crops_from_split
from swarm_common.config import REPO_ROOT


def _embed_crop_paths(
    session: ort.InferenceSession,
    paths: list[Path],
    backend: str,
    input_size: int,
) -> np.ndarray:
    in_name = session.get_inputs()[0].name
    vecs: list[np.ndarray] = []
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        inp = preprocess_crop(img, backend, input_size)
        out = l2_normalize(session.run(None, {in_name: inp})[0])[0]
        vecs.append(out)
    return np.stack(vecs, axis=0) if vecs else np.empty((0, 0), dtype=np.float32)


def evaluate_threshold_metrics(
    index: faiss.Index,
    labels: list[str],
    val_grouped: dict[str, list[Path]],
    session: ort.InferenceSession,
    backend: str,
    input_size: int,
    threshold: float,
) -> dict[str, Any]:
    """Measure known recall and false-positive rate on a validation set at a given threshold."""
    known_total = 0
    known_correct = 0
    neg_total = 0
    false_positives = 0

    for cid, paths in val_grouped.items():
        if not paths:
            continue
        embs = _embed_crop_paths(session, paths, backend, input_size)
        if len(embs) == 0:
            continue
        sims, idxs = index.search(embs, 1)
        for sim, idx in zip(sims[:, 0], idxs[:, 0], strict=True):
            pred = labels[int(idx)] if float(sim) >= threshold else "unknown"
            if cid == "unknown":
                neg_total += 1
                if pred != "unknown":
                    false_positives += 1
            else:
                known_total += 1
                if pred == cid:
                    known_correct += 1
                elif pred != "unknown":
                    false_positives += 1

    fpr = false_positives / neg_total if neg_total else 0.0
    known_acc = known_correct / known_total if known_total else 0.0
    return {
        "threshold": threshold,
        "val_known_total": known_total,
        "val_known_acc": round(known_acc, 4),
        "val_unknown_total": neg_total,
        "val_false_positives": false_positives,
        "val_fpr": round(fpr, 4),
    }


def calibrate_threshold(
    index: faiss.Index,
    labels: list[str],
    val_grouped: dict[str, list[Path]],
    session: ort.InferenceSession,
    backend: str,
    input_size: int,
) -> float:
    """Pick the similarity cutoff where false matches on known+unknown val crops stay < 1%."""
    known_sims: list[float] = []
    negative_sims: list[float] = []

    for cid, paths in val_grouped.items():
        if not paths:
            continue
        embs = _embed_crop_paths(session, paths, backend, input_size)
        if len(embs) == 0:
            continue
        sims, idxs = index.search(embs, 1)
        for sim, idx in zip(sims[:, 0], idxs[:, 0], strict=True):
            pred = labels[int(idx)]
            if cid == "unknown" or pred != cid:
                negative_sims.append(float(sim))
            else:
                known_sims.append(float(sim))

    if not negative_sims:
        return 0.90

    max_neg = max(negative_sims)
    min_pos = min(known_sims) if known_sims else max_neg + 0.02
    sorted_negs = sorted(negative_sims)
    allowed_false = max(0, int(len(sorted_negs) * 0.009))
    cutoff_from_neg = (
        sorted_negs[-1 - allowed_false] + 0.005
        if len(sorted_negs) > allowed_false
        else max_neg + 0.005
    )
    if min_pos > max_neg:
        # Place threshold closer to min_pos to guard against unseen out-of-catalog parts.
        return round(max_neg + 0.72 * (min_pos - max_neg), 4)
    return round(min(0.995, max(0.5, cutoff_from_neg)), 4)


def build_index(
    *,
    model_dir: Path,
    train_split: Path,
    val_split: Path | None = None,
    max_refs_per_item: int = 20,
    reexport_laptop: bool = False,
) -> dict[str, Any]:
    """Build FAISS IndexFlatIP from an existing encoder (preserving DINOv2/SigLIP2 unless reexport_laptop=True)."""
    meta_path = model_dir / "metadata.json"
    encoder_path = model_dir / "encoder.onnx"
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    existing_backend = existing_meta.get("backend", "")

    if reexport_laptop:
        if existing_backend in {"dinov2_onnx", "siglip2_onnx"}:
            raise ValueError(
                f"Refusing to overwrite {existing_backend} encoder with laptop baseline; use a separate --model-dir"
            )
        export_laptop_encoder_onnx(model_dir, train_split=train_split)
    elif not encoder_path.exists():
        export_laptop_encoder_onnx(model_dir, train_split=train_split)

    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    backend = meta.get("backend", "bench_onnx")
    input_size = int(meta.get("input_size", 224 if backend in {"dinov2_onnx", "siglip2_onnx"} else 64))

    crops_tmp = model_dir / "_build_crops"
    train_grouped = extract_crops_from_split(train_split, crops_tmp / "train")
    session = ort.InferenceSession(str(encoder_path), providers=["CPUExecutionProvider"])

    ref_vectors: list[np.ndarray] = []
    ref_labels: list[str] = []
    for cid, paths in sorted(train_grouped.items()):
        if cid == "unknown":
            continue
        selected = paths[:max_refs_per_item]
        embs = _embed_crop_paths(session, selected, backend, input_size)
        for vec in embs:
            ref_vectors.append(vec)
            ref_labels.append(cid)

    if not ref_vectors:
        raise ValueError("No reference catalog crops found to build FAISS index")

    mat = l2_normalize(np.stack(ref_vectors, axis=0))
    index = faiss.IndexFlatIP(mat.shape[1])
    index.add(mat)

    threshold = float(meta.get("threshold", 0.90))
    val_metrics: dict[str, Any] = {}
    if val_split and val_split.exists():
        val_grouped = extract_crops_from_split(val_split, crops_tmp / "val")
        threshold = calibrate_threshold(index, ref_labels, val_grouped, session, backend, input_size)
        val_metrics = evaluate_threshold_metrics(
            index, ref_labels, val_grouped, session, backend, input_size, threshold
        )

    faiss.write_index(index, str(model_dir / "index.faiss"))
    (model_dir / "labels.json").write_text(json.dumps(ref_labels, indent=2) + "\n", encoding="utf-8")
    meta["threshold"] = threshold
    meta["embedding_dim"] = int(mat.shape[1])
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return {
        "index_size": int(index.ntotal),
        "embedding_dim": int(mat.shape[1]),
        "backend": backend,
        "catalog_items": sorted(set(ref_labels)),
        "threshold": threshold,
        "validation_metrics": val_metrics,
    }


def build_laptop_default_index(model_dir: Path) -> dict[str, Any]:
    """Ensure splits + encoder + FAISS index exist for out-of-the-box laptop operation."""
    splits_dir = REPO_ROOT / "data" / "splits"
    if not (splits_dir / "train.json").exists():
        synthesize_bench_dataset(REPO_ROOT / "data")
    info = build_index(
        model_dir=model_dir,
        train_split=splits_dir / "train.json",
        val_split=splits_dir / "val.json",
        reexport_laptop=not (model_dir / "encoder.onnx").exists(),
    )
    verify_lock(update=True)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FAISS index and calibrate similarity threshold")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=REPO_ROOT / "models" / "child2" / "child2-dinov2s-v1",
    )
    parser.add_argument("--train-split", type=Path, default=REPO_ROOT / "data" / "splits" / "train.json")
    parser.add_argument("--val-split", type=Path, default=REPO_ROOT / "data" / "splits" / "val.json")
    parser.add_argument("--max-refs", type=int, default=20)
    parser.add_argument(
        "--reexport-laptop",
        action="store_true",
        help="Explicitly rebuild the Fisher LDA + SVD laptop encoder.onnx before indexing",
    )
    parser.add_argument(
        "--update-lock",
        action="store_true",
        help="Update deploy/models.lock hashes after rebuilding artifacts",
    )
    args = parser.parse_args()

    if not args.train_split.exists():
        synthesize_bench_dataset(REPO_ROOT / "data")
    info = build_index(
        model_dir=args.model_dir,
        train_split=args.train_split,
        val_split=args.val_split,
        max_refs_per_item=args.max_refs,
        reexport_laptop=args.reexport_laptop,
    )
    if args.update_lock:
        verify_lock(update=True)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
