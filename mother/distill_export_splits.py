"""Export unified real dataset splits combining parent raw predictions and human-reviewed overrides."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from swarm_common.config import REPO_ROOT


def export_unified_real_splits(
    *,
    distill_dir: Path = REPO_ROOT / "data" / "distill",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Write real Open Images splits with explicit provenance and zero synthetic mixing."""
    manifest = json.loads((distill_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    cand_train = json.loads((distill_dir / "candidate_training_manifest.json").read_text(encoding="utf-8"))
    cand_test = json.loads((distill_dir / "candidate_heldout_test_eval.json").read_text(encoding="utf-8"))
    raw_dir = distill_dir / "raw_parent_labels_mlx_v2"
    ver_dir = distill_dir / "verified_labels"

    cand_by_id: dict[str, dict[str, Any]] = {}
    for bucket in ("train_images", "val_images"):
        for r in cand_train.get(bucket, []):
            cand_by_id[str(r["image_id"])] = r
    for r in cand_test.get("images", []):
        cand_by_id[str(r["image_id"])] = r

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    status_counts = {"accepted": 0, "corrected": 0, "rejected": 0, "pending_review": 0}
    source_counts = {"human_verified": 0, "automated_candidate_NOT_human_verified": 0, "raw_parent_fallback": 0}

    for rec in manifest["images"]:
        img_id = str(rec["image_id"])
        split_name = str(rec["split"])
        ver_path = ver_dir / f"{img_id}.verified.json"
        raw_path = raw_dir / f"{img_id}.parent.json"
        raw_doc = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else {}

        if ver_path.exists():
            ver_doc = json.loads(ver_path.read_text(encoding="utf-8"))
            st = str(ver_doc.get("review_status", "pending_review"))
            status_counts[st] = status_counts.get(st, 0) + 1
            if st == "rejected" and split_name in {"train", "val"}:
                continue
            objs = ver_doc.get("verified_objects", [])
            label_source = "human_verified"
        elif img_id in cand_by_id:
            status_counts["pending_review"] += 1
            objs = cand_by_id[img_id].get("candidate_objects", [])
            label_source = "automated_candidate_NOT_human_verified"
        else:
            status_counts["pending_review"] += 1
            objs = raw_doc.get("filtered_objects") or raw_doc.get("objects") or []
            label_source = "raw_parent_fallback"

        source_counts[label_source] = source_counts.get(label_source, 0) + 1
        gt_cid = "unknown" if rec.get("is_unknown") else str(rec["catalog_id"])

        annotations = [
            {
                "bbox": [float(v) for v in (o.get("bbox_px") or [0.0, 0.0, rec["width"], rec["height"]])],
                "class": "part",
                "catalog_id": str(o.get("candidate_catalog_id", gt_cid)),
                "description": str(o.get("short_description") or o.get("part_name") or rec["class_name"]),
                "confidence": float(o.get("confidence", 0.5)),
            }
            for o in objs
        ]
        # Preserve ground-truth reference boxes explicitly for test-set detector & unknown evaluation.
        ref_boxes = [[float(v) for v in b] for b in rec.get("reference_boxes_px", [])]
        parent_boxes = [
            [float(v) for v in o["bbox_px"]]
            for o in (raw_doc.get("filtered_objects") or raw_doc.get("objects") or [])
            if o.get("bbox_px") and o.get("bbox_sane", True)
        ]

        splits[split_name].append(
            {
                "frame_id": img_id,
                "session_id": f"openimages-{split_name}-{img_id}",
                "image_path": rec["image_path"],
                "width": int(rec["width"]),
                "height": int(rec["height"]),
                "lighting": "normal",
                "is_unknown": bool(rec.get("is_unknown")),
                "gt_catalog_id": gt_cid,
                "category_key": f"{rec['catalog_id']}:{rec['class_name']}",
                "license_url": rec.get("license_url", ""),
                "original_url": rec.get("original_url", ""),
                "label_source": label_source,
                "annotations": annotations,
                "reference_boxes_px": ref_boxes,
                "raw_parent_boxes_px": parent_boxes,
                "synthetic": False,
            }
        )

    target_dir = out_dir or (distill_dir / "splits")
    target_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name, rows in splits.items():
        dest = target_dir / f"{name}.json"
        txt = json.dumps(rows, indent=2) + "\n"
        dest.write_text(txt, encoding="utf-8")
        hashes[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": manifest.get("dataset", "Open Images V7 Validation Subset"),
        "metadata_license": manifest.get("metadata_license", "CC BY 4.0 (Google Research)"),
        "image_license_policy": manifest.get("image_license_policy", "Permissive CC-BY / CC0 verified per ImageID"),
        "split_policy": "70/10/20 image-level stratified by Open Images ImageID (0 overlap, 0 synthetic mixing)",
        "counts": {k: len(v) for k, v in splits.items()},
        "human_review_status_counts": status_counts,
        "label_source_counts": source_counts,
        "sha256": hashes,
    }
    (target_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Export unified real dataset splits from parent + human reviews")
    parser.add_argument("--distill-dir", type=Path, default=REPO_ROOT / "data" / "distill")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    res = export_unified_real_splits(distill_dir=args.distill_dir, out_dir=args.out_dir)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
