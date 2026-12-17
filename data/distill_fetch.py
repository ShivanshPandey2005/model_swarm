"""Download, license-verify, deduplicate, and split real public Open Images V7 photos."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import httpx
import imagehash
from PIL import Image
from swarm_common.config import REPO_ROOT

OI_CLASS_CSV_URL = "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv"
OI_VAL_BBOX_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv"
OI_VAL_IMAGES_URL = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"

# 12 industrial/workshop/bench known catalog items + 3 distinct held-out unknown categories.
CANDIDATE_KNOWN_CLASSES: list[tuple[str, str, str]] = [
    ("IND-AUT", "Auto part", "mechanical_component"),
    ("IND-WHL", "Wheel", "mechanical_component"),
    ("IND-TIR", "Tire", "mechanical_component"),
    ("PPE-HLM", "Helmet", "safety_gear"),
    ("PPE-BOT", "Boot", "safety_footwear"),
    ("CONT-BOX", "Box", "packaging"),
    ("CONT-BTL", "Bottle", "container"),
    ("STAT-PEN", "Pen", "bench_marking"),
    ("EQP-LMP", "Lamp", "lighting_inspection"),
    ("ELEC-KEY", "Computer keyboard", "bench_peripheral"),
    ("ELEC-PHN", "Mobile phone", "handheld_device"),
    ("ELEC-HDP", "Headphones", "audio_ppe"),
]

CANDIDATE_UNKNOWN_CLASSES: list[tuple[str, str, str]] = [
    ("unknown", "Camera", "unregistered_holdout"),
    ("unknown", "Coffee cup", "unregistered_holdout"),
    ("unknown", "Clock", "unregistered_holdout"),
]

EXCLUDED_PERSON_CLASSES = {
    "Person",
    "Man",
    "Woman",
    "Boy",
    "Girl",
    "Human face",
    "Human head",
    "Human body",
}


def is_permissive_cc_license(license_url: str) -> bool:
    """Accept only explicit CC-BY or CC0 / Public Domain URLs; reject NC, ND, or empty strings."""
    lower = license_url.strip().lower()
    if not lower:
        return False
    if any(bad in lower for bad in ("by-nc", "by-nd", "/nc/", "/nd/", "noncommercial")):
        return False
    return (
        "creativecommons.org/licenses/by/" in lower
        or "creativecommons.org/licenses/by-sa/" in lower
        or "creativecommons.org/publicdomain/" in lower
    )


def ensure_metadata_csvs(meta_dir: Path) -> tuple[Path, Path, Path]:
    """Download Open Images V7 validation metadata CSVs if not cached."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        (meta_dir / "class-descriptions-boxable.csv", OI_CLASS_CSV_URL),
        (meta_dir / "validation-annotations-bbox.csv", OI_VAL_BBOX_URL),
        (meta_dir / "validation-images-with-rotation.csv", OI_VAL_IMAGES_URL),
    ]
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for dest, url in targets:
            if dest.exists() and dest.stat().st_size > 100:
                continue
            resp = client.get(url)
            resp.raise_for_status()
            dest.write_bytes(resp.content)
    return targets[0][0], targets[1][0], targets[2][0]


def index_permissive_candidates(
    meta_dir: Path,
) -> dict[str, Any]:
    """Load CSVs, verify per-image Creative Commons licenses, and group clean single-category images."""
    class_csv, bbox_csv, img_csv = ensure_metadata_csvs(meta_dir)

    name_to_mid: dict[str, str] = {}
    mid_to_name: dict[str, str] = {}
    with class_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 2:
                mid, cname = row[0].strip(), row[1].strip()
                name_to_mid[cname] = mid
                mid_to_name[mid] = cname

    target_entries = [(cid, cname, cat, False) for cid, cname, cat in CANDIDATE_KNOWN_CLASSES] + [
        (cid, cname, cat, True) for cid, cname, cat in CANDIDATE_UNKNOWN_CLASSES
    ]
    mid_to_meta: dict[str, tuple[str, str, str, bool]] = {}
    for cid, cname, category, is_unk in target_entries:
        mid = name_to_mid.get(cname)
        if mid:
            mid_to_meta[mid] = (cid, cname, category, is_unk)

    person_mids = {name_to_mid[cname] for cname in EXCLUDED_PERSON_CLASSES if cname in name_to_mid}

    boxes_by_img: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    person_images: set[str] = set()
    with bbox_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mid = row["LabelName"]
            if mid in person_mids:
                person_images.add(row["ImageID"])
                continue
            if mid not in mid_to_meta:
                continue
            if row.get("IsDepiction") == "1" or row.get("IsInside") == "1" or row.get("IsGroupOf") == "1":
                continue
            xmin = float(row["XMin"])
            xmax = float(row["XMax"])
            ymin = float(row["YMin"])
            ymax = float(row["YMax"])
            area = max(0.0, xmax - xmin) * max(0.0, ymax - ymin)
            if area < 0.025 or area > 0.90:
                continue
            boxes_by_img[row["ImageID"]][mid].append([xmin, ymin, xmax, ymax])

    per_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    license_counts: dict[str, int] = defaultdict(int)
    rejected_license_count = 0

    with img_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            img_id = row["ImageID"]
            if img_id in person_images or img_id not in boxes_by_img:
                continue
            class_map = boxes_by_img[img_id]
            if len(class_map) != 1:
                continue
            mid, norm_boxes = next(iter(class_map.items()))
            if len(norm_boxes) > 3:
                continue
            lic_url = (row.get("License") or "").strip()
            if not is_permissive_cc_license(lic_url):
                rejected_license_count += 1
                continue
            orig_url = (row.get("OriginalURL") or "").strip()
            thumb_url = (row.get("Thumbnail300KURL") or "").strip()
            if not orig_url.startswith(("http://", "https://")):
                continue
            try:
                orig_size = int(row.get("OriginalSize") or 0)
            except ValueError:
                orig_size = 0

            cid, cname, category, is_unk = mid_to_meta[mid]
            license_counts[lic_url] += 1
            per_class[cname].append(
                {
                    "image_id": img_id,
                    "class_id": mid,
                    "class_name": cname,
                    "catalog_id": cid,
                    "category": category,
                    "is_unknown": is_unk,
                    "license_url": lic_url,
                    "author": (row.get("Author") or "").strip(),
                    "original_url": orig_url,
                    "thumbnail_url": thumb_url,
                    "original_size_bytes": orig_size,
                    "original_landing_url": (row.get("OriginalLandingURL") or "").strip(),
                    "rotation": row.get("Rotation") or "0",
                    "open_images_norm_boxes": norm_boxes,
                }
            )

    summary = {
        "dataset": "Open Images V7 Validation Subset",
        "metadata_license": "CC BY 4.0 (Google Research)",
        "rejected_non_permissive_or_missing_license": rejected_license_count,
        "permissive_license_counts": dict(sorted(license_counts.items())),
        "available_per_class": {k: len(v) for k, v in sorted(per_class.items())},
    }
    return {"summary": summary, "candidates_by_class": per_class}


def _compute_phash(img_path: Path) -> str:
    with Image.open(img_path) as pil_img:
        return str(imagehash.phash(pil_img.convert("RGB")))


def _stable_split_key(image_id: str) -> str:
    return hashlib.sha256(f"model_swarm_distill_split:{image_id}".encode()).hexdigest()


def assign_stratified_splits(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign leakage-free stratified image-level train/val/test (70/10/20) splits per class."""
    grouped: dict[tuple[bool, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[(bool(rec["is_unknown"]), str(rec["class_name"]))].append(rec)

    split_counts = {"train": 0, "val": 0, "test": 0}
    per_class_splits: dict[str, dict[str, int]] = {}

    for (_is_unk, cname), group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda r: (_stable_split_key(r["image_id"]), r["image_id"]))
        n = len(ordered)
        n_test = max(1, math.ceil(0.20 * n)) if n >= 3 else 0
        n_val = max(1, round(0.10 * n)) if n >= 5 else 0
        if n_test + n_val >= n and n >= 3:
            n_val = max(0, n - n_test - 1)
        n_train = n - n_test - n_val

        counts = {"train": 0, "val": 0, "test": 0}
        for idx, rec in enumerate(ordered):
            if idx < n_train:
                split_name = "train"
            elif idx < n_train + n_val:
                split_name = "val"
            else:
                split_name = "test"
            rec["split"] = split_name
            split_counts[split_name] += 1
            counts[split_name] += 1
        per_class_splits[cname] = counts

    # Explicit cross-split leakage verification (image_id, original_url, pHash hamming <= 4).
    seen_ids: dict[str, str] = {}
    seen_urls: dict[str, str] = {}
    phashes_by_split: list[tuple[str, str, imagehash.ImageHash]] = []
    id_overlaps = 0
    url_overlaps = 0
    phash_overlaps = 0

    for rec in records:
        sp = rec["split"]
        img_id = rec["image_id"]
        url = rec["original_url"]
        if img_id in seen_ids and seen_ids[img_id] != sp:
            id_overlaps += 1
        seen_ids[img_id] = sp
        if url in seen_urls and seen_urls[url] != sp:
            url_overlaps += 1
        seen_urls[url] = sp
        ph = rec.get("phash")
        if ph:
            parsed = imagehash.hex_to_hash(ph)
            for _prev_id, prev_sp, prev_h in phashes_by_split:
                if prev_sp != sp and (parsed - prev_h) <= 4:
                    phash_overlaps += 1
                    break
            phashes_by_split.append((img_id, sp, parsed))

    total = len(records)
    split_pcts = {
        k: round(100.0 * v / total, 2) if total else 0.0
        for k, v in split_counts.items()
    }
    audit = {
        "split_counts": split_counts,
        "split_percentages": split_pcts,
        "per_class_splits": per_class_splits,
        "leakage_check": {
            "overlapping_image_ids": id_overlaps,
            "overlapping_urls": url_overlaps,
            "near_duplicate_phash_cross_split": phash_overlaps,
        },
    }
    return records, audit


def plan_controlled_expansion(
    *,
    out_dir: Path,
    known_classes: list[str] | None = None,
    unknown_classes: list[str] | None = None,
    known_per_class: int = 10,
    unknown_per_class: int = 10,
    max_single_mb: float = 3.5,
) -> dict[str, Any]:
    """Compute exact candidate image count and estimated download MB before fetching."""
    meta_dir = out_dir / "metadata"
    indexed = index_permissive_candidates(meta_dir)
    candidates = indexed["candidates_by_class"]
    manifest_path = out_dir / "dataset_manifest.json"
    existing_ids: set[str] = set()
    existing_by_class: dict[str, int] = defaultdict(int)
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rec in prev.get("images", []):
            if (REPO_ROOT / rec["image_path"]).exists():
                existing_ids.add(rec["image_id"])
                existing_by_class[rec["class_name"]] += 1

    selected_known = known_classes or [c for _, c, _ in CANDIDATE_KNOWN_CLASSES]
    selected_unknown = unknown_classes or [c for _, c, _ in CANDIDATE_UNKNOWN_CLASSES]
    plan = [(c, known_per_class) for c in selected_known] + [
        (c, unknown_per_class) for c in selected_unknown
    ]

    planned_new_count = 0
    estimated_bytes = 0
    per_class_plan: dict[str, dict[str, Any]] = {}
    max_single_bytes = int(max_single_mb * 1024 * 1024)

    for cname, quota in plan:
        need = max(0, quota - existing_by_class[cname])
        pool = sorted(
            candidates.get(cname, []),
            key=lambda r: (
                r["original_size_bytes"] if r["original_size_bytes"] > 0 else 10_000_000,
                r["image_id"],
            ),
        )
        # Prefer originals under cap first, then fall back to Thumbnail300KURL or remaining.
        picked = []
        for cand in pool:
            if cand["image_id"] in existing_ids:
                continue
            if cand["original_size_bytes"] <= max_single_bytes or cand.get("thumbnail_url"):
                picked.append(cand)
            if len(picked) >= need:
                break
        cls_bytes = sum(
            min(c["original_size_bytes"], 300_000)
            if (c["original_size_bytes"] > max_single_bytes and c.get("thumbnail_url"))
            else (c["original_size_bytes"] or 250_000)
            for c in picked
        )
        planned_new_count += len(picked)
        estimated_bytes += cls_bytes
        per_class_plan[cname] = {
            "existing": existing_by_class[cname],
            "target": quota,
            "planned_new": len(picked),
            "estimated_download_mb": round(cls_bytes / (1024 * 1024), 2),
        }

    return {
        "existing_images": len(existing_ids),
        "planned_new_images": planned_new_count,
        "target_total_images": len(existing_ids) + planned_new_count,
        "estimated_download_mb": round(estimated_bytes / (1024 * 1024), 2),
        "per_class_plan": per_class_plan,
        "license_policy": "CC-BY / CC0 only; rejected_non_permissive="
        + str(indexed["summary"]["rejected_non_permissive_or_missing_license"]),
    }


def download_verified_subset(
    *,
    out_dir: Path,
    known_classes: list[str] | None = None,
    unknown_classes: list[str] | None = None,
    known_per_class: int = 10,
    unknown_per_class: int = 10,
    min_side_px: int = 200,
    max_single_mb: float = 3.5,
    max_total_mb: float = 65.0,
) -> dict[str, Any]:
    """Download size-bounded, license-verified CC-BY Open Images V7 photos and assign 70/10/20 splits."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "metadata"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    indexed = index_permissive_candidates(meta_dir)
    candidates = indexed["candidates_by_class"]
    selected_known = known_classes or [c for _, c, _ in CANDIDATE_KNOWN_CLASSES]
    selected_unknown = unknown_classes or [c for _, c, _ in CANDIDATE_UNKNOWN_CLASSES]

    manifest_path = out_dir / "dataset_manifest.json"
    existing_records: dict[str, dict[str, Any]] = {}
    if manifest_path.exists():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rec in prev.get("images", []):
            p = REPO_ROOT / rec["image_path"]
            if p.exists():
                if not rec.get("phash"):
                    rec["phash"] = _compute_phash(p)
                existing_records[rec["image_id"]] = rec

    existing_hashes: list[imagehash.ImageHash] = [
        imagehash.hex_to_hash(r["phash"])
        for r in existing_records.values()
        if r.get("phash")
    ]
    downloaded_by_class: dict[str, int] = defaultdict(int)
    for rec in existing_records.values():
        downloaded_by_class[rec["class_name"]] += 1

    download_failures: list[dict[str, str]] = []
    total_downloaded_bytes = 0
    max_total_bytes = int(max_total_mb * 1024 * 1024)
    max_single_bytes = int(max_single_mb * 1024 * 1024)

    headers = {"User-Agent": "ModelSwarmEducationalDistillation/1.0"}
    with httpx.Client(follow_redirects=True, timeout=12.0, headers=headers) as client:
        plan = [(cname, known_per_class) for cname in selected_known] + [
            (cname, unknown_per_class) for cname in selected_unknown
        ]
        for cname, quota in plan:
            if quota <= 0:
                continue
            pool = sorted(
                candidates.get(cname, []),
                key=lambda r: (
                    r["original_size_bytes"] if r["original_size_bytes"] > 0 else 10_000_000,
                    r["image_id"],
                ),
            )
            for cand in pool:
                if downloaded_by_class[cname] >= quota:
                    break
                if total_downloaded_bytes >= max_total_bytes:
                    break
                img_id = cand["image_id"]
                if img_id in existing_records:
                    continue

                use_thumb = cand["original_size_bytes"] > max_single_bytes and bool(cand.get("thumbnail_url"))
                url_to_fetch = cand["thumbnail_url"] if use_thumb else cand["original_url"]
                try:
                    resp = client.get(url_to_fetch)
                    if resp.status_code >= 400 and not use_thumb and cand.get("thumbnail_url"):
                        url_to_fetch = cand["thumbnail_url"]
                        resp = client.get(url_to_fetch)
                    resp.raise_for_status()

                    ctype = resp.headers.get("content-type", "").lower()
                    if "image" not in ctype and not url_to_fetch.lower().endswith((".jpg", ".jpeg", ".png")):
                        download_failures.append({"image_id": img_id, "reason": f"non_image_content_{ctype}"})
                        continue
                    total_downloaded_bytes += len(resp.content)

                    raw_path = images_dir / f"{img_id}.jpg"
                    raw_path.write_bytes(resp.content)
                    img = cv2.imread(str(raw_path))
                    if img is None:
                        raw_path.unlink(missing_ok=True)
                        download_failures.append({"image_id": img_id, "reason": "cv2_decode_failed"})
                        continue
                    h, w = img.shape[:2]
                    if min(h, w) < min_side_px:
                        raw_path.unlink(missing_ok=True)
                        download_failures.append({"image_id": img_id, "reason": f"too_small_{w}x{h}"})
                        continue

                    max_dim = max(w, h)
                    if max_dim > 960:
                        scale = 960.0 / max_dim
                        new_w, new_h = int(round(w * scale)), int(round(h * scale))
                        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(raw_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        w, h = new_w, new_h

                    phash_str = _compute_phash(raw_path)
                    phash_val = imagehash.hex_to_hash(phash_str)
                    if any((phash_val - prev_h) <= 4 for prev_h in existing_hashes):
                        raw_path.unlink(missing_ok=True)
                        download_failures.append({"image_id": img_id, "reason": "near_duplicate_phash"})
                        continue
                    existing_hashes.append(phash_val)

                    ref_boxes_px = [
                        [round(b[0] * w, 1), round(b[1] * h, 1), round(b[2] * w, 1), round(b[3] * h, 1)]
                        for b in cand["open_images_norm_boxes"]
                    ]
                    rel_path = (
                        str(raw_path.resolve().relative_to(REPO_ROOT.resolve()))
                        if raw_path.resolve().is_relative_to(REPO_ROOT.resolve())
                        else str(raw_path.resolve())
                    )
                    existing_records[img_id] = {
                        "image_id": img_id,
                        "image_path": rel_path,
                        "width": w,
                        "height": h,
                        "phash": phash_str,
                        "class_id": cand["class_id"],
                        "class_name": cand["class_name"],
                        "catalog_id": cand["catalog_id"],
                        "category": cand["category"],
                        "is_unknown": cand["is_unknown"],
                        "license_url": cand["license_url"],
                        "author": cand["author"],
                        "original_url": cand["original_url"],
                        "fetched_url": url_to_fetch,
                        "original_landing_url": cand["original_landing_url"],
                        "reference_boxes_px": ref_boxes_px,
                    }
                    downloaded_by_class[cname] += 1
                except Exception as exc:
                    download_failures.append({"image_id": img_id, "reason": str(exc)[:140]})

    records = sorted(existing_records.values(), key=lambda r: (r["is_unknown"], r["class_name"], r["image_id"]))
    records, split_audit = assign_stratified_splits(records)

    lic_breakdown: dict[str, int] = defaultdict(int)
    class_counts: dict[str, int] = defaultdict(int)
    disk_bytes = 0
    for rec in records:
        lic_breakdown[rec["license_url"]] += 1
        class_counts[f"{rec['catalog_id']}:{rec['class_name']}"] += 1
        p = REPO_ROOT / rec["image_path"]
        if p.exists():
            disk_bytes += p.stat().st_size

    manifest = {
        "dataset": "Open Images V7 Validation Subset (Real Photographs)",
        "metadata_license": "CC BY 4.0 (Google Research)",
        "image_license_policy": "Explicit permissive CC-BY / CC0 verified per ImageID; no NC/ND",
        "total_images": len(records),
        "known_images": sum(1 for r in records if not r["is_unknown"]),
        "unknown_images": sum(1 for r in records if r["is_unknown"]),
        "split_counts": split_audit["split_counts"],
        "split_percentages": split_audit["split_percentages"],
        "per_class_splits": split_audit["per_class_splits"],
        "leakage_check": split_audit["leakage_check"],
        "downloaded_transfer_mb": round(total_downloaded_bytes / (1024 * 1024), 2),
        "stored_images_mb": round(disk_bytes / (1024 * 1024), 2),
        "license_breakdown": dict(sorted(lic_breakdown.items())),
        "class_distribution": dict(sorted(class_counts.items())),
        "download_failures_count": len(download_failures),
        "images": records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest_path": str(manifest_path),
        "total_images": manifest["total_images"],
        "known_images": manifest["known_images"],
        "unknown_images": manifest["unknown_images"],
        "split_counts": manifest["split_counts"],
        "split_percentages": manifest["split_percentages"],
        "leakage_check": manifest["leakage_check"],
        "downloaded_transfer_mb": manifest["downloaded_transfer_mb"],
        "stored_images_mb": manifest["stored_images_mb"],
        "license_breakdown": manifest["license_breakdown"],
        "class_distribution": manifest["class_distribution"],
        "download_failures_count": len(download_failures),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & verify permissive Open Images V7 real dataset")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "distill")
    parser.add_argument("--inspect-only", action="store_true", help="Only fetch metadata CSVs and print audit")
    parser.add_argument("--plan-only", action="store_true", help="Estimate download size & count before fetching")
    parser.add_argument("--known-per-class", type=int, default=10)
    parser.add_argument("--unknown-per-class", type=int, default=10)
    parser.add_argument("--max-single-mb", type=float, default=3.5)
    parser.add_argument("--max-total-mb", type=float, default=65.0)
    parser.add_argument("--classes", nargs="*", default=None, help="Optional subset of known class names")
    parser.add_argument("--unknown-classes", nargs="*", default=None, help="Optional subset of unknown class names")
    args = parser.parse_args()

    if args.inspect_only:
        res = index_permissive_candidates(args.out_dir / "metadata")
        print(json.dumps(res["summary"], indent=2))
        return

    if args.plan_only:
        plan = plan_controlled_expansion(
            out_dir=args.out_dir,
            known_classes=args.classes,
            unknown_classes=args.unknown_classes,
            known_per_class=args.known_per_class,
            unknown_per_class=args.unknown_per_class,
            max_single_mb=args.max_single_mb,
        )
        print(json.dumps(plan, indent=2))
        return

    summary = download_verified_subset(
        out_dir=args.out_dir,
        known_classes=args.classes,
        unknown_classes=args.unknown_classes,
        known_per_class=args.known_per_class,
        unknown_per_class=args.unknown_per_class,
        max_single_mb=args.max_single_mb,
        max_total_mb=args.max_total_mb,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
