"""Step 4: Crop labeled parts, verify pairs with mother, and track >=20 crops/item."""

from __future__ import annotations

import argparse
import base64
import json
import random
from pathlib import Path
from typing import Any

import cv2
from mother.label import call_ollama_chat
from mother.prompts import PAIR_JSON_SCHEMA, PAIR_SYSTEM_PROMPT
from swarm_common.config import REPO_ROOT, resolve_repo_path


def extract_crops_from_split(split_path: Path, crops_dir: Path) -> dict[str, list[Path]]:
    """Crop every labeled object and group file paths by catalog_id."""
    records = json.loads(split_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[Path]] = {}
    for rec in records:
        img_path = resolve_repo_path(rec["image_path"])
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for idx, ann in enumerate(rec.get("annotations", [])):
            cat_id = ann.get("catalog_id", "unknown")
            x1, y1, x2, y2 = [int(round(v)) for v in ann["bbox"]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            dest_dir = crops_dir / cat_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / f"{rec['frame_id']}_obj{idx}.jpg"
            cv2.imwrite(str(dest), img[y1:y2, x1:x2])
            grouped.setdefault(cat_id, []).append(dest)
    return grouped


def check_pair_with_mother(crop_a: Path, crop_b: Path, *, use_ollama: bool = True) -> dict[str, Any]:
    """Ask the mother model whether two crops show the same catalog item."""
    if use_ollama:
        b64_a = base64.b64encode(crop_a.read_bytes()).decode("ascii")
        b64_b = base64.b64encode(crop_b.read_bytes()).decode("ascii")
        return call_ollama_chat(
            prompt="Are these two crops the same part or different parts?",
            system_prompt=PAIR_SYSTEM_PROMPT,
            images_b64=[b64_a, b64_b],
            json_schema=PAIR_JSON_SCHEMA,
        )
    # Deterministic offline proxy based on folder label when running tests without Ollama.
    same = crop_a.parent.name == crop_b.parent.name and crop_a.parent.name != "unknown"
    return {
        "same_item": same,
        "confidence": 0.95 if same else 0.9,
        "reason": "offline-test-proxy",
    }


def audit_crop_counts(grouped: dict[str, list[Path]], min_crops: int = 20) -> list[str]:
    """Return catalog IDs with fewer than min_crops that need more recording."""
    return sorted(cid for cid, paths in grouped.items() if cid != "unknown" and len(paths) < min_crops)


def sample_spot_checks(
    grouped: dict[str, list[Path]],
    *,
    count: int = 200,
    seed: int = 42,
) -> list[tuple[Path, Path]]:
    """Sample unlabeled/unverified pairs for mother spot checking."""
    all_crops = [(cid, p) for cid, paths in grouped.items() for p in paths]
    if len(all_crops) < 2:
        return []
    rng = random.Random(seed)
    pairs: list[tuple[Path, Path]] = []
    for _ in range(count):
        (_, pa), (_, pb) = rng.sample(all_crops, 2)
        pairs.append((pa, pb))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build child 2 matching crop groups")
    parser.add_argument("--split", type=Path, default=REPO_ROOT / "data" / "splits" / "train.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "crops" / "train")
    parser.add_argument("--min-crops", type=int, default=20)
    args = parser.parse_args()

    grouped = extract_crops_from_split(args.split, args.out_dir)
    needs_more = audit_crop_counts(grouped, min_crops=args.min_crops)
    print(json.dumps({
        "counts": {k: len(v) for k, v in sorted(grouped.items())},
        "needs_more_recording": needs_more,
    }, indent=2))


if __name__ == "__main__":
    main()
