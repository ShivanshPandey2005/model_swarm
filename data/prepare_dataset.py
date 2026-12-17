"""Dataset ingestion, perceptual deduplication, session splits, and bench test fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image
from swarm_common.config import REPO_ROOT

CATALOG_PATH = REPO_ROOT / "data" / "catalog" / "parts_catalog.json"

UNKNOWN_SPECS: list[dict[str, Any]] = [
    {
        "catalog_id": "unknown",
        "name": "Unregistered Rubber Gasket",
        "shape": "triangle",
        "primary_bgr": [55, 65, 200],
        "accent_bgr": [35, 35, 130],
    },
    {
        "catalog_id": "unknown",
        "name": "Foreign Plastic Clip",
        "shape": "diamond",
        "primary_bgr": [195, 70, 175],
        "accent_bgr": [130, 40, 110],
    },
    {
        "catalog_id": "unknown",
        "name": "Unlisted Copper Washer",
        "shape": "cross",
        "primary_bgr": [40, 130, 165],
        "accent_bgr": [25, 85, 105],
    },
]

EXPECTED_ACTION_BY_PART: dict[str, str] = {
    "4471-B": "log",
    "4471-A": "log",
    "8820-K": "alert",
    "1094-C": "log",
    "3312-M": "alert",
    "7750-R": "escalate",
    "unknown": "escalate",
}


def load_catalog(path: Path = CATALOG_PATH) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_bench_catalog(path: Path = CATALOG_PATH) -> list[dict[str, Any]]:
    """Return only catalog entries carrying procedural visual_signature specs for bench fixtures."""
    return [c for c in load_catalog(path) if isinstance(c.get("visual_signature"), dict)]


def sample_and_deduplicate_video(
    video_path: Path,
    out_dir: Path,
    *,
    sample_interval_sec: float = 2.0,
    hash_distance_threshold: int = 6,
) -> list[Path]:
    """Sample frames every sample_interval_sec and drop near-duplicates using pHash."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    step = max(1, int(round(fps * sample_interval_sec)))
    kept_hashes: list[imagehash.ImageHash] = []
    saved: list[Path] = []
    idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ph = imagehash.phash(Image.fromarray(rgb))
                if all(abs(ph - prev) > hash_distance_threshold for prev in kept_hashes):
                    kept_hashes.append(ph)
                    dest = out_dir / f"{video_path.stem}_f{idx:06d}.jpg"
                    cv2.imwrite(str(dest), frame)
                    saved.append(dest)
            idx += 1
    finally:
        cap.release()
    return saved


def deduplicate_images(
    image_paths: list[Path],
    *,
    hash_distance_threshold: int = 5,
) -> list[Path]:
    """Keep perceptually distinct images using pHash."""
    kept: list[Path] = []
    kept_hashes: list[imagehash.ImageHash] = []
    for path in sorted(image_paths):
        with Image.open(path) as img:
            ph = imagehash.phash(img.convert("RGB"))
        if all(abs(ph - prev) > hash_distance_threshold for prev in kept_hashes):
            kept_hashes.append(ph)
            kept.append(path)
    return kept


def _draw_part(
    canvas: np.ndarray,
    spec: dict[str, Any],
    cx: int,
    cy: int,
    scale: int,
    angle_deg: float,
    occluded: bool = False,
) -> list[int]:
    """Render a distinct, deterministic industrial part silhouette onto the bench frame."""
    sig = spec.get("visual_signature", spec)
    shape = sig["shape"]
    primary = tuple(int(c) for c in sig["primary_bgr"])
    accent = tuple(int(c) for c in sig["accent_bgr"])

    patch = np.zeros((scale * 2 + 20, scale * 2 + 20, 3), dtype=np.uint8)
    pc = scale + 10

    if shape == "hex":
        pts = np.array(
            [
                [
                    int(pc + scale * 0.85 * math.cos(math.radians(a + angle_deg))),
                    int(pc + scale * 0.85 * math.sin(math.radians(a + angle_deg))),
                ]
                for a in range(0, 360, 60)
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(patch, [pts], primary)
        cv2.circle(patch, (pc, pc), int(scale * 0.42), accent, -1)
        cv2.circle(patch, (pc, pc), int(scale * 0.18), (28, 30, 34), -1)
        dots = 6 if sig.get("marker") == "6-dot" else 4
        for i in range(dots):
            ang = math.radians(angle_deg + i * (360 / dots))
            dx = int(pc + scale * 0.62 * math.cos(ang))
            dy = int(pc + scale * 0.62 * math.sin(ang))
            cv2.circle(patch, (dx, dy), max(3, scale // 10), (245, 245, 245), -1)
    elif shape == "gear":
        cv2.circle(patch, (pc, pc), int(scale * 0.72), primary, -1)
        for i in range(12):
            ang = math.radians(angle_deg + i * 30)
            tx = int(pc + scale * 0.84 * math.cos(ang))
            ty = int(pc + scale * 0.84 * math.sin(ang))
            cv2.circle(patch, (tx, ty), max(4, scale // 7), primary, -1)
        cv2.circle(patch, (pc, pc), int(scale * 0.35), accent, -1)
        cv2.rectangle(
            patch,
            (pc - scale // 8, pc - scale // 8),
            (pc + scale // 8, pc + scale // 8),
            (28, 30, 34),
            -1,
        )
    elif shape == "block":
        rect = ((pc, pc), (scale * 1.45, scale * 1.05), angle_deg)
        box = np.int32(cv2.boxPoints(rect))
        cv2.fillPoly(patch, [box], primary)
        for offset in (-scale // 3, 0, scale // 3):
            rad = math.radians(angle_deg)
            px = int(pc + offset * math.cos(rad))
            py = int(pc + offset * math.sin(rad))
            cv2.circle(patch, (px, py), max(4, scale // 8), accent, -1)
    elif shape == "l_bracket":
        p1 = ((pc - int(scale * 0.2), pc), (scale * 0.55, scale * 1.5), angle_deg)
        p2 = ((pc + int(scale * 0.25), pc + int(scale * 0.45)), (scale * 1.2, scale * 0.48), angle_deg)
        cv2.fillPoly(patch, [np.int32(cv2.boxPoints(p1))], primary)
        cv2.fillPoly(patch, [np.int32(cv2.boxPoints(p2))], primary)
        cv2.circle(patch, (pc - int(scale * 0.2), pc - int(scale * 0.35)), max(4, scale // 9), accent, -1)
        cv2.circle(patch, (pc + int(scale * 0.35), pc + int(scale * 0.45)), max(4, scale // 9), accent, -1)
    elif shape == "ring":
        cv2.circle(patch, (pc, pc), int(scale * 0.82), primary, -1)
        cv2.circle(patch, (pc, pc), int(scale * 0.56), accent, 3)
        cv2.circle(patch, (pc, pc), int(scale * 0.38), (28, 30, 34), -1)
    elif shape == "triangle":
        pts = np.array(
            [
                [
                    int(pc + scale * 0.85 * math.cos(math.radians(a + angle_deg))),
                    int(pc + scale * 0.85 * math.sin(math.radians(a + angle_deg))),
                ]
                for a in (0, 120, 240)
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(patch, [pts], primary)
        cv2.circle(patch, (pc, pc), int(scale * 0.22), accent, -1)
    elif shape == "diamond":
        pts = np.array(
            [
                [
                    int(pc + scale * (0.9 if i % 2 == 0 else 0.55) * math.cos(math.radians(i * 90 + angle_deg))),
                    int(pc + scale * (0.9 if i % 2 == 0 else 0.55) * math.sin(math.radians(i * 90 + angle_deg))),
                ]
                for i in range(4)
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(patch, [pts], primary)
        cv2.line(patch, tuple(pts[0]), tuple(pts[2]), accent, 3)
    else:  # cross / unknown washer
        r1 = ((pc, pc), (scale * 1.5, scale * 0.45), angle_deg)
        r2 = ((pc, pc), (scale * 0.45, scale * 1.5), angle_deg)
        cv2.fillPoly(patch, [np.int32(cv2.boxPoints(r1))], primary)
        cv2.fillPoly(patch, [np.int32(cv2.boxPoints(r2))], primary)
        cv2.circle(patch, (pc, pc), int(scale * 0.2), accent, -1)

    mask = np.any(patch > 0, axis=2)
    h, w = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x0 = max(0, cx - pc)
    y0 = max(0, cy - pc)
    x1 = min(w, x0 + pw)
    y1 = min(h, y0 + ph)
    sx1 = x1 - x0
    sy1 = y1 - y0
    sub_mask = mask[:sy1, :sx1]
    roi = canvas[y0:y1, x0:x1]
    roi[sub_mask] = patch[:sy1, :sx1][sub_mask]

    ys, xs = np.where(sub_mask)
    if len(xs) == 0:
        return [max(0, cx - scale), max(0, cy - scale), min(w, cx + scale), min(h, cy + scale)]

    if occluded:
        bx1 = int(x0 + xs.min())
        by1 = int(y0 + ys.min())
        bx2 = int(x0 + xs.max())
        by2 = int(y0 + ys.max())
        cv2.rectangle(canvas, (bx1, by1), (bx1 + (bx2 - bx1) // 4, by2), (42, 44, 48), -1)

    pad = 4
    return [
        max(0, int(x0 + xs.min()) - pad),
        max(0, int(y0 + ys.min()) - pad),
        min(w, int(x0 + xs.max()) + pad),
        min(h, int(y0 + ys.max()) + pad),
    ]


def render_bench_frame(
    items: list[dict[str, Any]],
    *,
    width: int = 640,
    height: int = 480,
    seed: int = 0,
    low_light: bool = False,
    motion_blur: bool = False,
    occluded: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Create a realistic 3-channel workbench image and ground-truth labels."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    base_val = 28 if not low_light else 14
    canvas = np.full((height, width, 3), base_val, dtype=np.uint8)
    # Subtle matte bench texture
    noise = np_rng.integers(-4, 5, size=(height, width, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv2.line(canvas, (0, 38), (width, 38), (38, 40, 44), 2)

    annotations: list[dict[str, Any]] = []
    centers = [(width // 2, height // 2)] if len(items) == 1 else [
        (width // 3, height // 2),
        (2 * width // 3, height // 2),
    ]

    for idx, spec in enumerate(items):
        cx, cy = centers[idx]
        cx += rng.randint(-35, 35)
        cy += rng.randint(-25, 25)
        scale = rng.randint(44, 58)
        angle = rng.uniform(-25.0, 25.0)
        bbox = _draw_part(
            canvas,
            spec,
            cx=cx,
            cy=cy,
            scale=scale,
            angle_deg=angle,
            occluded=(occluded and idx == 0),
        )
        annotations.append(
            {
                "bbox": bbox,
                "class": "part",
                "catalog_id": spec["catalog_id"],
                "description": spec.get("description", spec["name"]),
            }
        )

    if low_light:
        canvas = np.clip(canvas.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
    if motion_blur:
        kernel = np.zeros((5, 5), dtype=np.float32)
        kernel[2, :] = 1.0 / 5.0
        canvas = cv2.filter2D(canvas, -1, kernel)

    return canvas, annotations


def split_by_session(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split records 70/15/15 by session_id so test scenes never overlap training scenes."""
    by_session: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_session.setdefault(rec["session_id"], []).append(rec)

    sessions = sorted(by_session)
    n = len(sessions)
    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(round(n * 0.15)))
    if n_train + n_val >= n and n >= 3:
        n_train = n - 2
        n_val = 1

    train_sess = set(sessions[:n_train])
    val_sess = set(sessions[n_train : n_train + n_val])
    test_sess = set(sessions[n_train + n_val :])

    return {
        "train": [r for s in sorted(train_sess) for r in by_session[s]],
        "val": [r for s in sorted(val_sess) for r in by_session[s]],
        "test": [r for s in sorted(test_sess) for r in by_session[s]],
    }


def synthesize_bench_dataset(out_root: Path) -> dict[str, Any]:
    """Generate multi-session bench dataset with known, unknown, empty, 2-item, and low-light cases."""
    catalog = load_bench_catalog()
    raw_dir = out_root / "raw"
    splits_dir = out_root / "splits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    sessions = [
        "sess-01-morning",
        "sess-02-morning",
        "sess-03-midday",
        "sess-04-midday",
        "sess-05-afternoon",
        "sess-06-afternoon",
        "sess-07-evening",
        "sess-08-val",
        "sess-09-val",
        "sess-10-test-frozen",
        "sess-11-test-frozen",
    ]

    records: list[dict[str, Any]] = []
    seed = 100
    for s_idx, session_id in enumerate(sessions):
        sess_dir = raw_dir / session_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        # 2 frames per catalog part + 2 unknown + 1 empty + 1 two-item + 1 low-light
        scenarios: list[tuple[list[dict[str, Any]], dict[str, bool], str]] = []
        for item in catalog:
            scenarios.append(([item], {"low_light": False, "occluded": False}, EXPECTED_ACTION_BY_PART[item["catalog_id"]]))
            scenarios.append(([item], {"low_light": False, "occluded": (s_idx % 3 == 0)}, EXPECTED_ACTION_BY_PART[item["catalog_id"]]))
        scenarios.append(([UNKNOWN_SPECS[s_idx % len(UNKNOWN_SPECS)]], {"low_light": False}, "escalate"))
        scenarios.append(([UNKNOWN_SPECS[(s_idx + 1) % len(UNKNOWN_SPECS)]], {"low_light": True}, "escalate"))
        scenarios.append(([], {"low_light": False}, "ignore"))
        scenarios.append(([catalog[0], catalog[2]], {"low_light": False}, "alert"))
        scenarios.append(([catalog[0]], {"low_light": True, "motion_blur": True}, "log"))

        for f_idx, (items, flags, expected_action) in enumerate(scenarios):
            seed += 1
            img, annotations = render_bench_frame(
                items,
                seed=seed,
                low_light=flags.get("low_light", False),
                motion_blur=flags.get("motion_blur", False),
                occluded=flags.get("occluded", False),
            )
            img_path = sess_dir / f"frame_{f_idx:03d}.jpg"
            cv2.imwrite(str(img_path), img)
            rel_path = str(img_path.relative_to(REPO_ROOT)) if img_path.is_relative_to(REPO_ROOT) else str(img_path)
            records.append(
                {
                    "frame_id": f"{session_id}_{f_idx:03d}",
                    "session_id": session_id,
                    "image_path": rel_path,
                    "width": 640,
                    "height": 480,
                    "lighting": "low_light" if flags.get("low_light") else "normal",
                    "annotations": annotations,
                    "expected_action": expected_action,
                }
            )

    splits = split_by_session(records)
    manifest_hashes: dict[str, str] = {}
    for name, split_records in splits.items():
        dest = splits_dir / f"{name}.json"
        payload = json.dumps(split_records, indent=2) + "\n"
        dest.write_text(payload, encoding="utf-8")
        manifest_hashes[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    freeze_info = {
        "split_policy": "70/15/15 by session_id",
        "counts": {k: len(v) for k, v in splits.items()},
        "sha256": manifest_hashes,
    }
    (splits_dir / "manifest.json").write_text(json.dumps(freeze_info, indent=2) + "\n", encoding="utf-8")
    return freeze_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare session-split dataset for swarm training")
    parser.add_argument("--synthesize-bench", action="store_true", help="Generate multi-session local bench dataset")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args()

    if args.synthesize_bench:
        info = synthesize_bench_dataset(args.out_dir)
        print(json.dumps(info, indent=2))
        return
    print("Pass --synthesize-bench to build the reproducible local bench dataset.")


if __name__ == "__main__":
    main()
