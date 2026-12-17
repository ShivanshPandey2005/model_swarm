"""Session-based dataset capture CLI using cv2.VideoCapture(0) with pHash dedup & 70/15/15 split."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import imagehash
from camera.capture import parse_camera_source
from data.prepare_dataset import split_by_session
from PIL import Image
from swarm_common.config import REPO_ROOT


def capture_session_frames(
    *,
    source: int | str = 0,
    out_dir: Path,
    catalog_id: str,
    session_id: str,
    lighting: str = "normal",
    max_frames: int = 20,
    interval_s: float = 0.4,
    phash_threshold: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Capture frames from webcam/video into session directory and return manifest records."""
    parsed = parse_camera_source(source)
    cap = cv2.VideoCapture(parsed)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera_source={parsed!r}")

    sess_dir = out_dir / "images" / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    kept_hashes: list[imagehash.ImageHash] = []
    records: list[dict[str, Any]] = []
    attempt = 0
    max_attempts = max(max_frames * 5, 30)

    try:
        while len(records) < max_frames and attempt < max_attempts:
            ok, frame = cap.read()
            attempt += 1
            if not ok or frame is None:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ph = imagehash.phash(Image.fromarray(rgb))
            if kept_hashes and any(abs(ph - prev) <= phash_threshold for prev in kept_hashes):
                sleep_fn(interval_s)
                continue
            kept_hashes.append(ph)
            fname = f"{session_id}_{len(records):03d}.jpg"
            dest = sess_dir / fname
            cv2.imwrite(str(dest), frame)
            h, w = frame.shape[:2]
            rel_path = str(dest.relative_to(REPO_ROOT)) if dest.is_relative_to(REPO_ROOT) else str(dest)
            records.append(
                {
                    "frame_id": f"{session_id}_{len(records):03d}",
                    "session_id": session_id,
                    "catalog_id": catalog_id,
                    "image_path": rel_path,
                    "width": w,
                    "height": h,
                    "lighting": lighting,
                    "phash": str(ph),
                    "annotations": [],
                }
            )
            if len(records) < max_frames:
                sleep_fn(interval_s)
    finally:
        cap.release()
    return records


def build_session_splits(records: list[dict[str, Any]], splits_dir: Path) -> dict[str, Any]:
    """Split captured records 70/15/15 strictly by session_id and write frozen split JSONs."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    grouped = split_by_session(records)
    hashes: dict[str, str] = {}
    for name, rows in grouped.items():
        dest = splits_dir / f"{name}.json"
        txt = json.dumps(rows, indent=2) + "\n"
        dest.write_text(txt, encoding="utf-8")
        hashes[name] = hashlib.sha256(txt.encode("utf-8")).hexdigest()

    manifest = {
        "split_policy": "70/15/15 by session_id",
        "counts": {k: len(v) for k, v in grouped.items()},
        "sha256": hashes,
    }
    (splits_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Capture multi-session dataset frames from webcam")
    parser.add_argument("--source", default="0", help="Webcam index (0) or video path")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "webcam_capture")
    parser.add_argument("--catalog-id", required=True, help="Catalog ID, 'unknown', or 'background'")
    parser.add_argument("--session-id", required=True, help="Unique session ID (determines split boundary)")
    parser.add_argument("--lighting", choices=["normal", "low_light", "bright"], default="normal")
    parser.add_argument("--frames", type=int, default=20, help="Frames to capture in this session")
    parser.add_argument("--interval-s", type=float, default=0.35, help="Delay between sampled frames")
    parser.add_argument("--phash-threshold", type=int, default=4, help="Minimum Hamming distance for dedup")
    parser.add_argument("--rebuild-splits", action="store_true", help="Write 70/15/15 splits from accumulated manifest")
    args = parser.parse_args()

    manifest_path = args.out_dir / "capture_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"images": []}
    captured = capture_session_frames(
        source=args.source,
        out_dir=args.out_dir,
        catalog_id=args.catalog_id,
        session_id=args.session_id,
        lighting=args.lighting,
        max_frames=args.frames,
        interval_s=args.interval_s,
        phash_threshold=args.phash_threshold,
    )
    by_fid = {r["frame_id"]: r for r in existing["images"]}
    for rec in captured:
        by_fid[rec["frame_id"]] = rec
    all_records = sorted(by_fid.values(), key=lambda r: (r["session_id"], r["frame_id"]))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"images": all_records}, indent=2) + "\n", encoding="utf-8")

    out: dict[str, Any] = {"captured": len(captured), "total_records": len(all_records), "manifest": str(manifest_path)}
    if args.rebuild_splits and len({r["session_id"] for r in all_records}) >= 3:
        out["splits"] = build_session_splits(all_records, args.out_dir / "splits")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
