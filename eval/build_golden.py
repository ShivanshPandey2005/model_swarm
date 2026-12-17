"""Build the 200-clip golden evaluation set (page 14 specification)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
from data.prepare_dataset import (
    EXPECTED_ACTION_BY_PART,
    UNKNOWN_SPECS,
    load_bench_catalog,
    render_bench_frame,
)
from swarm_common.config import REPO_ROOT


def build_golden_set(out_dir: Path, *, frames_per_clip: int = 3) -> dict[str, Any]:
    """Generate 200 short 3-frame clips meeting minimum category quotas."""
    catalog = load_bench_catalog()
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    plan: list[tuple[str, list[dict[str, Any]], dict[str, bool], str]] = []
    # >= 30 unknown items (35)
    for i in range(35):
        spec = UNKNOWN_SPECS[i % len(UNKNOWN_SPECS)]
        plan.append(("unknown", [spec], {"low_light": (i % 5 == 0)}, "escalate"))
    # >= 20 empty scenes (25)
    for i in range(25):
        plan.append(("empty", [], {"low_light": (i % 4 == 0)}, "ignore"))
    # >= 20 two-item scenes (25)
    for i in range(25):
        p1 = catalog[i % len(catalog)]
        p2 = catalog[(i + 1 + (i // len(catalog))) % len(catalog)]
        plan.append(("two_items", [p1, p2], {"low_light": False}, "alert"))
    # >= 20 low-light scenes (25)
    for i in range(25):
        part = catalog[i % len(catalog)]
        plan.append(("low_light", [part], {"low_light": True}, EXPECTED_ACTION_BY_PART[part["catalog_id"]]))
    # 90 normal / occluded / motion-blurred known scenes -> total 200 clips
    for i in range(90):
        part = catalog[i % len(catalog)]
        plan.append(
            (
                "normal",
                [part],
                {"low_light": False, "occluded": (i % 5 == 0), "motion_blur": (i % 7 == 0)},
                EXPECTED_ACTION_BY_PART[part["catalog_id"]],
            )
        )

    assert len(plan) == 200
    clips: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for idx, (category, items, flags, expected_action) in enumerate(plan):
        counts[category] = counts.get(category, 0) + 1
        clip_id = f"clip_{idx:03d}"
        clip_dir = clips_dir / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        frame_paths: list[str] = []
        base_seed = 5000 + idx * 10
        for f_idx in range(frames_per_clip):
            img, _ = render_bench_frame(
                items,
                seed=base_seed + f_idx,
                low_light=flags.get("low_light", False),
                motion_blur=flags.get("motion_blur", False),
                occluded=flags.get("occluded", False),
            )
            fp = clip_dir / f"f{f_idx:02d}.jpg"
            cv2.imwrite(str(fp), img)
            frame_paths.append(str(fp.relative_to(REPO_ROOT)) if fp.is_relative_to(REPO_ROOT) else str(fp))

        clips.append(
            {
                "clip_id": clip_id,
                "category": category,
                "lighting": "low_light" if flags.get("low_light") else "normal",
                "expected_catalog_ids": [it["catalog_id"] for it in items],
                "expected_action": expected_action,
                "frames": frame_paths,
            }
        )

    manifest = {
        "total_clips": len(clips),
        "category_counts": counts,
        "clips": clips,
    }
    (out_dir / "golden.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"total_clips": len(clips), "category_counts": counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 200-clip golden evaluation set")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "eval" / "golden")
    args = parser.parse_args()
    summary = build_golden_set(args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
