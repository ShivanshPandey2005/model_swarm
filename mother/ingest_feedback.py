"""Validate and stage resolved human escalation feedback for future training/indexing."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from swarm_common.config import REPO_ROOT

VALID_CATALOG_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
ALLOWED_ACTIONS = {"log", "alert", "escalate", "ignore"}
APPROVED_REVIEW_STATUSES = {"approved", "resolved"}


def _resolve_crop_path(raw_crop: str, feedback_dir: Path) -> Path | None:
    candidate = Path(raw_crop)
    if candidate.is_absolute():
        return candidate if candidate.exists() else None
    for base in (REPO_ROOT, feedback_dir):
        joined = (base / candidate).resolve()
        if joined.exists():
            return joined
    return None


def _load_allowed_catalog_ids(catalog_path: Path | None) -> set[str] | None:
    if catalog_path is None or not catalog_path.exists():
        return None
    entries = json.loads(catalog_path.read_text(encoding="utf-8"))
    return {str(entry["catalog_id"]) for entry in entries if isinstance(entry, dict) and "catalog_id" in entry}


def validate_feedback_record(
    record: Any,
    *,
    feedback_dir: Path,
    allowed_catalog_ids: set[str] | None = None,
    require_crops: bool = True,
) -> tuple[bool, str, list[Path]]:
    """Validate one resolved feedback JSON record and verify its referenced crop files."""
    if not isinstance(record, dict):
        return False, "record_not_object", []

    for field in ("trace_id", "stage", "reason", "resolved_catalog_id", "expected_action", "resolved_at"):
        val = record.get(field)
        if not isinstance(val, str) or not val.strip():
            return False, f"missing_or_empty_{field}", []

    review_status = record.get("review_status")
    if review_status is not None and review_status not in APPROVED_REVIEW_STATUSES:
        return False, f"unreviewed_status_{review_status}", []

    catalog_id = record["resolved_catalog_id"].strip()
    if catalog_id != "unknown":
        if not VALID_CATALOG_ID_RE.match(catalog_id):
            return False, "invalid_catalog_id_format", []
        if allowed_catalog_ids is not None and catalog_id not in allowed_catalog_ids:
            return False, f"unknown_catalog_reference_{catalog_id}", []

    action = record["expected_action"].strip()
    if action not in ALLOWED_ACTIONS:
        return False, f"invalid_expected_action_{action}", []

    raw_crops = record.get("crops", [])
    if not isinstance(raw_crops, list):
        return False, "invalid_crops_list", []

    valid_crops: list[Path] = []
    for raw_crop in raw_crops:
        if not isinstance(raw_crop, str) or not raw_crop.strip():
            continue
        crop_path = _resolve_crop_path(raw_crop.strip(), feedback_dir)
        if crop_path is None:
            return False, f"missing_crop_{raw_crop}", []
        img = cv2.imread(str(crop_path))
        if img is None or img.size == 0:
            return False, f"unreadable_crop_{raw_crop}", []
        valid_crops.append(crop_path)

    if require_crops and not valid_crops:
        return False, "no_valid_crops", []

    return True, "ok", valid_crops


def ingest_feedback(
    *,
    feedback_dir: Path | None = None,
    out_dir: Path | None = None,
    catalog_path: Path | None = None,
    require_crops: bool = True,
) -> dict[str, Any]:
    """Validate resolved feedback files and copy approved crops/records into a staging folder.

    Never invokes training or replaces production artifacts in models/.
    """
    src_dir = (feedback_dir or (REPO_ROOT / "data" / "feedback")).resolve()
    dest_dir = (out_dir or (REPO_ROOT / "data" / "feedback_staged")).resolve()
    models_root = (REPO_ROOT / "models").resolve()
    if dest_dir == models_root or models_root in dest_dir.parents:
        raise ValueError(f"Refusing to stage feedback inside production models directory: {dest_dir}")

    cat_path = catalog_path if catalog_path is not None else (REPO_ROOT / "data" / "catalog" / "parts_catalog.json")
    allowed_ids = _load_allowed_catalog_ids(cat_path)

    dest_dir.mkdir(parents=True, exist_ok=True)
    crops_out_root = dest_dir / "crops"
    crops_out_root.mkdir(parents=True, exist_ok=True)

    json_files = sorted(src_dir.glob("*.json")) if src_dir.exists() else []
    seen_traces: set[str] = set()
    staged_records: list[dict[str, Any]] = []
    rejected_details: list[dict[str, str]] = []
    by_catalog: dict[str, int] = {}

    for jf in json_files:
        try:
            record = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            rejected_details.append({"file": jf.name, "reason": "malformed_json"})
            continue

        ok, reason, crop_paths = validate_feedback_record(
            record,
            feedback_dir=src_dir,
            allowed_catalog_ids=allowed_ids,
            require_crops=require_crops,
        )
        if not ok:
            rejected_details.append({"file": jf.name, "reason": reason})
            continue

        trace_id = record["trace_id"].strip()
        if trace_id in seen_traces:
            rejected_details.append({"file": jf.name, "reason": "duplicate_trace_id"})
            continue
        seen_traces.add(trace_id)

        cid = record["resolved_catalog_id"].strip()
        cls_dir = crops_out_root / cid
        cls_dir.mkdir(parents=True, exist_ok=True)
        staged_crops: list[str] = []
        for idx, src_crop in enumerate(crop_paths):
            dst_crop = cls_dir / f"{trace_id}_crop{idx}{src_crop.suffix or '.jpg'}"
            shutil.copy2(src_crop, dst_crop)
            staged_crops.append(
                str(dst_crop.relative_to(REPO_ROOT)) if dst_crop.is_relative_to(REPO_ROOT) else str(dst_crop)
            )

        staged_entry = {
            "trace_id": trace_id,
            "stage": record["stage"],
            "reason": record["reason"],
            "resolved_catalog_id": cid,
            "expected_action": record["expected_action"].strip(),
            "notes": str(record.get("notes", "")),
            "resolved_at": record["resolved_at"],
            "staged_crops": staged_crops,
            "source_file": jf.name,
        }
        staged_records.append(staged_entry)
        by_catalog[cid] = by_catalog.get(cid, 0) + 1

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source_dir": str(src_dir),
        "auto_train_triggered": False,
        "production_models_modified": False,
        "accepted": len(staged_records),
        "rejected": len(rejected_details),
        "by_catalog_id": dict(sorted(by_catalog.items())),
        "records": staged_records,
        "rejected_details": rejected_details,
    }
    manifest_path = dest_dir / "staged_feedback.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "scanned": len(json_files),
        "accepted": len(staged_records),
        "rejected": len(rejected_details),
        "by_catalog_id": dict(sorted(by_catalog.items())),
        "rejected_details": rejected_details,
        "manifest_path": str(manifest_path),
        "production_models_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and stage reviewed feedback crops for retraining")
    parser.add_argument("--feedback-dir", type=Path, default=REPO_ROOT / "data" / "feedback")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "feedback_staged")
    parser.add_argument("--catalog", type=Path, default=REPO_ROOT / "data" / "catalog" / "parts_catalog.json")
    args = parser.parse_args()

    summary = ingest_feedback(
        feedback_dir=args.feedback_dir,
        out_dir=args.out_dir,
        catalog_path=args.catalog,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
