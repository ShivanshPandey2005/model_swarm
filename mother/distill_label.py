"""Run local parent VLM inference (Ollama qwen3-vl:2b) to generate strict raw distillation labels."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
from jsonschema import Draft202012Validator
from swarm_common.config import REPO_ROOT

PARENT_LABEL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["image_id", "objects"],
    "properties": {
        "image_id": {"type": "string", "minLength": 1},
        "objects": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "part_name",
                    "bbox",
                    "short_description",
                    "candidate_catalog_id",
                    "confidence",
                ],
                "properties": {
                    "part_name": {"type": "string", "minLength": 1},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "short_description": {"type": "string", "minLength": 1},
                    "candidate_catalog_id": {"type": "string", "minLength": 1},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
            },
        },
    },
}

_SCHEMA_VALIDATOR = Draft202012Validator(PARENT_LABEL_JSON_SCHEMA)


def _measure_rss_mb() -> dict[str, Any]:
    """Read current RSS MB and macOS VM pageouts to track actual memory pressure."""
    stats: dict[str, Any] = {"python_rss_mb": 0.0, "ollama_rss_mb": 0.0, "combined_rss_mb": 0.0}
    try:
        proc = subprocess.run(
            ["ps", "-eo", "pid,rss,comm"],
            capture_output=True,
            text=True,
            check=False,
        )
        ollama_kb = 0
        self_kb = 0
        my_pid = os.getpid()
        for line in proc.stdout.splitlines()[1:]:
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            pid_s, rss_s, comm = parts
            pid = int(pid_s)
            rss = int(rss_s)
            if pid == my_pid:
                self_kb = rss
            if "ollama" in comm.lower():
                ollama_kb += rss
        stats["python_rss_mb"] = round(self_kb / 1024.0, 2)
        stats["ollama_rss_mb"] = round(ollama_kb / 1024.0, 2)
        stats["combined_rss_mb"] = round((self_kb + ollama_kb) / 1024.0, 2)
    except Exception:
        pass
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, check=False)
        for line in vm.stdout.splitlines():
            if "Pageouts:" in line or "Pages free:" in line or "Pages wired down:" in line:
                key, val = line.split(":", 1)
                stats[key.strip().lower().replace(" ", "_")] = int(val.strip().rstrip("."))
    except Exception:
        pass
    return stats


def _bbox_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _bbox_intersection(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    inter = _bbox_intersection(a, b)
    area_a = _bbox_area(a)
    area_b = _bbox_area(b)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def filter_duplicate_and_subpart_objects(
    objects: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.65,
    containment_threshold: float = 0.80,
    subpart_area_ratio: float = 0.75,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify same-class duplicate boxes and contained sub-parts via IoU & containment.

    Orders candidates from largest enclosing bounding box first (breaking near-equal
    area ties by descending confidence) so whole-object detections suppress redundant
    sub-parts (e.g. a phone screen inside a phone, or a visor inside a helmet) even
    when the sub-part reports slightly higher confidence. Returns:
    `(kept_objects, suppressed_objects, containment_warnings)`.
    """
    indexed = []
    for idx, obj in enumerate(objects):
        box = obj.get("bbox_px") or obj.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        indexed.append((idx, _bbox_area(box), float(obj.get("confidence", 0.0)), obj, box))

    # Process larger boxes first (bucket area within 5% ties by confidence) so whole
    # parent objects are retained before nested child sub-parts.
    ordered = sorted(indexed, key=lambda item: (-round(item[1], -1), -item[2], item[0]))

    # Track kept indices so returned primary predictions preserve catalog priority and VLM emission order.
    kept_with_idx: list[tuple[int, dict[str, Any]]] = []
    suppressed: list[dict[str, Any]] = []
    warnings_out: list[dict[str, Any]] = []

    for idx, area_b, _conf_b, obj_b, box_b in ordered:
        cid_b = str(obj_b.get("candidate_catalog_id", "unknown"))
        suppression_info: dict[str, Any] | None = None

        for _k_idx, kept_entry in kept_with_idx:
            box_a = kept_entry.get("bbox_px") or kept_entry.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            area_a = _bbox_area(box_a)
            cid_a = str(kept_entry.get("candidate_catalog_id", "unknown"))
            inter = _bbox_intersection(box_a, box_b)
            iou = _bbox_iou(box_a, box_b)
            contain_b_in_a = (inter / area_b) if area_b > 0 else 0.0

            if cid_a == cid_b:
                if iou >= iou_threshold:
                    suppression_info = {
                        "reason": "duplicate_same_class",
                        "parent_part_name": kept_entry.get("part_name"),
                        "parent_bbox_px": box_a,
                        "iou": round(iou, 4),
                        "containment": round(contain_b_in_a, 4),
                    }
                    break
                if (
                    cid_a != "unknown"
                    and area_a > 0
                    and area_b <= subpart_area_ratio * area_a
                    and contain_b_in_a >= containment_threshold
                ):
                    suppression_info = {
                        "reason": "subpart_contained_same_class",
                        "parent_part_name": kept_entry.get("part_name"),
                        "parent_bbox_px": box_a,
                        "iou": round(iou, 4),
                        "containment": round(contain_b_in_a, 4),
                    }
                    break
            elif contain_b_in_a >= containment_threshold or (
                area_a > 0 and (inter / area_a) >= containment_threshold
            ):
                warnings_out.append(
                    {
                        "warning": "cross_class_containment",
                        "kept_part_name": kept_entry.get("part_name"),
                        "kept_catalog_id": cid_a,
                        "other_part_name": obj_b.get("part_name"),
                        "other_catalog_id": cid_b,
                        "iou": round(iou, 4),
                        "containment_in_kept": round(contain_b_in_a, 4),
                    }
                )

        if suppression_info is not None:
            suppressed.append({**obj_b, "suppression": suppression_info})
        else:
            kept_with_idx.append((idx, obj_b))

    kept = [
        obj
        for _, obj in sorted(
            kept_with_idx,
            key=lambda pair: (str(pair[1].get("candidate_catalog_id", "unknown")) == "unknown", pair[0]),
        )
    ]
    return kept, suppressed, warnings_out


def _convert_bbox_to_pixels(
    raw_bbox: list[float],
    *,
    width: int,
    height: int,
) -> tuple[list[float], str]:
    """Handle Qwen3-VL 0..1000 relative boxes or [0..1] or pixel coordinates cleanly."""
    x1, y1, x2, y2 = [float(v) for v in raw_bbox]
    max_v = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if max_v <= 1.05:
        scale_mode = "normalized_0_1"
        px = [x1 * width, y1 * height, x2 * width, y2 * height]
    elif max_v <= 1000.0 and (max(width, height) != 1000):
        # Qwen3-VL defaults to 0..1000 coordinates when grounded as 2D boxes.
        scale_mode = "relative_0_1000"
        px = [x1 * width / 1000.0, y1 * height / 1000.0, x2 * width / 1000.0, y2 * height / 1000.0]
    else:
        scale_mode = "pixels"
        px = [x1, y1, x2, y2]

    cx1 = max(0.0, min(float(width), min(px[0], px[2])))
    cy1 = max(0.0, min(float(height), min(px[1], px[3])))
    cx2 = max(0.0, min(float(width), max(px[0], px[2])))
    cy2 = max(0.0, min(float(height), max(px[1], px[3])))
    return [round(cx1, 1), round(cy1, 1), round(cx2, 1), round(cy2, 1)], scale_mode


def _build_prompt(image_id: str, width: int, height: int, catalog_entries: list[dict[str, str]]) -> tuple[str, str]:
    catalog_lines = "\n".join(
        f"- {c['catalog_id']}: {c['class_name']} ({c['category']})"
        for c in catalog_entries
    )
    system_prompt = (
        "You inspect workshop and industrial equipment images to label candidate parts for a catalog index. "
        "Return STRICT JSON matching the schema with at most 3 distinct whole objects. "
        "Only select a candidate_catalog_id from the provided catalog if the visible object genuinely belongs "
        "to that exact category; any other object (such as a hand, laptop, monitor, table, glass, camera, knife, "
        "or cup if not listed in the catalog) MUST receive candidate_catalog_id 'unknown'. "
        "Do NOT split a single whole object into sub-parts (e.g., phone screen inside a phone, or visor/strap inside a helmet). "
        "Provide tight bounding box coordinates [x1, y1, x2, y2] on a 0 to 1000 normalized grid."
    )
    user_prompt = (
        f"Image ID: {image_id} (original dimensions {width}x{height} pixels).\n"
        f"Candidate Catalog:\n{catalog_lines}\n"
        "- unknown: Any object not belonging to one of the listed catalog categories above\n\n"
        "Inspect the image and list up to 3 most prominent distinct whole objects with part_name, bbox [x1, y1, x2, y2] (0..1000), "
        "short_description (material/shape/color), candidate_catalog_id, and confidence (0.0 to 1.0)."
    )
    return system_prompt, user_prompt


def run_parent_labeling(
    *,
    manifest_path: Path,
    raw_out_dir: Path,
    model: str = "qwen3-vl:2b",
    ollama_host: str = "http://127.0.0.1:11434",
    limit: int | None = None,
    overwrite: bool = False,
    timeout_s: float = 90.0,
    num_ctx: int | None = None,
) -> dict[str, Any]:
    """Run local Ollama VLM over manifest images and persist immutable raw parent label JSONs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images: list[dict[str, Any]] = manifest["images"]
    if limit is not None:
        images = images[:limit]

    # Build deduplicated candidate catalog list (known items only, excluding 'unknown').
    seen_cids: dict[str, dict[str, str]] = {}
    for rec in manifest["images"]:
        if not rec["is_unknown"] and rec["catalog_id"] not in seen_cids:
            seen_cids[rec["catalog_id"]] = {
                "catalog_id": rec["catalog_id"],
                "class_name": rec["class_name"],
                "category": rec["category"],
            }
    catalog_entries = sorted(seen_cids.values(), key=lambda c: c["catalog_id"])

    raw_out_dir.mkdir(parents=True, exist_ok=True)
    latencies_ms: list[float] = []
    peak_ollama_mb = 0.0
    peak_combined_mb = 0.0
    json_valid_count = 0
    bbox_sane_count = 0
    top1_agreement_known = 0
    known_evaluated = 0
    unknown_rejected = 0
    unknown_evaluated = 0
    ious: list[float] = []
    failed_items: list[dict[str, str]] = []
    results_summary: list[dict[str, Any]] = []

    mem_start = _measure_rss_mb()

    for idx, rec in enumerate(images):
        img_id = rec["image_id"]
        out_path = raw_out_dir / f"{img_id}.parent.json"
        if out_path.exists() and not overwrite:
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            if saved.get("json_valid"):
                json_valid_count += 1
            if saved.get("bbox_sane"):
                bbox_sane_count += 1
            if saved.get("latency_ms"):
                latencies_ms.append(float(saved["latency_ms"]))
            if saved.get("best_ref_iou") is not None:
                ious.append(float(saved["best_ref_iou"]))
            if not rec["is_unknown"]:
                known_evaluated += 1
                if saved.get("top_candidate_matches_manifest"):
                    top1_agreement_known += 1
            else:
                unknown_evaluated += 1
                if saved.get("predicted_unknown"):
                    unknown_rejected += 1
            results_summary.append(saved["compact"])
            continue

        img_path = REPO_ROOT / rec["image_path"]
        encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
        sys_prompt, usr_prompt = _build_prompt(img_id, rec["width"], rec["height"], catalog_entries)
        options: dict[str, Any] = {"temperature": 0}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": PARENT_LABEL_JSON_SCHEMA,
            "options": options,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": usr_prompt, "images": [encoded]},
            ],
        }

        t0 = time.perf_counter()
        raw_text = ""
        parsed_json: dict[str, Any] | None = None
        err_msg: str | None = None
        try:
            resp = httpx.post(f"{ollama_host.rstrip('/')}/api/chat", json=body, timeout=timeout_s)
            resp.raise_for_status()
            payload = resp.json()
            raw_text = str(payload["message"]["content"])
            parsed_json = json.loads(raw_text)
            _SCHEMA_VALIDATOR.validate(parsed_json)
            json_valid_count += 1
        except httpx.HTTPStatusError as exc:
            err_msg = f"HTTP {exc.response.status_code}: {exc.response.text}"[:400]
            failed_items.append({"image_id": img_id, "error": err_msg})
        except Exception as exc:
            err_msg = str(exc)[:300]
            failed_items.append({"image_id": img_id, "error": err_msg})

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies_ms.append(latency_ms)

        mem_now = _measure_rss_mb()
        peak_ollama_mb = max(peak_ollama_mb, mem_now["ollama_rss_mb"])
        peak_combined_mb = max(peak_combined_mb, mem_now["combined_rss_mb"])

        pixel_objects: list[dict[str, Any]] = []
        all_boxes_sane = False
        best_iou = 0.0
        top_cid = "unknown"
        if parsed_json and parsed_json.get("objects"):
            all_boxes_sane = True
            for obj in parsed_json["objects"]:
                px_box, scale_mode = _convert_bbox_to_pixels(
                    obj["bbox"],
                    width=rec["width"],
                    height=rec["height"],
                )
                bw = px_box[2] - px_box[0]
                bh = px_box[3] - px_box[1]
                sane = bw >= 8.0 and bh >= 8.0 and px_box[2] <= rec["width"] and px_box[3] <= rec["height"]
                if not sane:
                    all_boxes_sane = False
                pixel_objects.append(
                    {
                        **obj,
                        "raw_bbox": obj["bbox"],
                        "bbox_px": px_box,
                        "bbox_scale_inferred": scale_mode,
                        "bbox_sane": sane,
                    }
                )
                for ref_b in rec.get("reference_boxes_px", []):
                    best_iou = max(best_iou, _bbox_iou(px_box, ref_b))
            top_cid = str(pixel_objects[0]["candidate_catalog_id"])

        if all_boxes_sane:
            bbox_sane_count += 1
        if parsed_json is not None and pixel_objects:
            ious.append(round(best_iou, 4))

        known_match = (not rec["is_unknown"]) and any(o["candidate_catalog_id"] == rec["catalog_id"] for o in pixel_objects)
        if not rec["is_unknown"]:
            known_evaluated += 1
            if known_match:
                top1_agreement_known += 1
        else:
            unknown_evaluated += 1
            if top_cid == "unknown":
                unknown_rejected += 1

        compact = {
            "idx": idx + 1,
            "image_id": img_id,
            "expected_catalog_id": rec["catalog_id"],
            "expected_class": rec["class_name"],
            "top_predicted_catalog_id": top_cid,
            "num_objects": len(pixel_objects),
            "json_valid": err_msg is None,
            "bbox_sane": all_boxes_sane,
            "best_ref_iou": round(best_iou, 4),
            "latency_ms": latency_ms,
            "ollama_rss_mb": mem_now["ollama_rss_mb"],
            "error": err_msg,
        }
        results_summary.append(compact)

        raw_record = {
            "image_id": img_id,
            "image_path": rec["image_path"],
            "width": rec["width"],
            "height": rec["height"],
            "parent_model": model,
            "raw_response_text": raw_text,
            "json_valid": err_msg is None,
            "error": err_msg,
            "bbox_sane": all_boxes_sane,
            "best_ref_iou": round(best_iou, 4),
            "top_candidate_matches_manifest": known_match,
            "predicted_unknown": (top_cid == "unknown"),
            "latency_ms": latency_ms,
            "objects": pixel_objects,
            "compact": compact,
        }
        out_path.write_text(json.dumps(raw_record, indent=2) + "\n", encoding="utf-8")

    n = len(images)
    ordered_lat = sorted(latencies_ms)
    p50_ms = ordered_lat[len(ordered_lat) // 2] if ordered_lat else 0.0
    p95_ms = ordered_lat[min(len(ordered_lat) - 1, int(0.95 * (len(ordered_lat) - 1)))] if ordered_lat else 0.0
    mem_end = _measure_rss_mb()
    summary = {
        "parent_model": model,
        "images_processed": n,
        "json_valid_count": json_valid_count,
        "json_valid_rate": round(json_valid_count / n, 4) if n else 0.0,
        "bbox_sane_count": bbox_sane_count,
        "bbox_sane_rate": round(bbox_sane_count / n, 4) if n else 0.0,
        "mean_best_ref_iou": round(sum(ious) / len(ious), 4) if ious else 0.0,
        "known_evaluated": known_evaluated,
        "known_match_rate_vs_open_images": round(top1_agreement_known / known_evaluated, 4) if known_evaluated else 0.0,
        "unknown_evaluated": unknown_evaluated,
        "unknown_predicted_as_unknown": unknown_rejected,
        "latency_p50_ms": round(p50_ms, 2),
        "latency_p95_ms": round(p95_ms, 2),
        "mem_start": mem_start,
        "mem_end": mem_end,
        "peak_ollama_rss_mb": peak_ollama_mb,
        "peak_combined_rss_mb": peak_combined_mb,
        "pageouts_delta": (
            int(mem_end.get("pageouts", 0)) - int(mem_start.get("pageouts", 0))
            if "pageouts" in mem_start and "pageouts" in mem_end
            else None
        ),
        "failed_count": len(failed_items),
        "failed_items": failed_items,
        "samples": results_summary,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local parent VLM inference for dataset labeling")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "distill" / "dataset_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "distill" / "raw_parent_labels")
    parser.add_argument("--model", default="qwen3-vl:2b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_parent_labeling(
        manifest_path=args.manifest,
        raw_out_dir=args.out_dir,
        model=args.model,
        ollama_host=args.ollama_url,
        limit=args.limit,
        overwrite=args.overwrite,
        timeout_s=args.timeout,
        num_ctx=args.num_ctx,
    )
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
