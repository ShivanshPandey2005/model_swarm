"""Single-image and batch runner for local MLX Qwen3-VL-2B-Instruct-4bit labeling."""

from __future__ import annotations

import argparse
import json
import re
import resource
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
from huggingface_hub import snapshot_download
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.structured import build_json_schema_logits_processor
from mother.distill_label import (
    _SCHEMA_VALIDATOR,
    PARENT_LABEL_JSON_SCHEMA,
    _bbox_iou,
    _build_prompt,
    _convert_bbox_to_pixels,
    _measure_rss_mb,
    filter_duplicate_and_subpart_objects,
)
from swarm_common.config import REPO_ROOT

DEFAULT_MLX_MODEL = "mlx-community/Qwen3-VL-2B-Instruct-4bit"
DEFAULT_MAX_TOKENS = 768


def _macos_memory_pressure() -> dict[str, Any]:
    """Read system-wide macOS memory free percentage via `memory_pressure -Q`."""
    info: dict[str, Any] = {}
    try:
        proc = subprocess.run(
            ["memory_pressure", "-Q"],
            capture_output=True,
            text=True,
            check=False,
        )
        raw = proc.stdout.strip()
        info["raw"] = raw
        match = re.search(r"System-wide memory free percentage:\s*(\d+)%", raw)
        if match:
            info["free_pct"] = int(match.group(1))
    except Exception as exc:
        info["error"] = str(exc)
    return info


def _build_catalog_entries(manifest_images: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build sorted candidate catalog entries (known classes only, excluding 'unknown')."""
    seen_cids: dict[str, dict[str, str]] = {}
    for rec in manifest_images:
        if not rec.get("is_unknown") and rec["catalog_id"] not in seen_cids:
            seen_cids[rec["catalog_id"]] = {
                "catalog_id": rec["catalog_id"],
                "class_name": rec["class_name"],
                "category": rec["category"],
            }
    return sorted(seen_cids.values(), key=lambda c: c["catalog_id"])


def _label_one_loaded_image(
    *,
    model: Any,
    processor: Any,
    schema_proc: Any,
    target_rec: dict[str, Any],
    catalog_entries: list[dict[str, str]],
    model_ref: str,
    raw_out_dir: Path,
    max_tokens: int,
    temperature: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run inference for one image using an already-loaded model & compiled grammar."""
    image_id = target_rec["image_id"]
    img_path = REPO_ROOT / target_rec["image_path"]
    sys_prompt, usr_prompt = _build_prompt(
        image_id,
        target_rec["width"],
        target_rec["height"],
        catalog_entries,
    )
    formatted_prompt = apply_chat_template(
        processor,
        model.config,
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": usr_prompt},
        ],
        num_images=1,
    )

    if hasattr(schema_proc, "reset"):
        schema_proc.reset()
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    vm_before = _measure_rss_mb()
    t_inf0 = time.perf_counter()
    raw_text = ""
    parsed_json: dict[str, Any] | None = None
    err_msg: str | None = None
    gen_meta: dict[str, Any] = {}
    try:
        result = generate(
            model,
            processor,
            formatted_prompt,
            image=str(img_path),
            max_tokens=max_tokens,
            temperature=temperature,
            logits_processors=[schema_proc],
            verbose=False,
        )
        raw_text = result.text
        gen_meta = {
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "total_tokens": result.total_tokens,
            "prompt_tps": round(result.prompt_tps, 2),
            "generation_tps": round(result.generation_tps, 2),
            "mlx_result_peak_memory_gb": round(result.peak_memory, 4),
            "finish_reason": result.finish_reason,
        }
        parsed_json = json.loads(raw_text)
        _SCHEMA_VALIDATOR.validate(parsed_json)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:500]
    inference_ms = round((time.perf_counter() - t_inf0) * 1000.0, 2)

    vm_after = _measure_rss_mb()
    os_peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)
    mlx_peak_gb = (
        round(mx.get_peak_memory() / (1024.0**3), 4)
        if hasattr(mx, "get_peak_memory")
        else gen_meta.get("mlx_result_peak_memory_gb")
    )

    pixel_objects: list[dict[str, Any]] = []
    all_boxes_sane = False
    raw_best_iou = 0.0
    if parsed_json and parsed_json.get("objects"):
        all_boxes_sane = True
        for obj in parsed_json["objects"]:
            px_box, scale_mode = _convert_bbox_to_pixels(
                obj["bbox"],
                width=target_rec["width"],
                height=target_rec["height"],
            )
            bw = px_box[2] - px_box[0]
            bh = px_box[3] - px_box[1]
            sane = (
                bw >= 8.0
                and bh >= 8.0
                and px_box[2] <= target_rec["width"]
                and px_box[3] <= target_rec["height"]
            )
            if not sane:
                all_boxes_sane = False
            obj_best_iou = 0.0
            for ref_b in target_rec.get("reference_boxes_px", []):
                obj_best_iou = max(obj_best_iou, _bbox_iou(px_box, ref_b))
            raw_best_iou = max(raw_best_iou, obj_best_iou)
            pixel_objects.append(
                {
                    **obj,
                    "raw_bbox": obj["bbox"],
                    "bbox_px": px_box,
                    "bbox_scale_inferred": scale_mode,
                    "bbox_sane": sane,
                    "ref_iou": round(obj_best_iou, 4),
                }
            )

    filtered_objects, suppressed_objects, containment_warnings = filter_duplicate_and_subpart_objects(
        pixel_objects
    )

    filtered_best_iou = 0.0
    for obj in filtered_objects:
        filtered_best_iou = max(filtered_best_iou, float(obj.get("ref_iou", 0.0)))

    top_cid = str(filtered_objects[0]["candidate_catalog_id"]) if filtered_objects else "unknown"
    expected_cid = str(target_rec["catalog_id"])
    is_unknown_img = bool(target_rec.get("is_unknown"))

    # Known images count at most 1 unique image-level match (sub-parts/duplicates never count as extra matches).
    top1_correct = (not is_unknown_img) and bool(filtered_objects) and (top_cid == expected_cid)
    any_correct = (not is_unknown_img) and any(
        o["candidate_catalog_id"] == expected_cid for o in filtered_objects
    )
    unknown_rejected_cleanly = (
        is_unknown_img
        and err_msg is None
        and all(o["candidate_catalog_id"] == "unknown" for o in filtered_objects)
    )
    template_copying_suspected = len(pixel_objects) >= len(catalog_entries)

    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    raw_out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_out_dir / f"{image_id}.parent.json"
    raw_record = {
        "image_id": image_id,
        "image_path": target_rec["image_path"],
        "split": target_rec.get("split"),
        "width": target_rec["width"],
        "height": target_rec["height"],
        "expected_catalog_id": expected_cid,
        "expected_class": target_rec["class_name"],
        "is_unknown_image": is_unknown_img,
        "reference_boxes_px": target_rec.get("reference_boxes_px", []),
        "parent_model": model_ref,
        "runtime": "mlx-vlm 0.8.5 (Apple Metal)",
        "schema_max_items": PARENT_LABEL_JSON_SCHEMA["properties"]["objects"].get("maxItems"),
        "max_tokens": max_tokens,
        "raw_response_text": raw_text,
        "json_valid": err_msg is None,
        "error": err_msg,
        "bbox_sane": all_boxes_sane,
        "best_ref_iou": round(filtered_best_iou if filtered_objects else raw_best_iou, 4),
        "raw_best_ref_iou": round(raw_best_iou, 4),
        "top_predicted_catalog_id": top_cid,
        "top1_catalog_match": top1_correct,
        "any_catalog_match": any_correct,
        "unknown_rejected_cleanly": unknown_rejected_cleanly,
        "template_copying_suspected": template_copying_suspected,
        "inference_ms": inference_ms,
        "generation_meta": gen_meta,
        "objects": pixel_objects,
        "filtered_objects": filtered_objects,
        "suppressed_objects": suppressed_objects,
        "containment_warnings": containment_warnings,
    }
    raw_path.write_text(json.dumps(raw_record, indent=2) + "\n", encoding="utf-8")

    raw_resolved = raw_path.resolve()
    repo_resolved = REPO_ROOT.resolve()
    rel_raw = str(raw_resolved.relative_to(repo_resolved)) if raw_resolved.is_relative_to(repo_resolved) else str(raw_resolved)

    telemetry = {
        "image_id": image_id,
        "split": target_rec.get("split"),
        "expected_catalog_id": expected_cid,
        "expected_class": target_rec["class_name"],
        "is_unknown_image": is_unknown_img,
        "inference_ms": inference_ms,
        "generation_meta": gen_meta,
        "os_peak_rss_mb": os_peak_rss_mb,
        "mlx_peak_memory_gb": mlx_peak_gb,
        "pageouts_delta": (
            int(vm_after.get("pageouts", 0)) - int(vm_before.get("pageouts", 0))
            if "pageouts" in vm_before and "pageouts" in vm_after
            else None
        ),
        "json_valid": err_msg is None,
        "bbox_sane": all_boxes_sane,
        "raw_num_objects": len(pixel_objects),
        "filtered_num_objects": len(filtered_objects),
        "suppressed_count": len(suppressed_objects),
        "containment_warnings_count": len(containment_warnings),
        "top_predicted_catalog_id": top_cid,
        "top1_catalog_match": top1_correct,
        "any_catalog_match": any_correct,
        "unknown_rejected_cleanly": unknown_rejected_cleanly,
        "template_copying_suspected": template_copying_suspected,
        "best_ref_iou": raw_record["best_ref_iou"],
        "error": err_msg,
        "raw_response_file": rel_raw,
    }
    return raw_record, telemetry


def run_single_image_mlx(
    *,
    manifest_path: Path,
    image_id: str,
    raw_out_dir: Path,
    benchmark_out: Path,
    model_ref: str = DEFAULT_MLX_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Load local MLX model once and run one-image labeling benchmark."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest["images"]
    target_rec = next((r for r in images if r["image_id"] == image_id), None)
    if target_rec is None:
        raise ValueError(f"Image ID {image_id!r} not found in {manifest_path}")
    catalog_entries = _build_catalog_entries(images)

    vm_before = _measure_rss_mb()
    mp_before = _macos_memory_pressure()

    local_model_path = (
        str(Path(model_ref))
        if Path(model_ref).exists()
        else snapshot_download(model_ref, local_files_only=True)
    )
    t_load0 = time.perf_counter()
    model, processor = load(local_model_path)
    model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

    t_schema0 = time.perf_counter()
    schema_proc = build_json_schema_logits_processor(
        processor.tokenizer,
        PARENT_LABEL_JSON_SCHEMA,
    )
    schema_build_ms = round((time.perf_counter() - t_schema0) * 1000.0, 2)
    vm_after_load = _measure_rss_mb()

    _, telemetry = _label_one_loaded_image(
        model=model,
        processor=processor,
        schema_proc=schema_proc,
        target_rec=target_rec,
        catalog_entries=catalog_entries,
        model_ref=model_ref,
        raw_out_dir=raw_out_dir,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    vm_end = _measure_rss_mb()
    mp_end = _macos_memory_pressure()
    benchmark = {
        "parent_model": model_ref,
        "runtime": "mlx-vlm 0.8.5",
        "device": str(mx.default_device()),
        **telemetry,
        "image_dimensions": [target_rec["width"], target_rec["height"]],
        "reference_boxes_px": target_rec.get("reference_boxes_px", []),
        "model_load_ms": model_load_ms,
        "schema_build_ms": schema_build_ms,
        "total_wall_ms": round(model_load_ms + schema_build_ms + telemetry["inference_ms"], 2),
        "mem_before": vm_before,
        "mem_after_load": vm_after_load,
        "mem_end": vm_end,
        "pageouts_delta": (
            int(vm_end.get("pageouts", 0)) - int(vm_before.get("pageouts", 0))
            if "pageouts" in vm_before and "pageouts" in vm_end
            else None
        ),
        "memory_pressure_before": mp_before,
        "memory_pressure_after": mp_end,
    }
    benchmark_out.parent.mkdir(parents=True, exist_ok=True)
    benchmark_out.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    return benchmark


def run_batch_mlx(
    *,
    manifest_path: Path,
    raw_out_dir: Path,
    summary_out: Path | None = None,
    model_ref: str = DEFAULT_MLX_MODEL,
    limit: int | None = None,
    overwrite: bool = False,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Reuse one loaded MLX model and one compiled JSON grammar across a batch of images."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_images: list[dict[str, Any]] = manifest["images"]
    catalog_entries = _build_catalog_entries(all_images)
    images = all_images[:limit] if limit is not None else all_images

    raw_out_dir.mkdir(parents=True, exist_ok=True)
    vm_start = _measure_rss_mb()
    mp_start = _macos_memory_pressure()

    pending_indices = [
        i
        for i, rec in enumerate(images)
        if overwrite or not (raw_out_dir / f"{rec['image_id']}.parent.json").exists()
    ]

    model = processor = schema_proc = None
    model_load_ms = 0.0
    schema_build_ms = 0.0
    if pending_indices:
        local_model_path = (
            str(Path(model_ref))
            if Path(model_ref).exists()
            else snapshot_download(model_ref, local_files_only=True)
        )
        t_load0 = time.perf_counter()
        model, processor = load(local_model_path)
        model_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)

        t_schema0 = time.perf_counter()
        schema_proc = build_json_schema_logits_processor(
            processor.tokenizer,
            PARENT_LABEL_JSON_SCHEMA,
        )
        schema_build_ms = round((time.perf_counter() - t_schema0) * 1000.0, 2)

    samples: list[dict[str, Any]] = []
    for idx, rec in enumerate(images, start=1):
        img_id = rec["image_id"]
        out_path = raw_out_dir / f"{img_id}.parent.json"
        if out_path.exists() and not overwrite:
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            out_resolved = out_path.resolve()
            repo_resolved = REPO_ROOT.resolve()
            rel_out = str(out_resolved.relative_to(repo_resolved)) if out_resolved.is_relative_to(repo_resolved) else str(out_resolved)
            samples.append(
                {
                    "image_id": img_id,
                    "split": rec.get("split"),
                    "expected_catalog_id": rec["catalog_id"],
                    "expected_class": rec["class_name"],
                    "is_unknown_image": bool(rec.get("is_unknown")),
                    "inference_ms": saved.get("inference_ms", 0.0),
                    "generation_meta": saved.get("generation_meta", {}),
                    "json_valid": bool(saved.get("json_valid")),
                    "bbox_sane": bool(saved.get("bbox_sane")),
                    "raw_num_objects": len(saved.get("objects", [])),
                    "filtered_num_objects": len(saved.get("filtered_objects", saved.get("objects", []))),
                    "suppressed_count": len(saved.get("suppressed_objects", [])),
                    "containment_warnings_count": len(saved.get("containment_warnings", [])),
                    "top_predicted_catalog_id": saved.get("top_predicted_catalog_id", "unknown"),
                    "top1_catalog_match": bool(saved.get("top1_catalog_match")),
                    "any_catalog_match": bool(saved.get("any_catalog_match")),
                    "unknown_rejected_cleanly": bool(saved.get("unknown_rejected_cleanly")),
                    "best_ref_iou": float(saved.get("best_ref_iou", 0.0)),
                    "error": saved.get("error"),
                    "raw_response_file": rel_out,
                }
            )
            continue

        _, tel = _label_one_loaded_image(
            model=model,
            processor=processor,
            schema_proc=schema_proc,
            target_rec=rec,
            catalog_entries=catalog_entries,
            model_ref=model_ref,
            raw_out_dir=raw_out_dir,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        samples.append(tel)
        print(
            f"[{idx}/{len(images)}] {img_id} ({rec['catalog_id']}:{rec['class_name']}) "
            f"json={tel['json_valid']} top1={tel['top_predicted_catalog_id']} "
            f"kept={tel['filtered_num_objects']} supp={tel['suppressed_count']} "
            f"iou={tel['best_ref_iou']:.4f} {tel['inference_ms']:.0f}ms",
            flush=True,
        )

    vm_end = _measure_rss_mb()
    mp_end = _macos_memory_pressure()
    os_peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 2)

    lats = [float(s["inference_ms"]) for s in samples if float(s.get("inference_ms", 0.0)) > 0]
    known_rows = [s for s in samples if not s["is_unknown_image"]]
    unknown_rows = [s for s in samples if s["is_unknown_image"]]
    valid_ious = [float(s["best_ref_iou"]) for s in known_rows if s["json_valid"]]
    metal_peaks = [
        float(s["generation_meta"]["mlx_result_peak_memory_gb"])
        for s in samples
        if s.get("generation_meta", {}).get("mlx_result_peak_memory_gb") is not None
    ]

    summary = {
        "parent_model": model_ref,
        "runtime": "mlx-vlm 0.8.5 (reused single load + single compiled llguidance grammar)",
        "device": str(mx.default_device()),
        "schema_max_items": PARENT_LABEL_JSON_SCHEMA["properties"]["objects"].get("maxItems"),
        "max_tokens": max_tokens,
        "images_total": len(samples),
        "images_newly_labeled": len(pending_indices),
        "model_load_ms": model_load_ms,
        "schema_build_ms": schema_build_ms,
        "json_valid_count": sum(1 for s in samples if s["json_valid"]),
        "json_valid_rate": round(sum(1 for s in samples if s["json_valid"]) / len(samples), 4) if samples else 0.0,
        "known_total": len(known_rows),
        "known_top1_matches": sum(1 for s in known_rows if s["top1_catalog_match"]),
        "known_any_matches": sum(1 for s in known_rows if s["any_catalog_match"]),
        "unknown_total": len(unknown_rows),
        "unknown_rejected_cleanly": sum(1 for s in unknown_rows if s["unknown_rejected_cleanly"]),
        "suppressed_duplicates_or_subparts_total": sum(int(s["suppressed_count"]) for s in samples),
        "containment_warnings_total": sum(int(s["containment_warnings_count"]) for s in samples),
        "mean_inference_ms": round(statistics.mean(lats), 2) if lats else 0.0,
        "median_inference_ms": round(statistics.median(lats), 2) if lats else 0.0,
        "mean_known_iou_all": round(statistics.mean(float(s["best_ref_iou"]) for s in known_rows), 4) if known_rows else 0.0,
        "mean_known_iou_json_valid": round(statistics.mean(valid_ious), 4) if valid_ious else 0.0,
        "peak_metal_gb": max(metal_peaks) if metal_peaks else None,
        "os_peak_rss_mb": os_peak_rss_mb,
        "mem_start": vm_start,
        "mem_end": vm_end,
        "pageouts_delta": (
            int(vm_end.get("pageouts", 0)) - int(vm_start.get("pageouts", 0))
            if "pageouts" in vm_start and "pageouts" in vm_end
            else None
        ),
        "memory_pressure_before": mp_start,
        "memory_pressure_after": mp_end,
        "failed_count": sum(1 for s in samples if not s["json_valid"]),
        "failed_items": [
            {"image_id": s["image_id"], "error": s["error"]}
            for s in samples
            if not s["json_valid"]
        ],
        "samples": samples,
    }
    if summary_out is not None:
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local MLX Qwen3-VL-2B-Instruct-4bit labeling")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "data" / "distill" / "dataset_manifest.json")
    parser.add_argument("--image-id", default=None, help="Run a single image benchmark")
    parser.add_argument("--batch", action="store_true", help="Run batch mode across manifest images reusing model & grammar")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--model", default=DEFAULT_MLX_MODEL)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "raw_parent_labels_mlx_v2",
    )
    parser.add_argument(
        "--benchmark-out",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "mlx_qwen3vl_1image_benchmark.json",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=REPO_ROOT / "data" / "distill" / "mlx_qwen3vl_batch_summary.json",
    )
    args = parser.parse_args()

    if args.batch:
        summary = run_batch_mlx(
            manifest_path=args.manifest,
            raw_out_dir=args.out_dir,
            summary_out=args.summary_out,
            model_ref=args.model,
            limit=args.limit,
            overwrite=args.overwrite,
            max_tokens=args.max_tokens,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=2))
        return

    target_id = args.image_id or "043f3655deab6e7c"
    result = run_single_image_mlx(
        manifest_path=args.manifest,
        image_id=target_id,
        raw_out_dir=args.out_dir,
        benchmark_out=args.benchmark_out,
        model_ref=args.model,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
