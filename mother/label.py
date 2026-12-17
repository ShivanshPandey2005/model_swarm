"""Step 2 & 3: Mother pre-labeling via Ollama structured JSON, Label Studio export, and error gate."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from typing import Any

import cv2
import httpx
from mother.prompts import LABEL_JSON_SCHEMA, LABEL_SYSTEM_PROMPT
from swarm_common.config import REPO_ROOT


def call_ollama_chat(
    *,
    prompt: str,
    system_prompt: str,
    model: str | None = None,
    host: str | None = None,
    images_b64: list[str] | None = None,
    json_schema: dict[str, Any] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Send a chat request to Ollama on 127.0.0.1 or the configured private GPU server."""
    base_url = host or os.environ.get("SWARM_MOTHER_URL", "http://127.0.0.1:11434")
    target_model = model or os.environ.get("SWARM_MOTHER_MODEL", "qwen3-vl:32b")
    user_msg: dict[str, Any] = {"role": "user", "content": prompt}
    if images_b64:
        user_msg["images"] = images_b64

    body: dict[str, Any] = {
        "model": target_model,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": system_prompt},
            user_msg,
        ],
    }
    if json_schema is not None:
        body["format"] = json_schema

    resp = httpx.post(f"{base_url.rstrip('/')}/api/chat", json=body, timeout=timeout_s)
    resp.raise_for_status()
    content = resp.json()["message"]["content"]
    return json.loads(content) if json_schema is not None else {"text": content}


def _heuristic_box_fallback(image_path: Path) -> list[dict[str, Any]]:
    """Fallback box extractor when VLM boxes are coarse or running without a GPU server."""
    img = cv2.imread(str(image_path))
    if img is None:
        return []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = float(gray[:24, :24].mean())
    diff = cv2.absdiff(gray, int(bg))
    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects: list[dict[str, Any]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 900:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        objects.append(
            {
                "class": "part",
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
                "description": "Foreground bench part detected by fallback contour proposal",
            }
        )
    return objects


def prelabel_image(
    image_path: Path,
    *,
    use_ollama: bool = True,
    overwrite: bool = False,
) -> Path:
    """Call mother to pre-label an image and write <stem>.mother.json without overwriting."""
    raw_out = image_path.with_suffix(".mother.json")
    if raw_out.exists() and not overwrite:
        return raw_out

    objects: list[dict[str, Any]]
    source = "ollama"
    if use_ollama:
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        try:
            res = call_ollama_chat(
                prompt="Locate and describe all parts visible on the workbench.",
                system_prompt=LABEL_SYSTEM_PROMPT,
                images_b64=[encoded],
                json_schema=LABEL_JSON_SCHEMA,
            )
            objects = res.get("objects", [])
        except Exception:
            source = "fallback_box_proposal"
            objects = _heuristic_box_fallback(image_path)
    else:
        source = "fallback_box_proposal"
        objects = _heuristic_box_fallback(image_path)

    payload = {
        "image_path": str(image_path),
        "source": source,
        "objects": objects,
    }
    raw_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return raw_out


def export_label_studio_tasks(records: list[dict[str, Any]], out_path: Path) -> Path:
    """Export pre-labels in Label Studio import JSON format."""
    tasks: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        width = rec["width"]
        height = rec["height"]
        predictions = []
        for ann in rec.get("annotations", []):
            x1, y1, x2, y2 = ann["bbox"]
            predictions.append(
                {
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "value": {
                        "x": round(100.0 * x1 / width, 2),
                        "y": round(100.0 * y1 / height, 2),
                        "width": round(100.0 * (x2 - x1) / width, 2),
                        "height": round(100.0 * (y2 - y1) / height, 2),
                        "rectanglelabels": [ann.get("catalog_id", ann.get("class", "part"))],
                    },
                }
            )
        tasks.append(
            {
                "id": idx + 1,
                "data": {"image": rec["image_path"], "session_id": rec["session_id"]},
                "predictions": [{"model_version": "mother-qwen3vl", "result": predictions}],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    return out_path


def compute_label_error_rate(
    mother_labels: list[dict[str, Any]],
    human_labels: list[dict[str, Any]],
    *,
    iou_threshold: float = 0.5,
) -> float:
    """Measure mother error rate on human-reviewed frames (gate: < 10%)."""
    if not human_labels:
        return 0.0
    mismatches = 0
    for pred, gt in zip(mother_labels, human_labels, strict=True):
        p_objs = pred.get("objects", [])
        g_objs = gt.get("objects", [])
        if len(p_objs) != len(g_objs):
            mismatches += 1
            continue
        matched = all(
            p.get("class") == g.get("class") and _bbox_iou(p["bbox"], g["bbox"]) >= iou_threshold
            for p, g in zip(p_objs, g_objs, strict=True)
        )
        if not matched:
            mismatches += 1
    return mismatches / len(human_labels)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-label frames using the mother model")
    parser.add_argument("--images-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--offline-fallback", action="store_true", help="Skip Ollama HTTP call")
    args = parser.parse_args()

    images = sorted(args.images_dir.rglob("*.jpg"))
    written = [prelabel_image(p, use_ollama=not args.offline_fallback) for p in images]
    print(f"Pre-labeled {len(written)} images")


if __name__ == "__main__":
    main()
