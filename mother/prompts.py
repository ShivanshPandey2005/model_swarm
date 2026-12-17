"""Fixed prompts and JSON schemas for the off-device mother model (Qwen3-VL / Gemma 4)."""

from __future__ import annotations

from typing import Any

LABEL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["objects"],
    "properties": {
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["class", "bbox", "description"],
                "properties": {
                    "class": {"type": "string"},
                    "bbox": {
                        "type": "array",
                        "minItems": 4,
                        "maxItems": 4,
                        "items": {"type": "number"},
                    },
                    "description": {"type": "string"},
                },
            },
        }
    },
}

PAIR_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["same_item", "confidence", "reason"],
    "properties": {
        "same_item": {"type": "boolean"},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
}

LABEL_SYSTEM_PROMPT = (
    "You are inspecting a fixed industrial workbench camera frame. "
    "Return strict JSON matching the schema with each visible part's class ('part'), "
    "pixel bounding box [x1, y1, x2, y2], and a concise physical description."
)

PAIR_SYSTEM_PROMPT = (
    "Compare two cropped workbench part images. Determine whether they depict the exact "
    "same catalog part (ignoring lighting and rotation). Respond with strict JSON only."
)

ESCALATION_SYSTEM_PROMPT = (
    "An edge smart-camera escalated an uncertain or unknown part crop. "
    "Describe its material, geometry, bolt/tooth pattern, and color so a technician "
    "can assign or add a catalog ID."
)

VARIATION_SYSTEM_PROMPT = (
    "Generate realistic tool-calling training variations for a warehouse receiving assistant. "
    "Use only the allowed functions: get_item, get_open_orders, log_event, raise_alert, escalate. "
    "Include missing records, conflicting orders, low-confidence inputs, and unknown items."
)
