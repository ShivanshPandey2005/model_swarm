"""Contract schema and boundary validation tests."""

from __future__ import annotations

import json
import uuid

import pytest
from contracts import (
    MAX_MESSAGE_BYTES,
    ContractError,
    make_envelope,
    validate_topic_message,
)
from hypothesis import given, settings
from hypothesis import strategies as st


def test_roundtrip_all_topics() -> None:
    tid = str(uuid.uuid4())
    samples = {
        "swarm/frames": {
            "frame_id": "f-001",
            "camera_id": "bench-cam-1",
            "session_id": "sess-01",
            "frame_ref": "/tmp/frames/f-001.jpg",
            "width": 1920,
            "height": 1080,
            "motion_score": 0.14,
            "lighting": "normal",
        },
        "swarm/c1/request": {
            "frame_ref": "/tmp/frames/f-001.jpg",
            "session_id": "sess-01",
            "frame_index": 1,
        },
        "swarm/c1/result": {
            "detections": [
                {
                    "bbox": [100, 120, 420, 390],
                    "class": "part",
                    "confidence": 0.91,
                    "crop_ref": "/tmp/crops/c1.jpg",
                }
            ],
            "latency_ms": 18.2,
        },
        "swarm/c2/request": {
            "crops": [
                {
                    "bbox": [100, 120, 420, 390],
                    "class": "part",
                    "confidence": 0.91,
                    "crop_ref": "/tmp/crops/c1.jpg",
                }
            ]
        },
        "swarm/c2/result": {
            "matches": [
                {
                    "bbox": [100, 120, 420, 390],
                    "catalog_id": "4471-B",
                    "similarity": 0.94,
                }
            ],
            "latency_ms": 11.4,
        },
        "swarm/c3/request": {
            "matches": [
                {
                    "bbox": [100, 120, 420, 390],
                    "catalog_id": "4471-B",
                    "similarity": 0.94,
                }
            ],
            "scene_context": {
                "session_id": "sess-01",
                "new_items_only": True,
                "item_count": 1,
            },
        },
        "swarm/c3/result": {
            "decision": {
                "action": "log",
                "tool_calls": [
                    {
                        "tool": "log_event",
                        "args": {
                            "item_id": "4471-B",
                            "event_type": "received",
                            "note": "Order PO-1001 complete",
                        },
                    }
                ],
                "reason": "Matched part 4471-B to open order PO-1001",
                "confidence": 0.96,
            },
            "latency_ms": 140.0,
        },
        "swarm/escalations": {
            "stage": "child2",
            "reason": "Similarity below threshold",
            "crop_refs": ["/tmp/crops/c1.jpg"],
            "trace": {"c1": {}},
            "mother_description": None,
            "status": "open",
        },
        "swarm/health": {
            "service": "child1_perception",
            "status": "ok",
            "model_version": "child1-yolo26n-v1",
            "ts": "2026-12-16T12:00:00.000Z",
        },
        "swarm/errors": {
            "topic": "swarm/c1/request",
            "error": "bad json",
            "raw_size_bytes": 12,
        },
    }

    for topic, payload in samples.items():
        env = make_envelope(
            trace_id=tid,
            producer="test",
            model_version="test-v1",
            payload=payload,
        )
        validated = validate_topic_message(topic, json.dumps(env))
        assert validated["trace_id"] == tid


def test_rejects_oversized_and_malformed_messages() -> None:
    oversized = b"{" + b"a" * (MAX_MESSAGE_BYTES + 10) + b"}"
    with pytest.raises(ContractError, match="byte limit"):
        validate_topic_message("swarm/frames", oversized)

    with pytest.raises(ContractError, match="Invalid JSON"):
        validate_topic_message("swarm/frames", b"{not-json")

    with pytest.raises(ContractError, match="validation failed"):
        validate_topic_message(
            "swarm/c3/result",
            make_envelope(
                trace_id=str(uuid.uuid4()),
                producer="child3",
                model_version="v1",
                payload={
                    "decision": {
                        "action": "delete_everything",
                        "tool_calls": [],
                        "reason": "bad",
                        "confidence": 0.5,
                    }
                },
            ),
        )


@settings(max_examples=40)
@given(
    garbage=st.one_of(
        st.binary(min_size=0, max_size=512),
        st.text(min_size=0, max_size=512),
    )
)
def test_arbitrary_fuzz_bytes_raise_contract_error(garbage: bytes | str) -> None:
    with pytest.raises(ContractError):
        validate_topic_message("swarm/c1/request", garbage)
