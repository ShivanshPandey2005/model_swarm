"""JSON schema loader and strict envelope/payload validation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_VERSION = "1.0"
MAX_MESSAGE_BYTES = 262_144
CONTRACTS_DIR = Path(__file__).resolve().parent

TOPIC_SCHEMAS: dict[str, str] = {
    "swarm/frames": "frame_event",
    "swarm/c1/request": "c1_request",
    "swarm/c1/result": "c1_result",
    "swarm/c2/request": "c2_request",
    "swarm/c2/result": "c2_result",
    "swarm/c3/request": "c3_request",
    "swarm/c3/result": "c3_result",
    "swarm/escalations": "escalation",
    "swarm/health": "health",
    "swarm/errors": "error",
}


class ContractError(ValueError):
    """Raised when an incoming or outgoing swarm message breaks its contract."""


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted with millisecond precision and trailing Z."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@lru_cache(maxsize=32)
def _get_validator(schema_name: str) -> Draft202012Validator:
    schema_path = CONTRACTS_DIR / f"{schema_name}.schema.json"
    if not schema_path.exists():
        raise ContractError(f"Unknown schema: {schema_name}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _parse_json_message(raw: bytes | str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        encoded = json.dumps(raw, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_MESSAGE_BYTES:
            raise ContractError(
                f"Message exceeds {MAX_MESSAGE_BYTES} byte limit ({len(encoded)} bytes)"
            )
        return raw

    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
    else:
        raise ContractError(f"Unsupported message type: {type(raw).__name__}")

    if len(raw_bytes) > MAX_MESSAGE_BYTES:
        raise ContractError(
            f"Message exceeds {MAX_MESSAGE_BYTES} byte limit ({len(raw_bytes)} bytes)"
        )

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ContractError(f"Invalid JSON payload: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ContractError("Envelope must decode to a JSON object")
    return parsed


def _validate_against(data: dict[str, Any], schema_name: str) -> None:
    validator = _get_validator(schema_name)
    errors = sorted(validator.iter_errors(data), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.path) or "<root>"
        raise ContractError(f"{schema_name} validation failed at {location}: {first.message}")


def validate_envelope(
    raw: bytes | str | dict[str, Any],
    payload_schema: str | None = None,
) -> dict[str, Any]:
    """Validate envelope header and optional payload schema."""
    msg = _parse_json_message(raw)
    _validate_against(msg, "envelope")

    try:
        UUID(msg["trace_id"])
    except ValueError as exc:
        raise ContractError(f"Invalid trace_id UUID: {msg['trace_id']}") from exc

    ts_value = msg["frame_ts"].replace("Z", "+00:00")
    try:
        datetime.fromisoformat(ts_value)
    except ValueError as exc:
        raise ContractError(f"Invalid frame_ts timestamp: {msg['frame_ts']}") from exc

    if payload_schema is not None:
        _validate_against(msg["payload"], payload_schema)

    return msg


def validate_topic_message(topic: str, raw: bytes | str | dict[str, Any]) -> dict[str, Any]:
    """Validate a message against the schema bound to an MQTT topic."""
    schema_name = TOPIC_SCHEMAS.get(topic)
    if schema_name is None:
        raise ContractError(f"Unregistered topic: {topic}")
    return validate_envelope(raw, payload_schema=schema_name)


def make_envelope(
    *,
    trace_id: str,
    producer: str,
    model_version: str,
    payload: dict[str, Any],
    frame_ts: str | None = None,
    schema_version: str = SCHEMA_VERSION,
    payload_schema: str | None = None,
) -> dict[str, Any]:
    """Construct and validate a swarm envelope dict."""
    envelope = {
        "trace_id": trace_id,
        "frame_ts": frame_ts or utc_now_iso(),
        "producer": producer,
        "model_version": model_version,
        "schema_version": schema_version,
        "payload": payload,
    }
    return validate_envelope(envelope, payload_schema=payload_schema)
