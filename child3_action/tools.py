"""Typed database tool interface and rules.yaml validation for Child 3 and Orchestrator."""

from __future__ import annotations

import re
from typing import Any

from swarm_common.db import SwarmDatabase

VALID_CATALOG_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


class RuleViolationError(ValueError):
    """Raised when a proposed tool call violates orchestrator/rules.yaml."""


class SwarmTools:
    """Only database interface exposed to Child 3 and Orchestrator tool execution."""

    def __init__(self, db: SwarmDatabase) -> None:
        self.db = db

    def get_item(self, catalog_id: str) -> dict[str, Any] | None:
        return self.db.get_item(catalog_id)

    def get_open_orders(self, catalog_id: str) -> list[dict[str, Any]]:
        return self.db.get_open_orders(catalog_id)

    def log_event(
        self,
        item_id: str,
        event_type: str,
        note: str,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        return self.db.log_event(item_id=item_id, event_type=event_type, note=note, trace_id=trace_id)

    def raise_alert(
        self,
        level: str,
        message: str,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        return self.db.raise_alert(level=level, message=message, trace_id=trace_id)

    def escalate(self, reason: str) -> dict[str, Any]:
        return {"escalated": True, "reason": reason}


def validate_tool_call(call: dict[str, Any], rules: dict[str, Any]) -> None:
    """Validate tool name and argument constraints against rules.yaml."""
    tool_name = call.get("tool")
    args = call.get("args")
    if not isinstance(tool_name, str) or not isinstance(args, dict):
        raise RuleViolationError("Tool call must contain string 'tool' and object 'args'")

    policy = rules.get("tool_policy", {})
    allowed_tools = set(policy.get("allowed_tools", []))
    if tool_name not in allowed_tools:
        raise RuleViolationError(f"Tool '{tool_name}' is not in rules.yaml allowed_tools")

    constraints = policy.get("tool_args", {}).get(tool_name, {})
    required_args = set(constraints.get("required", []))
    allowed_args = set(constraints.get("allowed", required_args))
    missing = required_args - set(args)
    if missing:
        raise RuleViolationError(f"Tool '{tool_name}' missing required args: {sorted(missing)}")
    extra = set(args) - allowed_args
    if extra:
        raise RuleViolationError(f"Tool '{tool_name}' received unexpected args: {sorted(extra)}")

    if tool_name == "log_event":
        item_id = args["item_id"]
        event_type = args["event_type"]
        note = args["note"]
        if not isinstance(item_id, str) or not VALID_CATALOG_ID_RE.match(item_id):
            raise RuleViolationError(f"Invalid item_id format: {item_id!r}")
        valid_types = set(constraints.get("event_types", []))
        if valid_types and event_type not in valid_types:
            raise RuleViolationError(f"Invalid event_type '{event_type}'")
        max_len = int(constraints.get("max_note_length", 240))
        if not isinstance(note, str) or len(note) == 0 or len(note) > max_len:
            raise RuleViolationError(f"note must be a string between 1 and {max_len} chars")

    elif tool_name == "raise_alert":
        level = args["level"]
        message = args["message"]
        valid_levels = set(constraints.get("levels", ["info", "warn", "critical"]))
        if level not in valid_levels:
            raise RuleViolationError(f"Invalid alert level '{level}'")
        max_len = int(constraints.get("max_message_length", 240))
        if not isinstance(message, str) or len(message) == 0 or len(message) > max_len:
            raise RuleViolationError(f"message must be 1..{max_len} chars")

    elif tool_name == "escalate":
        reason = args["reason"]
        max_len = int(constraints.get("max_reason_length", 240))
        if not isinstance(reason, str) or len(reason) == 0 or len(reason) > max_len:
            raise RuleViolationError(f"reason must be 1..{max_len} chars")

    elif tool_name in {"get_item", "get_open_orders"}:
        cid = args["catalog_id"]
        if not isinstance(cid, str) or not VALID_CATALOG_ID_RE.match(cid):
            raise RuleViolationError(f"Invalid catalog_id: {cid!r}")


def execute_tool_call(
    tools: SwarmTools,
    call: dict[str, Any],
    *,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Execute an already-validated tool call."""
    tool_name = call["tool"]
    args = call["args"]
    if tool_name == "log_event":
        return tools.log_event(
            item_id=args["item_id"],
            event_type=args["event_type"],
            note=args["note"],
            trace_id=trace_id,
        )
    if tool_name == "raise_alert":
        return tools.raise_alert(
            level=args["level"],
            message=args["message"],
            trace_id=trace_id,
        )
    if tool_name == "escalate":
        return tools.escalate(reason=args["reason"])
    if tool_name == "get_item":
        return {"item": tools.get_item(args["catalog_id"])}
    if tool_name == "get_open_orders":
        return {"orders": tools.get_open_orders(args["catalog_id"])}
    raise RuleViolationError(f"Unsupported tool: {tool_name}")
