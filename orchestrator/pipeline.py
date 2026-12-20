"""Deterministic hub-and-spoke swarm orchestrator (Rules 1-5)."""

from __future__ import annotations

import argparse
import contextlib
import os
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from child3_action.tools import (
    RuleViolationError,
    SwarmTools,
    execute_tool_call,
    validate_tool_call,
)
from contracts import make_envelope, utc_now_iso
from swarm_common.config import load_rules
from swarm_common.db import DatabaseUnavailableError, SwarmDatabase
from swarm_common.http_health import start_health_server
from swarm_common.mqtt_client import MqttConfig, PahoSwarmBus, SwarmBus


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass(slots=True)
class _TrackedObject:
    catalog_id: str
    bbox: list[float]
    last_seen_frame: int


@dataclass
class _PendingWaiter:
    event: threading.Event = field(default_factory=threading.Event)
    message: dict[str, Any] | None = None


class SwarmOrchestrator:
    """Routes frames through Children 1-3, checks rules.yaml, logs traces, and handles escalations."""

    REQUIRED_CHILDREN = ("child1_perception", "child2_matching", "child3_action")

    def __init__(
        self,
        bus: SwarmBus,
        db: SwarmDatabase,
        rules: dict[str, Any] | None = None,
        *,
        shadow_mode: bool = False,
        model_version: str = "orchestrator-1.0",
        max_degraded_frames: int | None = None,
        async_frames: bool = False,
    ) -> None:
        """`async_frames=True` is required on a real MQTT bus (PahoSwarmBus): its single dispatch
        thread delivers swarm/frames to this handler, and process_frame then blocks waiting for
        swarm/c1/result, which that same thread would have to deliver. Frames are therefore handed
        to a dedicated worker thread so the bus thread stays free. InMemorySwarmBus delivers
        synchronously, so tests and the offline replay keep the default (inline processing)."""
        self.bus = bus
        self.db = db
        self.tools = SwarmTools(db)
        self.rules = rules or load_rules()
        self.shadow_mode = shadow_mode
        self.model_version = model_version

        self._lock = threading.RLock()
        self._waiters: dict[tuple[str, str], _PendingWaiter] = {}
        self._frame_counters: dict[str, int] = {}
        self._persistence_streaks: dict[str, int] = {}
        self._active_scene: dict[str, list[_TrackedObject]] = {}

        now = time.monotonic()
        self._last_heartbeat: dict[str, float] = {svc: now for svc in self.REQUIRED_CHILDREN}
        self.degraded = False
        self.degraded_services: set[str] = set()
        self._degraded_alert_raised = False
        cap = (
            max_degraded_frames
            if max_degraded_frames is not None
            else int(self.rules.get("health", {}).get("max_degraded_frames", 256))
        )
        self.max_degraded_frames = max(1, int(cap))
        self.recorded_frames_while_degraded: deque[str] = deque(maxlen=self.max_degraded_frames)

        self._frame_queue: queue.Queue[dict[str, Any]] | None = None
        if async_frames:
            self._frame_queue = queue.Queue(maxsize=self.max_degraded_frames)
            threading.Thread(target=self._frame_worker, name="orchestrator-frames", daemon=True).start()

        self.bus.subscribe("swarm/frames", self._on_frame, role="orchestrator")
        self.bus.subscribe("swarm/c1/result", self._on_child_result, role="orchestrator")
        self.bus.subscribe("swarm/c2/result", self._on_child_result, role="orchestrator")
        self.bus.subscribe("swarm/c3/result", self._on_child_result, role="orchestrator")
        self.bus.subscribe("swarm/health", self._on_health, role="orchestrator")

    def _on_health(self, _topic: str, msg: dict[str, Any]) -> None:
        svc = msg["payload"]["service"]
        status = msg["payload"]["status"]
        with self._lock:
            if svc in self._last_heartbeat:
                if status == "ok":
                    self._last_heartbeat[svc] = time.monotonic()
                    self.degraded_services.discard(svc)
                    if not self.degraded_services and self.degraded:
                        self.degraded = False
                        self._degraded_alert_raised = False
                else:
                    self.degraded_services.add(svc)
                    self.degraded = True

    def check_heartbeats(self, now: float | None = None) -> bool:
        """Mark device degraded if any child is silent past child_silence_timeout_s."""
        timeout = float(self.rules.get("health", {}).get("child_silence_timeout_s", 2.0))
        current = time.monotonic() if now is None else now
        with self._lock:
            silent = {
                svc
                for svc, ts in self._last_heartbeat.items()
                if (current - ts) > timeout
            }
            if silent:
                self.degraded_services.update(silent)
                self.degraded = True
                if not self._degraded_alert_raised:
                    self._degraded_alert_raised = True
                    with contextlib.suppress(DatabaseUnavailableError):
                        self.tools.raise_alert(
                            level="critical",
                            message=f"Child service(s) silent > {timeout}s: {sorted(silent)}",
                        )
            elif not self.degraded_services:
                self.degraded = False
                self._degraded_alert_raised = False
            return self.degraded

    def _on_child_result(self, topic: str, msg: dict[str, Any]) -> None:
        key = (topic, msg["trace_id"])
        with self._lock:
            waiter = self._waiters.get(key)
        if waiter is not None:
            waiter.message = msg
            waiter.event.set()

    def _request_child(
        self,
        *,
        req_topic: str,
        res_topic: str,
        trace_id: str,
        frame_ts: str,
        payload: dict[str, Any],
        payload_schema: str,
        timeout_s: float,
    ) -> dict[str, Any] | None:
        waiter = _PendingWaiter()
        key = (res_topic, trace_id)
        with self._lock:
            self._waiters[key] = waiter
        try:
            env = make_envelope(
                trace_id=trace_id,
                frame_ts=frame_ts,
                producer="orchestrator",
                model_version=self.model_version,
                payload=payload,
                payload_schema=payload_schema,
            )
            self.bus.publish(req_topic, env, role="orchestrator")
            if not waiter.event.wait(timeout=timeout_s):
                return None
            return waiter.message
        finally:
            with self._lock:
                self._waiters.pop(key, None)

    def _on_frame(self, _topic: str, msg: dict[str, Any]) -> None:
        if self._frame_queue is None:
            self.process_frame(msg)
            return
        # Backpressure: drop the frame rather than stall the bus; the camera keeps streaming.
        with contextlib.suppress(queue.Full):
            self._frame_queue.put_nowait(msg)

    def _frame_worker(self) -> None:
        assert self._frame_queue is not None
        while True:
            msg = self._frame_queue.get()
            try:
                res = self.process_frame(msg)
                print(
                    f"orchestrator: session={msg['payload']['session_id']} trace={res.get('trace_id')} "
                    f"action={res.get('action')} reason={res.get('reason', '')}",
                    flush=True,
                )
            except Exception as exc:  # one bad frame must not kill the worker
                print(f"orchestrator: frame processing failed: {type(exc).__name__}: {exc}", flush=True)

    def _emit_escalation(
        self,
        *,
        trace_id: str,
        frame_ts: str,
        stage: str,
        reason: str,
        crop_refs: list[str],
        trace_data: dict[str, Any],
    ) -> None:
        with contextlib.suppress(DatabaseUnavailableError):
            self.db.record_escalation(
                trace_id=trace_id,
                stage=stage,
                reason=reason,
                crop_refs=crop_refs,
                trace=trace_data,
                mother_description=None,
            )
        env = make_envelope(
            trace_id=trace_id,
            frame_ts=frame_ts,
            producer="orchestrator",
            model_version=self.model_version,
            payload={
                "stage": stage,
                "reason": reason,
                "crop_refs": crop_refs,
                "trace": trace_data,
                "mother_description": None,
                "status": "open",
            },
            payload_schema="escalation",
        )
        self.bus.publish("swarm/escalations", env, role="orchestrator")

    def _filter_new_scene_items(
        self,
        session_id: str,
        frame_idx: int,
        matches: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        tracker_cfg = self.rules.get("scene_tracker", {})
        iou_thr = float(tracker_cfg.get("iou_match_threshold", 0.45))
        cooldown = int(tracker_cfg.get("cooldown_frames", 30))

        with self._lock:
            prev_items = [
                item
                for item in self._active_scene.get(session_id, [])
                if (frame_idx - item.last_seen_frame) <= cooldown
            ]

            new_matches: list[dict[str, Any]] = []
            updated: list[_TrackedObject] = []
            for match in matches:
                matched_prev = None
                for prev in prev_items:
                    if prev.catalog_id == match["catalog_id"] and _bbox_iou(prev.bbox, match["bbox"]) >= iou_thr:
                        matched_prev = prev
                        break
                if matched_prev is None:
                    new_matches.append(match)
                updated.append(
                    _TrackedObject(
                        catalog_id=match["catalog_id"],
                        bbox=match["bbox"],
                        last_seen_frame=frame_idx,
                    )
                )

            self._active_scene[session_id] = updated
            return new_matches

    def _record_trace_safe(
        self,
        *,
        trace_id: str,
        frame_ts: str,
        session_id: str,
        c1_msg: dict[str, Any] | None,
        c2_msg: dict[str, Any] | None,
        c3_msg: dict[str, Any] | None,
        final_action: str,
        t0: float,
    ) -> None:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        with contextlib.suppress(DatabaseUnavailableError):
            self.db.record_trace(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=c2_msg,
                c3_msg=c3_msg,
                final_action=final_action,
                latency_ms=latency_ms,
                shadow_mode=self.shadow_mode,
            )

    def process_frame(self, frame_env: dict[str, Any]) -> dict[str, Any]:
        """Run the deterministic Rule 3/4 pipeline for one incoming frame event."""
        t0 = time.perf_counter()
        payload = frame_env["payload"]
        trace_id = str(uuid.uuid4())
        frame_ts = frame_env["frame_ts"]
        session_id = payload["session_id"]

        with self._lock:
            if session_id not in self._frame_counters and len(self._frame_counters) >= 128:
                oldest = next(iter(self._frame_counters))
                self._frame_counters.pop(oldest, None)
                self._persistence_streaks.pop(oldest, None)
                self._active_scene.pop(oldest, None)
            frame_idx = self._frame_counters.get(session_id, 0)
            self._frame_counters[session_id] = frame_idx + 1
            if self.degraded:
                self.recorded_frames_while_degraded.append(payload["frame_ref"])
            pending_streak = self._persistence_streaks.get(session_id, 0)

        # Step 1: Motion check unless waiting on a Child 1 persistence streak.
        motion_min = float(self.rules.get("motion_min_score", 0.01))
        if float(payload["motion_score"]) < motion_min and pending_streak == 0:
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=None,
                c2_msg=None,
                c3_msg=None,
                final_action="ignore",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "ignore", "reason": "no_motion"}

        # Step 2: Child 1 perception.
        c1_cfg = self.rules.get("child1", {})
        c1_msg = self._request_child(
            req_topic="swarm/c1/request",
            res_topic="swarm/c1/result",
            trace_id=trace_id,
            frame_ts=frame_ts,
            payload={
                "frame_ref": payload["frame_ref"],
                "session_id": session_id,
                "frame_index": frame_idx,
            },
            payload_schema="c1_request",
            timeout_s=float(c1_cfg.get("request_timeout_s", 2.0)),
        )
        if c1_msg is None:
            with self._lock:
                self.degraded = True
                self.degraded_services.add("child1_perception")
            self._emit_escalation(
                trace_id=trace_id,
                frame_ts=frame_ts,
                stage="child1",
                reason="Child 1 perception timeout (> 2s)",
                crop_refs=[],
                trace_data={"frame": payload},
            )
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=None,
                c2_msg=None,
                c3_msg=None,
                final_action="escalate",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "escalate", "reason": "child1_timeout"}

        min_conf = float(c1_cfg.get("min_confidence", 0.50))
        band_max = float(c1_cfg.get("uncertain_band_max", 0.70))
        req_persist = int(c1_cfg.get("persistence_frames", 3))
        dets = [d for d in c1_msg["payload"]["detections"] if float(d["confidence"]) >= min_conf]

        if not dets:
            with self._lock:
                self._persistence_streaks[session_id] = 0
                self._active_scene.pop(session_id, None)
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=None,
                c3_msg=None,
                final_action="ignore",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "ignore", "reason": "no_detection"}

        max_conf = max(float(d["confidence"]) for d in dets)
        if max_conf <= band_max:
            with self._lock:
                streak = self._persistence_streaks.get(session_id, 0) + 1
                self._persistence_streaks[session_id] = streak
            if streak < req_persist:
                self._record_trace_safe(
                    trace_id=trace_id,
                    frame_ts=frame_ts,
                    session_id=session_id,
                    c1_msg=c1_msg,
                    c2_msg=None,
                    c3_msg=None,
                    final_action="ignore",
                    t0=t0,
                )
                return {
                    "trace_id": trace_id,
                    "action": "ignore",
                    "reason": f"persistence_wait_{streak}_of_{req_persist}",
                }
        with self._lock:
            self._persistence_streaks[session_id] = 0

        # Step 3: Child 2 matching.
        c2_cfg = self.rules.get("child2", {})
        c2_msg = self._request_child(
            req_topic="swarm/c2/request",
            res_topic="swarm/c2/result",
            trace_id=trace_id,
            frame_ts=frame_ts,
            payload={"crops": dets},
            payload_schema="c2_request",
            timeout_s=float(c2_cfg.get("request_timeout_s", 2.0)),
        )
        if c2_msg is None:
            with self._lock:
                self.degraded = True
                self.degraded_services.add("child2_matching")
            crop_refs = [d["crop_ref"] for d in dets]
            self._emit_escalation(
                trace_id=trace_id,
                frame_ts=frame_ts,
                stage="child2",
                reason="Child 2 matching timeout (> 2s)",
                crop_refs=crop_refs,
                trace_data={"c1": c1_msg["payload"]},
            )
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=None,
                c3_msg=None,
                final_action="escalate",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "escalate", "reason": "child2_timeout"}

        sim_threshold = float(c2_cfg.get("similarity_threshold", 0.90))
        matches = []
        for raw_match in c2_msg["payload"]["matches"]:
            match_entry = dict(raw_match)
            if (
                match_entry.get("catalog_id") != "unknown"
                and float(match_entry.get("similarity", 0.0)) < sim_threshold
            ):
                match_entry["catalog_id"] = "unknown"
            matches.append(match_entry)
        crop_refs = [d["crop_ref"] for d in dets]
        if all(m["catalog_id"] == "unknown" for m in matches):
            self._emit_escalation(
                trace_id=trace_id,
                frame_ts=frame_ts,
                stage="child2",
                reason="All detected objects returned unknown similarity",
                crop_refs=crop_refs,
                trace_data={"c1": c1_msg["payload"], "c2": c2_msg["payload"]},
            )
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=c2_msg,
                c3_msg=None,
                final_action="escalate",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "escalate", "reason": "unknown_item"}

        # Step 4: Scene tracker (avoid duplicate Child 3 calls for stationary items).
        new_matches = self._filter_new_scene_items(session_id, frame_idx, matches)
        if not new_matches:
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=c2_msg,
                c3_msg=None,
                final_action="ignore",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "ignore", "reason": "duplicate_scene_item"}

        # Step 5: Child 3 reasoning with retry-once on rule/schema failure.
        c3_cfg = self.rules.get("child3", {})
        max_retries = int(c3_cfg.get("max_retries", 1))
        c3_msg: dict[str, Any] | None = None
        valid_decision: dict[str, Any] | None = None
        last_err = "Child 3 timeout"

        for _attempt in range(max_retries + 1):
            c3_msg = self._request_child(
                req_topic="swarm/c3/request",
                res_topic="swarm/c3/result",
                trace_id=trace_id,
                frame_ts=frame_ts,
                payload={
                    "matches": new_matches,
                    "scene_context": {
                        "session_id": session_id,
                        "new_items_only": True,
                        "item_count": len(new_matches),
                    },
                },
                payload_schema="c3_request",
                timeout_s=float(c3_cfg.get("request_timeout_s", 2.0)),
            )
            if c3_msg is None:
                last_err = "Child 3 timeout (> 2s)"
                continue
            decision = c3_msg["payload"]["decision"]
            try:
                for call in decision.get("tool_calls", []):
                    validate_tool_call(call, self.rules)
                valid_decision = decision
                break
            except RuleViolationError as exc:
                last_err = f"Rule check rejected Child 3 tool call: {exc}"
                valid_decision = None

        if valid_decision is None:
            self._emit_escalation(
                trace_id=trace_id,
                frame_ts=frame_ts,
                stage="child3",
                reason=last_err,
                crop_refs=crop_refs,
                trace_data={
                    "c1": c1_msg["payload"],
                    "c2": c2_msg["payload"],
                    "c3": c3_msg["payload"] if c3_msg else None,
                },
            )
            self._record_trace_safe(
                trace_id=trace_id,
                frame_ts=frame_ts,
                session_id=session_id,
                c1_msg=c1_msg,
                c2_msg=c2_msg,
                c3_msg=c3_msg,
                final_action="escalate",
                t0=t0,
            )
            return {"trace_id": trace_id, "action": "escalate", "reason": last_err}

        action = valid_decision["action"]
        if action == "escalate":
            self._emit_escalation(
                trace_id=trace_id,
                frame_ts=frame_ts,
                stage="child3",
                reason=valid_decision["reason"],
                crop_refs=crop_refs,
                trace_data={
                    "c1": c1_msg["payload"],
                    "c2": c2_msg["payload"],
                    "c3": c3_msg["payload"],
                },
            )
        elif not self.shadow_mode:
            for call in valid_decision.get("tool_calls", []):
                if call["tool"] == "escalate":
                    continue
                try:
                    if (
                        call["tool"] == "log_event"
                        and call["args"].get("event_type") in {"received", "partial_received"}
                    ):
                        self.db.record_receiving_event(
                            item_id=call["args"]["item_id"],
                            event_type=call["args"]["event_type"],
                            note=call["args"]["note"],
                            trace_id=trace_id,
                            quantity=1,
                        )
                    else:
                        execute_tool_call(self.tools, call, trace_id=trace_id)
                except (DatabaseUnavailableError, ValueError) as exc:
                    self._emit_escalation(
                        trace_id=trace_id,
                        frame_ts=frame_ts,
                        stage="orchestrator",
                        reason=f"PO/DB failure executing tool {call['tool']}: {exc}",
                        crop_refs=crop_refs,
                        trace_data={"c1": c1_msg["payload"], "c2": c2_msg["payload"], "c3": c3_msg["payload"]},
                    )
                    action = "escalate"
                    break

        self._record_trace_safe(
            trace_id=trace_id,
            frame_ts=frame_ts,
            session_id=session_id,
            c1_msg=c1_msg,
            c2_msg=c2_msg,
            c3_msg=c3_msg,
            final_action=action,
            t0=t0,
        )
        return {
            "trace_id": trace_id,
            "action": action,
            "reason": valid_decision["reason"],
            "matches": new_matches,
            "tool_calls": valid_decision.get("tool_calls", []),
            "shadow_mode": self.shadow_mode,
        }

    def health_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "service": "orchestrator",
                "status": "degraded" if self.degraded else "ok",
                "model_version": self.model_version,
                "ts": utc_now_iso(),
                "degraded_services": sorted(self.degraded_services),
                "degraded_queue_size": len(self.recorded_frames_while_degraded),
                "max_degraded_frames": self.max_degraded_frames,
            }


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Run the smart camera swarm orchestrator")
    parser.add_argument("--shadow", action="store_true", help="Log decisions without executing DB writes")
    args = parser.parse_args()

    db = SwarmDatabase()
    bus = PahoSwarmBus(MqttConfig.from_env("orchestrator", "orchestrator"))
    orch = SwarmOrchestrator(bus, db, shadow_mode=args.shadow, async_frames=True)
    port = int(os.environ.get("SWARM_HEALTH_PORT", "8080"))
    start_health_server(port, orch.health_status)

    try:
        while True:
            orch.check_heartbeats()
            bus.publish(
                "swarm/health",
                make_envelope(
                    trace_id="00000000-0000-4000-8000-000000000000",
                    producer="orchestrator",
                    model_version=orch.model_version,
                    payload={
                        "service": "orchestrator",
                        "status": "degraded" if orch.degraded else "ok",
                        "model_version": orch.model_version,
                        "ts": utc_now_iso(),
                    },
                    payload_schema="health",
                ),
                role="orchestrator",
            )
            time.sleep(0.5)
    except KeyboardInterrupt:
        bus.close()


if __name__ == "__main__":  # pragma: no cover
    main()
