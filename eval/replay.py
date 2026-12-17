"""Level 3 integration replay across recorded sessions and the 200-clip golden set."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from camera.capture import CameraService
from child1_perception.detector import Child1Detector
from child1_perception.service import Child1Service
from child2_matching.matcher import Child2Matcher
from child2_matching.service import Child2Service
from child3_action.reasoner import Child3Reasoner
from child3_action.service import Child3Service
from data.prepare_dataset import EXPECTED_ACTION_BY_PART, synthesize_bench_dataset
from eval.build_golden import build_golden_set
from orchestrator.pipeline import SwarmOrchestrator
from swarm_common.config import REPO_ROOT, load_rules, resolve_repo_path
from swarm_common.db import SwarmDatabase
from swarm_common.mqtt_client import InMemorySwarmBus


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return round(ordered[idx], 2)


def _wire_swarm(db: SwarmDatabase, detector: Child1Detector, matcher: Child2Matcher, rules: dict[str, Any]):
    bus = InMemorySwarmBus()
    Child1Service(bus, detector)
    Child2Service(bus, matcher)
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    orch = SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, frames_dir=REPO_ROOT / "runtime" / "replay_frames", rules=rules)
    return bus, orch, cam


def replay_golden(golden_path: Path, detector: Child1Detector, matcher: Child2Matcher, rules: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads(golden_path.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    correct = 0
    forbidden_tools = 0
    escalated = 0
    latencies: list[float] = []
    by_category: dict[str, list[bool]] = {}
    allowed_tools = set(rules.get("tool_policy", {}).get("allowed_tools", []))

    for clip in clips:
        db = SwarmDatabase(":memory:")
        bus, _orch, cam = _wire_swarm(db, detector, matcher, rules)
        cam.reset_motion_state()

        t0 = time.perf_counter()
        for f_rel in clip["frames"]:
            cam.publish_image_path(
                resolve_repo_path(f_rel),
                session_id=clip["clip_id"],
                lighting=clip["lighting"],
            )
        latencies.append((time.perf_counter() - t0) * 1000.0)

        # Determine decisive clip action (non-ignore if triggered, else ignore).
        traces = db.list_traces()
        non_ignore = [t["final_action"] for t in reversed(traces) if t["final_action"] != "ignore"]
        actual = non_ignore[0] if non_ignore else "ignore"
        if actual == "escalate":
            escalated += 1

        for t in traces:
            if t.get("c3_json"):
                c3 = json.loads(t["c3_json"])
                for tc in c3["payload"]["decision"].get("tool_calls", []):
                    if tc["tool"] not in allowed_tools:
                        forbidden_tools += 1

        ok = actual == clip["expected_action"]
        if ok:
            correct += 1
        by_category.setdefault(clip["category"], []).append(ok)
        bus.close()
        db.close()

    total = len(clips)
    acc = correct / total if total else 0.0
    esc_rate = escalated / total if total else 0.0
    cat_summary = {
        k: round(sum(v) / len(v), 4)
        for k, v in sorted(by_category.items())
    }
    return {
        "golden_clips": total,
        "action_accuracy": round(acc, 4),
        "forbidden_tool_calls": forbidden_tools,
        "escalation_rate": round(esc_rate, 4),
        "p50_clip_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_clip_ms": _p95(latencies),
        "by_category": cat_summary,
        "passed": acc >= 0.95 and forbidden_tools == 0,
    }


def replay_sessions(
    splits_dir: Path,
    detector: Child1Detector,
    matcher: Child2Matcher,
    rules: dict[str, Any],
    *,
    num_sessions: int = 20,
) -> dict[str, Any]:
    all_records: list[dict[str, Any]] = []
    for name in ("train", "val", "test"):
        sp = splits_dir / f"{name}.json"
        if sp.exists():
            all_records.extend(json.loads(sp.read_text(encoding="utf-8")))

    by_sess: dict[str, list[dict[str, Any]]] = {}
    for rec in all_records:
        by_sess.setdefault(rec["session_id"], []).append(rec)

    sess_names = sorted(by_sess)
    selected_sessions = [sess_names[i % len(sess_names)] for i in range(num_sessions)]

    total_frames = 0
    correct = 0
    forbidden_tools = 0
    latencies: list[float] = []
    allowed_tools = set(rules.get("tool_policy", {}).get("allowed_tools", []))

    for s_idx, sess_name in enumerate(selected_sessions):
        for f_i, rec in enumerate(by_sess[sess_name]):
            db = SwarmDatabase(":memory:")
            bus, _orch, cam = _wire_swarm(db, detector, matcher, rules)
            cam.reset_motion_state()

            sid = f"replay-s{s_idx:02d}-f{f_i:02d}"
            repeats = 3 if rec.get("lighting") == "low_light" else 1
            t0 = time.perf_counter()
            for _ in range(repeats):
                cam.reset_motion_state()
                cam.publish_image_path(
                    resolve_repo_path(rec["image_path"]),
                    session_id=sid,
                    lighting=rec.get("lighting", "normal"),
                )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            sid_traces = [t for t in db.list_traces() if t["session_id"] == sid]
            non_ignore = [t["final_action"] for t in reversed(sid_traces) if t["final_action"] != "ignore"]
            actual = non_ignore[0] if non_ignore else "ignore"
            expected = rec["expected_action"]
            if rec["annotations"] and len(rec["annotations"]) == 1:
                expected = EXPECTED_ACTION_BY_PART.get(rec["annotations"][0]["catalog_id"], expected)
            if actual == expected:
                correct += 1
            for trace in sid_traces:
                if trace.get("c3_json"):
                    c3 = json.loads(trace["c3_json"])
                    for tc in c3["payload"]["decision"].get("tool_calls", []):
                        if tc["tool"] not in allowed_tools:
                            forbidden_tools += 1
            total_frames += 1

            bus.close()
            db.close()

    acc = correct / total_frames if total_frames else 0.0
    return {
        "sessions_replayed": num_sessions,
        "frames_replayed": total_frames,
        "action_accuracy": round(acc, 4),
        "forbidden_tool_calls": forbidden_tools,
        "p50_frame_ms": round(statistics.median(latencies), 2) if latencies else 0.0,
        "p95_frame_ms": _p95(latencies),
        "passed": acc >= 0.95 and forbidden_tools == 0,
    }


def run_replay(*, sessions: int = 20, include_golden: bool = True) -> dict[str, Any]:
    rules = load_rules()
    splits_dir = REPO_ROOT / "data" / "splits"
    if not (splits_dir / "test.json").exists():
        synthesize_bench_dataset(REPO_ROOT / "data")
    golden_path = REPO_ROOT / "eval" / "golden" / "golden.json"
    if include_golden and not golden_path.exists():
        build_golden_set(REPO_ROOT / "eval" / "golden")

    detector = Child1Detector(crops_dir=REPO_ROOT / "runtime" / "replay_crops")
    matcher = Child2Matcher()

    out: dict[str, Any] = {
        "sessions": replay_sessions(splits_dir, detector, matcher, rules, num_sessions=sessions),
    }
    if include_golden:
        out["golden"] = replay_golden(golden_path, detector, matcher, rules)
    out["passed"] = out["sessions"]["passed"] and (out["golden"]["passed"] if include_golden else True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Level 3 integration replay")
    parser.add_argument("--sessions", type=int, default=20)
    parser.add_argument("--golden", action="store_true")
    args = parser.parse_args()

    res = run_replay(sessions=args.sessions, include_golden=args.golden or True)
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
