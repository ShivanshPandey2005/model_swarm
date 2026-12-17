"""Master test runner (`make test-all`) generating eval/reports/<date>.md."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.failure_tests import run_all_failure_tests
from eval.replay import run_replay
from eval.run_child import run_eval
from swarm_common.config import REPO_ROOT


def _check_regression(
    current: dict[str, Any],
    reports_dir: Path,
    today_stem: str,
) -> tuple[bool, str]:
    prior_jsons = sorted(
        p
        for p in reports_dir.glob("????-??-??.json")
        if p.stem != today_stem
    )
    if not prior_jsons:
        return True, "No prior baseline report; current run establishes baseline."

    prev = json.loads(prior_jsons[-1].read_text(encoding="utf-8"))
    curr_acc = current["replay"]["golden"]["action_accuracy"]
    prev_acc = prev["replay"]["golden"]["action_accuracy"]
    if curr_acc < prev_acc:
        return False, f"Golden action accuracy dropped from {prev_acc:.4f} to {curr_acc:.4f}"

    for c_curr, c_prev in zip(current["children"], prev["children"], strict=False):
        for key in ("recall", "mAP50_proxy", "known_top1_acc", "unknown_reject_acc", "tool_and_arg_acc", "escalate_acc"):
            if key in c_curr and key in c_prev and (c_prev[key] - c_curr[key]) > 0.01:
                return False, f"Child {c_curr['child']} {key} dropped >1pt ({c_prev[key]} -> {c_curr[key]})"

    return True, f"Passed regression check against {prior_jsons[-1].name}"


def main() -> None:
    reports_dir = REPO_ROOT / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    lint_proc = subprocess.run([sys.executable, "-m", "ruff", "check", "."], cwd=REPO_ROOT, capture_output=True, text=True)
    unit_proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO_ROOT, capture_output=True, text=True)

    child_results = run_eval("all")
    replay_results = run_replay(sessions=20, include_golden=True)
    failure_results = run_all_failure_tests()

    summary: dict[str, Any] = {
        "date": today,
        "host": f"{platform.system()} {platform.machine()} (laptop CPU runner)",
        "lint_passed": lint_proc.returncode == 0,
        "unit_passed": unit_proc.returncode == 0,
        "children": child_results,
        "replay": replay_results,
        "failures_and_security": failure_results,
    }
    reg_ok, reg_note = _check_regression(summary, reports_dir, today)
    summary["regression_passed"] = reg_ok
    summary["regression_note"] = reg_note

    overall_pass = (
        summary["lint_passed"]
        and summary["unit_passed"]
        and all(c["passed"] for c in child_results)
        and replay_results["passed"]
        and all(f["passed"] for f in failure_results)
        and reg_ok
    )
    summary["overall_passed"] = overall_pass

    (reports_dir / f"{today}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    c1, c2, c3 = child_results
    g = replay_results["golden"]
    s = replay_results["sessions"]
    md_lines = [
        f"# Swarm Evaluation Report — {today}",
        "",
        f"- **Environment**: `{summary['host']}` (hardware Jetson Orin NX / 48 GB GPU server benchmarks not run on laptop)",
        f"- **Overall Gate**: {'PASS' if overall_pass else 'FAIL'}",
        f"- **Regression Gate**: {'PASS' if reg_ok else 'FAIL'} — {reg_note}",
        "",
        "## Level 1 — Lint & Unit Tests",
        f"- `ruff check .`: {'PASS' if summary['lint_passed'] else 'FAIL'}",
        f"- `pytest`: {'PASS' if summary['unit_passed'] else 'FAIL'} (`{unit_proc.stdout.strip().splitlines()[-1] if unit_proc.stdout.strip() else ''}`)",
        "",
        "## Level 2 — Individual Child Models (Frozen Test Set)",
        f"- **Child 1 (Perception)**: recall={c1['recall']:.4f}, mAP50_proxy={c1['mAP50_proxy']:.4f}, p95={c1['p95_ms']} ms -> {'PASS' if c1['passed'] else 'FAIL'}",
        f"- **Child 2 (Matching)**: known_top1={c2['known_top1_acc']:.4f}, unknown_reject={c2['unknown_reject_acc']:.4f}, p95={c2['p95_ms']} ms -> {'PASS' if c2['passed'] else 'FAIL'}",
        f"- **Child 3 (Action)**: valid_json={c3['valid_json_rate']:.4f}, tool_acc={c3['tool_and_arg_acc']:.4f}, escalate_acc={c3['escalate_acc']:.4f}, p95={c3['p95_ms']} ms -> {'PASS' if c3['passed'] else 'FAIL'}",
        "",
        "## Level 3 — End-to-End Integration Replay",
        f"- **20 Sessions ({s['frames_replayed']} frames)**: accuracy={s['action_accuracy']:.4f}, forbidden_tools={s['forbidden_tool_calls']}, p95={s['p95_frame_ms']} ms -> {'PASS' if s['passed'] else 'FAIL'}",
        f"- **200-Clip Golden Set**: accuracy={g['action_accuracy']:.4f}, escalation_rate={g['escalation_rate']:.4f}, forbidden_tools={g['forbidden_tool_calls']}, p95_clip={g['p95_clip_ms']} ms -> {'PASS' if g['passed'] else 'FAIL'}",
        f"  - Per-category accuracy: `{json.dumps(g['by_category'])}`",
        "",
        "## Failure & Security Checks",
    ]
    for f in failure_results:
        md_lines.append(f"- `{f['name']}`: {'PASS' if f['passed'] else 'FAIL'}")

    md_lines.extend(
        [
            "",
            "## Level 4 — Field Trial",
            "- Status: Pending target Jetson Orin NX + fixed 1080p bench camera hardware (2 live shifts, 8-hour hardware soak).",
        ]
    )

    report_md = reports_dir / f"{today}.md"
    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_md}")
    if not overall_pass:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
