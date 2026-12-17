"""Streamlit escalation review dashboard closing the Rule 5 feedback loop."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from swarm_common.config import REPO_ROOT
from swarm_common.db import SwarmDatabase


def save_feedback_example(
    *,
    escalation: dict,
    catalog_id: str,
    expected_action: str,
    notes: str = "",
    feedback_dir: Path | None = None,
) -> Path:
    """Persist a resolved escalation into data/feedback/ for fortnightly retraining."""
    target_dir = feedback_dir or (REPO_ROOT / "data" / "feedback")
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_id = escalation["trace_id"]
    crops = json.loads(escalation["crop_refs_json"])
    copied_crops: list[str] = []

    for idx, src_str in enumerate(crops):
        src = Path(src_str)
        if src.exists():
            dest = target_dir / f"{trace_id}_crop{idx}{src.suffix or '.jpg'}"
            shutil.copy2(src, dest)
            copied_crops.append(str(dest.relative_to(REPO_ROOT)) if dest.is_relative_to(REPO_ROOT) else str(dest))

    record = {
        "trace_id": trace_id,
        "stage": escalation["stage"],
        "reason": escalation["reason"],
        "resolved_catalog_id": catalog_id,
        "expected_action": expected_action,
        "notes": notes,
        "crops": copied_crops,
        "resolved_at": datetime.now(UTC).isoformat(),
    }
    out_file = target_dir / f"{trace_id}.json"
    out_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return out_file


def run_sample_frame_through_swarm(image_path: Path, session_id: str = "localhost-demo") -> dict:
    """Run one frame end-to-end through Camera -> Children 1-3 -> Orchestrator into runtime DB."""
    from camera.capture import CameraService
    from child1_perception.detector import Child1Detector
    from child1_perception.service import Child1Service
    from child2_matching.matcher import Child2Matcher
    from child2_matching.service import Child2Service
    from child3_action.reasoner import Child3Reasoner
    from child3_action.service import Child3Service
    from mother.service import MotherEscalationService
    from orchestrator.pipeline import SwarmOrchestrator
    from swarm_common.config import load_rules
    from swarm_common.mqtt_client import InMemorySwarmBus

    db = SwarmDatabase()
    bus = InMemorySwarmBus()
    rules = load_rules()
    Child1Service(bus, Child1Detector())
    Child2Service(bus, Child2Matcher())
    Child3Service(bus, Child3Reasoner(db, backend="policy"))
    MotherEscalationService(bus, db, use_ollama=False)
    SwarmOrchestrator(bus, db, rules=rules)
    cam = CameraService(bus, rules=rules)
    try:
        cam.publish_image_path(image_path, session_id=session_id)
        traces = db.list_traces()
        return traces[0] if traces else {}
    finally:
        bus.close()
        db.close()


def render_dashboard() -> None:  # pragma: no cover
    import streamlit as st

    st.set_page_config(page_title="Model Swarm Escalation Review", layout="wide")
    st.title("Smart Camera Swarm — Localhost Dashboard")

    db = SwarmDatabase()
    open_rows = db.list_escalations(status="open")
    resolved_rows = db.list_escalations(status="resolved")
    events = db.list_events()
    alerts = db.list_alerts()
    traces = db.list_traces()
    catalog_ids = [
        c["catalog_id"]
        for c in json.loads((REPO_ROOT / "data" / "catalog" / "parts_catalog.json").read_text(encoding="utf-8"))
    ]
    catalog_choices = [*catalog_ids, "unknown"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Open Escalations", len(open_rows))
    c2.metric("Resolved Escalations", len(resolved_rows))
    c3.metric("Logged Events", len(events))
    c4.metric("Alerts", len(alerts))
    c5.metric("Total Traces", len(traces))

    tab_esc, tab_logs, tab_live = st.tabs(["Escalation Review", "Events, Alerts & Traces", "Live Swarm Runner"])

    with tab_esc:
        if not open_rows:
            st.success("No open escalations waiting for review.")
        for row in open_rows:
            esc_id = row["escalation_id"]
            with st.expander(f"Escalation #{esc_id} | stage={row['stage']} | trace={row['trace_id']}", expanded=True):
                st.write("**Reason:**", row["reason"])
                if row.get("mother_description"):
                    st.info(f"Mother description: {row['mother_description']}")

                crop_refs = json.loads(row["crop_refs_json"])
                for c_ref in crop_refs:
                    if Path(c_ref).exists():
                        st.image(c_ref, caption=Path(c_ref).name, width=220)

                st.json(json.loads(row["trace_json"]))
                sel_cat = st.selectbox("Confirmed catalog ID", catalog_choices, key=f"cat_{esc_id}")
                sel_act = st.selectbox("Correct action", ["log", "alert", "escalate", "ignore"], key=f"act_{esc_id}")
                notes = st.text_input("Reviewer note", key=f"note_{esc_id}")
                if st.button("Resolve & Save to data/feedback/", key=f"btn_{esc_id}"):
                    save_feedback_example(
                        escalation=row,
                        catalog_id=sel_cat,
                        expected_action=sel_act,
                        notes=notes,
                    )
                    db.resolve_escalation(
                        esc_id,
                        catalog_id=sel_cat,
                        action=sel_act,
                        mother_description=notes or None,
                    )
                    st.rerun()

    with tab_logs:
        st.subheader("Logged Events")
        st.dataframe(events or [{"status": "empty"}], width="stretch")
        st.subheader("Alerts")
        st.dataframe(alerts or [{"status": "empty"}], width="stretch")
        st.subheader("Recent Traces")
        compact_traces = [
            {
                "trace_id": t["trace_id"],
                "session_id": t["session_id"],
                "final_action": t["final_action"],
                "latency_ms": t["latency_ms"],
                "created_at": t["created_at"],
            }
            for t in traces[:25]
        ]
        st.dataframe(compact_traces or [{"status": "empty"}], width="stretch")

    with tab_live:
        st.subheader("Run a Test Frame Through the Swarm")
        test_split = REPO_ROOT / "data" / "splits" / "test.json"
        if test_split.exists():
            samples = json.loads(test_split.read_text(encoding="utf-8"))
            labels = [
                f"{rec['frame_id']} | {', '.join(a['catalog_id'] for a in rec['annotations']) or 'empty'} | expected={rec['expected_action']}"
                for rec in samples
            ]
            choice = st.selectbox("Select test frame", range(len(samples)), format_func=lambda idx: labels[idx])
            selected = samples[choice]
            img_path = REPO_ROOT / selected["image_path"]
            if img_path.exists():
                st.image(str(img_path), caption=selected["frame_id"], width=420)
            if st.button("Run Frame Through Swarm"):
                trace = run_sample_frame_through_swarm(
                    img_path,
                    session_id=f"live-{datetime.now(UTC).strftime('%H%M%S')}",
                )
                st.success(f"Completed trace {trace.get('trace_id')} -> action={trace.get('final_action')}")
                st.json(trace)


if __name__ == "__main__":  # pragma: no cover
    render_dashboard()
