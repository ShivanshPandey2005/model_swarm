"""Mocked PostgreSQL driver tests and static Docker/Compose/Rollback deployment checks."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import psycopg
import pytest
import yaml
from swarm_common.config import REPO_ROOT
from swarm_common.db import DatabaseUnavailableError, SwarmDatabase


class _FakePgCursor:
    def __init__(self, state: dict[str, Any], calls: list[tuple[str, Any]]) -> None:
        self.state = state
        self.calls = calls
        self.rowcount = 1
        self._rows: list[Any] = []

    def __enter__(self) -> _FakePgCursor:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        self.calls.append((sql, params))
        norm = " ".join(sql.split())
        self.rowcount = 1
        if norm.startswith("SELECT event_id, item_id, event_type, note FROM events"):
            trace_id = params[0]
            self._rows = [e for e in self.state["events"] if e["trace_id"] == trace_id][:1]
        elif norm.startswith("SELECT order_id, catalog_id, expected_qty, received_qty, status FROM orders"):
            self._rows = [
                o for o in self.state["orders"] if o["catalog_id"] == params[0] and o["status"] == "open"
            ]
        elif norm.startswith("INSERT INTO events") and "RETURNING event_id" in norm:
            eid = len(self.state["events"]) + 101
            self.state["events"].append(
                {
                    "event_id": eid,
                    "item_id": params[0],
                    "event_type": params[1],
                    "note": params[2],
                    "trace_id": params[3],
                }
            )
            self._rows = [{"event_id": eid} if self.state["dict_row"] else (eid,)]
        elif norm.startswith("INSERT INTO alerts") and "RETURNING alert_id" in norm:
            self._rows = [(55,)]
        elif norm.startswith("INSERT INTO escalations") and "RETURNING escalation_id" in norm:
            self._rows = [(77,)]
        elif norm.startswith("UPDATE orders SET received_qty = %s, status = %s"):
            for order in self.state["orders"]:
                if order["order_id"] == params[2]:
                    order["received_qty"] = params[0]
                    order["status"] = params[1]
            self._rows = []
        else:
            self._rows = []

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return list(self._rows)


class _FakePgConn:
    def __init__(self, state: dict[str, Any], calls: list[tuple[str, Any]]) -> None:
        self.state = state
        self.calls = calls
        self.committed = 0

    def __enter__(self) -> _FakePgConn:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self.state, self.calls)

    def commit(self) -> None:
        self.committed += 1


def test_postgres_driver_queries_transactions_and_boolean_types(monkeypatch) -> None:
    calls: list[tuple[str, Any]] = []
    conns: list[_FakePgConn] = []
    state: dict[str, Any] = {
        "events": [],
        "orders": [
            {
                "order_id": "PO-2026-4470",
                "catalog_id": "4471-A",
                "expected_qty": 3,
                "received_qty": 1,
                "status": "open",
            }
        ],
        "dict_row": False,
    }

    def _fake_connect(_dsn: str, row_factory: Any = None, connect_timeout: int = 3):
        assert connect_timeout == 3
        state["dict_row"] = row_factory is not None
        conn = _FakePgConn(state, calls)
        conns.append(conn)
        return conn

    monkeypatch.setattr(psycopg, "connect", _fake_connect)
    db = SwarmDatabase("postgresql://swarm_admin:pw@postgres:5432/swarm")

    # seed_defaults and record_trace must bind native booleans for Postgres BOOLEAN columns.
    db.seed_defaults()
    db.record_trace(
        trace_id="t-pg-1",
        frame_ts="2026-12-17T12:00:00Z",
        session_id="s-pg",
        c1_msg=None,
        c2_msg=None,
        c3_msg=None,
        final_action="log",
        latency_ms=10.5,
        shadow_mode=True,
    )
    trace_insert = next(p for s, p in calls if "INSERT INTO traces" in s)
    assert trace_insert[-1] is True and isinstance(trace_insert[-1], bool)

    # RETURNING IDs returned on Postgres inserts (not rowcount=1).
    ev = db.log_event("4471-A", "inspected", "checked", trace_id="t-pg-ev")
    assert ev["event_id"] == 101
    al = db.raise_alert("warn", "check")
    assert al["alert_id"] == 55
    esc_id = db.record_escalation(
        trace_id="t-pg-esc",
        stage="child2",
        reason="unknown",
        crop_refs=[],
        trace={},
    )
    assert esc_id == 77

    # Transactional PO receipt with FOR UPDATE and idempotency.
    po_res = db.record_receiving_event(
        item_id="4471-A",
        event_type="partial_received",
        note="unit 2",
        trace_id="t-pg-po-1",
        quantity=1,
    )
    assert po_res["order_updated"] is True
    assert po_res["received_qty"] == 2
    assert po_res["status"] == "open"
    assert state["orders"][0]["received_qty"] == 2
    assert any("FOR UPDATE" in sql for sql, _ in calls)

    # Mid-transaction failure skips commit.
    commits_before = sum(c.committed for c in conns)
    db.set_fail_after_event_insert(True)
    with pytest.raises(DatabaseUnavailableError):
        db.record_receiving_event(
            item_id="4471-A",
            event_type="received",
            note="fail",
            trace_id="t-pg-po-fail",
            quantity=1,
        )
    assert sum(c.committed for c in conns) == commits_before

    # psycopg.Error maps cleanly to DatabaseUnavailableError.
    def _failing_connect(*_args: Any, **_kwargs: Any):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(psycopg, "connect", _failing_connect)
    with pytest.raises(DatabaseUnavailableError, match="connection refused"):
        db.get_item("4471-A")


def test_docker_compose_and_requirements_consistency() -> None:
    compose = yaml.safe_load((REPO_ROOT / "deploy" / "docker-compose.yml").read_text(encoding="utf-8"))
    laptop = yaml.safe_load((REPO_ROOT / "deploy" / "docker-compose.laptop.yml").read_text(encoding="utf-8"))

    assert compose["networks"]["swarm_isolated"]["internal"] is True
    services = compose["services"]

    # Every container service that imports contracts must declare jsonschema.
    for svc_dir in ("camera", "child1_perception", "child2_matching", "child3_action", "orchestrator", "mother", "eval"):
        req_text = (REPO_ROOT / svc_dir / "requirements.txt").read_text(encoding="utf-8")
        assert "jsonschema" in req_text, f"{svc_dir}/requirements.txt missing jsonschema"

    # Child 3 container needs rules.yaml mounted because Child3Reasoner loads it at init.
    child3 = services["child3"]
    assert any("orchestrator/rules.yaml:/app/orchestrator/rules.yaml" in v for v in child3["volumes"])
    assert "swarm_child3:" in child3["environment"]["SWARM_DB_DSN"]

    # Ollama server inside isolated bridge must bind 0.0.0.0 so child3 reaches http://ollama-child3:11434.
    assert services["ollama-child3"]["environment"]["OLLAMA_HOST"] == "0.0.0.0:11434"
    assert "swarm_admin:" in services["orchestrator"]["environment"]["SWARM_DB_DSN"]
    assert "swarm_admin:" in services["review"]["environment"]["SWARM_DB_DSN"]
    assert "mother" in services
    assert "healthcheck" in services["review"]

    # Laptop override disables GPU l4t images cleanly.
    assert laptop["services"]["child1"]["build"]["dockerfile"] == "deploy/docker/Dockerfile.python"
    assert laptop["services"]["child2"]["build"]["dockerfile"] == "deploy/docker/Dockerfile.python"


def test_rollback_script_updates_env_versions_safely(tmp_path: Path) -> None:
    model_root = tmp_path / "models"
    (model_root / "child2" / "child2-dinov2s-v3").mkdir(parents=True)
    env_file = tmp_path / ".env.versions"

    proc = subprocess.run(
        [str(REPO_ROOT / "deploy" / "rollback.sh"), "child2", "child2-dinov2s-v3"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "SWARM_VERSIONS_FILE": str(env_file),
            "SWARM_MODEL_ROOT": str(model_root),
            "SWARM_SKIP_COMPOSE_UP": "1",
            "PATH": "/usr/bin:/bin",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Updated CHILD2_VERSION=child2-dinov2s-v3" in proc.stdout
    assert "CHILD2_VERSION=child2-dinov2s-v3" in env_file.read_text(encoding="utf-8")

    bad_proc = subprocess.run(
        [str(REPO_ROOT / "deploy" / "rollback.sh"), "child2", "missing-version"],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "SWARM_VERSIONS_FILE": str(env_file),
            "SWARM_MODEL_ROOT": str(model_root),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
