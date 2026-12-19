"""Live PostgreSQL 16 test: boots a real, ephemeral `postgres` cluster (not a mock cursor,
not `_FakePgConn`) with `initdb`/`pg_ctl`, applies the repo's real deploy/postgres/init.sql,
and drives it through the project's own SwarmDatabase class. Skipped automatically where no
PostgreSQL 16 binaries are installed, so it never blocks the offline unit suite; run it
directly on a machine with `brew install postgresql@16` for a real, non-mocked verification
of the transactional PO-update path and the swarm_child3 least-privilege role.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest
from swarm_common.config import REPO_ROOT
from swarm_common.db import SwarmDatabase

_CANDIDATE_BIN_DIRS = [
    Path("/opt/homebrew/opt/postgresql@16/bin"),
    Path("/usr/local/opt/postgresql@16/bin"),
    Path("/opt/homebrew/opt/postgresql/bin"),
    Path("/usr/local/opt/postgresql/bin"),
]


def _find_pg_bin_dir() -> Path | None:
    for name in ("initdb", "pg_ctl", "postgres"):
        found = shutil.which(name)
        if found:
            return Path(found).parent
    for d in _CANDIDATE_BIN_DIRS:
        if (d / "initdb").exists():
            return d
    return None


PG_BIN = _find_pg_bin_dir()
pytestmark = pytest.mark.skipif(
    PG_BIN is None,
    reason="PostgreSQL 16 binaries not found; install via `brew install postgresql@16` to run this live test",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_pg(tmp_path: Path):
    data_dir = tmp_path / "pgdata"
    # Unix socket paths are capped at ~104 bytes on macOS/BSD; pytest's nested tmp_path
    # is too long once postgres appends ".s.PGSQL.<port>", so the socket dir lives in a
    # short mkdtemp() under /tmp instead while the (long) data dir stays under tmp_path.
    sock_dir = Path(tempfile.mkdtemp(prefix="swarmpg-"))
    port = _free_port()
    subprocess.run(
        [str(PG_BIN / "initdb"), "-D", str(data_dir), "-U", "swarm_admin", "-A", "trust", "-E", "UTF-8"],
        check=True,
        capture_output=True,
    )
    log_path = tmp_path / "pg.log"
    subprocess.run(
        [
            str(PG_BIN / "pg_ctl"),
            "-D",
            str(data_dir),
            "-o",
            f"-p {port} -k {sock_dir}",
            "-l",
            str(log_path),
            "-w",
            "start",
        ],
        check=True,
        capture_output=True,
    )
    try:
        subprocess.run(
            [str(PG_BIN / "createdb"), "-h", str(sock_dir), "-p", str(port), "-U", "swarm_admin", "swarm"],
            check=True,
            capture_output=True,
        )
        init_sql = (REPO_ROOT / "deploy" / "postgres" / "init.sql").read_text(encoding="utf-8")
        subprocess.run(
            [str(PG_BIN / "psql"), "-h", str(sock_dir), "-p", str(port), "-U", "swarm_admin", "-d", "swarm"],
            input=init_sql,
            text=True,
            check=True,
            capture_output=True,
        )
        dsn = f"postgresql://swarm_admin@/swarm?host={sock_dir}&port={port}"
        yield dsn, port, sock_dir
    finally:
        subprocess.run(
            [str(PG_BIN / "pg_ctl"), "-D", str(data_dir), "-m", "fast", "stop"],
            check=False,
            capture_output=True,
        )
        shutil.rmtree(sock_dir, ignore_errors=True)


def test_live_postgres_transactional_receiving_and_idempotency(live_pg) -> None:
    dsn, _port, _sock_dir = live_pg
    db = SwarmDatabase(dsn, seed=False)
    try:
        assert db._is_postgres

        item = db.get_item("4471-B")
        assert item is not None and item["name"] == "Hex Flange Coupling 4471-B"

        result = db.record_receiving_event(
            order_id="PO-2026-4471",
            item_id="4471-B",
            event_type="received",
            note="live pg fixture test",
            quantity=1,
            trace_id="live-pg-fixture-1",
        )
        assert result["logged"] is True
        assert result["order_updated"] is True
        assert result["status"] == "complete"

        # Idempotent retry with the same trace_id must not double-apply the receipt.
        retry = db.record_receiving_event(
            order_id="PO-2026-4471",
            item_id="4471-B",
            event_type="received",
            note="retry",
            quantity=1,
            trace_id="live-pg-fixture-1",
        )
        assert retry["duplicate"] is True
        assert retry.get("order_updated", False) is False
    finally:
        db.close()


def test_live_postgres_child3_role_is_read_only_except_events_alerts(live_pg) -> None:
    """Exercises the real swarm_child3 Postgres role created by init.sql directly via psql,
    confirming GRANT/REVOKE boundaries hold on a live server (not just documented intent)."""
    _dsn, port, sock_dir = live_pg

    def run_as_child3(sql: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                str(PG_BIN / "psql"),
                "-h",
                str(sock_dir),
                "-p",
                str(port),
                "-U",
                "swarm_admin",
                "-d",
                "swarm",
                "-v",
                "ON_ERROR_STOP=1",
            ],
            input=f"SET ROLE swarm_child3;\n{sql}",
            text=True,
            capture_output=True,
        )

    read_catalog = run_as_child3("SELECT catalog_id FROM catalog LIMIT 1;")
    assert read_catalog.returncode == 0, read_catalog.stderr

    insert_event = run_as_child3(
        "INSERT INTO events (item_id, event_type, note) VALUES ('test-item', 'inspected', 'live role test');"
    )
    assert insert_event.returncode == 0, insert_event.stderr

    forbidden_update = run_as_child3("UPDATE orders SET status = 'complete' WHERE order_id = 'PO-2026-4470';")
    assert forbidden_update.returncode != 0
    assert "permission denied" in forbidden_update.stderr.lower()

    forbidden_delete = run_as_child3("DELETE FROM catalog WHERE catalog_id = '4471-B';")
    assert forbidden_delete.returncode != 0
    assert "permission denied" in forbidden_delete.stderr.lower()
