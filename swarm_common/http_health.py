"""Minimal HTTP /health server used by container healthchecks."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def start_health_server(
    port: int,
    check_fn: Callable[[], dict[str, Any]],
    host: str = "0.0.0.0",
) -> ThreadingHTTPServer:
    """Start a daemon HTTP server exposing GET /health."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_response(404)
                self.end_headers()
                return
            try:
                body = check_fn()
                healthy = body.get("status") in {"ok", "degraded"}
                code = 200 if healthy else 503
            except Exception as exc:  # pragma: no cover - defensive fallback
                body = {"status": "error", "detail": str(exc)}
                code = 503
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
