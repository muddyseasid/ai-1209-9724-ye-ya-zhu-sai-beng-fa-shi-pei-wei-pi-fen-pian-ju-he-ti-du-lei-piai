"""Standard-library HTTP API server and route dispatcher for piston_pump_rank."""

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .coordinator import PumpRankCoordinator

EXPOSED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active policy revision"},
    {"method": "GET", "path": "/routes", "summary": "List exposed HTTP API endpoints"},
    {"method": "GET", "path": "/api/v1/pump/state", "summary": "Current policy weights and frozen batches"},
    {"method": "POST", "path": "/api/v1/pump/batches", "summary": "Submit pump-valve ranking batch"},
    {"method": "POST", "path": "/api/v1/pump/policies/rollback", "summary": "Rollback policy revision and freeze batches"},
    {"method": "GET", "path": "/api/v1/pump/audit", "summary": "WAL commit and retraction audit trail"},
)


def dispatch_request(
    coordinator: PumpRankCoordinator,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    parsed = urlparse(raw_path)
    path = parsed.path.rstrip("/") or "/"
    query = parse_qs(parsed.query)
    verb = method.upper()

    if verb == "GET" and path == "/healthz":
        state = coordinator.get_state()
        return HTTPStatus.OK, {
            "status": "ok",
            "service": "piston_pump_rank",
            "policy_version": state["policy_version"],
            "revision": state["revision"],
        }

    if verb == "GET" and path == "/routes":
        return HTTPStatus.OK, {"routes": list(EXPOSED_ROUTES)}

    if verb == "GET" and path == "/api/v1/pump/state":
        return HTTPStatus.OK, coordinator.get_state()

    if verb == "GET" and path == "/api/v1/pump/audit":
        limit_raw = query.get("limit", ["50"])[0]
        try:
            limit = max(1, min(500, int(limit_raw)))
        except ValueError:
            limit = 50
        return HTTPStatus.OK, coordinator.get_audit(limit=limit)

    if verb == "POST" and path in {"/api/v1/pump/batches", "/api/v1/pump/policies/rollback"}:
        if not body_bytes.strip():
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": "request body is empty"}
        try:
            payload = json.loads(body_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": str(exc)}
        if not isinstance(payload, dict):
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_json", "detail": "JSON body must be an object"}
        if path == "/api/v1/pump/batches":
            return coordinator.submit_batch(payload)
        return coordinator.rollback_policy(payload)

    return HTTPStatus.NOT_FOUND, {"error": "not_found", "method": verb, "path": path}


class _PumpRequestHandler(BaseHTTPRequestHandler):
    coordinator: PumpRankCoordinator

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        status, body = dispatch_request(self.coordinator, "GET", self.path)
        self._send_json(status, body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        status, body = dispatch_request(self.coordinator, "POST", self.path, raw)
        self._send_json(status, body)


class PumpHttpServer:
    """Thin lifecycle wrapper around ThreadingHTTPServer for pump ranking endpoints."""

    def __init__(self, coordinator: PumpRankCoordinator, host: str = "0.0.0.0", port: int = 8000) -> None:
        self.coordinator = coordinator
        handler_cls = type(
            "BoundPumpRequestHandler",
            (_PumpRequestHandler,),
            {"coordinator": coordinator},
        )
        self._httpd = ThreadingHTTPServer((host, port), handler_cls)

    @property
    def server_port(self) -> int:
        return int(self._httpd.server_address[1])

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
