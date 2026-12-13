"""Standard-library HTTP service implementing the required API contract."""

from __future__ import annotations

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .answering import AnswerEngine

DEFAULT_PORT = 8000
DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent.parent / "policies"
MAX_QUESTION_LENGTH = 1000
MAX_BODY_BYTES = 16_384


class PolicyQAHandler(BaseHTTPRequestHandler):
    server_version = "PolicyQA/1.0"

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._error(404, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != "/ask":
            self._error(404, "Not found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error(400, "Invalid Content-Length")
            return
        if length <= 0 or length > MAX_BODY_BYTES:
            self._error(400, "Request body must be a JSON object")
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._error(400, "Malformed JSON")
            return
        if not isinstance(payload, dict):
            self._error(422, "Request body must be a JSON object")
            return

        question = payload.get("question")
        if not isinstance(question, str):
            self._error(422, "question must be a string")
            return
        if not question.strip():
            self._error(422, "question must not be empty")
            return
        if len(question) > MAX_QUESTION_LENGTH:
            self._error(422, "question must be at most 1000 characters")
            return

        try:
            engine = getattr(self.server, "engine", None)  # type: ignore[attr-defined]
            if engine is None:
                raise RuntimeError("Answer engine was not initialized")
            answer = engine.answer(question)
            self._send_json(200, answer.as_dict())
        except Exception:  # pragma: no cover - defensive contract boundary
            traceback.print_exc(file=sys.stderr)
            self._error(500, "Internal server error")

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


class PolicyQAServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str, port: int, policies_dir: str | Path):
        super().__init__((host, port), PolicyQAHandler)
        self.engine = AnswerEngine(policies_dir)


def create_server(host: str = "0.0.0.0", port: int | None = None, policies_dir: str | Path | None = None) -> PolicyQAServer:
    resolved_port = port if port is not None else int(os.environ.get("PORT", str(DEFAULT_PORT)))
    resolved_dir = policies_dir or os.environ.get("POLICIES_DIR", str(DEFAULT_POLICIES_DIR))
    return PolicyQAServer(host, resolved_port, resolved_dir)


def main() -> None:
    server = create_server()
    print(
        f"Policy QA service listening on 0.0.0.0:{server.server_port} "
        f"with policies from {os.environ.get('POLICIES_DIR', DEFAULT_POLICIES_DIR)}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
