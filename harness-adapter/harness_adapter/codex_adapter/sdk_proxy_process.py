"""Python 3.9 compatible loopback SDK listener for the authenticated tunnel."""

from __future__ import annotations

import base64
import contextlib
import json
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


_MAX_BODY = 4 * 1024 * 1024
_pending: dict[str, tuple[threading.Event, dict]] = {}
_lock = threading.Lock()
_capacity = threading.BoundedSemaphore(16)
_ticket = ""


def _emit(payload: dict) -> None:
    with _lock:
        print(json.dumps(payload, separators=(",", ":")), flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args) -> None:
        pass

    def _request(self) -> None:
        if not secrets.compare_digest(
            self.headers.get("Authorization", ""), "Bearer " + _ticket
        ):
            self._reply(401, b'{"error":"SDK ticket is required"}')
            self.close_connection = True
            return
        if not _capacity.acquire(blocking=False):
            self._reply(429, b'{"error":"SDK tunnel is busy"}')
            self.close_connection = True
            return
        request_id = secrets.token_hex(16)
        event, response = threading.Event(), {}
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 <= length <= _MAX_BODY:
                self._reply(413, b'{"error":"SDK request exceeds its limit"}')
                self.close_connection = True
                return
            body = self.rfile.read(length)
            if len(body) != length:
                self.close_connection = True
                return
            with _lock:
                _pending[request_id] = event, response
            _emit(
                {
                    "id": request_id,
                    "method": self.command,
                    "path": self.path,
                    "cluster": self.headers.get("X-Cluster", ""),
                    "body": base64.b64encode(body).decode(),
                }
            )
            if event.wait(90):
                data = base64.b64decode(response["body"], validate=True)
                if len(data) > _MAX_BODY:
                    raise ValueError("SDK response exceeds its limit")
                self._reply(int(response["status"]), data)
            else:
                self._reply(504, b'{"error":"SDK receipt is unknown; do not resubmit"}')
        except (KeyError, ValueError):
            self._reply(400, b'{"error":"Invalid SDK request or response"}')
            self.close_connection = True
        finally:
            with _lock:
                _pending.pop(request_id, None)
            _capacity.release()

    def _reply(self, status: int, body: bytes) -> None:
        if status >= 400:
            payload = json.loads(body)
            if isinstance(payload, dict) and isinstance(payload.get("error"), str):
                body = json.dumps(
                    {
                        "success": False,
                        "error": {
                            "code": "SDK_PROXY_ERROR",
                            "message": payload["error"],
                        },
                    }
                ).encode()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    do_GET = _request
    do_POST = _request
    do_PUT = _request
    do_DELETE = _request


def main(ticket: str) -> None:
    global _ticket
    _ticket = ticket
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _emit({"type": "ready", "port": server.server_port})
    try:
        while line := sys.stdin.buffer.readline(8 * 1024 * 1024):
            if not line.endswith(b"\n"):
                raise ValueError("SDK frame exceeds its limit")
            message = json.loads(line)
            if message == {"type": "shutdown"}:
                break
            with _lock:
                pending = _pending.get(message["id"])
            if pending is not None:
                event, response = pending
                response.update(message)
                event.set()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        _emit({"type": "closed"})


if __name__ == "__main__":
    main(sys.argv[1])
