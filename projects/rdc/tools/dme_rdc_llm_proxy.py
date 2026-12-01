#!/usr/bin/env python3
"""Local proxy between the DME sync agent and the LLM gateway.

The gateway key never reaches the agent: this proxy reads it once from the
LSTT_GITHUB_AGENTS environment variable, re-executes itself as a daemon with an
empty environment (the key arrives over a pipe, so the daemon's /proc environ
does not hold it either), and adds the key to each request it forwards. The
agent runs as another user and talks to http://127.0.0.1:<port>.

Only POST /v1/messages and /v1/messages/count_tokens are forwarded, only for the
allowed model ids, with a cap on the number of requests, the request size and
the daemon's lifetime. The daemon logs counters only, never headers or bodies.

    dme_rdc_llm_proxy.py start --upstream URL --model ID [--model ID ...]
        --state-dir DIR [--max-requests N] [--max-seconds S]
    dme_rdc_llm_proxy.py stop --state-dir DIR
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import signal
import ssl
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

KEY_ENV = "LSTT_GITHUB_AGENTS"
KEY_HEADER = "Ocp-Apim-Subscription-Key"
ALLOWED_PATHS = ("/v1/messages", "/v1/messages/count_tokens")
MAX_BODY = 8 * 1024 * 1024
# Hop-by-hop headers, and every header that could carry a credential from the agent.
DROPPED = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",  # codespell:ignore te
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",
    "x-api-key",
    "anthropic-api-key",
    KEY_HEADER.lower(),
}


class Upstream:
    def __init__(self, url: str):
        parts = urllib.parse.urlsplit(url)
        local = parts.hostname in ("127.0.0.1", "localhost")
        if parts.scheme != "https" and not (parts.scheme == "http" and local):
            raise ValueError("the upstream must be https (http only for 127.0.0.1)")
        if not parts.hostname or parts.query or parts.fragment:
            raise ValueError("the upstream must be scheme://host[:port][/prefix]")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port
        self.prefix = parts.path.rstrip("/")

    def connect(self, timeout: float) -> http.client.HTTPConnection:
        if self.scheme == "https":
            return http.client.HTTPSConnection(
                self.host, self.port, timeout=timeout, context=ssl.create_default_context()
            )
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, upstream: Upstream, key: str, models: set[str], max_requests: int, stats_path
    ):
        super().__init__(("127.0.0.1", 0), Handler)
        self.upstream = upstream
        self.key = key
        # Claude Code lowercases the model id it is given; the gateway accepts either case.
        self.models = {m.lower() for m in models}
        self.max_requests = max_requests
        self.stats_path = stats_path
        self.lock = threading.Lock()
        self.stats = {"forwarded": 0, "denied": {}, "status": {}, "bytes_out": 0, "bytes_in": 0}

    def count(self, kind: str, value: str | None = None, **amounts) -> None:
        with self.lock:
            if kind == "denied":
                self.stats["denied"][value] = self.stats["denied"].get(value, 0) + 1
            elif kind == "status":
                self.stats["status"][value] = self.stats["status"].get(value, 0) + 1
            for name, amount in amounts.items():
                self.stats[name] += amount
            if self.stats_path is not None:
                tmp = self.stats_path.with_suffix(".tmp")
                tmp.write_text(json.dumps(self.stats, sort_keys=True))
                tmp.replace(self.stats_path)

    def take_request_slot(self) -> bool:
        with self.lock:
            if self.stats["forwarded"] >= self.max_requests:
                return False
            self.stats["forwarded"] += 1
            return True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ProxyServer

    def log_message(self, format, *args):  # noqa: A002 - no request logs: paths only go to stats
        pass

    def _reply(self, code: int, reason: str) -> None:
        body = json.dumps({"type": "error", "error": {"type": "proxy_denied", "message": reason}})
        data = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _deny(self, code: int, reason: str) -> None:
        self.server.count("denied", reason)
        self._reply(code, reason)

    def do_GET(self):  # noqa: N802 - http.server naming
        if self.path == "/healthz":
            self._reply(200, "ok")
        else:
            self._deny(403, "path")

    def do_POST(self):  # noqa: N802 - http.server naming
        path = urllib.parse.urlsplit(self.path).path
        if path not in ALLOWED_PATHS:
            return self._deny(403, "path")
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._deny(413, "size")
        body = self.rfile.read(length)
        try:
            model = json.loads(body).get("model")
        except (ValueError, AttributeError):
            return self._deny(400, "body")
        if not isinstance(model, str) or model.lower() not in self.server.models:
            shown = re.sub(r"[^A-Za-z0-9._-]", "?", str(model))[:64]
            return self._deny(403, f"model {shown}")
        if not self.server.take_request_slot():
            return self._deny(429, "budget")
        headers = {k: v for k, v in self.headers.items() if k.lower() not in DROPPED}
        headers[KEY_HEADER] = self.server.key
        headers["Content-Length"] = str(len(body))
        upstream = self.server.upstream
        try:
            conn = upstream.connect(timeout=900)
            conn.request("POST", upstream.prefix + self.path, body, headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as err:
            self.server.count("status", "upstream_" + type(err).__name__)
            return self._reply(502, "upstream unreachable")
        self.send_response(resp.status)
        for name, value in resp.getheaders():
            if name.lower() not in DROPPED:
                self.send_header(name, value)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        sent = 0
        try:
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                self.wfile.flush()
                sent += len(chunk)
            self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            conn.close()
            self.server.count("status", str(resp.status), bytes_out=len(body), bytes_in=sent)


def serve(args) -> int:
    key = os.read(args.key_fd, 4096).decode().strip()
    os.close(args.key_fd)
    if not key:
        return 2
    state = Path(args.state_dir)
    server = ProxyServer(
        Upstream(args.upstream), key, set(args.model), args.max_requests, state / "stats.json"
    )
    server.count("status", "started")
    (state / "pid").write_text(str(os.getpid()))
    os.write(args.ready_fd, str(server.server_address[1]).encode())
    os.close(args.ready_fd)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    lifetime = threading.Timer(args.max_seconds, server.shutdown)
    lifetime.daemon = True
    lifetime.start()
    server.serve_forever()
    server.count("status", "stopped")
    return 0


def start(args) -> int:
    key = os.environ.pop(KEY_ENV, "").strip()
    if not key:
        print(f"{KEY_ENV} is empty", file=sys.stderr)
        return 1
    Upstream(args.upstream)  # validate before forking
    state = Path(args.state_dir)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    key_r, key_w = os.pipe()
    ready_r, ready_w = os.pipe()
    child = os.fork()
    if child == 0:  # child: detach, then exec the daemon with an empty environment
        os.setsid()
        if os.fork() != 0:
            os._exit(0)
        os.close(key_w)
        os.close(ready_r)
        os.set_inheritable(key_r, True)
        os.set_inheritable(ready_w, True)
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        argv = [sys.executable, os.path.abspath(__file__), "serve", "--key-fd", str(key_r)]
        argv += ["--ready-fd", str(ready_w), "--upstream", args.upstream, "--state-dir", str(state)]
        argv += ["--max-requests", str(args.max_requests), "--max-seconds", str(args.max_seconds)]
        for model in args.model:
            argv += ["--model", model]
        os.execve(sys.executable, argv, {"PATH": "/usr/bin:/bin"})
    os.waitpid(child, 0)
    os.close(key_r)
    os.close(ready_w)
    os.write(key_w, key.encode())
    os.close(key_w)
    del key
    port = b""
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        part = os.read(ready_r, 16)
        if not part:
            break
        port += part
    os.close(ready_r)
    if not port.isdigit():
        print("the proxy did not start", file=sys.stderr)
        return 1
    (state / "port").write_text(port.decode())
    print(f"proxy listening on 127.0.0.1:{port.decode()}")
    return 0


def stop(args) -> int:
    state = Path(args.state_dir)
    try:
        pid = int((state / "pid").read_text())
        os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        pass
    stats = state / "stats.json"
    print(stats.read_text() if stats.exists() else "{}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("start", "serve"):
        p = sub.add_parser(name)
        p.add_argument("--upstream", required=True)
        p.add_argument("--model", action="append", required=True)
        p.add_argument("--state-dir", required=True)
        p.add_argument("--max-requests", type=int, default=600)
        p.add_argument("--max-seconds", type=int, default=5400)
        if name == "serve":
            p.add_argument("--key-fd", type=int, required=True)
            p.add_argument("--ready-fd", type=int, required=True)
    p = sub.add_parser("stop")
    p.add_argument("--state-dir", required=True)
    args = ap.parse_args()
    return {"start": start, "serve": serve, "stop": stop}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
