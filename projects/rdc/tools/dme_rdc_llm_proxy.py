#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Local proxy between the DME sync agent and the LLM gateway.

The gateway key never reaches the agent: this proxy reads it once from the
LSTT_GITHUB_AGENTS environment variable, re-executes itself as a daemon with an
empty environment (the key arrives over a pipe, so the daemon's /proc environ
does not hold it either), and adds the key to each request it forwards. The
agent runs as another user and talks to http://127.0.0.1:<port> with a round
token instead of a key; the token is in a root-only file that the agent job
rotates before and empties after each round, so nothing else can use the proxy.

Only POST /v1/messages and /v1/messages/count_tokens are forwarded, only for the
allowed model ids, with caps on requests, bytes, concurrency and lifetime. The
daemon keeps counters only, never headers or bodies.

    dme_rdc_llm_proxy.py start --upstream URL --model ID [--model ID ...]
        --state-dir DIR [--max-requests N] [--max-round-requests N] [--max-seconds S]
    dme_rdc_llm_proxy.py stop --state-dir DIR
"""

from __future__ import annotations

import argparse
import ctypes
import hmac
import http.client
import json
import os
import re
import resource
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
MAX_TOTAL_IN = 400 * 1024 * 1024
MAX_RESPONSE = 64 * 1024 * 1024
MAX_CONCURRENT = 4
MAX_CONNECTIONS = 32
IDLE_TIMEOUT = 60
CONNECT_TIMEOUT = 30
READ_TIMEOUT = 600
FORWARDED = ("content-type", "accept", "anthropic-version", "anthropic-beta", "user-agent", "x-app")
HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",  # codespell:ignore te
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


class Upstream:
    def __init__(self, url: str, allow_local: bool = False):
        parts = urllib.parse.urlsplit(url)
        host = (parts.hostname or "").lower()
        local = allow_local and parts.scheme in ("http", "https") and host == "127.0.0.1"
        if not local:
            if (
                parts.scheme != "https"
                or not host.endswith(".amd.com")
                or parts.port not in (None, 443)
            ):
                raise ValueError("the upstream must be https://<host>.amd.com[:443][/prefix]")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError("the upstream must be scheme://host[:port][/prefix]")
        if not re.fullmatch(r"(/[A-Za-z0-9._-]+)*/?", parts.path or ""):
            raise ValueError("the upstream path has unexpected characters")
        self.scheme = parts.scheme
        self.host = host
        self.port = parts.port
        self.prefix = (parts.path or "").rstrip("/")

    def connect(self, context: ssl.SSLContext | None = None) -> http.client.HTTPConnection:
        if self.scheme == "https":
            conn = http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=CONNECT_TIMEOUT,
                context=context or ssl.create_default_context(),
            )
        else:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=CONNECT_TIMEOUT)
        conn.connect()
        conn.sock.settimeout(READ_TIMEOUT)
        return conn


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True

    def process_request(self, request, client_address):
        # Bound the root threads any local process can make the proxy start.
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def __init__(
        self,
        upstream: Upstream,
        key: str,
        models: set[str],
        max_requests: int,
        max_round_requests: int,
        state: Path | None,
        token_file: Path | None,
        context: ssl.SSLContext | None = None,
    ):
        super().__init__(("127.0.0.1", 0), Handler)
        self.upstream = upstream
        self.key = key
        # Claude Code lowercases the model id it is given; the gateway accepts either case.
        self.models = {m.lower() for m in models}
        self.max_requests = max_requests
        self.max_round_requests = max_round_requests
        self.state = state
        self.token_file = token_file
        self.context = context
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(MAX_CONCURRENT)
        self.connections = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.round_token = ""
        self.round_requests = 0
        self.stats = {
            "requests": 0,
            "denied": {},
            "status": {},
            "bytes_out": 0,
            "bytes_in": 0,
            "cap_hits": 0,
        }

    def write_stats(self) -> None:
        if self.state is None:
            return
        tmp = self.state / f".stats.{threading.get_ident()}.{os.urandom(4).hex()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(self.stats, sort_keys=True))
        os.replace(tmp, self.state / "stats.json")

    def count(self, kind: str, value: str | None = None, **amounts) -> None:
        with self.lock:
            if kind in ("denied", "status"):
                self.stats[kind][value] = self.stats[kind].get(value, 0) + 1
            for name, amount in amounts.items():
                self.stats[name] += amount
            self.write_stats()

    def current_token(self) -> str:
        if self.token_file is None:
            return ""
        try:
            fd = os.open(self.token_file, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return ""
        try:
            return os.read(fd, 256).decode("ascii", "replace").strip()
        finally:
            os.close(fd)

    def take(self, token: str, size: int) -> str:
        """'' if the request may go, else the reason it may not."""
        with self.lock:
            # A request checked before the token rotated must not reset the new round's count.
            if token != self.current_token():
                return "token"
            if token != self.round_token:
                self.round_token, self.round_requests = token, 0
            if (
                self.stats["requests"] >= self.max_requests
                or self.round_requests >= self.max_round_requests
            ):
                self.stats["cap_hits"] += 1
                return "request cap"
            if self.stats["bytes_out"] + size > MAX_TOTAL_IN:
                self.stats["cap_hits"] += 1
                return "byte cap"
            self.stats["requests"] += 1
            self.round_requests += 1
            self.stats["bytes_out"] += size
            self.write_stats()  # before the call goes out: the driver polls these counters
            return ""


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")  # the gateway might read the other one
    return dict(pairs)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = IDLE_TIMEOUT  # a client that sends nothing is dropped
    server: ProxyServer

    def log_message(self, format, *args):  # noqa: A002 - no request logs: counters only
        pass

    def _reply(self, code: int, reason: str, close: bool = True) -> None:
        data = json.dumps(
            {"type": "error", "error": {"type": "proxy_denied", "message": reason}}
        ).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def _deny(self, code: int, reason: str) -> None:
        self.server.count("denied", reason.split(" ")[0])
        self._reply(code, reason)

    def do_GET(self):  # noqa: N802 - http.server naming
        self._deny(403, "path")

    do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = do_GET  # noqa: N815

    def do_POST(self):  # noqa: N802 - http.server naming
        parts = urllib.parse.urlsplit(self.path)
        if parts.path not in ALLOWED_PATHS or parts.fragment:
            return self._deny(403, "path")
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if query not in ([], [("beta", "true")]):
            return self._deny(403, "query")
        token = self.server.current_token()
        given = self.headers.get("x-api-key") or ""
        if not token or not hmac.compare_digest(given.encode(), token.encode()):
            return self._deny(401, "token")
        if "transfer-encoding" in {k.lower() for k in self.headers}:
            return self._deny(411, "chunked")
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            return self._deny(413, "size")
        body = self.rfile.read(length)
        try:
            # Strict UTF-8 first: json.loads would also take UTF-16 or UTF-32 bytes.
            model = json.loads(body.decode("utf-8"), object_pairs_hook=_no_duplicates).get("model")
        except (ValueError, AttributeError, RecursionError):
            return self._deny(400, "body")
        if (
            not isinstance(model, str)
            or not model.isascii()
            or model.lower() not in self.server.models
        ):
            shown = re.sub(r"[^A-Za-z0-9._-]", "?", str(model))[:64]
            return self._deny(403, f"model {shown}")
        seen: set[str] = set()
        for name, value in self.headers.items():
            low = name.lower()
            if low in FORWARDED or low.startswith("x-stainless-"):
                # A folded or repeated header could reach the gateway differently than checked here.
                if "\r" in value or "\n" in value or low in seen:
                    return self._deny(400, "header")
                seen.add(low)
        why = self.server.take(token, len(body))
        if why:
            return self._deny(401 if why == "token" else 429, why)
        if not self.server.slots.acquire(timeout=120):
            return self._deny(429, "concurrency")
        try:
            # The round may have ended while the request waited for a slot.
            if self.server.current_token() != token:
                return self._deny(401, "token")
            self._forward(parts.path + ("?beta=true" if query else ""), body)
        finally:
            self.server.slots.release()

    def _forward(self, target: str, body: bytes) -> None:
        headers = {}
        for name, value in self.headers.items():
            low = name.lower()
            if low in FORWARDED or low.startswith("x-stainless-"):
                headers[name] = value
        headers[KEY_HEADER] = self.server.key
        headers["Content-Length"] = str(len(body))
        headers["Accept-Encoding"] = "identity"
        upstream = self.server.upstream
        try:
            conn = upstream.connect(self.server.context)
            conn.request("POST", upstream.prefix + target, body, headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException, ssl.SSLError, ValueError) as err:
            self.server.count("status", "upstream_" + type(err).__name__)
            return self._reply(502, "upstream unreachable")
        try:
            if 300 <= resp.status < 400:
                self.server.count("status", str(resp.status))
                return self._reply(502, "upstream redirect")
            if (resp.getheader("Content-Encoding") or "identity").strip().lower() != "identity":
                # The key could not be found in compressed bytes.
                self.server.count("status", "encoded")
                return self._reply(502, "upstream sent an encoded body")
            if (resp.getheader("Transfer-Encoding") or "chunked").strip().lower() != "chunked":
                # http.client unframes only "chunked"; any other coding would pass through raw.
                self.server.count("status", "encoded")
                return self._reply(502, "upstream sent an encoded body")
            streaming = "text/event-stream" in (resp.getheader("Content-Type") or "")
            if resp.status >= 400 and not streaming:
                data = resp.read(MAX_RESPONSE + 1)[:MAX_RESPONSE]
                data = data.replace(self.server.key.encode(), b"[redacted]")
                self.send_response(resp.status)
                for name, value in self._response_headers(resp):
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                self.server.count("status", str(resp.status), bytes_in=len(data))
                return
            self.send_response(resp.status)
            for name, value in self._response_headers(resp):
                self.send_header(name, value)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            sent = 0
            key = self.server.key.encode()
            # The key is redacted in every response. A tail that could be the start of the key
            # waits for the next chunk, so a key split across two chunks is redacted too.
            carry = b""
            try:
                while sent < MAX_RESPONSE:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    sent += len(chunk)
                    buf = (carry + chunk).replace(key, b"[redacted]")
                    cut = len(buf) - _key_prefix_tail(buf, key)
                    out, carry = buf[:cut], buf[cut:]
                    if out:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(out), out))
                        self.wfile.flush()
                if sent >= MAX_RESPONSE:
                    self.server.count("denied", "response")
                    with self.server.lock:
                        self.server.stats["cap_hits"] += 1
                    self.close_connection = True
                else:
                    if carry:
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(carry), carry))
                    self.wfile.write(b"0\r\n\r\n")
            except (OSError, http.client.HTTPException):
                self.close_connection = True
            self.server.count("status", str(resp.status), bytes_in=sent)
        finally:
            conn.close()

    def _response_headers(self, resp) -> list[tuple[str, str]]:
        out = []
        for name, value in resp.getheaders():
            low = name.lower()
            if (
                low in HOP_BY_HOP
                or low == "set-cookie"
                or low.startswith("ocp-apim")
                or low == "location"
            ):
                continue
            if self.server.key in value or "key" in low:
                continue
            out.append((name, value))
        return out


def _key_prefix_tail(buf: bytes, key: bytes) -> int:
    """Length of the longest end of buf that is a proper start of key."""
    for n in range(min(len(key) - 1, len(buf)), 0, -1):
        if buf.endswith(key[:n]):
            return n
    return 0


def _harden() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if ctypes.CDLL(None, use_errno=True).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE = 0
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_DUMPABLE, 0) failed")


def _write_new(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def serve(args) -> int:
    _harden()
    key = os.read(args.key_fd, 4096).decode().strip()
    os.close(args.key_fd)
    if not key:
        return 2
    state = Path(args.state_dir)
    server = ProxyServer(
        Upstream(args.upstream, args.allow_local_upstream),
        key,
        set(args.model),
        args.max_requests,
        args.max_round_requests,
        state,
        state / "token",
    )
    del key
    server.count("status", "started")
    _write_new(state / "pid", str(os.getpid()))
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
    Upstream(args.upstream, args.allow_local_upstream)  # validate before forking
    state = Path(args.state_dir)
    st = os.lstat(state)
    if (
        not os.path.isdir(state)
        or os.path.islink(state)
        or (st.st_mode & 0o077)
        or st.st_uid != os.getuid()
    ):
        print(
            "the state directory must be an existing 0700 directory of this user", file=sys.stderr
        )
        return 1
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
        argv = [sys.executable, "-I", os.path.abspath(__file__), "serve", "--key-fd", str(key_r)]
        argv += ["--ready-fd", str(ready_w), "--upstream", args.upstream, "--state-dir", str(state)]
        argv += [
            "--max-requests",
            str(args.max_requests),
            "--max-round-requests",
            str(args.max_round_requests),
        ]
        argv += ["--max-seconds", str(args.max_seconds)]
        if args.allow_local_upstream:
            argv.append("--allow-local-upstream")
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
    _write_new(state / "port", port.decode())
    print(f"proxy listening on 127.0.0.1:{port.decode()}")
    return 0


def stop(args) -> int:
    state = Path(args.state_dir)
    try:
        pid = int((state / "pid").read_text())
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if any(a.endswith(b"dme_rdc_llm_proxy.py") for a in cmdline) and b"serve" in cmdline:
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
        p.add_argument("--max-round-requests", type=int, default=250)
        p.add_argument("--max-seconds", type=int, default=9600)
        p.add_argument("--allow-local-upstream", action="store_true", help=argparse.SUPPRESS)
        if name == "serve":
            p.add_argument("--key-fd", type=int, required=True)
            p.add_argument("--ready-fd", type=int, required=True)
    p = sub.add_parser("stop")
    p.add_argument("--state-dir", required=True)
    args = ap.parse_args()
    return {"start": start, "serve": serve, "stop": stop}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
