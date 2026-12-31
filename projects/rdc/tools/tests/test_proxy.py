# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gateway proxy against a fake upstream: what it forwards, strips, caps and refuses."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from conftest import ON_CI, TOOLS

sys.path.insert(0, str(TOOLS))
import dme_rdc_llm_proxy as proxy  # noqa: E402

KEY = "test-gateway-key-0123"
MODEL = "Claude-Opus-5-5"


class Upstream(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), UpstreamHandler)
        self.seen: list[dict] = []
        self.mode = "ok"
        self.gate = threading.Event()
        self.gate.set()
        self.release = threading.Event()
        self.active = 0
        self.peak = 0
        self.lock = threading.Lock()


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Upstream

    def log_message(self, *a):
        pass

    def do_POST(self):  # noqa: N802
        with self.server.lock:
            self.server.active += 1
            self.server.peak = max(self.server.peak, self.server.active)
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.server.seen.append(
                {"path": self.path, "headers": dict(self.headers), "body": body}
            )
            self.server.gate.wait(10)
            mode = self.server.mode
            if mode == "redirect":
                self.send_response(302)
                self.send_header("Location", "https://elsewhere.example/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if mode == "error_echo":
                data = json.dumps({"error": f"bad key {KEY}"}).encode()
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
            elif mode == "stream":
                data = b"".join(b"event: x\ndata: %d\n\n" % i for i in range(50))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
            elif mode == "gzip":
                data = b"\x1f\x8b compressed"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
            elif mode == "te_gzip":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Transfer-Encoding", "gzip, chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nhello\r\n0\r\n\r\n")
                self.close_connection = True
                return
            elif mode == "stream_slow":
                first, second = b"data: one\n\n", b"data: two\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(first) + len(second)))
                self.end_headers()
                self.wfile.write(first)
                self.wfile.flush()
                self.server.release.wait(10)
                self.wfile.write(second)
                return
            elif mode in ("stream_key", "ok_key"):
                # The key split across two writes, so the proxy reads it in two chunks.
                first, second = b"data: " + KEY[:5].encode(), KEY[5:].encode() + b"\n\n"
                self.send_response(200)
                kind = "text/event-stream" if mode == "stream_key" else "application/json"
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(first) + len(second)))
                self.end_headers()
                self.wfile.write(first)
                self.wfile.flush()
                time.sleep(0.3)
                self.wfile.write(second)
                return
            else:
                data = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
            self.send_header("Set-Cookie", "session=1")
            self.send_header("Ocp-Apim-Trace-Location", "x")
            self.send_header("X-Upstream", "kept")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        finally:
            with self.server.lock:
                self.server.active -= 1


@pytest.fixture
def upstream():
    s = Upstream()
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s
    s.shutdown()


@pytest.fixture
def server(upstream, tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    (state / "token").write_text("round-token-1")
    up = proxy.Upstream(
        f"http://127.0.0.1:{upstream.server_address[1]}/anthropic", allow_local=True
    )
    s = proxy.ProxyServer(up, KEY, {MODEL, "Claude-Haiku-5-5"}, 5, 3, state, state / "token")
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s
    s.shutdown()


def call(
    server, path="/v1/messages", body=None, token="round-token-1", headers=None, method="POST"
):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    data = json.dumps(
        body if body is not None else {"model": MODEL.lower(), "messages": []}
    ).encode()
    h = {"Content-Type": "application/json", "x-api-key": token, **(headers or {})}
    conn.request(method, path, data if method == "POST" else None, h)
    r = conn.getresponse()
    out = (r.status, dict(r.getheaders()), r.read())
    conn.close()
    return out


def test_forwards_with_the_key_and_allowlisted_headers_only(server, upstream):
    status, headers, body = call(
        server,
        "/v1/messages?beta=true",
        headers={
            "Authorization": "Bearer agent",
            "anthropic-version": "2023-06-01",
            "x-stainless-os": "Linux",
            "X-Forwarded-For": "1.2.3.4",
            "Cookie": "a=b",
        },
    )
    assert status == 200 and json.loads(body) == {"ok": True}
    seen = upstream.seen[-1]
    sent = {k.lower(): v for k, v in seen["headers"].items()}
    assert seen["path"] == "/anthropic/v1/messages?beta=true"
    assert sent["ocp-apim-subscription-key"] == KEY
    assert sent["anthropic-version"] == "2023-06-01" and sent["x-stainless-os"] == "Linux"
    for dropped in ("authorization", "x-api-key", "x-forwarded-for", "cookie"):
        assert dropped not in sent
    low = {k.lower() for k in headers}
    assert "set-cookie" not in low and "ocp-apim-trace-location" not in low and "x-upstream" in low
    stats = json.loads((server.state / "stats.json").read_text())
    assert stats["requests"] == 1 and KEY not in json.dumps(stats)


@pytest.mark.parametrize(
    "kw,code",
    [
        ({"token": "wrong"}, 401),
        ({"token": ""}, 401),
        ({"path": "/v1/models"}, 403),
        ({"path": "/v1/messages/../complete"}, 403),
        ({"path": "/v1/messages?beta=true&x=1"}, 403),
        ({"path": "/v1/messages?redirect=http://x"}, 403),
        ({"body": {"model": "claude-other", "messages": []}}, 403),
        ({"body": ["not", "an", "object"]}, 400),
        ({"method": "GET"}, 403),
    ],
)
def test_denies(server, upstream, kw, code):
    status, headers, _ = call(server, **kw)
    assert status == code
    assert headers.get("Connection", "").lower() == "close"
    assert upstream.seen == []


def test_revoked_token_file_denies_everything(server):
    (server.state / "token").write_text("")
    assert call(server, token="")[0] == 401
    assert call(server, token="round-token-1")[0] == 401


def test_a_stale_token_neither_passes_nor_resets_the_round_count(server, upstream):
    assert [call(server)[0] for _ in range(2)] == [200, 200]
    (server.state / "token").write_text("round-token-2")
    assert call(server, token="round-token-2")[0] == 200
    # A request checked against round 1's token before the rotation reaches take() now.
    assert server.take("round-token-1", 10) == "token"
    assert [call(server, token="round-token-2")[0] for _ in range(3)] == [200, 200, 429]
    assert len(upstream.seen) == 5


def test_a_request_whose_round_ends_while_it_waits_for_a_slot_is_refused(server, upstream):
    for _ in range(proxy.MAX_CONCURRENT):
        server.slots.acquire()
    out = []
    t = threading.Thread(target=lambda: out.append(call(server)[0]))
    t.start()
    deadline = time.monotonic() + 10
    while server.stats["requests"] < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    (server.state / "token").write_text("round-token-2")
    server.slots.release()
    t.join(20)
    for _ in range(proxy.MAX_CONCURRENT - 1):
        server.slots.release()
    assert out == [401] and upstream.seen == []


def test_chunked_and_oversized_request_bodies_are_refused(server, upstream):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    conn.putrequest("POST", "/v1/messages")
    conn.putheader("x-api-key", "round-token-1")
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    conn.send(b"5\r\nhello\r\n0\r\n\r\n")
    assert conn.getresponse().status == 411
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
    conn.putrequest("POST", "/v1/messages")
    conn.putheader("x-api-key", "round-token-1")
    conn.putheader("Content-Length", str(proxy.MAX_BODY + 1))
    conn.endheaders()
    assert conn.getresponse().status == 413
    conn.close()
    assert upstream.seen == []


def test_request_caps_per_round_and_per_run(server, upstream):
    assert [call(server)[0] for _ in range(4)] == [200, 200, 200, 429]  # 3 per round
    (server.state / "token").write_text("round-token-2")
    assert [call(server, token="round-token-2")[0] for _ in range(3)] == [
        200,
        200,
        429,
    ]  # 5 per run
    stats = json.loads((server.state / "stats.json").read_text())
    assert stats["requests"] == 5 and stats["cap_hits"] == 2 and len(upstream.seen) == 5


def test_the_byte_cap_refuses_a_request_past_it(server, upstream, monkeypatch):
    size = len(json.dumps({"model": MODEL.lower(), "messages": []}))
    monkeypatch.setattr(proxy, "MAX_TOTAL_IN", 2 * size + 1)
    assert [call(server)[0] for _ in range(3)] == [200, 200, 429]
    stats = json.loads((server.state / "stats.json").read_text())
    assert stats["cap_hits"] == 1 and stats["denied"] == {"byte": 1} and len(upstream.seen) == 2


def test_the_response_cap_cuts_a_long_response(server, upstream, monkeypatch):
    monkeypatch.setattr(proxy, "MAX_RESPONSE", 100)
    upstream.mode = "stream"
    # The proxy forwards the read that crosses the cap, then ends the response without its
    # last chunk.
    with pytest.raises(http.client.IncompleteRead):
        call(server)
    stats = json.loads((server.state / "stats.json").read_text())
    assert stats["cap_hits"] == 1 and stats["denied"] == {"response": 1}


def test_redirects_become_502_and_error_bodies_lose_the_key(server, upstream):
    upstream.mode = "redirect"
    status, headers, _ = call(server)
    assert status == 502 and "Location" not in headers
    upstream.mode = "error_echo"
    status, _, body = call(server)
    assert status == 401 and KEY.encode() not in body and b"[redacted]" in body


def test_streams_event_streams(server, upstream):
    upstream.mode = "stream"
    status, headers, body = call(server)
    assert status == 200 and headers.get("Transfer-Encoding") == "chunked"
    assert body.count(b"event: x") == 50


def test_concurrent_upstream_calls_are_bounded(server, upstream, monkeypatch):
    upstream.gate.clear()
    server.max_requests = server.max_round_requests = 50
    results = []
    threads = [threading.Thread(target=lambda: results.append(call(server)[0])) for _ in range(6)]
    for t in threads:
        t.start()
    for _ in range(100):  # wait until the slots are full, then check none more get through
        if upstream.active == proxy.MAX_CONCURRENT:
            break
        time.sleep(0.1)
    time.sleep(0.3)
    assert upstream.active == proxy.MAX_CONCURRENT
    upstream.gate.set()
    for t in threads:
        t.join(30)
    assert results == [200] * 6 and upstream.peak == proxy.MAX_CONCURRENT


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://llm-api.amd.com/anthropic", True),
        ("https://llm-api.amd.com:443/anthropic", True),
        ("https://llm-api.amd.com:8443/anthropic", False),
        ("http://llm-api.amd.com/anthropic", False),
        ("https://llm-api.amd.com.evil.example/anthropic", False),
        ("https://amd.com/anthropic", False),
        ("https://user:pw@llm-api.amd.com/anthropic", False),
        ("https://llm-api.amd.com/anthropic?x=1", False),
        ("http://127.0.0.1:8080/anthropic", False),
    ],
)
def test_upstream_rules(url, ok):
    if ok:
        proxy.Upstream(url)
    else:
        with pytest.raises(ValueError):
            proxy.Upstream(url)


@pytest.mark.skipif(shutil.which("openssl") is None and not ON_CI, reason="needs openssl")
def test_tls_verification_refuses_a_self_signed_upstream(tmp_path):
    key, cert = tmp_path / "k.pem", tmp_path / "c.pem"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key),
            "-out",
            str(cert),
        ]
        + ["-days", "1", "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1"],
        check=True,
        capture_output=True,
    )
    up = Upstream()
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    up.socket = ctx.wrap_socket(up.socket, server_side=True)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    (state / "token").write_text("t")
    target = proxy.Upstream(f"https://127.0.0.1:{up.server_address[1]}/anthropic", allow_local=True)
    s = proxy.ProxyServer(target, KEY, {MODEL}, 5, 5, state, state / "token")
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        assert call(s, token="t")[0] == 502
        assert up.seen == []
        # Control: the same upstream works when its certificate is trusted.
        s.context = ssl.create_default_context(cafile=str(cert))
        assert call(s, token="t")[0] == 200
    finally:
        s.shutdown()
        up.shutdown()


def test_daemon_start_and_stop(tmp_path, upstream):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    script = TOOLS / "dme_rdc_llm_proxy.py"
    url = f"http://127.0.0.1:{upstream.server_address[1]}/anthropic"
    env = {"PATH": "/usr/bin:/bin", proxy.KEY_ENV: KEY}
    p = subprocess.run(
        [sys.executable, "-I", str(script), "start", "--upstream", url, "--allow-local-upstream"]
        + ["--model", MODEL, "--state-dir", str(state), "--max-seconds", "60"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 0, p.stderr
    pid = int((state / "pid").read_text())
    port = int((state / "port").read_text())
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        assert KEY.encode() not in cmdline
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes()
            assert KEY.encode() not in environ  # readable only when we are root
        except PermissionError:
            pass  # not dumpable: not even its own user can read it
        (state / "token").write_text("tok")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        conn.request("POST", "/v1/messages", json.dumps({"model": MODEL}), {"x-api-key": "tok"})
        assert conn.getresponse().status == 200
    finally:
        subprocess.run(
            [sys.executable, "-I", str(script), "stop", "--state-dir", str(state)], timeout=30
        )
    for _ in range(50):
        if (
            not Path(f"/proc/{pid}").exists()
            or b"zombie" in Path(f"/proc/{pid}/status").read_bytes().lower()
        ):
            break
        time.sleep(0.1)
    else:
        os.kill(pid, signal.SIGKILL)
        pytest.fail("stop did not end the daemon")


def test_stop_signals_only_the_proxy(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    code = "import time; time.sleep(30)"
    others = [
        subprocess.Popen(["sleep", "30"]),
        # The script's name without the serve command, and serve without the script.
        subprocess.Popen([sys.executable, "-c", code, "x/dme_rdc_llm_proxy.py"]),
        subprocess.Popen([sys.executable, "-c", code, "serve"]),
    ]
    try:
        for proc in others:
            (state / "pid").write_text(str(proc.pid))
            out = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(TOOLS / "dme_rdc_llm_proxy.py"),
                    "stop",
                    "--state-dir",
                    str(state),
                ],
                timeout=30,
                capture_output=True,
                text=True,
            )
            assert out.returncode == 0 and out.stdout.strip() == "{}", out
        time.sleep(0.3)
        assert [proc.poll() for proc in others] == [None, None, None]
    finally:
        for proc in others:
            proc.kill()


def test_start_refuses_an_unsafe_state_dir(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o755)
    p = subprocess.run(
        [sys.executable, "-I", str(TOOLS / "dme_rdc_llm_proxy.py"), "start"]
        + [
            "--upstream",
            "https://llm-api.amd.com/anthropic",
            "--model",
            MODEL,
            "--state-dir",
            str(state),
        ],
        env={"PATH": "/usr/bin:/bin", proxy.KEY_ENV: KEY},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert p.returncode == 1 and not (state / "pid").exists()


@pytest.mark.parametrize("mode", ["stream_key", "ok_key"])
def test_the_key_is_redacted_from_every_response_even_split_across_chunks(server, upstream, mode):
    upstream.mode = mode
    status, _, body = call(server)
    assert status == 200
    assert KEY.encode() not in body and b"[redacted]" in body
    assert body.startswith(b"data: ") and body.endswith(b"\n\n")


def raw_request(server, head: bytes, body: bytes) -> bytes:
    import socket

    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=20) as sock:
        sock.sendall(head + b"Content-Length: %d\r\n\r\n" % len(body) + body)
        return sock.recv(65536)


def test_a_utf16_body_is_refused(server, upstream):
    body = json.dumps({"model": MODEL.lower(), "messages": []}).encode("utf-16")
    head = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: round-token-1\r\n"
    assert b" 400 " in raw_request(server, head, body)[:20]
    assert upstream.seen == []


@pytest.mark.parametrize(
    "extra",
    [b"anthropic-beta: a\r\nanthropic-beta: b\r\n", b"x-stainless-os: a\r\n b\r\n"],
    ids=["duplicate", "folded"],
)
def test_odd_forwarded_headers_are_refused(server, upstream, extra):
    body = json.dumps({"model": MODEL.lower(), "messages": []}).encode()
    head = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: round-token-1\r\n" + extra
    assert b" 400 " in raw_request(server, head, body)[:20]
    assert upstream.seen == []


def test_an_encoded_response_is_refused(server, upstream):
    upstream.mode = "gzip"
    status, _, body = call(server)
    assert status == 502 and b"compressed" not in body
    upstream.mode = "te_gzip"
    status, _, body = call(server)
    assert status == 502 and b"hello" not in body


def test_a_stream_is_forwarded_as_it_arrives(server, upstream):
    upstream.mode = "stream_slow"
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    body = json.dumps({"model": MODEL.lower(), "messages": []}).encode()
    conn.request(
        "POST",
        "/v1/messages",
        body,
        {"Content-Type": "application/json", "x-api-key": "round-token-1"},
    )
    r = conn.getresponse()
    try:
        # No end of the first event can start the key, so none of it waits for the second.
        assert r.read1(65536) == b"data: one\n\n"
    finally:
        upstream.release.set()
    assert r.read() == b"data: two\n\n"
    conn.close()


def test_a_deeply_nested_body_is_refused(server, upstream):
    body = b"[" * 100000 + b"]" * 100000
    head = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: round-token-1\r\n"
    assert b" 400 " in raw_request(server, head, body)[:20]
    assert upstream.seen == []


def test_a_refused_header_does_not_use_up_a_request(server, upstream):
    body = json.dumps({"model": MODEL.lower(), "messages": []}).encode()
    head = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: round-token-1\r\nx-app: a\r\nx-app: b\r\n"
    assert b" 400 " in raw_request(server, head, body)[:20]
    stats = server.state / "stats.json"
    assert not stats.exists() or json.loads(stats.read_text())["requests"] == 0


def test_only_a_possible_start_of_the_key_is_held_back():
    assert proxy._key_prefix_tail(b"data: abcKE", b"KEY") == 2
    assert proxy._key_prefix_tail(b"data: abc\n\n", b"KEY") == 0
    assert proxy._key_prefix_tail(b"K", b"KEY") == 1
