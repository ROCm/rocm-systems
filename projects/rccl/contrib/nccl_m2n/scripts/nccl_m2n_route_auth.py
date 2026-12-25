# ************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
# ************************************************************************
"""Per-run bearer token on every vLLM route but ``/health``.

Loaded with ``vllm serve --middleware nccl_m2n_route_auth.RequireToken``. The lane runs
the server with ``VLLM_SERVER_DEV_MODE=1``, which opens ``/collective_rpc``, ``/sleep``
and the weight-transfer routes, and ``--api-key`` guards only ``/v1``-style paths. This
guards every path, WebSocket included, and refuses everything when the token is unset.

Plain ASGI so that it needs nothing beyond the standard library.
"""

from __future__ import annotations

import hmac
import os

TOKEN_ENV = "M2N_ROUTE_TOKEN"
OPEN_PATHS = frozenset({"/health"})


class RequireToken:
    def __init__(self, app) -> None:
        self.app = app
        self.expected = b"Bearer " + os.environ.get(TOKEN_ENV, "").encode()
        self.armed = os.environ.get(TOKEN_ENV, "") != ""

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket") or scope.get("path") in OPEN_PATHS:
            await self.app(scope, receive, send)
            return
        given = b""
        for name, value in scope.get("headers", []):
            if name.lower() == b"authorization":
                given = value
                break
        if self.armed and hmac.compare_digest(given, self.expected):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = b'{"error":"unauthorized"}'
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})
