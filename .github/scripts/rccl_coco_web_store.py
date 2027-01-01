#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Let a fresh coco install send its results to the coco web server.

The permanent coco install of a cluster keeps the web server values in
``<root>/env``: COCO_WEB_URL, COCO_WEB_TOKEN and COCO_WEB_CA_FILE. The root of
each cluster is in rccl_coco_permanent.py. A leg that checked out and installed
coco itself has no ``.env``, so it writes to the database URL.

This script reads ``<root>/env`` and checks the token with
GET /api/data/auth/token against the CA file that the env file names. Only when
the check passes, it links ``<checkout>/.env`` to ``<root>/env``. coco reads that
``.env`` and writes through the web server. The script never replaces a ``.env``
that is already there, so it cannot change the permanent install.

The values do not go into GITHUB_ENV or the process environment. The token is
not a GitHub secret, so the runner would not mask it in the step logs.

Input, from the environment: RUNS_ON, COCO_CHECKOUT, GITHUB_ENV and
GITHUB_STEP_SUMMARY. When the link is made, the script exports
WEB_STORE_USED=true. Any other result changes nothing and prints a warning, and
the job does not fail.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from rccl_coco_permanent import INSTALL_ROOTS

# The cluster env file in an install root; tRCCL/.env of the install links to it.
ENV_FILE_NAME = "env"
_KEYS = ("COCO_WEB_URL", "COCO_WEB_TOKEN", "COCO_WEB_CA_FILE")
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TOKEN_ROUTE = "/api/data/auth/token"
_TIMEOUT_SECONDS = 30
_NOT_USED = "this run does not write its results through the coco web server."


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse a redirect, so the token goes to the configured server only."""

    def redirect_request(self, *args, **kwargs):
        return None


def _append(path: str, text: str) -> None:
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text)


def read_env_file(path: Path) -> dict[str, str]:
    """The ``KEY=value`` lines of a .env file, with one pair of quotes removed."""
    values = {}
    # Split on "\n" only: a "\r" inside a value stays there for the line-break check.
    for line in path.read_bytes().decode("utf-8").split("\n"):
        match = _LINE.match(line)
        if not match:
            continue
        value = match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[match.group(1)] = value
    return values


def _check_token(url: str, token: str, ca_file: str) -> tuple[str, bool]:
    """Ask the server who the token belongs to.

    Returns one summary line and whether the check passed.
    """
    try:
        request = urllib.request.Request(
            url + _TOKEN_ROUTE, headers={"Authorization": f"Bearer {token}"}
        )
        # coco builds the same context.
        context = ssl.create_default_context(cafile=ca_file)
        opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=context), _NoRedirect()
        )
        with opener.open(request, timeout=_TIMEOUT_SECONDS) as response:
            identity = json.load(response)
        return (
            f"Web server write: the token `{identity['token_prefix']}` runs as "
            f"`{identity['run_as_user']}` on {url}.",
            True,
        )
    except urllib.error.HTTPError as exc:
        reason = f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        reason = type(exc.reason).__name__
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as exc:
        reason = type(exc).__name__
    return (
        f"Web server write: the token check on {url} failed ({reason}); "
        "this run uses the database URL.",
        False,
    )


def prepare(
    env: Mapping[str, str], roots: Mapping[str, str] = INSTALL_ROOTS
) -> list[str]:
    """Do the step; return the warning lines to print."""
    runs_on = env.get("RUNS_ON", "")
    root = roots.get(runs_on)
    if not root:
        return [
            f"::warning::Runner label {runs_on!r} has no permanent coco install, "
            f"so there is no cluster env file; {_NOT_USED}"
        ]
    env_file = Path(root) / ENV_FILE_NAME
    dotenv = Path(env["COCO_CHECKOUT"]) / ".env"
    if os.path.lexists(dotenv):
        return [
            f"::warning::{dotenv} is already there and is not replaced; {_NOT_USED}"
        ]
    try:
        values = read_env_file(env_file)
    except (OSError, UnicodeDecodeError) as exc:
        return [
            f"::warning::Cannot read {env_file} ({type(exc).__name__}); {_NOT_USED}"
        ]
    missing = [key for key in _KEYS if not values.get(key)]
    if missing:
        return [f"::warning::{env_file} has no {', '.join(missing)}; {_NOT_USED}"]
    if any("\r" in values[key] for key in _KEYS):
        return [f"::warning::A value in {env_file} holds a line break; {_NOT_USED}"]
    url = values["COCO_WEB_URL"].rstrip("/")
    if not url.lower().startswith("https://"):
        return [
            f"::warning::COCO_WEB_URL in {env_file} is not an https URL; {_NOT_USED}"
        ]
    line, passed = _check_token(
        url, values["COCO_WEB_TOKEN"], values["COCO_WEB_CA_FILE"]
    )
    if passed:
        try:
            os.symlink(env_file, dotenv)
        except OSError as exc:
            line = (
                f"Web server write: cannot link {dotenv} to {env_file} "
                f"({type(exc).__name__}); this run uses the database URL."
            )
            passed = False
    _append(env.get("GITHUB_STEP_SUMMARY", ""), line + "\n\n")
    if not passed:
        return [f"::warning::{line}"]
    _append(env.get("GITHUB_ENV", ""), "WEB_STORE_USED=true\n")
    return []


def main() -> int:
    for line in prepare(os.environ):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
