# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Constants and small helpers shared by the DME sync agent's steps."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path

RDC = "projects/rdc"

# The only files the agent may edit (repo-relative).
HEADER = f"{RDC}/include/rdc/rdc.h"
FIELD_DATA = f"{RDC}/common/rdc_field.data"
FETCHER = f"{RDC}/rdc_libs/rdc/src/RdcMetricFetcherImpl.cc"
FETCHER_HEADER = f"{RDC}/include/rdc_lib/impl/RdcMetricFetcherImpl.h"
SMILIB = f"{RDC}/rdc_libs/rdc/src/RdcSmiLib.cc"
ROCP = f"{RDC}/rdc_libs/rdc_modules/rdc_rocp/RdcRocpFields.cc"
BINDING = f"{RDC}/python_binding/rdc_bootstrap.py"
MAPPING = f"{RDC}/tools/dme_rdc_metric_mapping.json"
CHANGELOG = f"{RDC}/CHANGELOG.md"
FAKE = f"{RDC}/tests/fake_amdsmi/fake_amdsmi.cc"
FAKE_VALUES = f"{RDC}/tests/fake_amdsmi/fake_values.inc"
UNIT_TEST = f"{RDC}/tests/unit/test_field_values.cc"
ALLOWED = (
    HEADER,
    FIELD_DATA,
    FETCHER,
    SMILIB,
    ROCP,
    BINDING,
    MAPPING,
    CHANGELOG,
    FAKE,
    FAKE_VALUES,
    UNIT_TEST,
)
CXX_FILES = (HEADER, FETCHER, SMILIB, ROCP, FAKE, UNIT_TEST)
CODE_FILES = (HEADER, FIELD_DATA, FETCHER, SMILIB, ROCP, BINDING, FAKE, FAKE_VALUES)

# Read-only context the agent and the gates need besides the allowlisted files.
AMDSMI_HEADER = "projects/amdsmi/include/amd_smi/amdsmi.h"
GOLDEN = f"{RDC}/tests/ci/fake_gpu_golden.py"
SYNC_CHECK = f"{RDC}/tools/dme_rdc_metric_sync_check.py"

METRIC_RE = re.compile(r"^(GPU|PCIE)_[A-Z0-9_]{1,96}$")
FIELD_RE = re.compile(r"^RDC_(FI|HEALTH)_[A-Z0-9_]{1,64}$")
SHA16_RE = re.compile(r"^[0-9a-f]{16}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA64_RE = re.compile(r"^[0-9a-f]{64}$")
RUN_ID_RE = re.compile(r"^[0-9]{1,20}$")
SANDBOX_REF_RE = re.compile(r"^users/[A-Za-z0-9_.-]+/rdc-dme-sync-sandbox-[a-z0-9-]+$")
BRANCH_PREFIX = "automation/rdc-dme-sync-"

MAX_METRICS = 8
MAX_NEW_FIELDS = 8
MAX_CHANGED_LINES = 1200
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TEXT = 300

DECISIONS = ("map", "implement", "missing", "skip", "remove")
KINDS = ("direct", "gpu_metrics", "violation", "profiler")
MODELS = ("Claude-Opus-5-5", "Claude-Opus-5", "Claude-Sonnet-5-5")
HAIKU = "Claude-Haiku-5-5"

# Blocks of rdc_field_t a new field may extend (value ranges, inclusive). ECC
# (600-699), events (1000-2999) and CPU fields (10000+) are out of scope.
PERMITTED_BLOCKS = (
    (1, 99),
    (100, 199),
    (200, 299),
    (300, 399),
    (400, 499),
    (500, 549),
    (550, 599),
    (700, 799),
    (800, 999),
    (3000, 3999),
)

# Text the PR and issue may carry from the agent: sanitize() keeps only these.
NEUTRAL_RE = re.compile(r"[^A-Za-z0-9 _.,:;()/=+-]")
REASON_CHARS = re.compile(r"^[A-Za-z0-9 _.,:;()/%+'*=-]*$")
CHANGELOG_CHARS = re.compile(r"^[A-Za-z0-9 _.,:;()/%+'*`-]*$")

SECRET_NAME = "LSTT_GITHUB_AGENTS"
SECRET_PATTERNS = (
    re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{32,}(?![0-9A-Fa-f])"),
    re.compile(r"ocp-apim", re.IGNORECASE),
    re.compile(r"subscription-key", re.IGNORECASE),
    re.compile(r"sk-ant-"),
    re.compile(SECRET_NAME),
)

_OUTPUT_RES = {
    "run_agent": re.compile(r"^(true|false)$"),
    "publish": re.compile(r"^(true|false)$"),
    "pr_allowed": re.compile(r"^(true|false)$"),
    "held": re.compile(r"^(true|false)$"),
    "tidy": re.compile(r"^(true|false)$"),
    "dry_run": re.compile(r"^(true|false)$"),
    "base_ref": re.compile(r"^(develop|users/[A-Za-z0-9_.-]+/rdc-dme-sync-sandbox-[a-z0-9-]+)$"),
    "base_sha": SHA40_RE,
    "dme_sha": SHA40_RE,
    "model": re.compile(r"^(" + "|".join(re.escape(m) for m in MODELS) + r")$"),
    "metrics": re.compile(r"^([A-Z0-9_]{1,100}(,[A-Z0-9_]{1,100}){0,7})?$"),
    "publish_from": re.compile(r"^([0-9]{1,20})?$"),
    "publish_from_artifact_id": re.compile(r"^([0-9]{1,20})?$"),
    "plan_artifact_name": re.compile(r"^dme-sync-plan-[0-9]{1,20}-[0-9]{1,4}$"),
    "outcome": re.compile(
        r"^(pr|held|all_missing|gates_failed|gateway_error|sandbox_error|agent_failed|skipped)$"
    ),
    "artifact_name": re.compile(r"^rdc-dme-sync-[0-9]{1,20}-[0-9]{1,4}-([0-9a-f]{16}|nopatch)$"),
    "artifact_dir": re.compile(r"^/[A-Za-z0-9_./-]{1,200}$"),
    "base": re.compile(r"^(develop|users/[A-Za-z0-9_.-]+/rdc-dme-sync-sandbox-[a-z0-9-]+)$"),
    "pr_ready": re.compile(r"^(true|false)$"),
    "branch": re.compile(r"^automation/rdc-dme-sync-[0-9]{1,20}-[0-9]{1,4}$"),
    "head_sha": SHA40_RE,
    "closed": re.compile(r"^(true|false)$"),
}


REF_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}")


class StepError(Exception):
    """A step failed in a way the workflow reports, not a bug."""


class SandboxError(StepError):
    """A confined user's process or file outlived its step: the run stops (never gate feedback)."""


def emit(name: str, value: str) -> None:
    """Writes a step output after checking it against its pattern (no newlines, no surprises)."""
    pattern = _OUTPUT_RES.get(name)
    if pattern is None or not pattern.fullmatch(value):
        raise StepError(f"refusing to write output {name!r}")
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{name}={value}\n")
    else:
        print(f"{name}={value}")


def sanitize(text: object, limit: int = MAX_TEXT) -> str:
    """Reduces free text to a neutral subset: no markup, no links, no mentions, one line."""
    s = str(text or "")
    s = s.replace("://", " ")
    s = re.sub(r"(?i)www\.", " ", s)
    s = re.sub(r"(?i)\bgh-(?=\d)", "GH ", s)  # GH-123 links (and closes) an issue
    s = NEUTRAL_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:  # say that text was cut, at a word boundary when one is near
        cut = s[: max(limit - 3, 0)]
        space = cut.rfind(" ")
        s = (cut[:space] if space > limit // 2 else cut).rstrip(" ,;:") + "..."
    return s[:limit]


def secret_hits(text: str, allow: tuple[str, ...] = ()) -> int:
    """Number of secret-like matches in text (the matches themselves are never returned).
    allow: commit ids the text may name (40 hex each); they are removed before the scan."""
    for sha in allow:
        if SHA40_RE.fullmatch(sha or ""):
            text = text.replace(sha, "")
    return sum(len(p.findall(text)) for p in SECRET_PATTERNS)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def drift16(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


def pr_marker(names: list[str], base: str) -> str:
    return f"<!-- rdc-dme-sync drift={drift16(names)} base={base} -->"


def issue_marker(names: list[str], base: str, outcome: str, at: str) -> str:
    return f"<!-- rdc-dme-sync drift={drift16(names)} base={base} outcome={outcome} at={at} -->"


MARKER_RE = re.compile(
    r"<!-- rdc-dme-sync drift=(?P<drift>[0-9a-f]{16}) base=(?P<base>[A-Za-z0-9_./-]{1,120})"
    r"(?: outcome=(?P<outcome>[a-z_]{1,20}) at=(?P<at>\d{4}-\d{2}-\d{2}))? -->"
)


def parse_marker(body: str | None) -> dict | None:
    m = MARKER_RE.search(body or "")
    return m.groupdict() if m else None


def parse_markers(body: str | None) -> list[dict]:
    """Every marker in body, first one first (an issue keeps those of earlier drift sets)."""
    return [m.groupdict() | {"text": m.group(0)} for m in MARKER_RE.finditer(body or "")]


def dump_mapping(data: dict) -> str:
    """The mapping file's style: one row per line, `, ` and `: ` separators."""
    keys = list(data.keys())
    lines = ["{"]
    for key_index, key in enumerate(keys):
        tail = "," if key_index < len(keys) - 1 else ""
        if key == "mappings":
            lines.append('  "mappings": [')
            rows = data["mappings"]
            for i, row in enumerate(rows):
                sep = "," if i < len(rows) - 1 else ""
                lines.append(
                    "    " + json.dumps(row, separators=(", ", ": "), ensure_ascii=False) + sep
                )
            lines.append("  ]" + tail)
        else:
            value = json.dumps(data[key], separators=(", ", ": "), ensure_ascii=False)
            lines.append(f"  {json.dumps(key)}: {value}{tail}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def extract_json(text: str) -> dict:
    """The last top-level JSON object in the agent's final message."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    decoder = json.JSONDecoder()
    found = None
    i = 0
    while True:
        start = text.find("{", i)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            i = start + 1
            continue
        except RecursionError:
            raise StepError("the agent's final JSON is nested too deeply") from None
        if isinstance(obj, dict):
            found = obj
        i = end
    if found is None:
        raise StepError("the agent's final message holds no JSON object")
    return found


def read_text(path: Path, limit: int = MAX_FILE_BYTES) -> str:
    st = path.lstat()
    if not path.is_file() or path.is_symlink() or st.st_size > limit:
        raise StepError(f"not a regular file within {limit} bytes: {path.name}")
    return path.read_text(encoding="utf-8")


# Who each bot PR asks for a review when RDC_DME_SYNC_REVIEWERS is unset or empty.
DEFAULT_REVIEWERS = ("adam360x", "dmitrii-galantsev")


def reviewers(value: str | None) -> list[str]:
    """RDC_DME_SYNC_REVIEWERS split on commas and spaces, at most 5 users; unset or empty gives
    DEFAULT_REVIEWERS."""
    names = (value or "").replace(",", " ").split()
    return (names or list(DEFAULT_REVIEWERS))[:5]


def auto_publish(value: str | None) -> bool:
    """RDC_DME_SYNC_AUTO_PUBLISH: unset or "true" opens PRs; "false", or any other value, holds
    them."""
    return (value or "").strip().lower() in ("", "true")


def load_sync_check(path: Path):
    spec = importlib.util.spec_from_file_location("dme_rdc_metric_sync_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
