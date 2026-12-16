# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The agent job's round driver: self-test, preflight, up to three rounds of claude + gates, package.

Runs as root in the job container. Claude runs as rdcagent in a copy of the tree
it may edit; the gates run as rdcgate. Only the 11 allowlisted files ever come
back from the agent's copy, and only through sandbox.read_back().
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import common as c
from . import gates, runner, sandbox

ROUNDS = 3
BUDGET_USD = 60.0
MIN_BUDGET_USD = 10.0
DEADLINE_S = 150 * 60
ROUND_S = 40 * 60
GATES_S = 15 * 60
ROUND_START_S = ROUND_S + GATES_S
CLI_OUT_CAP = 8 * 1024 * 1024


@dataclass
class Layout:
    run: Path

    def __post_init__(self) -> None:
        r = self.run
        self.base, self.canon, self.tools, self.dme = (
            r / "base",
            r / "canon",
            r / "tools",
            r / "dme",
        )
        self.proxy, self.fmt, self.agent, self.gates, self.out = (
            r / "proxy",
            r / "fmt",
            r / "agent",
            r / "gates",
            r / "out",
        )
        self.tree, self.home = self.agent / "tree", self.agent / "home"
        self.token = self.proxy / "token"
        self.cli = (
            self.tools
            / c.RDC
            / "tools/agent/node_modules/@anthropic-ai/claude-code-linux-x64/claude"
        )
        self.prompt = self.tools / c.RDC / "tools/dme_rdc_sync_agent_prompt.md"
        self.sync_check = self.tools / c.SYNC_CHECK


@dataclass
class State:
    started: float = field(default_factory=time.monotonic)
    spent: float = 0.0
    cost_known: bool = False
    turns: int = 0
    rounds: int = 0
    requests: list[int] = field(default_factory=list)
    session: str = ""
    notes: list[str] = field(default_factory=list)
    held: bool = False
    unanswered: int = 0  # rounds in which the gateway answered no request

    def left(self) -> float:
        return DEADLINE_S - (time.monotonic() - self.started)


def write_token(layout: Layout, token: str) -> None:
    tmp = layout.proxy / f".token.{secrets.token_hex(4)}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    os.replace(tmp, layout.token)


def proxy_stats(layout: Layout) -> dict:
    try:
        return json.loads((layout.proxy / "stats.json").read_text())
    except (OSError, ValueError):
        return {}


def agent_env(layout: Layout, model: str, token: str, port: int) -> dict:
    return {
        "HOME": str(layout.home),
        "PATH": "/usr/bin:/bin",
        "CLAUDE_CONFIG_DIR": str(layout.home / ".claude"),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_API_KEY": token,
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": c.HAIKU,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_ERROR_REPORTING": "1",
    }


def claude(
    layout: Layout,
    prompt: str,
    model: str,
    token: str,
    port: int,
    timeout: int,
    budget: float,
    resume: str = "",
    max_turns: int = 150,
    tools: str = "Read,Glob,Grep,Edit",
    stop=None,
) -> dict:
    argv = [str(layout.cli), "--bare", "-p", prompt]
    if resume:
        argv += ["--resume", resume]
    argv += [
        "--model",
        model,
        "--effort",
        "high",
        "--tools",
        tools,
        "--allowedTools",
        "Read(./**)",
        f"Read(/{layout.dme}/**)",
        "Glob(./**)",
        "Grep(./**)",
        *[f"Edit(./{rel})" for rel in c.ALLOWED],
        "--permission-mode",
        "dontAsk",
        "--disallowedTools",
        "Bash,Write,WebFetch,WebSearch,NotebookEdit,Task,Agent,Skill",
        "--setting-sources",
        "user",
        "--strict-mcp-config",
        "--disable-slash-commands",
        "--add-dir",
        str(layout.dme),
        "--max-turns",
        str(max_turns),
        "--max-budget-usd",
        f"{max(budget, 0.5):.2f}",
        "--output-format",
        "json",
    ]
    rc, out, timed_out = sandbox.run_as(
        sandbox.AGENT_UID,
        argv,
        env=agent_env(layout, model, token, port),
        cwd=layout.tree,
        timeout=timeout,
        cap=CLI_OUT_CAP,
        stop=stop,
    )
    result = {"rc": rc, "timed_out": timed_out}
    for line in reversed(out.strip().splitlines()):
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("type") == "result":
            result.update(data)
            break
    return result


def preflight(layout: Layout, model: str, port: int, state: State) -> bool:
    token = secrets.token_hex(32)
    write_token(layout, token)
    sandbox.make_agent_tree(layout.canon, layout.tree, sandbox.AGENT_UID)
    ok = True
    try:
        for mid in (model, c.HAIKU):
            res = claude(
                layout,
                "Reply with the single word OK.",
                mid,
                token,
                port,
                timeout=300,
                budget=1.0,
                max_turns=1,
                tools="Read",
            )
            if res.get("is_error") or "OK" not in str(res.get("result", "")):
                ok = False
                state.notes.append(f"preflight with {mid} failed")
            if res.get("total_cost_usd"):
                state.cost_known = True
                state.spent += float(res["total_cost_usd"])
    finally:
        write_token(layout, "")
        sandbox.kill_user(sandbox.AGENT_UID)
    return ok


def sync_report(layout: Layout, tree: Path) -> dict:
    with tempfile.TemporaryDirectory(dir=layout.out) as d:
        out = Path(d) / "report.json"
        subprocess.run(
            [
                "python3",
                "-I",
                str(layout.sync_check),
                "--rdc-header",
                str(tree / c.HEADER),
                "--mapping",
                str(tree / c.MAPPING),
                "--dme-path",
                str(layout.dme),
                "--output",
                str(out),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        return json.loads(out.read_text())


def base_enum_values(base: Path, scratch: Path) -> dict[str, int]:
    """Values of the BASE header's enumerators, from a probe built from it. The base is
    trusted: the agent job runs this as root, a local `validate` as its user."""
    names = [n for n, _ in gates.enum_entries((base / c.HEADER).read_text())]
    src = ["#include <cstdio>", '#include "rdc/rdc.h"', "int main() {"]
    src += [f'  std::printf("%s=%lld\\n", "{n}", static_cast<long long>({n}));' for n in names]
    src += ["  return 0;", "}"]
    try:
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            cc, exe = Path(d) / "probe.cc", Path(d) / "probe"
            cc.write_text("\n".join(src) + "\n")
            subprocess.run(
                ["g++", "-std=c++17", f"-I{base / c.RDC / 'include'}", str(cc), "-o", str(exe)],
                check=True,
                capture_output=True,
                timeout=120,
            )
            out = subprocess.run(
                [str(exe)], check=True, capture_output=True, text=True, timeout=30
            ).stdout
    except (OSError, subprocess.SubprocessError) as e:
        raise c.StepError(f"cannot read the base enumerator values ({type(e).__name__})") from e
    values = {k: int(v) for k, v in (ln.split("=", 1) for ln in out.splitlines() if "=" in ln)}
    if len(values) != len(names) or not values:
        raise c.StepError("cannot read the base enumerator values")
    return values


def dme_context(layout: Layout, metrics: list[str]) -> str:
    lines = []
    for m in metrics:
        hits = []
        for p in sorted(layout.dme.rglob("*")):
            if len(hits) >= 6 or not p.is_file() or p.suffix not in (".proto", ".go"):
                continue
            try:
                text = p.read_text(errors="replace")
            except OSError:
                continue
            for i, ln in enumerate(text.splitlines(), 1):
                if re.search(rf"\b{m}\b", ln):
                    hits.append(f"{p.relative_to(layout.dme)}:{i}")
                    break
        where = ", ".join(hits) if hits else "not found in DME (DME may have dropped it)"
        lines.append(f"- `{m}` (seen at: {where})")
    return "\n".join(lines)


def make_prompt(layout: Layout, metrics: list[str]) -> str:
    text = layout.prompt.read_text()
    text = text.replace("{{DME_DIR}}", str(layout.dme))
    text = text.replace("{{EDITABLE}}", "\n".join(f"- `{rel}`" for rel in c.ALLOWED))
    text = text.replace("{{METRICS}}", dme_context(layout, metrics))
    text = text.replace("{{MODE}}", "Finish all edits first; the gates run once you reply.")
    return text


def unified_patch(base: Path, head: Path) -> str:
    out = []
    for rel in c.ALLOWED:
        a = (base / rel).read_text(encoding="utf-8").splitlines(keepends=True)
        b = (head / rel).read_text(encoding="utf-8").splitlines(keepends=True)
        if a == b:
            continue
        out.append(f"diff --git a/{rel} b/{rel}\n")
        for line in difflib.unified_diff(a, b, fromfile=f"a/{rel}", tofile=f"b/{rel}"):
            out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def clean_decisions(summary: dict | None) -> list[dict]:
    """The structured part of the agent's JSON that the PR body and publish's re-gate use."""
    out = []
    for d in (summary or {}).get("metrics") or []:
        if not isinstance(d, dict):
            continue
        src = d.get("source") if isinstance(d.get("source"), dict) else {}
        units = d.get("units") if isinstance(d.get("units"), dict) else {}

        def pick(value, pattern):
            return value if isinstance(value, str) and re.fullmatch(pattern, value) else None

        out.append(
            {
                "dme": pick(d.get("dme"), r"(GPU|PCIE)_[A-Z0-9_]{1,96}"),
                "decision": pick(d.get("decision"), "|".join(c.DECISIONS)),
                "rdc_field": pick(d.get("rdc_field"), r"RDC_(FI|HEALTH)_[A-Z0-9_]{1,64}"),
                "reference_field": pick(
                    d.get("reference_field"), r"RDC_(FI|HEALTH)_[A-Z0-9_]{1,64}"
                ),
                "source": {
                    "kind": pick(src.get("kind"), "|".join(c.KINDS)),
                    "api_or_counter": pick(src.get("api_or_counter"), r"[A-Za-z0-9_]{1,80}"),
                },
                "xcc_scope": c.sanitize(d.get("xcc_scope"), 60),
                "units": {
                    "dme": c.sanitize(units.get("dme"), 30),
                    "rdc": c.sanitize(units.get("rdc"), 30),
                },
                "evidence": c.sanitize(d.get("evidence"), 1000),
                "test": pick(d.get("test"), r"[A-Za-z0-9_]{1,80}"),
            }
        )
    return out


def gate_summary(results: dict) -> dict:
    return {
        name: {
            "ok": res["ok"],
            "errors": [c.sanitize(e, 200) for e in res["errors"][:5]],
            "notes": [c.sanitize(n, 200) for n in res["notes"][:5]],
        }
        for name, res in results.items()
    }


def run(
    layout: Layout,
    metrics: list[str],
    model: str,
    port: int,
    proxy_pid: int,
    base_ref: str,
    base_sha: str,
    dme_sha: str,
    dry_run: bool,
    held: bool,
    job_start: float | None = None,
) -> dict:
    sandbox.become_subreaper()
    sandbox.ensure_users()
    for d, mode in ((layout.out, 0o700), (layout.gates, 0o710), (layout.agent, 0o710)):
        d.mkdir(mode=mode, parents=True, exist_ok=True)
        os.chmod(d, mode)
    # root owns both; only the user that works in one (through its group) may enter it
    os.chown(layout.gates, 0, sandbox.GATE_UID)
    os.chown(layout.agent, 0, sandbox.AGENT_UID)
    for link in [p for p in layout.base.rglob("*") if p.is_symlink()]:
        if not link.resolve().is_relative_to(layout.base.resolve()):
            raise c.StepError(f"a symlink in the target leads outside it: {link.name}")
    if not layout.canon.exists():
        shutil.copytree(layout.base, layout.canon, symlinks=True)
    state = State(held=held)
    if job_start:  # the deadline counts from the job's start, not this step's
        state.started -= max(0.0, time.time() - job_start)
    summary = {
        "outcome": "agent_failed",
        "held": held,
        "dry_run": dry_run,
        "base_ref": base_ref,
        "base_sha": base_sha,
        "dme_sha": dme_sha,
        "handled": metrics,
        "drift16": c.drift16(metrics),
        "model": model,
        "decisions": [],
        "gates": {},
        "needs_validation": [],
        "notes": [],
    }
    for d in (layout.home, layout.home / ".claude"):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chown(d, sandbox.AGENT_UID, sandbox.AGENT_UID)
    probe_token = secrets.token_hex(32)
    write_token(layout, probe_token)
    try:
        problems = sandbox.self_test(proxy_pid, layout.token, layout.proxy, layout.run)
    finally:
        write_token(layout, "")
    if problems:
        summary.update(outcome="sandbox_error", notes=[c.sanitize(p, 120) for p in problems[:8]])
        return summary
    gate_runner = runner.Runner(layout.base, layout.canon, layout.gates, user=sandbox.GATE_UID)
    canary_ok, canary_note = gate_runner.canary()
    if not canary_ok:
        state.held = True
        state.notes.append("the target lacked the with_fake knob check: " + canary_note)
    if not preflight(layout, model, port, state):
        summary.update(outcome="gateway_error", notes=state.notes)
        return summary
    base_values = base_enum_values(layout.base, layout.out)
    sync = c.load_sync_check(layout.sync_check)
    dme_metrics = set(sync.parse_dme_metrics_from_go(layout.dme))
    prompt = make_prompt(layout, metrics)
    results: dict = {}
    agent_json: dict | None = None
    for k in range(1, ROUNDS + 1):
        if state.left() < ROUND_START_S or (
            state.cost_known and BUDGET_USD - state.spent < MIN_BUDGET_USD
        ):
            state.notes.append(f"round {k} not started: time or budget left too small")
            break
        state.rounds = k
        sandbox.kill_user(sandbox.AGENT_UID)
        sandbox.kill_user(sandbox.GATE_UID)
        sandbox.make_agent_tree(layout.canon, layout.tree, sandbox.AGENT_UID)
        token = secrets.token_hex(32)
        before = proxy_stats(layout)
        write_token(layout, token)

        def cap_hit(before=before) -> bool:
            now = proxy_stats(layout)
            return now.get("cap_hits", 0) > before.get("cap_hits", 0)

        try:
            res = claude(
                layout,
                prompt if k == 1 else gates.feedback(results),
                model,
                token,
                port,
                timeout=int(min(ROUND_S, max(60, state.left() - GATES_S))),
                budget=BUDGET_USD - state.spent,
                resume=state.session,
                stop=cap_hit,
            )
        finally:
            write_token(layout, "")
            sandbox.kill_user(sandbox.AGENT_UID)
        after = proxy_stats(layout)
        state.requests.append(after.get("requests", 0) - before.get("requests", 0))
        if after.get("requests", 0) > before.get("requests", 0) and answered(before, after) == 0:
            state.unanswered += 1
        if cap_hit():
            state.notes.append(f"round {k}: the proxy request cap was reached")
        state.session = res.get("session_id") or state.session
        turns, cost = res.get("num_turns"), res.get("total_cost_usd")
        state.turns += turns if isinstance(turns, int) and turns > 0 else 0
        if isinstance(cost, (int, float)) and cost > 0:
            state.cost_known = True
            state.spent += float(cost)
        log = {
            "round": k,
            "requests": state.requests[-1],
            "turns": turns if isinstance(turns, int) else 0,
        }
        log["end"] = c.sanitize(
            res.get("subtype") or ("timed out" if res.get("timed_out") else ""), 40
        )
        summary.setdefault("round_log", []).append(log)
        try:
            sandbox.copy_back(layout.tree, layout.canon)
        except c.StepError as e:
            results = {"G1": {"ok": False, "errors": [str(e)], "notes": []}}
            log["result"] = "copy-back refused: " + c.sanitize(e, 120)
            continue
        try:
            agent_json = c.extract_json(str(res.get("result", "")))
        except c.StepError as e:
            agent_json = None
            results = {"G9": {"ok": False, "errors": [str(e)], "notes": []}}
            log["result"] = "no final JSON"
            if res.get("timed_out"):
                state.notes.append(f"round {k} timed out")
            continue
        # Every file the agent changed in any round: an earlier round's edit is formatted
        # even when this round left the file alone.
        changed = sandbox.changed_from(layout.base, layout.canon)
        if changed:
            formatted = gate_runner.format_files(changed, layout.fmt / "bin", layout.base / c.RDC)
            if isinstance(formatted, str):
                results = {"format": {"ok": False, "errors": [formatted], "notes": []}}
                log["result"] = "format: " + c.sanitize(formatted, 120)
                continue
            for rel, data in formatted.items():
                (layout.canon / rel).write_bytes(data)
        ctx = gates.Ctx(
            base=layout.base,
            head=layout.canon,
            handled=metrics,
            summary=agent_json,
            dme=layout.dme,
            runner=gate_runner,
        )
        started = time.monotonic()
        gate_runner.deadline = started + GATES_S
        try:
            report = sync_report(layout, layout.canon)
        except (OSError, ValueError, subprocess.SubprocessError):
            report = None
        results = gates.validate(
            ctx, report=report, base_values=base_values, dme_metrics=dme_metrics
        )
        gate_runner.deadline = None
        summary.setdefault("gate_seconds", []).append(round(time.monotonic() - started))
        summary["needs_validation"] = sorted(set(ctx.results.get("needs_validation", [])))
        summary["shared_counters"] = ctx.results.get("shared_counters", {})
        failed = [name for name, res in results.items() if not res["ok"]]
        log["result"] = "gates failed: " + ", ".join(failed) if failed else "gates passed"
        log["errors"] = [
            c.sanitize(e, 160) for name in failed for e in results[name]["errors"][:2]
        ][:4]
        if passed_all(results):
            break
    summary.update(
        rounds=state.rounds,
        turns=state.turns,
        cost_usd=round(state.spent, 2),
        cost_known=state.cost_known,
        requests=state.requests,
        gates=gate_summary(results),
        decisions=clean_decisions(agent_json),
        held=state.held,
        notes=state.notes,
    )
    passed = passed_all(results)
    if not passed:
        summary["outcome"], notes = failed_outcome(state)
        summary["notes"] = state.notes + notes
        return summary
    decisions = [d.get("decision") for d in summary["decisions"]]
    if decisions and all(d == "missing" for d in decisions):
        summary["outcome"] = "all_missing"
        summary["missing_reasons"] = missing_reasons(layout, metrics)
        return summary
    summary["outcome"] = "held" if state.held else "pr"
    return summary


def failed_outcome(state: State) -> tuple[str, list[str]]:
    """The outcome of a run whose change did not pass, and the notes it adds. Only a round in
    which the gateway answered the agent counts against the change (gates_failed)."""
    if not state.rounds:
        # No change was made, so none failed: a later run may try again.
        return "agent_failed", []
    if state.unanswered == state.rounds:
        # The preflight passed, then the gateway failed: not the change's fault.
        return "gateway_error", ["no round got an answer from the gateway"]
    silent = sum(1 for n in state.requests if n == 0)
    if state.unanswered + silent == state.rounds:
        # The CLI failed or stopped before it asked anything.
        rounds = f"{state.rounds} round" + ("s" if state.rounds != 1 else "")
        return "agent_failed", [
            f"no round got an answer: no request reached the gateway in {silent} of {rounds}"
        ]
    return "gates_failed", []


def answered(before: dict, after: dict) -> int:
    """Successful gateway answers between two proxy stats snapshots."""

    def ok(stats: dict) -> int:
        status = stats.get("status") or {}
        return sum(v for k, v in status.items() if str(k)[:1] == "2" and isinstance(v, int))

    return ok(after) - ok(before)


def passed_all(results: dict) -> bool:
    return set(results) == set(gates.ALL) and all(r["ok"] for r in results.values())


def missing_reasons(layout: Layout, metrics: list[str]) -> list[dict]:
    rows = gates.mapping_rows((layout.canon / c.MAPPING).read_text())
    return [
        {"dme": m, "reason": c.sanitize(r.get("reason"), 200)}
        for m, r in rows.items()
        if r.get("status") == "missing" and m in metrics
    ]


def package(layout: Layout, summary: dict, run_id: str, attempt: str) -> tuple[str, Path]:
    """Writes the artifact directory; returns (artifact name, directory)."""
    layout.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = layout.out / "artifact"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(mode=0o700)
    name = f"rdc-dme-sync-{run_id}-{attempt}-nopatch"
    if summary["outcome"] in ("pr", "held"):
        patch = unified_patch(layout.base, layout.canon)
        shas = (summary.get("base_sha", ""), summary.get("dme_sha", ""))
        if c.secret_hits(patch) or c.secret_hits(json.dumps(summary), allow=shas):
            summary.update(
                outcome="gates_failed", notes=summary["notes"] + ["the secret scan matched"]
            )
        else:
            digest = c.sha256_bytes(patch.encode())
            (out / "patch.diff").write_text(patch, encoding="utf-8")
            (out / "patch.sha256").write_text(digest + "\n")
            summary["patch_sha16"] = digest[:16]
            # What the gates passed, byte for byte: publish checks the applied files against it.
            summary["files_sha256"] = {
                rel: c.sha256_bytes((layout.canon / rel).read_bytes())
                for rel in sandbox.changed_from(layout.base, layout.canon)
            }
            name = f"rdc-dme-sync-{run_id}-{attempt}-{digest[:16]}"
    summary["generated"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return name, out
