# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Agent-job helpers that run without root: safe read-back, the agent tree, decisions, packaging."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest
from conftest import c

from dme_sync import driver, runner, sandbox

REL = "projects/rdc/include/rdc/rdc.h"


def test_read_back_refuses_links_and_odd_files(tmp_path):
    root = tmp_path / "t"
    (root / "projects/rdc/include/rdc").mkdir(parents=True)
    target = tmp_path / "secret"
    target.write_text("s")
    (root / REL).symlink_to(target)
    with pytest.raises(c.StepError):
        sandbox.read_back(root, REL)
    (root / REL).unlink()
    (root / REL).write_text("ok")
    os.link(root / REL, tmp_path / "hard")
    with pytest.raises(c.StepError):
        sandbox.read_back(root, REL)
    (tmp_path / "hard").unlink()
    assert sandbox.read_back(root, REL) == b"ok"
    os.rename(root / "projects/rdc/include", tmp_path / "inc")
    (root / "projects/rdc/include").symlink_to(tmp_path / "inc")
    with pytest.raises(c.StepError):
        sandbox.read_back(root, REL)


def test_agent_tree_drops_links_and_agent_config(tmp_path):
    canon = tmp_path / "canon"
    (canon / "projects/rdc/.claude").mkdir(parents=True)
    (canon / "projects/rdc/.claude/settings.json").write_text("{}")
    (canon / "projects/rdc/a.txt").write_text("a")
    (canon / "projects/rdc/link").symlink_to("/etc/passwd")
    tree = tmp_path / "tree"
    sandbox.make_agent_tree(canon, tree, os.getuid())
    assert (tree / "projects/rdc/a.txt").read_text() == "a"
    assert (
        not (tree / "projects/rdc/link").exists() and not (tree / "projects/rdc/link").is_symlink()
    )
    assert not (tree / "projects/rdc/.claude").exists()
    (canon / "projects/rdc/.env").write_text("X=1")
    with pytest.raises(c.StepError):
        sandbox.make_agent_tree(canon, tree, os.getuid())


def test_clean_decisions_keeps_only_well_formed_values():
    raw = {
        "metrics": [
            {
                "dme": "GPU_A",
                "decision": "implement",
                "rdc_field": "RDC_FI_GPU_A; rm -rf /",
                "reference_field": "RDC_FI_POWER_USAGE",
                "source": {"kind": "shell", "api_or_counter": "amdsmi_get_x"},
                "units": {"dme": "W\n<b>", "rdc": "uW"},
                "evidence": "see https://x.example\n@user",
                "test": "GpuAIsRead",
            },
            "not a dict",
        ]
    }
    (d,) = driver.clean_decisions(raw)
    assert d["rdc_field"] is None and d["source"]["kind"] is None
    assert d["source"]["api_or_counter"] == "amdsmi_get_x" and d["test"] == "GpuAIsRead"
    assert "\n" not in d["units"]["dme"] and "<" not in d["units"]["dme"]
    assert "://" not in d["evidence"] and "@" not in d["evidence"]


def summary(**kw):
    s = {
        "outcome": "pr",
        "held": False,
        "dry_run": True,
        "base_ref": "develop",
        "base_sha": "0123456789abcdef0123456789abcdef01234567",
        "dme_sha": "fedcba9876543210fedcba9876543210fedcba98",
        "handled": ["GPU_A"],
        "drift16": c.drift16(["GPU_A"]),
        "decisions": [],
        "gates": {},
        "notes": [],
    }
    s.update(kw)
    return s


def layout_with_trees(tmp_path: Path, head_text: str) -> driver.Layout:
    layout = driver.Layout(tmp_path / "run")
    for side, text in (("base", "a\n"), ("canon", head_text)):
        for rel in c.ALLOWED:
            p = getattr(layout, side) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text if rel == REL else "x\n")
    return layout


def test_package_names_the_artifact_after_the_patch(tmp_path):
    layout = layout_with_trees(tmp_path, "a\nb\n")
    s = summary()
    name, out = driver.package(layout, s, "123", "2")
    digest = (out / "patch.sha256").read_text().strip()
    assert name == f"rdc-dme-sync-123-2-{digest[:16]}" and s["patch_sha16"] == digest[:16]
    assert c.sha256_bytes((out / "patch.diff").read_bytes()) == digest
    assert json.loads((out / "summary.json").read_text())["outcome"] == "pr"
    assert s["files_sha256"] == {REL: c.sha256_bytes(b"a\nb\n")}


def test_package_drops_a_patch_the_secret_scan_matches(tmp_path):
    layout = layout_with_trees(tmp_path, "a\n" + "ab12" * 8 + "\n")
    s = summary()
    name, out = driver.package(layout, s, "123", "1")
    assert name == "rdc-dme-sync-123-1-nopatch" and s["outcome"] == "gates_failed"
    assert not (out / "patch.diff").exists()


def test_package_without_a_patch(tmp_path):
    layout = layout_with_trees(tmp_path, "a\n")
    name, out = driver.package(layout, summary(outcome="gateway_error"), "9", "1")
    assert name == "rdc-dme-sync-9-1-nopatch" and sorted(p.name for p in out.iterdir()) == [
        "summary.json"
    ]


def test_loose_entries_finds_what_a_confined_user_could_change(tmp_path):
    root = tmp_path / "actions"
    (root / "a").mkdir(parents=True)
    (root / "a" / "ok.js").write_text("x")
    loose = root / "a" / "loose.js"
    loose.write_text("x")
    loose.chmod(0o666)
    sticky = root / "tmp"
    sticky.mkdir()
    sticky.chmod(0o1777)
    (root / "link").symlink_to("/etc/passwd")
    found = sandbox.loose_entries([str(root)], {os.getuid() + 12345})
    assert found == [f"{loose} is writable by everyone"]
    assert sandbox.loose_entries([str(root)], {os.getuid()})[0].endswith(
        "belongs to a confined user"
    )
    assert sandbox.loose_entries([str(root)], set(), limit=2) == [
        f"more than 2 entries under {root}; not all checked"
    ]
    # The limit counts each root on its own.
    other = tmp_path / "other"
    other.mkdir()
    assert sandbox.loose_entries([str(root / "a"), str(other)], set(), limit=3) == [
        f"{loose} is writable by everyone"
    ]


def test_remove_owned_deletes_only_the_users_entries(tmp_path):
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "f").write_text("x")
    (tmp_path / "file").write_text("x")
    (tmp_path / "link").symlink_to(tmp_path / "file")
    sandbox.remove_owned(os.getuid() + 12345, roots=(str(tmp_path),))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["file", "link", "mine"]
    sandbox.remove_owned(os.getuid(), roots=(str(tmp_path),))
    assert list(tmp_path.iterdir()) == []


def test_remove_owned_fails_when_something_survives(tmp_path, monkeypatch):
    (tmp_path / "f").write_text("x")
    monkeypatch.setattr(sandbox.os, "unlink", lambda path: None)
    with pytest.raises(c.SandboxError, match="survive the cleanup"):
        sandbox.remove_owned(os.getuid(), roots=(str(tmp_path),))


def test_remove_owned_skips_vanished_entries_and_fails_on_unreadable_ones(tmp_path, monkeypatch):
    class Entry:
        path = str(tmp_path / "x")

        def __init__(self, error):
            self.error = error

        def stat(self, follow_symlinks=True):
            raise self.error

    entries = [Entry(FileNotFoundError())]
    monkeypatch.setattr(sandbox.os, "scandir", lambda root: iter(entries))
    sandbox.remove_owned(os.getuid(), roots=(str(tmp_path),))
    entries[:] = [Entry(PermissionError("denied"))]
    with pytest.raises(PermissionError):
        sandbox.remove_owned(os.getuid(), roots=(str(tmp_path),))


def test_sandbox_failures_end_the_run_instead_of_failing_a_gate(s2_cases, monkeypatch):
    from dme_sync import gates

    def survive(*a, **k):
        raise c.SandboxError("processes of uid 61421 survive SIGKILL")

    monkeypatch.setattr(gates, "g10_tests", survive)
    case = s2_cases("energy")
    with pytest.raises(c.SandboxError):
        gates.validate(case.ctx(), only=("G10",))


def test_loose_entries_reports_what_it_cannot_read(tmp_path, monkeypatch):
    def walk(root, onerror=None, **k):
        onerror(PermissionError(13, "Permission denied", str(tmp_path / "x")))
        return iter([])

    monkeypatch.setattr(sandbox.os, "walk", walk)
    found = sandbox.loose_entries([str(tmp_path)], {12345})
    assert found == [f"{tmp_path / 'x'}: cannot be checked (Permission denied)"]


def test_field_probe_hands_the_base_build_to_root_before_any_change_runs(tmp_path, monkeypatch):
    from conftest import REPO

    from dme_sync import runner

    owners, runs = [], []
    monkeypatch.setattr(sandbox, "chown_tree", lambda root, uid: owners.append((root, uid)))
    monkeypatch.setattr(sandbox, "kill_user", lambda uid, wait=5.0: None)
    monkeypatch.setattr(runner.Runner, "_build_unit_tests", lambda self, rdc: (True, ""))

    def fake_exec(self, argv, cwd, timeout=None, env=None, cap=0):
        base = Path(cwd).parents[2] / "base"
        loose = [
            p for p in [base, *base.rglob("*")] if not p.is_symlink() and p.lstat().st_mode & 0o022
        ]
        runs.append((Path(cwd).parents[1].name, env["DMESYNC_DELAY_MS"], len(loose)))
        return 0, "", False

    monkeypatch.setattr(runner.Runner, "exec", fake_exec)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = runner.Runner(REPO, REPO, scratch, user=os.getuid())
    # Under umask 002 the copied tree's directories are group-writable until the hand-over.
    old = os.umask(0o002)
    try:
        result = r.field_probe("// probe")
    finally:
        os.umask(old)
    assert result == {
        "built": True,
        **{k: {"rc": 0, "log": "", "timed_out": False} for k in ("base1", "base2", "head")},
    }
    assert [(Path(root).name, uid) for root, uid in owners][-1] == ("base", 0)
    # Both base runs come first, and no base entry is writable by group or others.
    assert runs == [("base", "0", 0), ("base", "1500", 0), ("head", "700", 0)]


def test_each_new_test_runs_on_its_own(tmp_path, monkeypatch):
    from conftest import REPO

    from dme_sync import runner

    calls = []
    monkeypatch.setattr(runner.Runner, "_build_unit_tests", lambda self, rdc: (True, ""))

    def fake_exec(self, argv, cwd, timeout=None, env=None, cap=0):
        calls.append(argv[1:])
        names = argv[1].removeprefix("--gtest_filter=").split(":") if len(argv) > 1 else []
        return 0, "".join(f"[       OK ] {n} (1 ms)\n" for n in names), False

    monkeypatch.setattr(runner.Runner, "exec", fake_exec)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = runner.Runner(REPO, REPO, scratch)
    res = r.unit_tests(also_filter=["FieldValues.A", "FieldValues.B"])
    # The whole suite once, then each new test in a process of its own.
    assert calls == [[], ["--gtest_filter=FieldValues.A"], ["--gtest_filter=FieldValues.B"]]
    assert res["alone"]["passed"] and not res["alone"]["timed_out"]
    assert "FieldValues.A" in res["alone"]["log"] and "FieldValues.B" in res["alone"]["log"]


def test_the_unit_tests_are_not_built_without_their_test_file(tmp_path):
    from conftest import REPO

    cmake = tmp_path / runner.UNIT_TEST_CMAKE
    cmake.parent.mkdir(parents=True)
    cmake.write_text("add_executable(rdc_field_values_tests ${SRC_DIR}/other.cc)\n")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ok, log = runner.Runner(REPO, REPO, scratch)._build_unit_tests(tmp_path)
    assert not ok and "lists no sources for rdc_field_values_tests" in log


def test_shifted_runs_stop_after_one_times_out(tmp_path, monkeypatch):
    from conftest import REPO

    calls = []
    monkeypatch.setattr(runner.Runner, "_build_unit_tests", lambda self, rdc: (True, ""))

    def fake_exec(self, argv, cwd, timeout=None, env=None, cap=0):
        shift = (env or {}).get("DMESYNC_FAKE_SHIFT")
        calls.append(shift)
        return 0, "", shift == "X"

    monkeypatch.setattr(runner.Runner, "exec", fake_exec)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    res = runner.Runner(REPO, REPO, scratch).unit_tests(
        also_filter=["FieldValues.A"],
        shift={"FieldValues.A": ["X"]},
        more_shifts=[{"FieldValues.A": ["Y"]}],
    )
    assert res["shifted"]["timed_out"] and res["more_shifted"] == []
    assert "Y" not in calls


def test_each_new_test_runs_with_only_its_readings_shifted(tmp_path, monkeypatch):
    from conftest import REPO

    calls = []
    monkeypatch.setattr(runner.Runner, "_build_unit_tests", lambda self, rdc: (True, ""))

    def fake_exec(self, argv, cwd, timeout=None, env=None, cap=0):
        calls.append((argv[1:], (env or {}).get("DMESYNC_FAKE_SHIFT")))
        name = argv[1].removeprefix("--gtest_filter=") if len(argv) > 1 else ""
        return 0, f"[       OK ] {name} (1 ms)\n", False

    monkeypatch.setattr(runner.Runner, "exec", fake_exec)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    r = runner.Runner(REPO, REPO, scratch)
    res = r.unit_tests(
        also_filter=["FieldValues.A", "FieldValues.B"],
        shift={"FieldValues.A": ["X"], "FieldValues.B": ["Y", "Z"]},
        more_shifts=[{"FieldValues.B": ["W"]}],
    )
    # The same build runs each test with its readings changed, then the next set of readings.
    assert calls[-3:] == [
        (["--gtest_filter=FieldValues.A"], "X"),
        (["--gtest_filter=FieldValues.B"], "Y,Z"),
        (["--gtest_filter=FieldValues.B"], "W"),
    ]
    assert res["shifted"]["passed"] and "FieldValues.B" in res["shifted"]["log"]
    assert [m["log"] for m in res["more_shifted"]] == ["[       OK ] FieldValues.B (1 ms)\n"]


def test_answered_counts_successful_gateway_answers():
    before = {"status": {"200": 3, "502": 1, "started": 1}}
    assert driver.answered(before, {"status": {"200": 3, "502": 4, "started": 1}}) == 0
    assert driver.answered(before, {"status": {"200": 5, "502": 1, "started": 1}}) == 2
    assert driver.answered({}, {"status": {"201": 1}}) == 1


def test_loose_entries_reports_a_confined_users_symlink(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    link = d / "node"
    link.symlink_to("/usr/bin/env")
    found = sandbox.loose_entries([str(d)], {os.getuid()})
    assert f"{link} belongs to a confined user" in found


def test_loose_entries_checks_a_file_root_itself(tmp_path):
    f = tmp_path / "set_env"
    f.write_text("")
    assert sandbox.loose_entries([str(f)], {os.getuid() + 12345}) == []
    assert sandbox.loose_entries([str(f)], {os.getuid()}) == [f"{f} belongs to a confined user"]
    f.chmod(0o666)
    assert sandbox.loose_entries([str(f)], {os.getuid() + 12345}) == [
        f"{f} is writable by everyone"
    ]


def test_swap_parents_skip_a_sticky_parent_only_above_others_entries(tmp_path):
    sticky, plain = tmp_path / "sticky", tmp_path / "plain"
    (sticky / "run").mkdir(parents=True)
    (plain / "run").mkdir(parents=True)
    sticky.chmod(0o1777)
    paths = [str(sticky / "run"), str(plain / "run")]
    found = sandbox.swap_parents(paths, {os.getuid() + 12345})
    assert str(sticky) not in found
    assert {str(plain), str(tmp_path), "/"} <= found
    # The child (or the sticky parent) belongs to a confined user: it can be swapped.
    assert str(sticky) in sandbox.swap_parents(paths, {os.getuid()})
    assert str(tmp_path / "gone") in sandbox.swap_parents([str(tmp_path / "gone" / "x")], set())


def test_owned_by_reports_a_confined_users_path_even_if_not_writable(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    d.chmod(0o555)
    assert sandbox.owned_by([str(d), str(tmp_path / "none")], {os.getuid()}) == [
        f"{d} belongs to a confined user"
    ]
    assert sandbox.owned_by([str(d)], {os.getuid() + 12345}) == []


def test_sticky_problems(tmp_path):
    loose, sticky = tmp_path / "loose", tmp_path / "sticky"
    loose.mkdir()
    sticky.mkdir()
    loose.chmod(0o777)
    sticky.chmod(0o1777)
    assert sandbox.sticky_problems((str(loose), str(sticky), str(tmp_path / "none"))) == [
        f"{loose} is writable by everyone but not sticky"
    ]


def test_a_step_directory_that_survives_is_a_sandbox_error(tmp_path, monkeypatch):
    d = tmp_path / "gate-x"
    (d / "deep").mkdir(parents=True)

    def too_deep(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(runner.shutil, "rmtree", too_deep)
    r = object.__new__(runner.Runner)
    r.user = None
    with pytest.raises(c.SandboxError, match="the step directory could not be removed"):
        r._done(d)


def test_a_step_cut_short_by_the_gate_deadline_is_out_of_time(tmp_path):
    r = object.__new__(runner.Runner)
    r.user, r.step_timeout = None, 600
    r.deadline = time.monotonic() + 2
    with pytest.raises(c.StepError, match="the gates ran out of time"):
        r.exec(["/bin/sleep", "30"], cwd=tmp_path, timeout=60)
    # Its own limit is still a timeout the gate reports.
    r.deadline = None
    assert r.exec(["/bin/sleep", "30"], cwd=tmp_path, timeout=1)[2] is True


def test_an_internal_error_is_traced_and_a_step_error_is_not(tmp_path, monkeypatch, capsys):
    import dme_rdc_sync_agent as cli

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    packaged = {}

    def package(layout, summary, run_id, attempt):
        packaged.update(summary)
        return f"rdc-dme-sync-{run_id}-{attempt}-nopatch", tmp_path / "out"

    monkeypatch.setattr(driver, "run", boom)
    monkeypatch.setattr(driver, "package", package)
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary"))
    sha = "0123456789abcdef0123456789abcdef01234567"
    args = cli.build_parser().parse_args(
        ["run", "--run", str(tmp_path / "run"), "--metrics", "GPU_A", "--model", c.MODELS[0]]
        + ["--port", "1", "--proxy-pid", "1", "--base-ref", "develop", "--base-sha", sha]
        + ["--dme-sha", sha, "--dry-run", "false", "--held", "false"]
        + ["--run-id", "7", "--attempt", "1"]
    )
    assert args.fn(args) == 0
    assert packaged["outcome"] == "agent_failed"
    assert packaged["notes"] == ["internal error: RuntimeError"]
    assert "outcome=agent_failed" in outputs.read_text().splitlines()
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err
    assert "RuntimeError: boom" in err

    # An expected failure (its text may name agent files) ends as sandbox_error, untraced.
    def step_error(*args, **kwargs):
        raise c.StepError("a symlink in the target leads outside it: x")

    monkeypatch.setattr(driver, "run", step_error)
    assert args.fn(args) == 0
    assert packaged["outcome"] == "sandbox_error"
    assert "Traceback" not in capsys.readouterr().err


def test_a_run_that_starts_no_round_sets_no_skip_rule(tmp_path, monkeypatch):
    layout = driver.Layout(tmp_path / "run")
    (layout.base / "x").mkdir(parents=True)
    (layout.base / "x" / "f").write_text("1\n")
    layout.proxy.mkdir(parents=True)

    class FakeRunner:
        def __init__(self, *a, **k):
            pass

        def canary(self):
            return True, ""

    class Sync:
        @staticmethod
        def parse_dme_metrics_from_go(path):
            return set()

    for name in ("become_subreaper", "ensure_users", "kill_user"):
        monkeypatch.setattr(sandbox, name, lambda *a, **k: None)
    monkeypatch.setattr(sandbox, "self_test", lambda *a, **k: [])
    monkeypatch.setattr(os, "chown", lambda *a, **k: None)
    monkeypatch.setattr(runner, "Runner", FakeRunner)
    monkeypatch.setattr(driver, "preflight", lambda *a, **k: True)
    monkeypatch.setattr(driver, "base_enum_values", lambda *a: {})
    monkeypatch.setattr(driver, "make_prompt", lambda *a: "p")
    monkeypatch.setattr(c, "load_sync_check", lambda path: Sync)
    # The job started 4 hours ago: no time is left for round 1.
    s = driver.run(
        layout,
        ["GPU_A"],
        "Claude-Opus-5-5",
        1,
        1,
        "develop",
        "0" * 40,
        "1" * 40,
        False,
        False,
        job_start=time.time() - 4 * 3600,
    )
    assert (s["outcome"], s["rounds"]) == ("agent_failed", 0)
    assert any("round 1 not started" in n for n in s["notes"])


@pytest.mark.skipif(shutil.which("c++filt") is None, reason="needs c++filt")
def test_a_symbol_named_like_an_option_does_not_change_the_others(tmp_path):
    from conftest import REPO

    r = runner.Runner(REPO, REPO, tmp_path)
    out = r._demangle(tmp_path, ["_ZN1a1bEv", "-p"])
    assert out == {"_ZN1a1bEv": "a::b()", "-p": "-p"}


@pytest.mark.skipif(
    shutil.which("c++filt", path="/usr/bin:/bin") is None, reason="needs c++filt in /usr/bin"
)
def test_a_symbol_named_like_a_response_file_is_not_read_as_one(tmp_path):
    import subprocess

    from conftest import REPO

    # c++filt reads @name as a file of more names, even after "--" (binutils 2.38 does).
    (tmp_path / "names").write_text("_ZN1c1dEv\n")
    seen = subprocess.run(
        ["c++filt", "--", "@names"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/bin:/bin"},
    )
    if seen.stdout.strip() != "c::d()":
        pytest.skip("this c++filt does not read @file arguments")
    r = runner.Runner(REPO, REPO, tmp_path)
    out = r._demangle(tmp_path, ["_ZN1a1bEv", "@names"])
    assert out == {"_ZN1a1bEv": "a::b()", "@names": "@names"}


@pytest.mark.parametrize(
    "requests,unanswered,want",
    [
        ([], 0, "agent_failed"),
        ([3, 4], 2, "gateway_error"),
        ([0, 0], 0, "agent_failed"),
        ([3, 0], 1, "agent_failed"),
        ([3, 0], 0, "gates_failed"),
        ([5], 0, "gates_failed"),
    ],
)
def test_only_a_round_the_gateway_answered_counts_against_the_change(requests, unanswered, want):
    state = driver.State(rounds=len(requests), requests=requests, unanswered=unanswered)
    assert driver.failed_outcome(state)[0] == want
    one = driver.State(rounds=1, requests=[0])
    assert driver.failed_outcome(one)[1] == [
        "no round got an answer: no request reached the gateway in 1 of 1 round"
    ]


def test_rounds_that_reach_no_gateway_end_agent_failed(tmp_path, monkeypatch):
    # The CLI ran in every round but no request reached the gateway: no skip rule.
    layout = driver.Layout(tmp_path / "run")
    (layout.base / "x").mkdir(parents=True)
    (layout.base / "x" / "f").write_text("1\n")
    layout.proxy.mkdir(parents=True)

    class FakeRunner:
        def __init__(self, *a, **k):
            pass

        def canary(self):
            return True, ""

    class Sync:
        @staticmethod
        def parse_dme_metrics_from_go(path):
            return set()

    for name in ("become_subreaper", "ensure_users", "kill_user", "make_agent_tree", "copy_back"):
        monkeypatch.setattr(sandbox, name, lambda *a, **k: None)
    monkeypatch.setattr(sandbox, "self_test", lambda *a, **k: [])
    monkeypatch.setattr(os, "chown", lambda *a, **k: None)
    monkeypatch.setattr(runner, "Runner", FakeRunner)
    monkeypatch.setattr(driver, "preflight", lambda *a, **k: True)
    monkeypatch.setattr(driver, "base_enum_values", lambda *a: {})
    monkeypatch.setattr(driver, "make_prompt", lambda *a: "p")
    monkeypatch.setattr(driver, "claude", lambda *a, **k: {})
    monkeypatch.setattr(driver, "proxy_stats", lambda *a: {"requests": 0})
    monkeypatch.setattr(c, "load_sync_check", lambda path: Sync)
    s = driver.run(
        layout,
        ["GPU_A"],
        "Claude-Opus-5-5",
        1,
        1,
        "develop",
        "0" * 40,
        "1" * 40,
        False,
        False,
        job_start=time.time(),
    )
    assert (s["outcome"], s["requests"]) == ("agent_failed", [0] * driver.ROUNDS)
    assert f"no request reached the gateway in {driver.ROUNDS} of {driver.ROUNDS} rounds" in (
        " ".join(s["notes"])
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_base_enum_values_reads_the_header(tmp_path):
    from conftest import REPO

    values = driver.base_enum_values(REPO, tmp_path)
    assert values["RDC_FI_GPU_COUNT"] == 1 and len(set(values.values())) == len(values)


def test_local_validate_gives_g4_the_base_values(tmp_path, monkeypatch):
    import argparse

    import dme_rdc_sync_agent as cli
    from dme_sync import gates

    seen = {}
    monkeypatch.setattr(driver, "base_enum_values", lambda base, scratch: {"RDC_FI_X": 7})
    monkeypatch.setattr(
        gates, "validate", lambda ctx, only=None, base_values=None: seen.update(v=base_values) or {}
    )
    args = argparse.Namespace(
        summary=None,
        base=str(tmp_path),
        head=str(tmp_path),
        scratch=str(tmp_path),
        metrics="GPU_A",
        only=None,
    )
    assert cli.cmd_validate(args) == 0
    assert seen["v"] == {"RDC_FI_X": 7}


def test_local_validate_without_scratch_says_g4_had_no_base_values(tmp_path, monkeypatch, capsys):
    import argparse

    import dme_rdc_sync_agent as cli
    from dme_sync import gates

    monkeypatch.setattr(
        gates,
        "validate",
        lambda ctx, only=None, base_values=None: {"G4": {"ok": True, "errors": [], "notes": []}},
    )
    args = argparse.Namespace(
        summary=None,
        base=str(tmp_path),
        head=str(tmp_path),
        scratch=None,
        metrics="GPU_A",
        only=None,
    )
    assert cli.cmd_validate(args) == 0
    notes = json.loads(capsys.readouterr().out)["G4"]["notes"]
    assert notes == ["the base header's values were not read: pass --scratch"]


def test_unit_test_sources_reads_only_the_forms_it_knows(tmp_path):
    from conftest import REPO

    real = runner.unit_test_sources(REPO / c.RDC)
    assert "tests/unit/test_field_values.cc" in real
    assert "rdc_libs/rdc/src/RdcMetricFetcherImpl.cc" in real
    cmake = tmp_path / runner.UNIT_TEST_CMAKE
    cmake.parent.mkdir(parents=True)

    def sources(block):
        # A commented-out block first: only code counts.
        cmake.write_text("# add_executable(rdc_field_values_tests ${SRC_DIR}/old.cc)\n" + block)
        return runner.unit_test_sources(tmp_path)

    good = (
        "add_executable(\n  rdc_field_values_tests\n  ${SRC_DIR}/test_field_values.cc  # it\n"
        "  ${PROJECT_SOURCE_DIR}/common/a.cc)\n"
    )
    assert sources(good) == ["tests/unit/test_field_values.cc", "common/a.cc"]
    for word in (
        "${OTHER}/a.cc",
        "${SRC_DIR}/a.cpp",
        "${SRC_DIR}/../a.cc",
        "${PROJECT_SOURCE_DIR}//a.cc",
        "${PROJECT_SOURCE_DIR}/-a.cc",
        "${PROJECT_SOURCE_DIR}/@a.cc",
        "a.cc",
        "$<TARGET_OBJECTS:x>",
    ):
        block = f"add_executable(rdc_field_values_tests ${{SRC_DIR}}/test_field_values.cc {word})\n"
        assert sources(block) == [], word
    assert sources("target_sources(rdc_field_values_tests PRIVATE ${SRC_DIR}/t.cc)\n") == []
    cmake.unlink()
    assert runner.unit_test_sources(tmp_path) == []


def test_unit_test_link_options_reads_only_wrap_options(tmp_path):
    from conftest import REPO

    assert runner.unit_test_link_options(REPO / c.RDC) == ["-Wl,--wrap=cap_set_proc"]
    cmake = tmp_path / runner.UNIT_TEST_CMAKE
    cmake.parent.mkdir(parents=True)

    def options(block):
        cmake.write_text('# target_link_options(rdc_field_values_tests PRIVATE "-Wl,-x")\n' + block)
        return runner.unit_test_link_options(tmp_path)

    assert options("add_executable(rdc_field_values_tests ${SRC_DIR}/t.cc)\n") == []
    assert options(
        'target_link_options(\n  rdc_field_values_tests\n  PRIVATE "LINKER:--wrap=a" LINKER:--wrap=b)\n'
        'target_link_options(other PRIVATE "-Wl,-x")\n'
    ) == ["-Wl,--wrap=a", "-Wl,--wrap=b"]
    for word in (
        '"-Wl,--wrap=a"',
        '"LINKER:--wrap=a',
        '"LINKER:--wrap=a,-x"',
        '"LINKER:--wrap=1a"',
        '"LINKER:-T,script"',
        "$<TARGET_FILE:x>",
    ):
        block = f"target_link_options(rdc_field_values_tests PRIVATE {word})\n"
        assert options(block) is None, word
    cmake.unlink()
    assert runner.unit_test_link_options(tmp_path) is None
