# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rccl_coco_upload_paths.py and its steps in rccl-coco-run.yml."""

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import rccl_coco_upload_paths as upload

DAY = 24 * 3600
SCRIPT = Path(upload.__file__).resolve()
WORKFLOW = (
    Path(__file__).resolve().parents[2] / "workflows" / "rccl-coco-run.yml"
).read_text(encoding="utf-8")
LIST_STEP = "List this run's logs to upload"
UPLOAD_STEP = "Upload coco output logs"


def workflow_steps() -> dict[str, str]:
    """The text of each step of rccl-coco-run.yml, by name, in order."""
    parts = WORKFLOW.split("\n      - name: ")[1:]
    return {part.split("\n", 1)[0]: part for part in parts}


def block(step: str, key: str) -> list[str]:
    """The lines of the ``key: |`` block in *step*, without their indent."""
    lines = step.split(f" {key}: |\n", 1)[1].splitlines()
    indent = len(lines[0]) - len(lines[0].lstrip())
    body = []
    for line in lines:
        if line.strip() and not line.startswith(" " * indent):
            break
        body.append(line[indent:])
    return body


def read_outputs(path: Path) -> dict[str, str]:
    """The step outputs in a GITHUB_OUTPUT file, read the way the runner reads them."""
    outputs = {}
    lines = iter(path.read_text(encoding="utf-8").splitlines())
    for line in lines:
        if "<<" in line:
            name, delimiter = line.split("<<", 1)
            value = []
            for body in lines:
                if body == delimiter:
                    break
                value.append(body)
            else:
                raise AssertionError(f"{name} has no closing {delimiter}")
            outputs[name] = "\n".join(value)
        else:
            name, value = line.split("=", 1)
            outputs[name] = value
    return outputs


class StageDir:
    """A persistent stage_dir and the stamp of the run being made in it."""

    def __init__(self, root: Path, now: float):
        self.root = root
        self.dir = root / "stage"
        self.dir.mkdir()
        self.logs = self.dir / "logs"
        self.now = now
        self.stamp = self.launch(1800)

    def launch(self, age: float) -> Path:
        """Start a run *age* seconds ago: a new scratch dir with a fresh stamp."""
        stamp = Path(tempfile.mkdtemp(dir=self.root)) / "launch.stamp"
        stamp.touch()
        os.utime(stamp, (self.now, self.now - age))
        self.stamp = stamp
        return stamp

    def attempt(self, relative: str, age: float) -> Path:
        """Make logs/<relative> with one file, last changed *age* seconds ago."""
        path = self.logs / relative
        path.mkdir(parents=True)
        (path / "spec.json").write_text("{}", encoding="utf-8")
        # atime differs, so only the mtime can place it.
        os.utime(path, (self.now, self.now - age))
        return path

    def harness_log(self, age: float) -> Path:
        """Make the harness log of a coco run that ended *age* seconds ago."""
        made = time.strftime("%Y%m%dT%H%M%S", time.localtime(self.now - age))
        path = self.dir / f"harness_{made}.log"
        path.write_text("log", encoding="utf-8")
        os.utime(path, (self.now, self.now - age))
        return path


class UploadPathsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stage = StageDir(self.tmp, time.time())
        self.logs = self.stage.logs
        self.attempt = self.stage.attempt
        self.harness = f"!{self.stage.dir}/harness_*.log"
        self.exclude = f"!{self.logs}/**/attempt-*/**"

    def all_lines(self):
        return upload.upload_paths(self.stage.dir, self.stage.stamp)

    def lines(self):
        """The lines after the harness logs' exclude, for a stage_dir with none."""
        lines = self.all_lines()
        self.assertEqual(lines[0], self.harness)
        return lines[1:]

    def test_adds_back_only_this_runs_attempts(self):
        rerun_old = self.attempt("var/t-vllm/attempt-aaaa", 2 * DAY)
        rerun_now = self.attempt("var/t-vllm/attempt-bbbb", 600)
        reused = self.attempt("base/u-vllm/attempt-dddd", DAY)
        retry_first = self.attempt("var/w-sglang/attempt-eeee", 900)
        retry_second = self.attempt("var/w-sglang/attempt-ffff", 300)
        (self.logs / "base" / "u.log").write_text("log", encoding="utf-8")

        lines = self.lines()

        self.assertEqual(lines[0], self.exclude)
        self.assertEqual(
            lines[1:], sorted(map(str, [rerun_now, retry_first, retry_second]))
        )
        self.assertNotIn(str(rerun_old), lines)
        self.assertNotIn(str(reused), lines)

    def test_the_lines_do_not_grow_with_the_stage_dirs_age(self):
        for night in range(1, 200):
            self.attempt(f"var/t-vllm/attempt-{night:08d}", night * DAY)
            # A stack or test renamed every night leaves a directory behind each time.
            self.attempt(f"stack-{night}/u-vllm/attempt-{night:08d}", night * DAY)
        tonight = self.attempt("var/t-vllm/attempt-tonight0", 60)
        self.assertEqual(self.lines(), [self.exclude, str(tonight)])

    def test_an_attempt_as_old_as_the_stamp_is_left_out(self):
        self.attempt("var/t-vllm/attempt-atstamp0", 1800)
        self.assertEqual(self.lines(), [self.exclude])

    def test_does_not_walk_into_attempts(self):
        outer = self.attempt("var/t-vllm/attempt-aaaa", 60)
        inner = outer / "node" / "attempt-inner000"
        inner.mkdir(parents=True)
        os.utime(outer, (self.stage.now, self.stage.now))
        self.assertEqual(self.lines(), [self.exclude, str(outer)])

    @unittest.skipIf(os.geteuid() == 0, "root reads every directory")
    def test_an_unreadable_directory_inside_an_attempt_is_never_read(self):
        attempt = self.attempt("var/t-vllm/attempt-aaaa", 60)
        container = attempt / "node"
        container.mkdir()
        container.chmod(0)
        self.addCleanup(container.chmod, 0o700)
        self.assertEqual(self.lines(), [self.exclude, str(attempt)])

    def test_no_stage_dir_adds_nothing(self):
        missing = self.tmp / "missing"
        self.assertEqual(upload.upload_paths(missing, self.stage.stamp), [])

    def test_no_logs_dir_adds_no_attempt_lines(self):
        self.assertEqual(self.lines(), [])

    def test_adds_back_only_this_runs_harness_logs(self):
        self.stage.harness_log(2 * DAY)
        self.stage.harness_log(DAY)
        build = self.stage.harness_log(900)
        smoke = self.stage.harness_log(300)
        (self.stage.dir / "notes.log").write_text("log", encoding="utf-8")
        self.assertEqual(self.all_lines(), [self.harness, str(build), str(smoke)])

    def test_a_harness_log_as_old_as_the_stamp_is_left_out(self):
        self.stage.harness_log(1800)
        self.assertEqual(self.all_lines(), [self.harness])

    def test_no_attempts_gives_only_the_exclude(self):
        (self.logs / "base").mkdir(parents=True)
        (self.logs / "base" / "u.log").write_text("log", encoding="utf-8")
        self.assertEqual(self.lines(), [self.exclude])

    def test_glob_characters_in_a_path_are_literal(self):
        attempt = self.attempt("var/t[1]*?-vllm/attempt-aaaa", 60)
        self.assertEqual(
            self.lines()[1],
            os.fspath(attempt).replace("[1]*?", "[[]1][*][?]"),
        )

    def test_glob_characters_in_the_stage_dir_are_literal(self):
        stage = self.tmp / "s[1]*?"
        (stage / "logs" / "var" / "attempt-aaaa").mkdir(parents=True)
        (stage / "harness_1.log").write_text("log", encoding="utf-8")
        escaped = os.fspath(self.tmp / "s[[]1][*][?]")
        self.assertEqual(
            upload.upload_paths(stage, self.stage.stamp),
            [
                f"!{escaped}/harness_*.log",
                f"{escaped}/harness_1.log",
                f"!{escaped}/logs/**/attempt-*/**",
                f"{escaped}/logs/var/attempt-aaaa",
            ],
        )

    def test_a_path_no_line_can_carry_raises(self):
        for relative in (
            "t\\x-vllm/attempt-aaaa",
            "t\nx-vllm/attempt-aaaa",
            "t\rx-vllm/attempt-aaaa",
            "t-vllm/attempt-aaaa ",
        ):
            with self.subTest(relative=relative):
                attempt = self.attempt(relative, 60)
                try:
                    with self.assertRaises(ValueError):
                        self.lines()
                finally:
                    shutil.rmtree(attempt.parent)

    def test_an_earlier_runs_attempt_no_line_can_carry_is_ignored(self):
        """An odd name in an earlier run's attempt cannot fail every later run."""
        self.attempt("t\\x-vllm/attempt-aaaa", DAY)
        tonight = self.attempt("t-vllm/attempt-bbbb", 60)
        self.assertEqual(self.lines(), [self.exclude, str(tonight)])

    @unittest.skipIf(os.geteuid() == 0, "root reads every directory")
    def test_an_unreadable_directory_raises(self):
        self.attempt("var/t-vllm/attempt-aaaa", 60)
        locked = self.logs / "locked"
        locked.mkdir()
        locked.chmod(0)
        self.addCleanup(locked.chmod, 0o700)
        with self.assertRaises(PermissionError):
            self.lines()

    def test_a_missing_stamp_raises(self):
        self.attempt("var/t-vllm/attempt-aaaa", 60)
        self.stage.stamp.unlink()
        with self.assertRaises(FileNotFoundError):
            self.lines()


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.stage = StageDir(self.tmp, time.time())
        self.attempt = self.stage.attempt("var/t-vllm/attempt-aaaa", 60)
        self.lines = [
            f"!{self.stage.dir}/harness_*.log",
            f"!{self.stage.logs}/**/attempt-*/**",
            str(self.attempt),
        ]
        self.output = self.tmp / "github_output"
        self.output.write_text("earlier=1\n", encoding="utf-8")
        self.args = [os.fspath(self.stage.dir), os.fspath(self.stage.stamp)]

    def run_main(self, env):
        out = io.StringIO()
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            upload.main(self.args)
        return out.getvalue().splitlines()

    def test_prints_the_lines_and_adds_them_as_one_output(self):
        printed = self.run_main({"GITHUB_OUTPUT": os.fspath(self.output)})
        self.assertEqual(printed, self.lines)
        self.assertEqual(
            read_outputs(self.output),
            {"earlier": "1", "paths": "\n".join(self.lines)},
        )

    def test_without_github_output_only_prints(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("GITHUB_OUTPUT", None)
            printed = self.run_main({})
        self.assertEqual(printed, self.lines)

    def test_a_failure_exits_non_zero_and_writes_nothing(self):
        self.stage.stamp.unlink()
        result = subprocess.run(
            [sys.executable, os.fspath(SCRIPT), *self.args],
            env={**os.environ, "GITHUB_OUTPUT": os.fspath(self.output)},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "earlier=1\n")


class WorkflowTest(unittest.TestCase):
    """rccl-coco-run.yml must call the script, and feed its lines to the upload."""

    def setUp(self):
        self.steps = workflow_steps()
        self.names = list(self.steps)

    def test_the_list_step_runs_this_script_with_the_launch_stamp(self):
        run = "\n".join(block(self.steps[LIST_STEP], "run"))
        self.assertIn(f"coco-rocm-systems/.github/scripts/{SCRIPT.name}", run)
        self.assertIn('"${ARTIFACT_DIR}" "${LAUNCH_STAMP:?}"', run)
        self.assertIn(
            "ARTIFACT_DIR: ${{ steps.artifact_dir.outputs.dir }}", self.steps[LIST_STEP]
        )

    def test_scheduled_runs_check_out_the_script(self):
        sparse = block(self.steps["Checkout rocm-systems"], "sparse-checkout")
        self.assertIn(".github/scripts", sparse)

    def test_the_stamp_is_touched_once_as_the_job_starts(self):
        scratch = self.steps["Set up coco scratch"]
        self.assertIn('touch "${scratch}/launch.stamp"', scratch)
        self.assertIn('echo "LAUNCH_STAMP=${scratch}/launch.stamp"', scratch)
        touches = re.compile(r"touch [^\n]*(launch\.stamp|LAUNCH_STAMP)")
        self.assertEqual(
            [name for name, text in self.steps.items() if touches.search(text)],
            ["Set up coco scratch"],
        )
        self.assertLess(
            self.names.index("Set up coco scratch"), self.names.index("Launch coco")
        )

    def test_the_list_step_runs_whenever_the_upload_does(self):
        self.assertEqual(self.names.index(UPLOAD_STEP), self.names.index(LIST_STEP) + 1)
        self.assertIn("\n        id: run_logs\n", self.steps[LIST_STEP])
        condition = "\n        if: always() && steps.artifact_dir.outputs.dir != ''\n"
        self.assertIn(condition, self.steps[LIST_STEP])
        self.assertIn(condition, self.steps[UPLOAD_STEP])

    def test_the_listed_lines_come_last_in_the_upload_path(self):
        path = [line for line in block(self.steps[UPLOAD_STEP], "path") if line]
        self.assertEqual(path[0], "${{ steps.artifact_dir.outputs.dir }}/logs")
        self.assertEqual(path[-1], "${{ steps.run_logs.outputs.paths }}")
        self.assertEqual(sum("steps.run_logs.outputs" in line for line in path), 1)


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TwoLaunchesTest(unittest.TestCase):
    """Two runs into one stage_dir, through the list step's own run: text."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # The step runs in the workspace, with the sparse checkout's copy of the script.
        self.workspace = self.tmp / "workspace"
        scripts = self.workspace / "coco-rocm-systems" / ".github" / "scripts"
        scripts.mkdir(parents=True)
        shutil.copy(SCRIPT, scripts / SCRIPT.name)
        self.venv = self.tmp / "venv"
        python = self.venv / "bin" / "python3"
        python.parent.mkdir(parents=True)
        python.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8"
        )
        python.chmod(0o755)
        self.step = self.tmp / "step.sh"
        self.step.write_text(
            "\n".join(block(workflow_steps()[LIST_STEP], "run")) + "\n",
            encoding="utf-8",
        )
        self.stage = StageDir(self.tmp, time.time())
        self.harness = f"!{self.stage.dir}/harness_*.log"
        self.exclude = f"!{self.stage.logs}/**/attempt-*/**"

    def run_step(self):
        """Run the step as GitHub runs it; return the log and the outputs."""
        output = Path(tempfile.mkdtemp(dir=self.tmp)) / "github_output"
        output.touch()
        result = subprocess.run(
            ["bash", "--noprofile", "--norc", "-eo", "pipefail", os.fspath(self.step)],
            cwd=self.workspace,
            env={
                **os.environ,
                "COCO_VENV": os.fspath(self.venv),
                "ARTIFACT_DIR": os.fspath(self.stage.dir),
                "LAUNCH_STAMP": os.fspath(self.stage.stamp),
                "GITHUB_OUTPUT": os.fspath(output),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout, read_outputs(output)

    def test_each_run_lists_only_its_own_logs(self):
        # Night 1, a day ago, from an empty stage_dir: one test tried twice.
        self.stage.launch(DAY + 1800)
        first = self.stage.attempt("var/w-sglang/attempt-w1w1", DAY + 900)
        second = self.stage.attempt("var/w-sglang/attempt-w2w2", DAY + 300)
        log_1 = self.stage.harness_log(DAY + 60)
        _log, outputs = self.run_step()
        self.assertEqual(
            outputs["paths"].splitlines(),
            [self.harness, str(log_1), self.exclude, str(first), str(second)],
        )

        # Night 2, now, in the same stage_dir: the test reruns once.
        self.stage.launch(1800)
        tonight = self.stage.attempt("var/w-sglang/attempt-w3w3", 300)
        log_2 = self.stage.harness_log(60)
        _log, outputs = self.run_step()
        self.assertEqual(
            outputs["paths"].splitlines(),
            [self.harness, str(log_2), self.exclude, str(tonight)],
        )

    def test_a_run_that_made_no_logs_dir_lists_its_harness_log(self):
        harness_log = self.stage.harness_log(60)
        _log, outputs = self.run_step()
        self.assertEqual(outputs, {"paths": f"{self.harness}\n{harness_log}"})

    def test_a_failure_warns_and_leaves_paths_unset(self):
        self.stage.attempt("var/t-vllm/attempt-aaaa", 60)
        self.stage.stamp.unlink()
        log, outputs = self.run_step()
        self.assertIn("::warning::Could not list this run's logs", log)
        self.assertEqual(outputs, {})


if __name__ == "__main__":
    unittest.main()
