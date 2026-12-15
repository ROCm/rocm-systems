# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for rccl_coco_permanent.py."""

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import rccl_coco_matrix as matrix
import rccl_coco_permanent as permanent

RUBY = "ruby-linux-slurm-scale-runner"
CRUSOE = "crusoe-linux-slurm-scale-runner"
TW = "tw-linux-slurm-scale-runner"
SHA = "a" * 40
OTHER = "b" * 40


class DecideTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.roots = {RUBY: os.fspath(self.tmp / "coco")}
        # By default the checkout is clean and at COMMIT; tests change this.
        self.git = mock.patch.object(
            permanent,
            "git_state",
            side_effect=lambda checkout: (
                (checkout.parent / "COMMIT").read_text(encoding="utf-8").strip(),
                "",
            ),
        )
        self.git_state = self.git.start()
        self.addCleanup(self.git.stop)

    def install(self, commit=SHA, release="releases/one"):
        """Lay out an install the way the installer does and flip ``current``."""
        root = self.tmp / "coco"
        rel = root / release
        (rel / "venv" / "bin").mkdir(parents=True)
        (rel / "tRCCL").mkdir()
        (self.tmp / "coco" / "env").write_text("COCO_WEB_URL=x\n", encoding="utf-8")
        env_link = rel / "tRCCL" / ".env"
        if not env_link.is_symlink():
            env_link.symlink_to(self.tmp / "coco" / "env")
        coco = rel / "venv" / "bin" / "coco"
        coco.write_text("#!/bin/sh\n", encoding="utf-8")
        coco.chmod(0o755)
        (rel / "COMMIT").write_text(commit + "\n", encoding="utf-8")
        link = root / "current"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(release)
        return rel

    def decide(self, runs_on=RUBY, coco_ref=SHA, has_app=True, mode="pr"):
        return permanent.decide(
            mode=mode,
            runs_on=runs_on,
            coco_ref=coco_ref,
            has_app=has_app,
            roots=self.roots,
        )

    # Trusted run (App id present)

    def test_no_install_falls_back_to_the_fresh_install(self):
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    def test_a_matching_sha_uses_the_install_and_reports_its_paths(self):
        rel = self.install()
        d = self.decide()
        self.assertTrue(d.use)
        self.assertEqual(d.commit, SHA)
        self.assertEqual(d.coco_dir, os.fspath(rel.resolve()))
        self.assertEqual(d.coco_venv, os.fspath(rel.resolve() / "venv"))

    def test_a_mismatched_sha_falls_back(self):
        self.install()
        d = self.decide(coco_ref=OTHER)
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    def test_a_branch_name_with_an_app_id_falls_back(self):
        self.install()
        self.assertFalse(self.decide(coco_ref="1.5.x").use)

    def test_a_broken_install_falls_back_in_auto_mode(self):
        rel = self.install()
        (rel / "venv" / "bin" / "coco").chmod(0o644)
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    def test_an_install_with_no_readable_env_is_not_installed(self):
        rel = self.install()
        (self.tmp / "coco" / "env").unlink()
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")
        self.assertIn(".env", d.reason)

    def test_a_fork_run_with_no_readable_env_fails_clearly(self):
        self.install()
        (self.tmp / "coco" / "env").unlink()
        d = self.decide(coco_ref="permanent", has_app=False)
        self.assertIn("no GitHub App credentials", d.error)

    def test_an_unreadable_root_counts_as_no_install(self):
        with mock.patch.object(Path, "exists", side_effect=PermissionError(13, "Permission denied")):
            d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")
        self.assertIn("Permission denied", d.reason)

    def test_an_unreadable_root_fails_a_fork_run_clearly(self):
        with mock.patch.object(Path, "exists", side_effect=PermissionError(13, "Permission denied")):
            d = self.decide(coco_ref="permanent", has_app=False)
        self.assertIn("no GitHub App credentials", d.error)

    def test_a_scheduled_run_never_uses_an_install_that_exists(self):
        """Mode run (scheduled, TheRock) never uses the install, whatever the host holds."""
        self.install()
        for coco_ref in (SHA, "1.5.x", "permanent"):
            d = self.decide(mode="run", coco_ref=coco_ref)
            self.assertFalse(d.use)
            self.assertEqual(d.error, "")
            self.assertEqual(d.coco_dir, "")

    def test_a_scheduled_run_never_errors_even_without_an_app_id(self):
        self.install()
        d = self.decide(mode="run", coco_ref="permanent", has_app=False)
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    def test_a_checkout_at_another_commit_is_not_installed(self):
        self.install()
        self.git_state.side_effect = None
        self.git_state.return_value = (OTHER, "")
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")
        self.assertIn("not at", d.reason)

    def test_a_checkout_with_changes_is_not_installed(self):
        self.install()
        self.git_state.side_effect = None
        self.git_state.return_value = (SHA, " M configs/jobs/x.yaml")
        d = self.decide()
        self.assertFalse(d.use)
        self.assertIn("git status", d.reason)

    def test_a_fork_run_with_a_changed_checkout_fails_clearly(self):
        self.install()
        self.git_state.side_effect = None
        self.git_state.return_value = (SHA, "?? x")
        d = self.decide(coco_ref="permanent", has_app=False)
        self.assertIn("no GitHub App credentials", d.error)

    def test_a_git_failure_counts_as_not_installed(self):
        self.install()
        self.git_state.side_effect = subprocess.CalledProcessError(128, "git")
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    def write_coco(self, body):
        coco = self.install() / "venv" / "bin" / "coco"
        coco.write_text(body, encoding="utf-8")
        coco.chmod(0o755)

    def test_a_coco_with_a_broken_shebang_is_not_installed(self):
        self.write_coco("#!/nonexistent/python\n")
        d = self.decide()
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")
        self.assertIn("--help", d.reason)

    def test_a_coco_that_exits_non_zero_is_not_installed(self):
        self.write_coco("#!/bin/sh\nexit 3\n")
        self.assertFalse(self.decide().use)

    def test_a_coco_that_hangs_is_not_installed(self):
        self.write_coco("#!/bin/sh\nexec sleep 30\n")
        with mock.patch.object(permanent, "COCO_HELP_TIMEOUT_SECONDS", 0.3):
            self.assertFalse(self.decide().use)

    def test_a_fork_run_with_a_broken_coco_fails_clearly(self):
        self.write_coco("#!/nonexistent/python\n")
        d = self.decide(coco_ref="permanent", has_app=False)
        self.assertIn("no GitHub App credentials", d.error)

    def test_an_unmapped_runner_falls_back(self):
        """Crusoe has no root yet."""
        d = self.decide(runs_on=CRUSOE)
        self.assertFalse(d.use)
        self.assertEqual(d.error, "")

    # Fork run (no App id)

    def test_a_fork_run_uses_current_without_comparing(self):
        self.install()
        d = self.decide(coco_ref="permanent", has_app=False)
        self.assertTrue(d.use)
        self.assertEqual(d.commit, SHA)

    def test_a_fork_run_with_no_install_fails_with_one_message(self):
        d = self.decide(coco_ref="permanent", has_app=False)
        self.assertFalse(d.use)
        self.assertIn("no GitHub App credentials", d.error)

    def test_a_permanent_ref_with_an_app_id_and_no_install_fails(self):
        d = self.decide(coco_ref="permanent", has_app=True)
        self.assertIn("names no commit", d.error)

    def test_a_flipped_current_does_not_move_a_decided_path(self):
        rel = self.install()

        def flip(checkout):
            self.install(commit=OTHER, release="releases/two")
            return SHA, ""

        self.git_state.side_effect = flip
        d = self.decide()
        self.assertTrue(d.use)
        self.assertEqual(d.commit, SHA)
        self.assertEqual(d.coco_dir, os.fspath(rel.resolve()))
        self.assertEqual(d.coco_venv, os.fspath(rel.resolve() / "venv"))


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class GitStateTest(unittest.TestCase):
    """The real git calls, on a throwaway repository."""

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.repo, ignore_errors=True)
        git = ["git", "-C", os.fspath(self.repo)]
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(git + ["init", "-q"], check=True)
        (self.repo / "f").write_text("1\n", encoding="utf-8")
        subprocess.run(git + ["add", "f"], check=True)
        subprocess.run(git[:1] + identity + git[1:] + ["commit", "-qm", "m"], check=True)
        self.head = subprocess.run(
            git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()

    def test_a_clean_checkout(self):
        self.assertEqual(permanent.git_state(self.repo), (self.head, ""))

    def test_an_edited_file_and_a_new_file_show_up(self):
        (self.repo / "f").write_text("2\n", encoding="utf-8")
        (self.repo / "g").write_text("x", encoding="utf-8")
        head, dirty = permanent.git_state(self.repo)
        self.assertEqual(head, self.head)
        self.assertIn(" M f", dirty)
        self.assertIn("?? g", dirty)


class RootsTest(unittest.TestCase):
    def test_the_cluster_roots(self):
        self.assertEqual(
            dict(permanent.INSTALL_ROOTS),
            {
                "ruby-linux-slurm-scale-runner": "/apps/rccl-ci/coco",
                "oci-linux-slurm-scale-runner": "/shared_inference/rccl-ci/coco",
            },
        )

    def test_the_labels_are_the_ones_the_workflows_use(self):
        labels = {c["runner"] for c in matrix.PR_CLUSTERS} | set(
            matrix.SCHEDULED_RUNNERS.values()
        )
        self.assertLessEqual(set(permanent.INSTALL_ROOTS), labels)
        self.assertEqual(
            {c["runner"] for c in matrix.PR_CLUSTERS}, set(permanent.INSTALL_ROOTS)
        )


class MainTest(unittest.TestCase):
    def run_main(self, *argv):
        outputs = {}
        out = io.StringIO()
        with (
            mock.patch.object(sys, "argv", ["rccl_coco_permanent.py", *argv]),
            mock.patch.object(permanent, "set_github_output", outputs.update),
            contextlib.redirect_stdout(out),
        ):
            try:
                permanent.main()
                code = 0
            except SystemExit as exc:
                code = exc.code
        return code, outputs, out.getvalue()

    def test_a_host_without_the_install_falls_back_and_emits_use_false(self):
        code, outputs, _ = self.run_main(
            "--mode", "pr", "--runs-on", CRUSOE, "--coco-ref", SHA, "--has-app", "true"
        )
        self.assertEqual(code, 0)
        self.assertEqual(outputs["use"], "false")
        self.assertEqual(outputs["coco_dir"], "")

    def test_the_tensorwave_and_crusoe_runners_are_not_mapped(self):
        self.assertNotIn(TW, permanent.INSTALL_ROOTS)
        self.assertNotIn(CRUSOE, permanent.INSTALL_ROOTS)

    def test_a_fork_run_without_an_install_exits_one_with_one_error_line(self):
        code, outputs, out = self.run_main(
            "--mode", "pr", "--runs-on", CRUSOE, "--coco-ref", "permanent", "--has-app", "false"
        )
        self.assertEqual(code, 1)
        self.assertEqual(outputs, {})
        self.assertEqual(out.count("::error::"), 1)


if __name__ == "__main__":
    unittest.main()
