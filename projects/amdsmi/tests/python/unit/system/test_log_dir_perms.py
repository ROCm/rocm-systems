#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Guard the permissions the maintainer scripts leave on the amd-smi log path.

The log directory must be root-owned and not writable by other users, on a
fresh install and on an upgrade over a directory left loose by an older
package. do_configureLogrotate() is run for real under bash and sh against a temp
directory, so the tests need no root, package manager or container.
"""

import os
import re
import shlex
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

# .../unit/system/<this file> -> amdsmi source root, or share/amd_smi when installed
# (tests/python/CMakeLists.txt ships the two templates there).
REPO_ROOT = Path(__file__).resolve().parents[4]
# CMake installs tests/python as .../tests/python_unittest.
INSTALLED_LAYOUT = Path(__file__).resolve().parents[2].name == "python_unittest"

SCRIPTLETS = {"deb": "DEBIAN/postinst.in", "rpm": "RPM/post.in"}

# dpkg honors the #!/bin/bash line; rpm runs the scriptlet text with /bin/sh.
SHELLS = {"deb": "bash", "rpm": "sh"}

LOG_DIR_LITERAL = "/var/log/amd_smi_lib"
LOGROTATE_CONF_LITERAL = "/etc/logrotate.d/amd_smi.conf"

LOG_FILE_NAME = "AMD-SMI-lib.log"

LOG_DIR_NAME = "amd_smi_lib"
LOG_DIR_MODE = 0o755
LOOSE_DIR_MODE = 0o777
STICKY_DIR_MODE = 0o1777
LOG_FILE_MODE = 0o644
VICTIM_MODE = 0o600
# Modes older packages gave the log: a+rw first, then group-writable; 0o646 is
# other-writable only, so only -perm -002 catches it.
LOOSE_LOG_MODES = (0o666, 0o664, 0o646)
# An admin may tighten the log; the scriptlet must not widen it back to 0644.
TIGHT_LOG_MODES = (0o600, 0o640)

PLANTED_CONTENT = "planted\n"
FORGED_CONTENT = "forged\n"
HISTORY_CONTENT = "history\n"
VICTIM_CONTENT = "secret\n"

# The space exercises the scriptlet's own quoting of the paths it is given.
TEMP_PREFIX = "amd smi "

# Shell functions prepended to the scriptlet text. They win over PATH lookups,
# so no executable stubs are written. chown records its owner and target (the
# test is not root) and resolves a relative target to its path, because the
# function works from inside the log directory; find maps "-user root" to the
# uid this run treats as root.
SHIMS = """_abs() {
  case $1 in
    .) pwd -P ;;
    ./*) printf '%s/%s\\n' "$(pwd -P)" "${1#./}" ;;
    *) printf '%s\\n' "$1" ;;
  esac
}
chown() {
  for _target; do :; done
  printf '%s -- %s\\n' "$1" "$(_abs "$_target")" >> @CHOWN_CALLS@
}
find() {
  _n=$#
  _prev=
  while [ "$_n" -gt 0 ]; do
    _arg=$1
    shift
    if [ "$_prev" = -user ] && [ "$_arg" = root ]; then
      set -- "$@" @UID@
    else
      set -- "$@" "$_arg"
    fi
    _prev=$_arg
    _n=$((_n - 1))
  done
  command find "$@"
}
"""

DEFAULT_PATH = "/usr/bin:/bin"


FUNCTION_START = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\(\) \{", re.M)


def _configure_function(relative_path: str) -> str:
    # The function embeds a heredoc with its own column-0 "}", so slice up to
    # the next top-level function instead of matching the closing brace.
    path = REPO_ROOT / relative_path
    if not path.is_file():
        # The installed copy must ship the templates (tests/python/CMakeLists.txt);
        # skipping there would hide a dropped install rule behind a green run.
        if INSTALLED_LAYOUT:
            raise AssertionError("{} missing from the installed tests".format(relative_path))
        raise unittest.SkipTest("{} not found".format(relative_path))
    script = path.read_text(encoding="utf-8")
    starts = list(FUNCTION_START.finditer(script))
    for index, match in enumerate(starts[:-1]):
        if script.startswith("do_configureLogrotate", match.start()):
            return script[match.start() : starts[index + 1].start()]
    raise AssertionError("do_configureLogrotate() not followed by a function in " + relative_path)


def _read_calls(path: Path) -> list:
    if not path.is_file():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def _run_configure(
    function_text: str,
    log_dir: Path,
    scratch: Path,
    shell: str,
    trusted_uid: int = None,
    umask: int = None,
    rm_fails: bool = False,
    expect_refusal: bool = False,
    extra_shims: str = "",
) -> dict:
    """Run the function with its literal paths pointed into a temp tree.

    The paths are re-quoted so a directory name containing a space exercises
    the function's own quoting. SHIMS stand in for chown and find:
    ``-user root`` maps to ``trusted_uid`` (default: the test user), so files
    the test creates count as root-owned, or as another user's when a different
    uid is passed. Returns ``{"chown": [...]}``, the recorded ``chown``
    calls as ``"<owner> -- <target>"`` strings. With ``rm_fails`` an ``rm`` that
    always fails is first on PATH, and the function is called the way the
    scriptlets call it (``|| exit 0``), so a refusal is not a test error.
    ``expect_refusal`` does the same, and also fails the run if the function
    returns zero, with or without ``rm_fails``. ``extra_shims`` is shell
    text defined after SHIMS.
    """
    if trusted_uid is None:
        trusted_uid = os.getuid()
    conf = scratch / "amd_smi.conf"
    chown_calls = scratch / "chown.calls"
    shims = SHIMS.replace("@CHOWN_CALLS@", shlex.quote(str(chown_calls))).replace(
        "@UID@", str(trusted_uid)
    )

    text = function_text.replace(
        "logPath=" + LOG_DIR_LITERAL, "logPath=" + shlex.quote(str(log_dir))
    ).replace(
        "logrotateConfFile=" + LOGROTATE_CONF_LITERAL, "logrotateConfFile=" + shlex.quote(str(conf))
    )
    if LOG_DIR_LITERAL in text or LOGROTATE_CONF_LITERAL in text:
        raise AssertionError("a system path survived substitution; refusing to run")

    path = os.environ.get("PATH", DEFAULT_PATH)
    if rm_fails:
        stub_dir = scratch / "failing-rm"
        stub_dir.mkdir()
        stub = stub_dir / "rm"
        stub.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        stub.chmod(0o755)
        path = "{}:{}".format(stub_dir, path)

    prologue = "" if umask is None else "umask {:03o}\n".format(umask)
    call = "do_configureLogrotate"
    if expect_refusal:
        call = "do_configureLogrotate && exit 3; exit 0"
    elif rm_fails:
        call = "do_configureLogrotate || exit 0"
    proc = subprocess.run(
        [shell, "-c", prologue + shims + extra_shims + text + "\n" + call],
        env={"PATH": path},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    )
    if proc.returncode != 0:
        raise AssertionError("{} exited {}:\n{}".format(shell, proc.returncode, proc.stdout))
    return {"chown": _read_calls(chown_calls)}


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.lstat().st_mode)


def _is_regular_file(path: Path) -> bool:
    return stat.S_ISREG(path.lstat().st_mode)


class LogDirPermissionsTest(unittest.TestCase):
    def _fresh_tree(self) -> Path:
        tmp = tempfile.TemporaryDirectory(prefix=TEMP_PREFIX)
        self.addCleanup(tmp.cleanup)
        # The function compares the resolved directory with its own path.
        return Path(tmp.name).resolve()

    def test_upgrade_repairs_world_writable_log_dir(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                log_dir.chmod(LOOSE_DIR_MODE)

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(oct(_mode(log_dir)), oct(LOG_DIR_MODE))

    def test_failed_dir_chown_or_chmod_is_refused_before_the_sweep(self):
        # A directory still writable by others could be refilled after the sweep.
        failing = {
            "chown": "chown() { return 1; }\n",
            "chmod": 'chmod() { [ "$1" = 0755 ] && return 1; command chmod "$@"; }\n',
        }
        for kind, relative_path in SCRIPTLETS.items():
            for command, shim in failing.items():
                with self.subTest(scriptlet=kind, failing=command):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME
                    log_dir.mkdir()
                    log_dir.chmod(LOOSE_DIR_MODE)
                    planted = log_dir / LOG_FILE_NAME
                    planted.symlink_to(scratch / "missing")

                    _run_configure(
                        _configure_function(relative_path),
                        log_dir,
                        scratch,
                        SHELLS[kind],
                        expect_refusal=True,
                        extra_shims=shim,
                    )

                    self.assertEqual(oct(_mode(log_dir)), oct(LOOSE_DIR_MODE))
                    self.assertTrue(planted.is_symlink())

    def test_log_file_is_not_writable_by_group_or_others(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(oct(_mode(log_dir / LOG_FILE_NAME)), oct(LOG_FILE_MODE))

    def test_log_dir_and_file_are_chowned_to_root(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME

                calls = _run_configure(
                    _configure_function(relative_path), log_dir, scratch, SHELLS[kind]
                )["chown"]

                for target in (log_dir, log_dir / LOG_FILE_NAME):
                    self.assertIn("root:root -- {}".format(target), calls)

    def test_planted_symlink_is_replaced_and_target_left_alone(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                victim = scratch / "victim"
                victim.write_text(VICTIM_CONTENT, encoding="utf-8")
                victim.chmod(VICTIM_MODE)
                (log_dir / LOG_FILE_NAME).symlink_to(victim)

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(oct(_mode(victim)), oct(VICTIM_MODE))
                self.assertEqual(victim.read_text(encoding="utf-8"), VICTIM_CONTENT)
                self.assertFalse((log_dir / LOG_FILE_NAME).is_symlink())

    def test_hard_linked_log_is_replaced_and_other_link_left_alone(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                victim = scratch / "victim"
                victim.write_text(VICTIM_CONTENT, encoding="utf-8")
                victim.chmod(VICTIM_MODE)
                try:
                    os.link(str(victim), str(log_dir / LOG_FILE_NAME))
                except OSError as error:
                    self.skipTest("hard links unavailable here: {}".format(error))

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(oct(_mode(victim)), oct(VICTIM_MODE))
                self.assertEqual(victim.read_text(encoding="utf-8"), VICTIM_CONTENT)
                self.assertEqual((log_dir / LOG_FILE_NAME).stat().st_nlink, 1)

    def test_log_not_owned_by_root_is_replaced_and_held_handle_cannot_write(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                log_file = log_dir / LOG_FILE_NAME
                log_file.write_text(PLANTED_CONTENT, encoding="utf-8")
                # Pin the mode so only the owner can select the file.
                log_file.chmod(LOG_FILE_MODE)
                planted_inode = log_file.stat().st_ino

                with log_file.open("a", encoding="utf-8") as held:
                    _run_configure(
                        _configure_function(relative_path),
                        log_dir,
                        scratch,
                        SHELLS[kind],
                        trusted_uid=(os.getuid() + 1),
                    )
                    held.write(FORGED_CONTENT)
                    held.flush()

                self.assertNotEqual(log_file.stat().st_ino, planted_inode)
                self.assertNotIn(FORGED_CONTENT, log_file.read_text(encoding="utf-8"))

    def test_root_owned_log_writable_by_group_or_others_is_replaced_and_held_handle_cannot_write(
        self,
    ):
        # chmod does not revoke a descriptor opened before the upgrade, so
        # the inode itself must change.
        for kind, relative_path in SCRIPTLETS.items():
            for loose_mode in LOOSE_LOG_MODES:
                with self.subTest(scriptlet=kind, mode=oct(loose_mode)):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME
                    log_dir.mkdir()
                    log_file = log_dir / LOG_FILE_NAME
                    log_file.write_text(PLANTED_CONTENT, encoding="utf-8")
                    log_file.chmod(loose_mode)
                    loose_inode = log_file.stat().st_ino

                    with log_file.open("a", encoding="utf-8") as held:
                        _run_configure(
                            _configure_function(relative_path), log_dir, scratch, SHELLS[kind]
                        )
                        held.write(FORGED_CONTENT)
                        held.flush()

                    self.assertNotEqual(log_file.stat().st_ino, loose_inode)
                    self.assertNotIn(FORGED_CONTENT, log_file.read_text(encoding="utf-8"))

    def test_subdirectory_below_log_dir_is_not_entered(self):
        # A filesystem mounted below the log directory looks like a directory;
        # removal must never descend into one.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                keep = log_dir / "sub" / "keep"
                keep.parent.mkdir(parents=True)
                keep.write_text(VICTIM_CONTENT, encoding="utf-8")
                # Loose modes catch a chmod that descends or matches directories.
                keep.chmod(LOOSE_LOG_MODES[0])
                keep.parent.chmod(LOOSE_DIR_MODE)
                # A second link makes it a removal candidate wherever the depth guard fails.
                try:
                    os.link(str(keep), str(scratch / "keep-alias"))
                except OSError as error:
                    self.skipTest("hard links unavailable here: {}".format(error))

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertTrue(keep.is_file())
                self.assertEqual(keep.read_text(encoding="utf-8"), VICTIM_CONTENT)
                self.assertEqual(oct(_mode(keep)), oct(LOOSE_LOG_MODES[0]))
                self.assertEqual(oct(_mode(keep.parent)), oct(LOOSE_DIR_MODE))

    def test_symlinked_log_dir_is_refused_and_target_left_alone(self):
        # root must not chown, chmod or sweep whatever a planted link points at.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                real_dir = scratch / "real"
                real_dir.mkdir()
                real_dir.chmod(STICKY_DIR_MODE)
                log_dir = scratch / LOG_DIR_NAME
                log_dir.symlink_to(real_dir)
                other = real_dir / "other_tool.log"
                other.write_text(VICTIM_CONTENT, encoding="utf-8")
                other.chmod(LOOSE_LOG_MODES[0])
                before = real_dir.stat()

                _run_configure(
                    _configure_function(relative_path),
                    log_dir,
                    scratch,
                    SHELLS[kind],
                    expect_refusal=True,
                )

                after = real_dir.stat()
                self.assertEqual(oct(stat.S_IMODE(after.st_mode)), oct(STICKY_DIR_MODE))
                self.assertEqual((after.st_uid, after.st_gid), (before.st_uid, before.st_gid))
                self.assertEqual(sorted(p.name for p in real_dir.iterdir()), [other.name])
                self.assertEqual(oct(_mode(other)), oct(LOOSE_LOG_MODES[0]))

    def test_log_dir_swapped_for_a_symlink_after_the_check_is_not_followed(self):
        # Swap the directory for a link once the symlink check has passed: the
        # function sits inside the link's target, whose real path is not the log path.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                real_dir = scratch / "real"
                real_dir.mkdir()
                real_dir.chmod(STICKY_DIR_MODE)
                other = real_dir / "other_tool.log"
                other.write_text(VICTIM_CONTENT, encoding="utf-8")
                other.chmod(LOOSE_LOG_MODES[0])
                log_dir = scratch / LOG_DIR_NAME
                swap = 'mkdir() {{ command mkdir "$@"; command rmdir {log}; ln -s {real} {log}; }}\n'.format(
                    log=shlex.quote(str(log_dir)), real=shlex.quote(str(real_dir))
                )

                _run_configure(
                    _configure_function(relative_path),
                    log_dir,
                    scratch,
                    SHELLS[kind],
                    expect_refusal=True,
                    extra_shims=swap,
                )

                self.assertEqual(oct(_mode(real_dir)), oct(STICKY_DIR_MODE))
                self.assertEqual(oct(_mode(other)), oct(LOOSE_LOG_MODES[0]))

    def test_log_dir_below_a_symlinked_parent_is_still_configured(self):
        # /var/log itself may be a link; only the final component is refused.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                real_parent = scratch / "real"
                real_parent.mkdir()
                (scratch / "var-log").symlink_to(real_parent)
                log_dir = scratch / "var-log" / LOG_DIR_NAME
                (real_parent / LOG_DIR_NAME).mkdir()
                (real_parent / LOG_DIR_NAME).chmod(LOOSE_DIR_MODE)

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(oct(_mode(real_parent / LOG_DIR_NAME)), oct(LOG_DIR_MODE))
                self.assertTrue(_is_regular_file(real_parent / LOG_DIR_NAME / LOG_FILE_NAME))

    def test_symlink_is_not_followed_when_cleanup_fails(self):
        # If removal fails, the root touch and chown must not run on a symlink
        # that is still at the log file path; a dangling one shows the touch.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                missing = scratch / "missing"
                (log_dir / LOG_FILE_NAME).symlink_to(missing)

                calls = _run_configure(
                    _configure_function(relative_path),
                    log_dir,
                    scratch,
                    SHELLS[kind],
                    rm_fails=True,
                )["chown"]

                self.assertFalse(os.path.lexists(str(missing)))
                self.assertNotIn("root:root -- {}".format(log_dir / LOG_FILE_NAME), calls)

    def test_root_owned_log_keeps_its_history(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                log_file = log_dir / LOG_FILE_NAME
                log_file.write_text(HISTORY_CONTENT, encoding="utf-8")
                # A group- or other-writable log is replaced, so pin the mode.
                log_file.chmod(LOG_FILE_MODE)
                history_inode = log_file.stat().st_ino

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(log_file.stat().st_ino, history_inode)
                self.assertEqual(log_file.read_text(encoding="utf-8"), HISTORY_CONTENT)

    def test_root_owned_sibling_file_is_kept(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                sibling = log_dir / "postinst.log"
                sibling.write_text(HISTORY_CONTENT, encoding="utf-8")
                sibling.chmod(LOG_FILE_MODE)
                inode = sibling.stat().st_ino

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertEqual(sibling.stat().st_ino, inode)
                self.assertEqual(sibling.read_text(encoding="utf-8"), HISTORY_CONTENT)
                self.assertEqual(oct(_mode(sibling)), oct(LOG_FILE_MODE))

    def test_rotated_copies_are_kept_without_group_or_other_write(self):
        # Rotated copies inherit the old live-log mode (copytruncate): the
        # history stays and loses only the write bits.
        for kind, relative_path in SCRIPTLETS.items():
            for mode, expected in (
                (0o666, 0o644),
                (0o664, 0o644),
                (0o646, 0o644),
                (0o660, 0o640),
                (0o600, 0o600),
            ):
                with self.subTest(scriptlet=kind, mode=oct(mode)):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME
                    log_dir.mkdir()
                    rotated = log_dir / (LOG_FILE_NAME + ".2026-01-01_00:00:00")
                    rotated.write_text(HISTORY_CONTENT, encoding="utf-8")
                    rotated.chmod(mode)

                    _run_configure(
                        _configure_function(relative_path), log_dir, scratch, SHELLS[kind]
                    )

                    self.assertEqual(rotated.read_text(encoding="utf-8"), HISTORY_CONTENT)
                    self.assertEqual(oct(_mode(rotated)), oct(expected))

    def test_foreign_owned_and_linked_rotated_files_are_still_removed(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                foreign = log_dir / (LOG_FILE_NAME + ".1")
                foreign.write_text(PLANTED_CONTENT, encoding="utf-8")
                victim = scratch / "victim"
                victim.write_text(VICTIM_CONTENT, encoding="utf-8")
                victim.chmod(VICTIM_MODE)
                link = log_dir / (LOG_FILE_NAME + ".2")
                link.symlink_to(victim)

                _run_configure(
                    _configure_function(relative_path),
                    log_dir,
                    scratch,
                    SHELLS[kind],
                    trusted_uid=(os.getuid() + 1),
                )

                self.assertFalse(foreign.exists())
                self.assertFalse(link.is_symlink())
                self.assertEqual(oct(_mode(victim)), oct(VICTIM_MODE))

    def test_foreign_owned_directories_are_removed(self):
        # A rotated-name directory would make logrotate evict real rotations.
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                planted = (log_dir / (LOG_FILE_NAME + ".2099-01-01_00:00:00"), log_dir / "junk")
                for directory in planted:
                    (directory / "nested").mkdir(parents=True)
                    (directory / "nested" / "file").write_text(PLANTED_CONTENT, encoding="utf-8")
                    directory.chmod(LOOSE_DIR_MODE)

                _run_configure(
                    _configure_function(relative_path),
                    log_dir,
                    scratch,
                    SHELLS[kind],
                    trusted_uid=(os.getuid() + 1),
                )

                for directory in planted:
                    self.assertFalse(os.path.lexists(str(directory)), directory.name)

    def test_directory_at_log_path_is_replaced_by_regular_file(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                (log_dir / LOG_FILE_NAME / "nested").mkdir(parents=True)

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertTrue(_is_regular_file(log_dir / LOG_FILE_NAME))
                self.assertEqual(oct(_mode(log_dir / LOG_FILE_NAME)), oct(LOG_FILE_MODE))

    def test_fifo_at_log_path_is_replaced_by_regular_file(self):
        for kind, relative_path in SCRIPTLETS.items():
            with self.subTest(scriptlet=kind):
                scratch = self._fresh_tree()
                log_dir = scratch / LOG_DIR_NAME
                log_dir.mkdir()
                os.mkfifo(str(log_dir / LOG_FILE_NAME))
                # Not group- or other-writable, so only the type predicate selects it.
                (log_dir / LOG_FILE_NAME).chmod(LOG_FILE_MODE)

                _run_configure(_configure_function(relative_path), log_dir, scratch, SHELLS[kind])

                self.assertTrue(_is_regular_file(log_dir / LOG_FILE_NAME))

    def test_non_regular_log_path_is_refused_when_cleanup_fails(self):
        # touch and chown would act on a directory or FIFO left at the log path.
        makers = {"directory": lambda p: p.mkdir(), "fifo": lambda p: os.mkfifo(str(p))}
        for kind, relative_path in SCRIPTLETS.items():
            for name, make in makers.items():
                with self.subTest(scriptlet=kind, leftover=name):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME
                    log_dir.mkdir()
                    make(log_dir / LOG_FILE_NAME)

                    calls = _run_configure(
                        _configure_function(relative_path),
                        log_dir,
                        scratch,
                        SHELLS[kind],
                        rm_fails=True,
                        expect_refusal=True,
                    )["chown"]

                    self.assertNotIn("root:root -- {}".format(log_dir / LOG_FILE_NAME), calls)

    def test_new_log_is_0644_whatever_the_callers_umask(self):
        for kind, relative_path in SCRIPTLETS.items():
            for caller_umask in (0o000, 0o077):
                with self.subTest(scriptlet=kind, umask=oct(caller_umask)):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME

                    _run_configure(
                        _configure_function(relative_path),
                        log_dir,
                        scratch,
                        SHELLS[kind],
                        umask=caller_umask,
                    )

                    self.assertEqual(oct(_mode(log_dir / LOG_FILE_NAME)), oct(LOG_FILE_MODE))

    def test_root_owned_log_tighter_than_0644_is_not_loosened(self):
        for kind, relative_path in SCRIPTLETS.items():
            for tight_mode in TIGHT_LOG_MODES:
                with self.subTest(scriptlet=kind, mode=oct(tight_mode)):
                    scratch = self._fresh_tree()
                    log_dir = scratch / LOG_DIR_NAME
                    log_dir.mkdir()
                    log_file = log_dir / LOG_FILE_NAME
                    log_file.write_text(HISTORY_CONTENT, encoding="utf-8")
                    log_file.chmod(tight_mode)
                    inode = log_file.stat().st_ino

                    _run_configure(
                        _configure_function(relative_path), log_dir, scratch, SHELLS[kind]
                    )

                    self.assertEqual(oct(_mode(log_file)), oct(tight_mode))
                    self.assertEqual(log_file.stat().st_ino, inode)

    def test_deb_and_rpm_functions_are_identical(self):
        # Two copies of one function: this keeps them from drifting apart.
        self.assertEqual(
            _configure_function(SCRIPTLETS["deb"]), _configure_function(SCRIPTLETS["rpm"])
        )
