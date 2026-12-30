#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# test_stability_check.py -- unit tests for stability_check.py. They need no GPU
# or ROCm install: a shell script stands in for videodecode, and the kernel log
# is scripted. Run with: python3 test/test_stability_check.py

import contextlib
import csv
import importlib.util
import io
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "stability_check", str(Path(__file__).resolve().parent / "stability_check.py")
)
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

# Stands in for videodecode: behaves according to the stream's file name and
# records its pid, so scripted kernel lines can name the decode.
FAKE_DECODER = r"""#!/bin/bash
stream=$(basename "$2")
echo $$ > "$PID_DIR/$stream.pid"
builtin=0
for a in "$@"; do [ "$a" = -no_ffmpeg_demux ] && builtin=1; done
report() { echo "info: Total pictures decoded: 1"; }
case $stream in
  *pass*|*.webm) report ;;
  crashafter*) report; kill -ABRT $$ ;;
  crash*) kill -SEGV $$ ;;
  abort*) echo " { RocVideoDecoder } exception"; exit 1 ;;
  hang*) exec sleep 60 ;;
  skip*) echo "info: Codec not supported on GPU, skipping!"; exit 77 ;;
  unrecognized*)
    if [ $builtin = 1 ]; then echo "Failed to create the bitstream reader."
    else echo "VideoDemuxer(): avformat_find_stream_info failed!"; fi
    exit 1 ;;
esac
"""

PF = "k amdgpu 0000:03:00.0: [mmhub] page fault (src_id:0 ring:40 vmid:15 pasid:185)"
TIMEOUT = "k amdgpu 0000:03:00.0: ring vcn_unified_0 timeout, signaled seq=1"
ADDR = "k amdgpu 0000:03:00.0:   in page starting at address 0x800100d00000"


def owner_line(pid):
    return "k amdgpu 0000:03:00.0:  Process videodecode pid %d thread x pid %d" % (
        pid,
        pid + 1,
    )


class _Result(object):
    returncode = 0

    def __init__(self, stdout):
        self.stdout = stdout


class KernelLogPollTest(unittest.TestCase):
    """KernelLog.poll() over scripted journalctl snapshots."""

    def setUp(self):
        self.snapshots = []
        self.commands = []
        self._run = sc.subprocess.run

        def fake_run(cmd, *a, **k):
            self.commands.append(cmd)
            return _Result("\n".join(self.snapshots.pop(0)))

        sc.subprocess.run = fake_run
        self.klog = sc.KernelLog.__new__(sc.KernelLog)
        self.klog.available, self.klog.seen, self.klog.pending = True, set(), set()
        self.klog.cursor, self.klog.since = "s=abc;i=1", None

    def tearDown(self):
        sc.subprocess.run = self._run

    def poll(self, snapshot, final=False):
        self.snapshots.append(snapshot)
        return self.klog.poll(final=final)

    def test_owner_on_next_line(self):
        self.assertEqual(self.poll([PF, owner_line(55), ADDR]), [(PF, 55)])

    def test_inline_owner(self):
        inline = "k amdgpu: [gfxhub0] retry page fault (pasid:1, for process videodecode pid 123 thread videodecode pid 124)"
        self.assertEqual(self.poll([inline]), [(inline, 123)])

    def test_owner_line_alone_is_not_a_fault(self):
        self.assertEqual(self.poll([owner_line(9), ADDR, "x", "x"]), [])

    def test_line_without_owner(self):
        self.assertEqual(self.poll([TIMEOUT, "x", "x", "x"]), [(TIMEOUT, None)])

    def test_each_line_returned_once(self):
        snap = [PF, owner_line(55), ADDR]
        self.assertEqual(self.poll(snap), [(PF, 55)])
        self.assertEqual(self.poll(snap), [])

    def test_fault_split_across_snapshots_keeps_its_owner(self):
        self.assertEqual(self.poll([PF]), [])
        self.assertEqual(self.poll([PF, owner_line(55), ADDR]), [(PF, 55)])

    def test_split_reset_is_reported_at_once(self):
        self.assertEqual(self.poll([TIMEOUT]), [(TIMEOUT, sc.OWNER_PENDING)])
        self.assertEqual(self.poll([TIMEOUT]), [])
        self.assertEqual(self.poll([TIMEOUT, owner_line(77), ADDR]), [(TIMEOUT, 77)])

    def test_mark_reads_after_cursor(self):
        self.klog.cursor = None
        self.snapshots.append(["-- cursor: s=xyz;i=2"])
        self.klog.mark()
        self.assertEqual(self.klog.cursor, "s=xyz;i=2")
        self.poll([PF, owner_line(55), ADDR])
        self.assertIn("--after-cursor", self.commands[-1])
        self.assertIn("s=xyz;i=2", self.commands[-1])

    def test_mark_without_cursor_ignores_logged_faults(self):
        # No cursor: fall back to --since, and ignore faults already in that second.
        self.klog.cursor = None
        self.snapshots += [[], [TIMEOUT, owner_line(5), ADDR]]
        self.klog.mark()
        self.assertIsNone(self.klog.cursor)
        self.assertEqual(
            self.poll([TIMEOUT, owner_line(5), ADDR, PF, owner_line(6)]), [(PF, 6)]
        )
        self.assertIn("--since", self.commands[-1])

    def test_final_poll_holds_nothing_back(self):
        self.assertEqual(self.poll([PF], final=True), [(PF, None)])


@unittest.skipIf(sc.IS_WINDOWS, "the fake decoder is a bash script")
class SweepTest(unittest.TestCase):
    """main() end to end, with the fake decoder and a scripted kernel log."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.streams = self.tmp / "streams"
        self.pid_dir = self.tmp / "pids"
        self.pid_dir.mkdir()
        self.exe = self.tmp / "videodecode"
        self.exe.write_text(FAKE_DECODER)
        self.exe.chmod(0o755)
        self.kernel = {}  # poll number -> [(line, pid or stream name)]
        self.final_lines = []
        self.saved = {
            name: getattr(sc, name)
            for name in ("KernelLog", "KERNEL_DRAIN_SECONDS", "check_rocm")
        }
        test = self

        class FakeKernelLog(object):
            available = True

            def __init__(self):
                self.calls = 0

            def mark(self):
                pass

            def poll(self, final=False):
                self.calls += 1
                lines = test.final_lines if final else test.kernel.get(self.calls, [])
                return [(l, test.pid_of(o)) for l, o in lines]

        sc.KernelLog = FakeKernelLog
        sc.KERNEL_DRAIN_SECONDS = 0
        sc.check_rocm = lambda: (True, "")
        self.env = dict(os.environ)
        os.environ["PID_DIR"] = str(self.pid_dir)
        os.environ["ROCDECODE_STABILITY_RESULTS_DIR"] = str(self.tmp / "results")

    def tearDown(self):
        for name, value in self.saved.items():
            setattr(sc, name, value)
        os.environ.clear()
        os.environ.update(self.env)
        shutil.rmtree(str(self.tmp))

    def pid_of(self, owner):
        """A stream name stands for the pid its fake decode recorded."""
        if isinstance(owner, str):
            return int((self.pid_dir / (owner + ".pid")).read_text())
        return owner

    def add_streams(self, *names, codec="AvcStability"):
        d = self.streams / codec / "a"
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            (d / n).write_text("x")

    def run_sweep(self, *args):
        argv = [
            "stability_check.py",
            "--stability-dir",
            str(self.streams),
            "--exe",
            str(self.exe),
        ] + list(args)
        out = io.StringIO()
        old_argv, sys.argv = sys.argv, argv
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                rc = sc.main()
        finally:
            sys.argv = old_argv
        self.output = out.getvalue()
        runs = sorted((self.tmp / "results").glob("*/results.csv"))
        rows = list(csv.DictReader(open(str(runs[-1])))) if runs else []
        self.results = {(r["demuxer"], Path(r["stream"]).name): r for r in rows}
        return rc

    def status(self, stream, demuxer="ffmpeg"):
        return self.results[(demuxer, stream)]["status"]

    def test_classification(self):
        self.add_streams(
            "pass.264",
            "crash.264",
            "crashafter.264",
            "abort.264",
            "hang.264",
            "skip.264",
            "unrecognized.264",
            "clip.webm",
        )
        rc = self.run_sweep("--timeout", "2")
        self.assertEqual(rc, 1)
        expected = {
            "pass.264": ("PASS", "PASS"),
            "crash.264": ("CRASH", "CRASH"),
            "crashafter.264": ("CRASH", "CRASH"),
            "abort.264": ("ABORTED", "ABORTED"),
            "hang.264": ("HANG", "HANG"),
            "skip.264": ("SKIPPED", "SKIPPED"),
            "unrecognized.264": ("UNRECOGNIZED", "UNRECOGNIZED"),
            "clip.webm": ("PASS", "N/A"),
        }
        for stream, (ffmpeg, builtin) in expected.items():
            self.assertEqual(self.status(stream, "ffmpeg"), ffmpeg, stream)
            self.assertEqual(self.status(stream, "builtin"), builtin, stream)
        # The report counts every stream, and its lines add up to the total.
        self.assertIn(
            "Decode status report of the 8 streams (FFmpeg demuxer):\n"
            "     - The number of streams whose decode session ended normally is 2\n"
            "     - The number of streams whose session ended normally but raised a GPU fault is 0\n"
            "     - The number of streams whose session did not end normally is 4\n"
            "     - The number of streams the demuxer could not recognize is 1\n"
            "     - The number of streams not decoded is 1 (1 skipped)\n",
            self.output,
        )
        self.assertIn(
            "Decode status report of the 8 streams (built-in reader):\n"
            "     - The number of streams whose decode session ended normally is 1\n"
            "     - The number of streams whose session ended normally but raised a GPU fault is 0\n"
            "     - The number of streams whose session did not end normally is 4\n"
            "     - The number of streams the demuxer could not recognize is 1\n"
            "     - The number of streams not decoded is 2 (1 n/a, 1 skipped)\n",
            self.output,
        )

    def test_clean_sweep_passes(self):
        self.add_streams("pass1.264", "pass2.264")
        self.assertEqual(self.run_sweep(), 0)

    def test_relative_exe(self):
        self.add_streams("pass.264")
        cwd = os.getcwd()
        os.chdir(str(self.tmp))
        try:
            argv_exe, self.exe = self.exe, Path("./videodecode")
            self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 0)
        finally:
            os.chdir(cwd)
            self.exe = argv_exe
        self.assertEqual(self.status("pass.264"), "PASS")

    def test_exclude_file(self):
        self.add_streams("pass.264", "hang.264")
        (self.streams / sc.EXCLUDE_FILE_NAME).write_text(
            "# known hangs\n*hang*   # ring timeout, TICKET-1\n*typo*\n"
        )
        self.assertEqual(self.run_sweep("--timeout", "2"), 0)
        self.assertEqual(self.status("hang.264"), "EXCLUDED")
        self.assertEqual(
            self.results[("ffmpeg", "hang.264")]["detail"], "ring timeout, TICKET-1"
        )
        self.assertIn("exclude pattern *typo* matches no stream", self.output)

        self.assertEqual(self.run_sweep("--timeout", "2", "--no-exclude-file"), 1)
        self.assertEqual(self.status("hang.264"), "HANG")

    def test_missing_exclude_file(self):
        self.add_streams("pass.264")
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 0)
        self.assertIn("WARNING: no exclude file", self.output)
        missing = str(self.tmp / "missing.txt")
        self.assertEqual(self.run_sweep("--exclude-file", missing), 2)

    def test_page_fault_marks_its_decode(self):
        self.add_streams("a_pass.264", "b_pass.264")
        self.kernel[1] = [(PF, "a_pass.264")]
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 1)
        self.assertEqual(self.status("a_pass.264"), "GPU")
        self.assertEqual(self.status("b_pass.264"), "PASS")
        # The session itself ended normally; the report and CSV keep that apart.
        row = self.results[("ffmpeg", "a_pass.264")]
        self.assertEqual(row["session"], "PASS")
        self.assertTrue(row["detail"].startswith("decode ended normally (exit 0); "))
        self.assertIn(
            "     - The number of streams whose decode session ended normally is 1\n"
            "     - The number of streams whose session ended normally but raised a GPU fault is 1\n"
            "     - The number of streams whose session did not end normally is 0\n",
            self.output,
        )
        # The decode's log ends with the final status, matching results.csv.
        log = next(self.tmp.glob("results/*/logs/AvcStability/ffmpeg/a/a_pass.264.log"))
        status_lines = [
            l for l in log.read_text().splitlines() if l.startswith("# stability_check")
        ]
        self.assertEqual(
            status_lines[-1], "# stability_check: GPU (kernel log), was PASS (exit 0)"
        )

    def test_late_fault_marks_the_earlier_decode(self):
        self.add_streams("a_pass.264", "b_pass.264", "c_pass.264")
        self.kernel[2] = [(PF, "a_pass.264")]  # seen only after the next decode
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 1)
        self.assertIn("LATE GPU FAULT", self.output)
        self.assertEqual(self.status("a_pass.264"), "GPU")
        self.assertEqual(self.status("b_pass.264"), "PASS")
        self.assertEqual(self.status("c_pass.264"), "PASS")  # rows after the rewrite

    def test_fault_after_the_last_decode(self):
        self.add_streams("a_pass.264", "b_pass.264")
        self.final_lines = [(PF, "b_pass.264")]
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 1)
        self.assertEqual(self.status("b_pass.264"), "GPU")

    def test_reset_stops_the_sweep(self):
        self.add_streams("a_pass.264", "b_pass.264", "c_pass.264")
        self.kernel[2] = [(TIMEOUT, None)]
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 1)
        self.assertEqual(self.status("b_pass.264"), "GPU")
        self.assertEqual(self.status("c_pass.264"), "NOT RUN")

    def test_pending_reset_stops_and_is_attributed_later(self):
        self.add_streams("a_pass.264", "b_pass.264", "c_pass.264")
        self.kernel[2] = [(TIMEOUT, sc.OWNER_PENDING)]
        self.final_lines = [(TIMEOUT, "b_pass.264")]
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 1)
        self.assertEqual(self.status("a_pass.264"), "PASS")
        self.assertEqual(self.status("b_pass.264"), "GPU")
        self.assertEqual(self.status("c_pass.264"), "NOT RUN")

    def test_stream_name_with_quote_and_comma(self):
        name = 'pass "q",x.264'
        self.add_streams(name)
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg"), 0)
        self.assertEqual(self.status(name), "PASS")

    def test_sigterm_kills_the_running_decode(self):
        # The script runs in a subprocess, with the same stubs, so it can be sent SIGTERM.
        self.add_streams("hang.264")
        runner = self.tmp / "runner.py"
        runner.write_text(
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('stability_check', %r)\n"
            "sc = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(sc)\n"
            "sc.check_rocm = lambda: (True, '')\n"
            "class NoKernelLog(object):\n"
            "    available = False\n"
            "    def mark(self): pass\n"
            "    def poll(self, final=False): return []\n"
            "sc.KernelLog = NoKernelLog\n"
            "sys.argv = ['stability_check.py'] + sys.argv[1:]\n"
            "sys.exit(sc.main())\n" % _spec.origin
        )
        script = subprocess.Popen(
            [
                sys.executable,
                str(runner),
                "--stability-dir",
                str(self.streams),
                "--exe",
                str(self.exe),
                "--demuxer",
                "ffmpeg",
                "--timeout",
                "60",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pid_file = self.pid_dir / "hang.264.pid"
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            time.sleep(0.1)
        decode_pid = int(pid_file.read_text())
        script.send_signal(signal.SIGTERM)
        script.wait(timeout=60)
        for _ in range(50):
            try:
                os.kill(decode_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            os.kill(decode_pid, signal.SIGKILL)
            self.fail("the decode kept running after the script got SIGTERM")

    def test_foreign_reset_fails_even_with_keep_going(self):
        self.add_streams("a_pass.264", "b_pass.264")
        self.kernel[1] = [(TIMEOUT, 999999)]
        self.assertEqual(self.run_sweep("--demuxer", "ffmpeg", "--keep-going"), 1)
        self.assertEqual(self.status("a_pass.264"), "PASS")
        self.assertEqual(self.status("b_pass.264"), "PASS")
        self.assertIn("GPU reset/ring timeout during the sweep", self.output)


if __name__ == "__main__":
    unittest.main()
