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
# stability_check.py -- decode a set of error/corrupted streams with the
# videoDecode sample and check that rocDecode handles them gracefully.
#
# Every stream is decoded in its own process, once per demuxer (the FFmpeg
# demuxer and the built-in bitstream reader). A run passes only if the decode
# session ends normally: the sample reaches its end-of-decode report ("Total
# pictures decoded") and exits without a signal. Everything else fails the gate:
#   CRASH    the process died from a signal (SIGSEGV, SIGABRT, ...), even after
#            the report was printed (e.g. in teardown)
#   ABORTED  the sample exited before the report, e.g. through a decoder exception
#   HANG     the decode did not finish within --timeout and was killed
#   GPU      amdgpu reported a fault, ring timeout or GPU reset in the kernel log
#            while the stream was decoding (Linux only)
# Not failures: SKIPPED (exit 77, codec not supported by this GPU), UNRECOGNIZED
# (the demuxer, FFmpeg or built-in, could not recognize the stream's format or
# codec, typically because of corrupted headers), N/A (container files,
# which the built-in reader cannot read) and EXCLUDED (matched --exclude or the
# exclude file, <stability dir>/stability_exclude.txt).
#
# Streams are located via ROCDECODE_STABILITY_DIR (default
# $HOME/rocDecodeStability), which holds the per-codec subdirectories
# AvcStability, HevcStability, Av1Stability and Vp9Stability. Every file under
# them is a stream. MD5s are not compared: corrupted input has no reference.

import argparse
import csv
import datetime
import fnmatch
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent  # .../test
PROJECT_ROOT = SCRIPT_DIR.parent  # .../rocdecode
IS_WINDOWS = sys.platform == "win32"
if IS_WINDOWS:
    DECODE_EXE = (
        PROJECT_ROOT
        / "samples"
        / "videoDecode"
        / "build"
        / "Release"
        / "videodecode.exe"
    )
else:
    DECODE_EXE = PROJECT_ROOT / "samples" / "videoDecode" / "build" / "videodecode"
_DEFAULT_ROCM = "C:/opt/rocm" if IS_WINDOWS else "/opt/rocm"

# (display name, stream subdirectory, --codec key) in report order
CODECS = [
    ("AVC", "AvcStability", "avc"),
    ("HEVC", "HevcStability", "hevc"),
    ("AV1", "Av1Stability", "av1"),
    ("VP9", "Vp9Stability", "vp9"),
]
# (key, display name, extra videodecode arguments)
DEMUXERS = [
    ("ffmpeg", "FFmpeg demuxer", []),
    ("builtin", "built-in reader", ["-no_ffmpeg_demux"]),
]
# Container formats: the built-in reader only reads elementary streams and IVF.
CONTAINER_EXTS = {".webm", ".mkv", ".mp4", ".mov", ".avi", ".flv", ".ts", ".m2ts"}
# Side files that may sit next to the streams.
IGNORED_EXTS = {".md5", ".txt", ".md", ".csv", ".log", ".json", ".yuv"}
QUICK_PER_FOLDER = 3
# Streams known to hang VCN on a given driver/firmware live in this file in the
# stability dir, so a plain run stays safe on that machine.
EXCLUDE_FILE_NAME = "stability_exclude.txt"

END_OF_DECODE = "info: Total pictures decoded:"
# Printed when the demuxer's probe cannot recognize the stream's format or codec:
# by videoDecode for the built-in reader, by VideoDemuxer for FFmpeg (which then
# carries on, so the decoder later fails on an unknown codec). avformat_open_input
# fails here on a readable file whose format probe failed.
READER_UNRECOGNIZED_RE = re.compile(
    r"Failed to create the bitstream reader|Unsupported stream file type or codec type by the bitstream reader"
)
FFMPEG_UNRECOGNIZED_RE = re.compile(
    r"avformat_open_input failed|avformat_find_stream_info failed|av_find_best_stream failed"
)
SKIP_EXIT_CODE = 77
# amdgpu kernel messages that mean the GPU (VCN) misbehaved. A ring timeout or a
# reset leaves later results meaningless, so those also stop the sweep.
GPU_FAULT_RE = re.compile(
    r"amdgpu.*(page fault|protection fault|timeout|timed out|reset|hang|test failed)|"
    r"\[drm\].*(GPU reset|ring .* timeout)",
    re.I,
)
GPU_FATAL_RE = re.compile(r"timeout|timed out|reset", re.I)
# amdgpu names the faulting process on a line following the fault, e.g.
# "Process videodecode pid 405667 thread videodecod:cs0 pid 405673".
FAULT_OWNER_RE = re.compile(
    r"[Pp]rocess\s+(?:information:\s+process\s+)?\S+\s+pid\s+(\d+)"
)
OWNER_LOOKAHEAD = 3
OWNER_PENDING = -1  # poll(): a reset whose owner line may not be logged yet
KILL_GRACE_SECONDS = 30
# Longer than amdgpu's default 10 s job timeout, so a timeout for the last decode's
# jobs is logged before the final kernel log check.
KERNEL_DRAIN_SECONDS = 12
CSV_HEADER = "codec,demuxer,stream,status,session,detail,seconds\n"
# How a decode session ended, from its exit, for a GPU result's detail.
SESSION_DESCRIPTIONS = {
    "PASS": "decode ended normally",
    "CRASH": "decode crashed",
    "ABORTED": "decode aborted",
    "HANG": "decode hung",
    "SKIPPED": "decode skipped",
    "UNRECOGNIZED": "stream not recognized",
}

FAIL_STATUSES = ("CRASH", "ABORTED", "HANG", "GPU")

GREEN, RED, YELLOW, NC = "\033[0;32m", "\033[0;31m", "\033[0;33m", "\033[0m"


def check_rocm():
    """Verify ROCM_PATH points at a ROCm install (the sample build derives its
    compiler from it). Return (ok, message)."""
    rp = os.environ.get("ROCM_PATH", _DEFAULT_ROCM)
    note = (
        "ROCM_PATH=" + rp
        if os.environ.get("ROCM_PATH")
        else "ROCM_PATH is unset; defaulting to " + _DEFAULT_ROCM
    )
    if IS_WINDOWS:
        if Path(rp).is_dir():
            return True, "Using ROCM_PATH=%s (Windows/MSVC)" % rp
        return False, "ERROR: ROCM_PATH does not exist: %s\n       (%s)" % (rp, note)
    compiler = Path(rp) / "lib" / "llvm" / "bin" / "amdclang++"
    if compiler.is_file() and os.access(str(compiler), os.X_OK):
        return True, "Using ROCM_PATH=%s (amdclang++ found)" % rp
    return False, (
        "ERROR: ROCm toolchain not found at: %s\n       (%s)\n"
        "  Fix: point ROCM_PATH at your ROCm install (the dir containing lib/llvm/bin).\n"
        "       Skills run cmake in a NON-interactive shell that does not source ~/.bashrc,\n"
        "       so set ROCM_PATH in ~/.profile (or export it before launching Claude Code)."
        % (compiler, note)
    )


def report_library(exe):
    """Print which librocdecode the sample loads, since LD_LIBRARY_PATH can shadow
    the freshly installed one."""
    if IS_WINDOWS or not shutil.which("ldd"):
        return
    out = subprocess.run(
        ["ldd", str(exe)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    ).stdout
    for line in out.splitlines():
        if "librocdecode" in line:
            print("librocdecode: " + line.strip())
    if os.environ.get("LD_LIBRARY_PATH"):
        print("LD_LIBRARY_PATH=" + os.environ["LD_LIBRARY_PATH"])


class KernelLog:
    """Reads new amdgpu kernel messages through journalctl (dmesg usually needs root)."""

    def __init__(self):
        self.available = False
        self.seen = set()
        self.pending = set()  # held-back resets already reported as OWNER_PENDING
        if IS_WINDOWS or not shutil.which("journalctl"):
            return
        probe = subprocess.run(
            ["journalctl", "-k", "-n", "1", "--no-pager", "-q"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )
        self.available = probe.returncode == 0 and probe.stdout.strip() != ""
        self.cursor = None
        self.since = None

    def _read(self):
        """Kernel log lines after the mark()ed position."""
        where = (
            ["--after-cursor", self.cursor]
            if self.cursor
            else ["--since", self.since.strftime("%Y-%m-%d %H:%M:%S")]
        )
        return subprocess.run(
            ["journalctl", "-k", "--no-pager", "-q", "-o", "short-precise"] + where,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        ).stdout.splitlines()

    def mark(self):
        """Remember the end of the kernel log, before the first decode, so polls see
        only later entries: a reset logged before the sweep must not fail it."""
        if not self.available:
            return
        out = subprocess.run(
            ["journalctl", "-k", "-n", "0", "-q", "--no-pager", "--show-cursor"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        ).stdout
        for line in out.splitlines():
            if line.startswith("-- cursor: "):
                self.cursor = line[len("-- cursor: ") :].strip()
        if not self.cursor:
            # --since has one-second resolution; ignore what is already logged.
            self.since = datetime.datetime.now()
            self.seen.update(l for l in self._read() if GPU_FAULT_RE.search(l))

    def poll(self, final=False):
        """New amdgpu fault lines logged since mark(), as (line, pid) pairs. PID is the process amdgpu names in the line itself ("... for process
        videodecode pid N ...") or on one of the next lines ("Process videodecode
        pid N"), or None when it names none (e.g. "Starting ... ring reset"). Each
        line is returned once across calls; every poll re-reads from the mark, so
        lines journald stored late are still caught.

        A fault at the end of the snapshot may have its owner line still to come, so
        it is held back for a later poll, which re-reads it with its owner; a reset or
        ring timeout among those is returned at once with pid OWNER_PENDING, so the
        caller can stop. FINAL (the last poll) holds nothing back."""
        if not self.available:
            return []
        lines = self._read()
        faults = []
        for i, l in enumerate(lines):
            if not GPU_FAULT_RE.search(l) or l in self.seen:
                continue
            m = FAULT_OWNER_RE.search(l)
            owner = int(m.group(1)) if m else None
            next_fault = False
            following = lines[i + 1 : i + 1 + OWNER_LOOKAHEAD]
            for nxt in following if owner is None else []:
                if GPU_FAULT_RE.search(nxt):
                    next_fault = True
                    break
                m = FAULT_OWNER_RE.search(nxt)
                if m:
                    owner = int(m.group(1))
                    break
            truncated = len(following) < OWNER_LOOKAHEAD and not next_fault
            if owner is None and truncated and not final:
                if GPU_FATAL_RE.search(l) and l not in self.pending:
                    self.pending.add(l)
                    faults.append((l, OWNER_PENDING))
                continue
            self.seen.add(l)
            faults.append((l, owner))
        return faults


def read_exclude_file(path):
    """(glob, reason) pairs from an exclude file: one glob per line, an optional
    '# reason' after it; blank and comment-only lines are skipped."""
    exclusions = []
    with open(str(path)) as f:
        for line in f:
            pattern, _, reason = line.partition("#")
            pattern = pattern.strip()
            if pattern:
                exclusions.append((pattern, reason.strip()))
    return exclusions


def find_exclusion(stream, stability_dir, exclusions):
    """The first (glob, reason) whose glob matches the stream's file name or its path
    relative to the stability dir (e.g. Av1Stability/ErrorResilience/name.av1)."""
    rel = stream.relative_to(stability_dir).as_posix()
    for pattern, reason in exclusions:
        if fnmatch.fnmatch(stream.name, pattern) or fnmatch.fnmatch(rel, pattern):
            return pattern, reason
    return None


def list_streams(codec_dir, quick):
    """Every stream file under a codec dir, in sorted order. QUICK keeps the first
    few per leaf folder."""
    streams = sorted(
        p
        for p in codec_dir.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() not in IGNORED_EXTS
    )
    if not quick:
        return streams
    kept, per_folder = [], {}
    for p in streams:
        n = per_folder.get(p.parent, 0)
        if n < QUICK_PER_FOLDER:
            kept.append(p)
            per_folder[p.parent] = n + 1
    return kept


def describe_exit(rc):
    if rc is None:
        return "killed"
    if rc < 0:
        try:
            return signal.Signals(-rc).name
        except ValueError:
            return "signal %d" % -rc
    if IS_WINDOWS and rc >= 0xC0000000:
        return "exception 0x%08X" % rc
    return "exit %d" % rc


def is_crash(rc):
    return rc is not None and (rc < 0 or (IS_WINDOWS and rc >= 0xC0000000))


def kill_tree(proc):
    """Kill the decode process (and its process group on POSIX). Return False if it
    does not die, which means it is stuck in the kernel driver."""
    try:
        if IS_WINDOWS:
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=KILL_GRACE_SECONDS)
        return True
    except subprocess.TimeoutExpired:
        return False


def sync_file(f):
    """Flush F to disk. A VCN hang can force a hard reboot, which drops anything
    still in the page cache."""
    f.flush()
    os.fsync(f.fileno())


def run_stream(exe, stream, demux_args, device, mem_type, timeout, log_path):
    """Decode one stream; return (status, detail, seconds, pid, stuck). GPU faults
    are matched to the decode afterwards, from the kernel log."""
    cmd = [str(exe), "-i", str(stream), "-d", str(device)] + demux_args
    if mem_type is not None:
        cmd += ["-m", str(mem_type)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timed_out = stuck = False
    with open(str(log_path), "w") as logf:
        logf.write("$ " + " ".join(cmd) + "\n")
        # On disk before the decode starts, so the stream that wedged the GPU is
        # identifiable after a reboot.
        sync_file(logf)
        kw = {} if IS_WINDOWS else {"start_new_session": True}
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, **kw)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            stuck = not kill_tree(proc)
            rc = proc.returncode
        except KeyboardInterrupt:
            # The decode runs in its own session, so Ctrl-C reaches only this
            # script; kill the decode before exiting rather than leave it unsupervised.
            kill_tree(proc)
            raise
    seconds = time.time() - t0
    with open(str(log_path), errors="replace") as f:
        output = f.read()
    reached_end = END_OF_DECODE in output

    if timed_out:
        status = "HANG"
        detail = "no exit after %ds%s" % (
            timeout,
            ", unkillable (stuck in driver)" if stuck else "",
        )
    elif is_crash(rc):
        status = "CRASH"
        detail = describe_exit(rc) + (
            " after the end-of-decode report" if reached_end else ""
        )
    elif reached_end:
        status, detail = "PASS", describe_exit(rc)
    elif rc == SKIP_EXIT_CODE:
        status, detail = "SKIPPED", "codec not supported on this GPU"
    elif (demux_args and READER_UNRECOGNIZED_RE.search(output)) or (
        not demux_args and FFMPEG_UNRECOGNIZED_RE.search(output)
    ):
        unrecognized_re = (
            READER_UNRECOGNIZED_RE if demux_args else FFMPEG_UNRECOGNIZED_RE
        )
        status, detail = "UNRECOGNIZED", unrecognized_re.search(output).group(0)
    else:
        status, detail = (
            "ABORTED",
            describe_exit(rc) + " before the end-of-decode report",
        )
    with open(str(log_path), "a") as logf:
        logf.write("\n# stability_check: %s (%s), %.1fs\n" % (status, detail, seconds))
        sync_file(logf)
    return status, detail, seconds, proc.pid, stuck


def last_lines(log_path, n=4):
    try:
        with open(str(log_path), errors="replace") as f:
            lines = [
                l.rstrip()
                for l in f
                if l.strip()
                and not l.startswith(("$ ", "# stability_check", "# kernel"))
            ]
    except OSError:
        return []
    return lines[-n:]


def summary_box(rows, overall_ok):
    title = "rocDecode Stability"
    width = max(len(x) for x in [r[0] for r in rows] + ["Overall", title])
    inner = width + 12
    line = lambda l, f, r: l + f * inner + r
    status = {
        "PASSED": (GREEN, "✓ PASSED"),
        "FAILED": (RED, "✗ FAILED"),
        "SKIPPED": (YELLOW, "- SKIPPED"),
        "NOT RUN": (YELLOW, "- NOT RUN"),
    }
    print()
    print(line("╔", "═", "╗"))
    print("║  " + title.ljust(inner - 2) + "║")
    print(line("╠", "═", "╣"))
    for name, st in rows:
        color, lbl = status.get(st, (NC, st))
        pad = inner - len(lbl) - 3
        print("║  %s %s%s%s  ║" % (name.ljust(pad), color, lbl, NC))
    print(line("╠", "═", "╣"))
    color, lbl = (GREEN, "✓ PASSED") if overall_ok else (RED, "✗ FAILED")
    pad = inner - len(lbl) - 3
    print("║  %s %s%s%s  ║" % ("Overall".ljust(pad), color, lbl, NC))
    print(line("╚", "═", "╝"))


def main():
    ap = argparse.ArgumentParser(description="rocDecode error-stream stability check")
    ap.add_argument(
        "--stability-dir",
        default=os.environ.get(
            "ROCDECODE_STABILITY_DIR", str(Path.home() / "rocDecodeStability")
        ),
        help="dir with the per-codec stream subdirs (default: $ROCDECODE_STABILITY_DIR "
        "or $HOME/rocDecodeStability)",
    )
    ap.add_argument(
        "--codec",
        action="append",
        choices=[c[2] for c in CODECS],
        help="only this codec; repeatable (default: all)",
    )
    ap.add_argument(
        "--demuxer",
        choices=["ffmpeg", "builtin", "both"],
        default="both",
        help="demux path(s) to run every stream through (default: both)",
    )
    ap.add_argument(
        "--mem-type",
        type=int,
        choices=range(4),
        default=None,
        help="output surface memory type passed to videodecode as -m (default: the "
        "sample's default, 0)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=int(os.environ.get("ROCDECODE_STABILITY_TIMEOUT", "180")),
        help="seconds before a decode counts as hung and is killed (default: 180)",
    )
    ap.add_argument("--device", type=int, default=0, help="GPU device id (default: 0)")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="fast check: the first %d streams of each leaf subfolder"
        % QUICK_PER_FOLDER,
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="GLOB",
        help="skip streams whose file name, or path relative to the stability dir, "
        "matches GLOB (e.g. '*Main_10bits_055*'); repeatable",
    )
    ap.add_argument(
        "--exclude-file",
        default=None,
        metavar="FILE",
        help="file of GLOBs to skip, one per line with an optional '# reason' "
        "(default: <stability-dir>/%s if it exists)" % EXCLUDE_FILE_NAME,
    )
    ap.add_argument(
        "--no-exclude-file",
        action="store_true",
        help="ignore the exclude file, e.g. to check whether a driver or firmware "
        "update fixed the streams listed in it",
    )
    ap.add_argument(
        "--keep-going",
        action="store_true",
        help="continue after a GPU reset/ring timeout or an unkillable decode "
        "(default: stop, since later results are unreliable)",
    )
    ap.add_argument(
        "--exe",
        default=str(DECODE_EXE),
        help="videodecode executable (default: the sample's build dir)",
    )
    ap.add_argument(
        "--check-rocm",
        action="store_true",
        help="only verify the ROCm toolchain (ROCM_PATH) and exit",
    )
    args = ap.parse_args()

    # Each decode runs in its own session, so a signal to this script doesn't reach it.
    # Turn SIGTERM and SIGHUP into KeyboardInterrupt, which run_stream() handles by
    # killing the running decode, so it isn't left running without its timeout.
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, interrupt)

    ok, msg = check_rocm()
    if not ok:
        print(msg, file=sys.stderr)
        return 2
    print(msg)
    if args.check_rocm:
        return 0

    # Absolute, so "./videodecode" is not looked up on PATH when launched.
    exe = Path(os.path.abspath(os.path.expanduser(args.exe)))
    if not exe.is_file():
        print("ERROR: videodecode not built: %s" % exe, file=sys.stderr)
        print(
            "       Build it first: cmake -S samples/videoDecode -B samples/videoDecode/build"
            " && cmake --build samples/videoDecode/build",
            file=sys.stderr,
        )
        return 2
    stability_dir = Path(os.path.expanduser(args.stability_dir))
    codecs = [c for c in CODECS if not args.codec or c[2] in args.codec]
    demuxers = [d for d in DEMUXERS if args.demuxer in ("both", d[0])]
    plan = []
    for disp, subdir, _ in codecs:
        codec_dir = stability_dir / subdir
        streams = list_streams(codec_dir, args.quick) if codec_dir.is_dir() else []
        plan.append((disp, subdir, codec_dir, streams))
    exclusions = [(pattern, "--exclude") for pattern in args.exclude]
    exclude_file = None
    if not args.no_exclude_file:
        if args.exclude_file:
            exclude_file = Path(os.path.expanduser(args.exclude_file))
            if not exclude_file.is_file():
                print(
                    "ERROR: exclude file not found: %s" % exclude_file, file=sys.stderr
                )
                return 2
        elif (stability_dir / EXCLUDE_FILE_NAME).is_file():
            exclude_file = stability_dir / EXCLUDE_FILE_NAME
    if exclude_file:
        exclusions += read_exclude_file(exclude_file)
    for pattern, _ in exclusions:
        if not any(
            find_exclusion(st, stability_dir, [(pattern, "")])
            for p in plan
            for st in p[3]
        ):
            print(
                YELLOW + "WARNING: exclude pattern %s matches no stream" % pattern + NC
            )
    total_runs = sum(len(p[3]) for p in plan) * len(demuxers)
    if total_runs == 0:
        print(
            "ERROR: no streams found under %s (expected subdirs %s). Set "
            "ROCDECODE_STABILITY_DIR."
            % (stability_dir, ", ".join(c[1] for c in codecs)),
            file=sys.stderr,
        )
        return 2

    results_base = Path(
        os.path.expanduser(
            os.environ.get(
                "ROCDECODE_STABILITY_RESULTS_DIR",
                str(Path.home() / "rocDecode_stability_results"),
            )
        )
    )
    results_base.mkdir(parents=True, exist_ok=True)
    # Suffix the timestamp when another run started in the same second.
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir, n_dup = results_base / stamp, 1
    while True:
        try:
            results_dir.mkdir()
            break
        except FileExistsError:
            results_dir, n_dup = results_base / ("%s_%d" % (stamp, n_dup)), n_dup + 1
    klog = KernelLog()
    print("Streams: %s" % stability_dir)
    print("Results: %s" % results_dir)
    report_library(exe)
    if not klog.available and not IS_WINDOWS:
        print(
            YELLOW
            + "WARNING: cannot read the kernel log with journalctl; VCN faults that "
            "do not crash or hang the decode will go unnoticed." + NC
        )
    print(
        "Mode: %s, demuxer: %s, memory type: %s, timeout: %ds\n"
        % (
            "quick" if args.quick else "full",
            args.demuxer,
            "sample default" if args.mem_type is None else args.mem_type,
            args.timeout,
        )
    )
    if exclude_file:
        print("Exclude file: %s" % exclude_file)
    elif args.no_exclude_file:
        print("Exclude file: ignored (--no-exclude-file)")
    else:
        print(
            YELLOW + "WARNING: no exclude file at %s; every stream runs, and one that "
            "hangs VCN may need a reboot. List known hangers there to skip them."
            % (stability_dir / EXCLUDE_FILE_NAME)
            + NC
        )
    if exclusions:
        print("Excluding: %s\n" % ", ".join(p for p, _ in exclusions))

    t_start = time.time()
    klog.mark()
    # [codec, demux key, stream, status, detail, seconds, log]
    records = []
    pid_records = {}  # decode pid -> its record, to place late kernel messages
    csv_path = results_dir / "results.csv"

    def csv_row(rec):
        disp, dkey, rel, status, detail, secs, _, session = rec
        # The csv module quotes fields that need it, such as a stream name with a comma
        # or a double quote.
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow(
            [disp, dkey, rel, status, session, detail, "%.1f" % secs]
        )
        return buf.getvalue()

    # Each row is written as its stream finishes, so a hard reboot after a VCN
    # hang keeps the results up to that stream.
    csvf = open(str(csv_path), "w")
    csvf.write(CSV_HEADER)
    sync_file(csvf)

    def add(rec):
        if len(rec) == 7:  # not run: the session field repeats the status
            rec = list(rec) + [rec[3]]
        records.append(rec)
        csvf.write(csv_row(rec))
        sync_file(csvf)

    def rewrite_csv():
        """Rewrite every row after a late kernel message changed an earlier result,
        then reopen the CSV for the rows still to come."""
        nonlocal csvf
        csvf.close()
        tmp = csv_path.with_suffix(".tmp")
        with open(str(tmp), "w") as f:
            f.write(CSV_HEADER)
            for rec in records:
                f.write(csv_row(rec))
            sync_file(f)
        os.replace(str(tmp), str(csv_path))
        csvf = open(str(csv_path), "a")

    # Every reset/ring timeout seen, whichever process it names: it fails the run
    # even with --keep-going or when no decode of ours owns it.
    gpu_fatal_lines = []

    def check_kernel_log(current, after_sweep=False):
        """Match new amdgpu fault lines to decodes. A line naming a decode's pid marks
        that decode GPU even if it already finished (amdgpu can report a job timeout
        after the process exits); a line naming no process goes to CURRENT, the
        decode that just ran, and one whose owner is not logged yet (OWNER_PENDING)
        to no decode until a later check. AFTER_SWEEP means the last check, with
        CURRENT already in the CSV.
        Return the first reset/ring timeout line, whoever it names, since it leaves
        later results unreliable."""
        fatal_line = None
        late = False
        changed = []  # (record, its status before the kernel log)
        for line, owner in klog.poll(final=after_sweep):
            # OWNER_PENDING matches no decode, so it only counts toward stopping.
            rec = current if owner is None else pid_records.get(owner)
            if GPU_FATAL_RE.search(line):
                if fatal_line is None:
                    fatal_line = line.strip()
                if line.strip() not in gpu_fatal_lines:
                    gpu_fatal_lines.append(line.strip())
            if rec is None:
                continue
            with open(str(rec[6]), "a") as logf:
                logf.write("# kernel: %s\n" % line)
                sync_file(logf)
            if rec[3] != "GPU":
                changed.append((rec, "%s (%s)" % (rec[3], rec[4])))
                rec[3], rec[4] = "GPU", "%s (%s); %s" % (
                    SESSION_DESCRIPTIONS.get(rec[3], rec[3].lower()),
                    rec[4],
                    line.strip(),
                )
                if after_sweep or rec is not current:
                    late = True
                    print(
                        "\n"
                        + RED
                        + "LATE GPU FAULT: %s %s %s - %s"
                        % (rec[0], rec[1], rec[2], line.strip())
                        + NC
                    )
        # The decode's log already ends with the status from its exit; append the
        # final one so the log agrees with results.csv.
        for rec, was in changed:
            with open(str(rec[6]), "a") as logf:
                logf.write("# stability_check: GPU (kernel log), was %s\n" % was)
                sync_file(logf)
        if late:
            rewrite_csv()
        return fatal_line

    stopped = None
    last_run = None
    n = 0
    for disp, subdir, codec_dir, streams in plan:
        for dkey, dname, dargs in demuxers:
            for stream in streams:
                n += 1
                rel = stream.relative_to(codec_dir)
                tag = "[%*d/%d] %-4s %-7s %s" % (
                    len(str(total_runs)),
                    n,
                    total_runs,
                    disp,
                    dkey,
                    rel,
                )
                exclusion = find_exclusion(stream, stability_dir, exclusions)
                if exclusion:
                    add(
                        (
                            disp,
                            dkey,
                            rel,
                            "EXCLUDED",
                            exclusion[1] or exclusion[0],
                            0.0,
                            None,
                        )
                    )
                    continue
                if stopped:
                    add((disp, dkey, rel, "NOT RUN", stopped, 0.0, None))
                    continue
                if dargs and stream.suffix.lower() in CONTAINER_EXTS:
                    add((disp, dkey, rel, "N/A", "container file", 0.0, None))
                    continue
                log_path = results_dir / "logs" / subdir / dkey / (str(rel) + ".log")
                print(tag + " ... ", end="", flush=True)
                status, detail, secs, pid, stuck = run_stream(
                    exe,
                    stream,
                    dargs,
                    args.device,
                    args.mem_type,
                    args.timeout,
                    log_path,
                )
                # [..., log, session]: session keeps how the process ended when
                # the kernel log later turns the result into GPU.
                rec = [disp, dkey, rel, status, detail, secs, log_path, status]
                pid_records[pid] = rec
                last_run = rec
                fatal_line = check_kernel_log(rec)
                color = (
                    GREEN
                    if rec[3] == "PASS"
                    else (RED if rec[3] in FAIL_STATUSES else YELLOW)
                )
                print(
                    "%s%s%s (%.1fs)%s"
                    % (
                        color,
                        rec[3],
                        NC,
                        secs,
                        "" if rec[3] == "PASS" else " - " + rec[4],
                    )
                )
                add(rec)
                if (fatal_line or stuck) and not args.keep_going:
                    stopped = "sweep stopped after a GPU fault in %s" % rel
                    print(
                        RED + "STOPPING: %s; later results would be unreliable. Check "
                        "`journalctl -k` and reboot if the GPU is wedged."
                        % (fatal_line or "the decode could not be killed")
                        + NC
                    )
    csvf.close()

    # amdgpu reports a job timeout about 10 s after the job was submitted, which can
    # be after the last decode exited; wait for it before reporting. After a stop
    # too, so the fault that stopped the sweep reaches the decode that caused it.
    if klog.available and last_run is not None:
        print(
            "\nWaiting %ds for late kernel messages..." % KERNEL_DRAIN_SECONDS,
            flush=True,
        )
        time.sleep(KERNEL_DRAIN_SECONDS)
        check_kernel_log(last_run, after_sweep=True)

    # Per codec x demuxer summary.
    rows = []
    overall_ok = stopped is None and not gpu_fatal_lines
    for disp, _, _, streams in plan:
        for dkey, dname, _ in demuxers:
            rs = [r for r in records if r[0] == disp and r[1] == dkey]
            counts = {}
            for r in rs:
                counts[r[3]] = counts.get(r[3], 0) + 1
            failed = sum(counts.get(s, 0) for s in FAIL_STATUSES)
            ran = sum(counts.get(s, 0) for s in ("PASS",) + FAIL_STATUSES)
            if not streams:
                rows.append(("%s, %s (no streams)" % (disp, dname), "SKIPPED"))
                continue
            label = "%s, %s (%d/%d ended normally" % (
                disp,
                dname,
                counts.get("PASS", 0),
                ran,
            )
            for s in ("SKIPPED", "UNRECOGNIZED", "N/A", "EXCLUDED", "NOT RUN"):
                if counts.get(s):
                    label += ", %d %s" % (counts[s], s.lower())
            label += ")"
            if failed:
                overall_ok = False
                detail = ", ".join(
                    "%d %s" % (counts[s], s.lower())
                    for s in FAIL_STATUSES
                    if counts.get(s)
                )
                rows.append((label + " - " + detail, "FAILED"))
            elif counts.get("NOT RUN"):
                rows.append((label, "NOT RUN"))
            elif ran == 0:
                rows.append((label, "SKIPPED"))
            else:
                rows.append((label, "PASSED"))

    failures = [r for r in records if r[3] in FAIL_STATUSES]
    if failures:
        print("\nStreams that failed the stability check:")
        for disp, dkey, rel, status, detail, secs, log_path, _ in failures:
            print(
                "  %s%-7s%s %-4s %-7s %s  (%s)"
                % (RED, status, NC, disp, dkey, rel, detail)
            )
            for l in last_lines(log_path):
                print("            | " + l[:160])
            print("            log: %s" % log_path)
    unrecognized = [r for r in records if r[3] == "UNRECOGNIZED"]
    if unrecognized:
        print("\nStreams the demuxer could not recognize (not counted as failures):")
        for disp, dkey, rel, status, detail, secs, _, _ in unrecognized:
            print("  %-4s %-7s %s  (%s)" % (disp, dkey, rel, detail))
    excluded = sorted(
        set((r[0], r[2], r[4]) for r in records if r[3] == "EXCLUDED"), key=str
    )
    if excluded:
        print("\nExcluded streams (not run):")
        for disp, rel, reason in excluded:
            print("  %-4s %s  (%s)" % (disp, rel, reason))

    # Per demuxer, every stream in the set; the lines add up to the total. The
    # unrecognized count shows how the demuxer itself copes with the stream errors.
    for dkey, dname, _ in demuxers:
        rs = [r for r in records if r[1] == dkey]
        count = lambda *statuses: sum(1 for r in rs if r[3] in statuses)
        not_decoded = [
            (count(st), st.lower())
            for st in ("EXCLUDED", "N/A", "SKIPPED", "NOT RUN")
            if count(st)
        ]
        # "Ended normally" rather than "completely decoded": a decoder may skip a
        # bad frame and still end its session normally.
        gpu_after_end = sum(1 for r in rs if r[3] == "GPU" and r[7] == "PASS")
        print("\nDecode status report of the %d streams (%s):" % (len(rs), dname))
        print(
            "     - The number of streams whose decode session ended normally is %d"
            % count("PASS")
        )
        print(
            "     - The number of streams whose session ended normally but raised a "
            "GPU fault is %d" % gpu_after_end
        )
        print(
            "     - The number of streams whose session did not end normally is %d"
            % (count(*FAIL_STATUSES) - gpu_after_end)
        )
        print(
            "     - The number of streams the demuxer could not recognize is %d"
            % count("UNRECOGNIZED")
        )
        if not_decoded:
            print(
                "     - The number of streams not decoded is %d (%s)"
                % (
                    sum(n for n, _ in not_decoded),
                    ", ".join("%d %s" % nd for nd in not_decoded),
                )
            )

    if gpu_fatal_lines:
        rows.append(
            (
                "GPU reset/ring timeout (%d kernel lines)" % len(gpu_fatal_lines),
                "FAILED",
            )
        )
    summary_box(rows, overall_ok)
    if stopped:
        print(RED + "Sweep incomplete: " + stopped + NC)
    if gpu_fatal_lines:
        print(RED + "GPU reset/ring timeout during the sweep:" + NC)
        for l in gpu_fatal_lines[:3]:
            print("  " + l)
    elapsed = int(time.time() - t_start)
    print(
        "Elapsed: %dm %02ds. Results: %s" % (elapsed // 60, elapsed % 60, results_dir)
    )
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
