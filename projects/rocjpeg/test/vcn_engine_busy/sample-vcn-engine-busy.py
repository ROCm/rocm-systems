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

"""Sample per-engine VCN and JPEG occupancy from amd-smi while a decode run is in flight.

Usage
-----
  # sample while a workload runs, stop when it exits
  python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 \
      --out perf/busy.csv -- <path_to_jpegdecodeperf> -i <path_to_jpeg_images> -t 4

  # sample for a fixed duration (run the workload yourself in another shell)
  python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 \
      --duration 30 --out perf/busy-30s.csv

  # sample until a launcher sends SIGTERM to the PID written to perf/busy.pid
  python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 \
      --pidfile perf/busy.pid --out perf/busy.csv

  # check the parser against your amd-smi build before trusting a long run
  python3 sample-vcn-engine-busy.py --rocm-path <path_to_rocm_installation> --gpu 0 --probe

--rocm-path is required; amd-smi is run from <rocm-path>/bin/amd-smi.
--out is optional. Without it the CSV goes to stdout and the workload's own output goes to
stderr, so the two do not mix. Missing directories in the --out path are created, e.g.
perf/ above, and the summary is written next to it as <out>.summary.txt.

Metrics
-------
Only two amd-smi metrics are read: VCN_BUSY for the VCN block and JPEG_BUSY for the JPEG block.
  MI series (MI300X, MI350, MI450, ...): one XCP_0 row per metric with a slot per engine,
        e.g. 4 VCN engines and 32 JPEG cores on MI300X (one row per XCP partition if
        amd-smi lists several).
  Navi: VCN_BUSY is a single device-wide value (on Navi3x, the busier of its two VCN
        instances), reported as engine 0. It includes JPEG decoding too (a rocJPEG-only run
        reads 100%), so video and JPEG work cannot be told apart. Navi has no JPEG_BUSY.
A metric that amd-smi does not print, or prints only as N/A, is left out of the CSV and the
summary. If neither metric has a value, there is nothing to sample.

Output
------
CSV: t_rel,xcp,block,engine,busy          one row per engine per sample
     The xcp column appears only when amd-smi reports XCP partitions (MI). On Navi the header
     is t_rel,block,engine,busy and each value covers the whole GPU.
Summary to stderr and to <out>.summary.txt: a header with the sample count, achieved rate,
steady window and engaged threshold; then per block (and per XCP on partitioned GPUs):
engines engaged, mean busy of engaged engines, peak, and each engine's mean. A JPEG row that
spans several VCNs also gets a per-VCN breakdown. Unless --cores-per-vcn is given, the JPEG
cores per VCN are worked out from the JPEG and VCN engine counts, and only when both rows have
readings from slot 0 with no gaps.
With --out, the summary is also written as JSON to <out>.summary.json, with full-precision
values, for tools such as rocjpeg_benchmark.py (see json_summary).

Exit status: 0 on success, 1 if no sample had a value, 2 for a usage or setup error or a
--probe that finds nothing to sample. If the workload fails, the script exits with the
workload's own exit code (128 + N if signal N killed it), after writing the CSV and summary.

"engaged" means the engine's mean over the steady window exceeds --engaged-threshold.
The steady window discards --warmup fraction at each end, so process start-up and teardown
do not drag the mean down. --warmup must be at least 0 and less than 0.5. If no sample falls
inside the window, all samples are used and the summary says so.
"""

import argparse
import json
import os
import signal
import re
import subprocess
import sys
import time

# The amd-smi metric each block is read from, and nothing else: a GPU that does not report
# one of them (Navi has no JPEG_BUSY) gets nothing for that block.
METRICS = {"VCN_BUSY": "VCN", "JPEG_BUSY": "JPEG"}

# ---------------------------------------------------------------- parsing
#
# amd-smi prints VCN_BUSY / JPEG_BUSY in one of two layouts:
#
#   MI series: one XCP_0 row per metric, one slot per engine (MI300X: 4 VCN, 32 JPEG cores)
#       VCN_BUSY:
#           XCP_0: [37 %, 0 %, 0 %, 0 %]
#       JPEG_BUSY:
#           XCP_0: [12 %, 0 %, 0 %, ..., 0 %]
#
#   Navi: a single value for the whole GPU, and no JPEG_BUSY
#       VCN_BUSY: 37 %
#
# On a partitioned GPU some amd-smi builds print one row per XCP partition (XCP_0, XCP_1,
# ...); each row then becomes its own group. Both parsers below return
# {(xcp, metric): [value, ...]}, with xcp None for a whole-GPU value, which becomes an
# array of one slot. An N/A slot (no engine behind it, or no reading) becomes None.

# "XCP_3: [0 %, 12 %, ...]" -> the partition number and the text inside the brackets.
XCP_RE = re.compile(r"XCP_(\d+)\s*:\s*\[([^\]]*)\]")
# "[0 %, 12 %, ...]" with no XCP label -> the text inside the brackets.
BARE_LIST_RE = re.compile(r"\[([^\]]*)\]")
# VCN_BUSY or JPEG_BUSY as a whole word, not part of a longer key.
BLOCK_RE = re.compile(r"\b(%s)\b" % "|".join(METRICS))
# Any "KEY:" at the start of a line. Inside a metric's scope, a key other than XCP_n
# starts the next field, which ends that scope.
KEY_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*:")


def _num(x):
    """One amd-smi value -> float, or None for N/A. Text gives "12 %"; --json gives
    {"value": 12, "unit": "%"} or "N/A"."""
    if isinstance(x, dict):
        x = x.get("value")
    if isinstance(x, (int, float)):
        return float(x)
    tok = "" if x is None else str(x).strip().replace("%", "").strip()
    if not tok or tok.upper() in ("N/A", "NA", "NONE", "NULL"):
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def _nums(s):
    """Text inside "[...]" -> one _num per comma-separated slot."""
    return [_num(tok) for tok in s.split(",")]


def _mean(xs):
    """Arithmetic mean. statistics.fmean needs Python 3.8; this script supports 3.6."""
    return sum(xs) / len(xs)


def parse_text(text):
    """Return {(xcp, metric): [busy, ...]} from amd-smi human-readable output, where
    metric is VCN_BUSY or JPEG_BUSY. xcp is None for a value amd-smi prints without an
    XCP label (Navi's "VCN_BUSY: 37 %"): it covers the whole GPU, not a partition."""
    # A line-by-line state machine. `current` is the metric that the following lines
    # belong to: set by a metric key line, cleared by a single value or bare list on that
    # line, or by the next key.
    result = {}
    current = None
    for line in text.splitlines():
        m = BLOCK_RE.search(line)
        if m:
            # A metric key line: "VCN_BUSY:" with XCP_n rows below it (MI), or the value
            # on the same line: "VCN_BUSY: 37 %" (Navi).
            current = m.group(1)
            # Older layouts, kept so that what the original parser accepted still parses:
            # XCP arrays on the key line itself ("VCN_BUSY: XCP_0: [..] XCP_1: [..]") ...
            for xm in XCP_RE.finditer(line):
                result[(int(xm.group(1)), current)] = _nums(xm.group(2))
            if XCP_RE.search(line):
                continue
            # ... or a bare list with no XCP label ("VCN_BUSY: [37 %, N/A]"), read as one
            # whole-GPU array.
            tail = line[m.end():]
            bm = BARE_LIST_RE.search(tail)
            if bm:
                result[(None, current)] = _nums(bm.group(1))
                current = None
            elif tail.strip(" \t:"):
                # A single value, e.g. Navi's device-wide "VCN_BUSY: 37 %": a whole-GPU
                # array of one slot. Nothing follows it, so it must not claim the next
                # line's list.
                result[(None, current)] = [_num(tail.strip(" \t:"))]
                current = None
            continue
        if current:
            # A line below a metric key: one of its XCP_n arrays, a bare list, or the
            # next field.
            km = KEY_RE.match(line)
            if km and not km.group(1).startswith("XCP_"):
                # A sibling key ends the current block's scope; its list is not ours.
                current = None
                continue
            # "XCP_n: [...]": partition n's array. The scope stays open for the next XCP.
            for xm in XCP_RE.finditer(line):
                result[(int(xm.group(1)), current)] = _nums(xm.group(2))
            if XCP_RE.search(line):
                continue
            # Older layout: a bare list on its own line, no XCP label (one whole-GPU array).
            bm = BARE_LIST_RE.search(line)
            if bm and "XCP" not in line:
                result[(None, current)] = _nums(bm.group(1))
                current = None
    return result


def _walk_json(node, out, xcp=None):
    """Find vcn_busy / jpeg_busy anywhere in amd-smi --json output and store them as
    {(xcp, metric): [busy, ...]}; xcp is None for a value no xcp_N key encloses (a
    whole-GPU value, as in parse_text)."""
    if isinstance(node, dict):
        for k, v in node.items():
            lk = str(k).lower()
            # An "xcp_N" key: everything below it belongs to partition N.
            m = re.fullmatch(r"xcp_?(\d+)", lk)
            if m:
                _walk_json(v, out, int(m.group(1)))
                continue
            # vcn_busy or jpeg_busy, in one of three shapes.
            if lk.upper() in METRICS:
                metric = lk.upper()
                if isinstance(v, list):
                    # A plain list (older layouts): one whole-GPU array.
                    out[(xcp, metric)] = [_num(x) for x in v]
                elif isinstance(v, dict) and "value" not in v:
                    # {"xcp_0": [...]} (MI; more xcp_N keys if amd-smi lists several
                    # partitions): one array per XCP.
                    for kk, vv in v.items():
                        mm = re.fullmatch(r"xcp_?(\d+)", str(kk).lower())
                        idx = int(mm.group(1)) if mm else xcp
                        if isinstance(vv, list):
                            out[(idx, metric)] = [_num(x) for x in vv]
                else:
                    # A single value: {"value": 37, "unit": "%"} (Navi's vcn_busy), or
                    # "N/A" on a GPU without the metric. A whole-GPU array of one slot.
                    out[(xcp, metric)] = [_num(v)]
                continue
            # Any other key: keep searching below it.
            _walk_json(v, out, xcp)
    elif isinstance(node, list):
        # Lists, e.g. "gpu_data": [{...}, ...]: search every item.
        for v in node:
            _walk_json(v, out, xcp)


def parse_json(text):
    """amd-smi --json output -> {(xcp, metric): [value, ...]}; {} if it is not valid JSON
    or holds neither metric (e.g. amd-smi's {"error": ...} object), and read_once then
    tries the text parser."""
    try:
        data = json.loads(text)
    except Exception:
        return {}
    out = {}
    _walk_json(data, out)
    return out


# ---------------------------------------------------------------- blocks and labels

def select_blocks(raw):
    """parse_text/parse_json output -> {(xcp, block): [busy, ...]}, block being VCN or JPEG.

    A metric is kept only if at least one of its slots holds a number. One that amd-smi
    did not print, or printed only as N/A, is dropped, so nothing about its block reaches
    the CSV or the summary."""
    vals = {}
    for metric, block in METRICS.items():
        # This metric's arrays across all XCPs, kept if any slot holds a number.
        groups = {xcp: arr for (xcp, mt), arr in raw.items() if mt == metric}
        if any(v is not None for arr in groups.values() for v in arr):
            for xcp, arr in groups.items():
                vals[(xcp, block)] = arr
    return vals


def _order(key):
    """Sort key for (xcp, block): whole-GPU groups (xcp None) first, then by XCP."""
    return (-1 if key[0] is None else key[0], key[1])


def _label(xcp, block):
    """'XCP_3 VCN  ' for one partition's array; just 'VCN  ' when amd-smi gave no XCP."""
    return ("" if xcp is None else "XCP_%d " % xcp) + "%-5s" % block


def json_summary(path, summary):
    """Write the summary dict to path as JSON. With samples, it holds:
      samples, span_s, achieved_hz (null with one sample), requested_hz
      steady_window_s   [start, end], or null when no sample fell inside it and all were used
      steady_samples    samples the means below are taken over
      engaged_threshold
      groups            one per (xcp, block), as in the text summary:
          xcp (null without XCP partitions), block (VCN or JPEG), engines, engaged,
          mean_busy (all engines), mean_busy_engaged (0 with none engaged), peak,
          engine_means {"<slot>": mean}, and for a JPEG row folded into per-VCN slices:
          vcns [{vcn, first_core, last_core, cores, engaged, mean_busy_engaged}] and
          vcns_reached [vcn, ...]; both null for a row that is not folded.
    Without samples it holds only samples (0) and error, the reason."""
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")


# ---------------------------------------------------------------- sampling

def smi_cmd(smi, gpu, use_json, sudo=False):
    """The amd-smi command for one sample: "amd-smi metric -g <gpu> --usage [--json]".
    --usage limits amd-smi to the usage section, which holds VCN_BUSY and JPEG_BUSY;
    without it every sample also reads power, clocks, temperatures, ECC counters and the
    rest, only to be discarded. With --sudo it runs under "sudo -n", which never prompts:
    without passwordless sudo it fails, and that shows up as the sample's error."""
    return ((["sudo", "-n"] if sudo else []) + [smi, "metric", "-g", str(gpu), "--usage"]
            + (["--json"] if use_json else []))


def _dump(path, cmd, returncode, stdout, stderr):
    """Save a failed amd-smi call to path for diagnosis; best effort, and none without path."""
    if not path:
        return
    try:
        with open(path, "w") as f:
            f.write("cmd: %s\nreturncode: %s\n--- stdout ---\n%s\n--- stderr ---\n%s\n"
                    % (" ".join(cmd), returncode, stdout, stderr))
    except Exception:
        pass


def read_once(smi, gpu, use_json, sudo=False, debug_dump=None):
    """One amd-smi sample -> ({(xcp, block): [busy, ...]}, error)."""
    cmd = smi_cmd(smi, gpu, use_json, sudo)
    try:
        # PIPE and universal_newlines rather than capture_output/text, which need 3.7.
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=10)
    except Exception as e:
        # amd-smi could not start or ran past 10 s: this sample fails, the run goes on.
        _dump(debug_dump, cmd, "none (%s)" % e, "", "")
        return {}, "amd-smi failed: %s" % e
    # Parse (JSON first when --json was given, the text parser as fallback), then keep
    # the metrics that have values.
    text = r.stdout or ""
    raw = parse_json(text) if use_json else {}
    if not raw:
        raw = parse_text(text)
    vals = select_blocks(raw)
    if vals:
        return vals, None
    # Nothing usable. Keep the evidence -- under load amd-smi may be writing to stderr, or
    # emitting a different shape, and guessing about that from an empty CSV is hopeless.
    _dump(debug_dump, cmd, r.returncode, text, r.stderr or "")
    err = (r.stderr or "").strip()
    # The command failed. amd-smi prints its own errors (e.g. a --gpu that does not exist)
    # on stdout -- as {"error": ...} with --json -- and exits non-zero.
    if r.returncode != 0:
        lines = err.splitlines() or text.strip().splitlines()
        msg = lines[0][:200] if lines else "no message"
        try:
            msg = json.loads(text)["error"]
        except Exception:
            pass
        return {}, "amd-smi%s exited with code %d: %s" % (
            " (via sudo -n)" if sudo else "", r.returncode, msg)
    # The command succeeded but gave nothing usable: say why, as precisely as possible.
    if raw:
        why = "%s present but every value is N/A" % "/".join(sorted(set(mt for _, mt in raw)))
    elif err:
        why = err.splitlines()[0][:200]
    elif not text.strip():
        why = "empty stdout"
    elif re.search(r"(?i)\b(vcn|jpeg)_busy\b", text):
        why = "present, but in a layout this script does not recognise"
    else:
        why = "neither is reported for this GPU"
    return {}, "no %s values in amd-smi output (%s)" % ("/".join(METRICS), why)


# ---------------------------------------------------------------- main

def main():
    """Parse the options, then either probe once (--probe) or sample until the workload
    exits, --duration ends or a stop signal arrives, streaming the CSV, and finish with
    the summary."""
    # --- command line
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0",
                    help="the one GPU to sample, as amd-smi -g takes it (default 0; not "
                         "'all')")
    ap.add_argument("--interval", type=float, default=0.2,
                    help="seconds between samples (default 0.2; amd-smi start-up cost "
                         "usually makes anything under ~0.1 unachievable)")
    ap.add_argument("--duration", type=float, default=None,
                    help="stop sampling after this many seconds; needed without a workload "
                         "command or --pidfile, optional with them (sampling then stops at "
                         "whichever comes first)")
    ap.add_argument("--out", default=None,
                    help="CSV path; missing directories are created, and the summary is "
                         "written next to it as <out>.summary.txt and <out>.summary.json "
                         "(default: CSV to stdout, with the workload's output sent to stderr)")
    ap.add_argument("--rocm-path", required=True,
                    help="ROCm install prefix; amd-smi is run from <rocm-path>/bin/amd-smi "
                         "(e.g. /opt/rocm)")
    ap.add_argument("--json", dest="use_json", action="store_true",
                    help="ask amd-smi for JSON (more robust if your build supports it)")
    ap.add_argument("--warmup", type=float, default=0.15,
                    help="fraction of the run discarded at each end before averaging, at "
                         "least 0 and less than 0.5 (default 0.15)")
    ap.add_argument("--engaged-threshold", type=float, default=1.0,
                    help="an engine counts as engaged if its window mean exceeds this "
                         "percentage (default 1.0)")
    ap.add_argument("--cores-per-vcn", type=int, default=None,
                    help="JPEG cores per VCN, used to fold each JPEG_BUSY row into "
                         "per-VCN slices. By default it is worked out for each XCP from "
                         "its JPEG and VCN engine counts (8 on MI300/MI325/MI308, 10 on "
                         "MI350/MI400), when both rows have readings from slot 0 with no "
                         "gaps; 0 turns the per-VCN breakdown off")
    ap.add_argument("--pidfile", default=None,
                    help="write this process's PID here at startup, so a launcher that "
                         "fully detached us can still find and stop us with SIGTERM; without "
                         "a workload or --duration, sampling runs until then")
    ap.add_argument("--sudo", action="store_true",
                    help="run amd-smi under sudo -n (needed on some builds once a "
                         "workload holds the device)")
    ap.add_argument("--probe", action="store_true",
                    help="take one sample, print what was parsed, and exit")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- followed by the workload to run while sampling")
    a = ap.parse_args()

    # --- amd-smi is <rocm-path>/bin/amd-smi. Check it now, so a wrong --rocm-path fails
    # once with a clear message instead of on every sample.
    smi = os.path.abspath(os.path.join(os.path.expanduser(a.rocm_path), "bin", "amd-smi"))
    if not (os.path.isfile(smi) and os.access(smi, os.X_OK)):
        print("amd-smi not found or not executable at %s (check --rocm-path)" % smi,
              file=sys.stderr)
        return 2

    # --- one GPU only: with "all", amd-smi prints every GPU and their values would merge.
    if str(a.gpu).strip().lower() == "all":
        print("--gpu takes a single GPU; 'all' would merge every GPU's values", file=sys.stderr)
        return 2

    # --- --warmup is discarded at each end of the run, so 0.5 or more would leave no
    # steady window at all, and a negative value would widen it past the run.
    if not 0.0 <= a.warmup < 0.5:
        print("--warmup must be at least 0 and less than 0.5, since that fraction of the run "
              "is discarded at each end (got %s)" % a.warmup, file=sys.stderr)
        return 2

    # --- --probe: take one sample, print what was parsed, and exit. Use it to check the
    # parser against an amd-smi build before trusting a long run. With --out, a sample with
    # nothing usable also writes amd-smi's raw output to <out>.amdsmi-dump.txt (if that
    # directory exists).
    if a.probe:
        vals, err = read_once(smi, a.gpu, a.use_json, a.sudo,
                              debug_dump=(a.out + ".amdsmi-dump.txt") if a.out else None)
        if err:
            # Nothing usable: say why, and print the command whose output explains it.
            print("nothing to sample: %s" % err, file=sys.stderr)
            print("\nTo see what amd-smi reports, run:\n  %s | head -60"
                  % " ".join(smi_cmd(smi, a.gpu, a.use_json, a.sudo)), file=sys.stderr)
            return 2
        # First line: how many XCP partitions amd-smi reported (Navi reports none).
        xcps = sorted(set(x for x, _ in vals if x is not None))
        if xcps:
            print("parsed OK -- %d XCP partition%s:" % (len(xcps), "" if len(xcps) == 1 else "s"))
        else:
            print("parsed OK:")
        for (xcp, block) in sorted(vals, key=_order):
            # amd-smi pads each array to a fixed width with N/A. Only slots holding a value
            # are engines, the same rule the CSV and summary use; list them by slot index.
            eng = [(i, x) for i, x in enumerate(vals[(xcp, block)]) if x is not None]
            print("  %s %2d %-7s  %s"
                  % (_label(xcp, block), len(eng), "engine" if len(eng) == 1 else "engines",
                     ", ".join("%d:%g%%" % e for e in eng) or "-"))
        return 0

    # --- workload: everything after the first "--"; any later "--" belongs to the workload
    # (e.g. a profiler wrapping an app). Sampling ends when the workload exits, when
    # --duration is reached, or on a stop signal, whichever comes first, so a workload,
    # --duration or a --pidfile for a launcher to read the PID to signal from is needed.
    workload = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not workload and a.duration is None and not a.pidfile:
        print("supply a workload command after --, --duration, or --pidfile for a launcher "
              "that stops sampling with SIGTERM", file=sys.stderr)
        return 2

    # --- output file. Open --out before the workload starts, so a bad path fails here
    # with a message rather than after the workload is already running with nothing
    # sampling it. Missing directories are created. The file is opened without truncating
    # and only emptied once the workload has started, so a typo in the workload command
    # keeps an earlier CSV.
    sink, out_new = sys.stdout, False
    if a.out:
        out_new = not os.path.exists(a.out)
        try:
            out_dir = os.path.dirname(os.path.abspath(a.out))
            if not os.path.isdir(out_dir):
                os.makedirs(out_dir)
                print("created directory %s" % out_dir, file=sys.stderr)
            sink = open(a.out, "a", buffering=1)
        except OSError as e:
            print("cannot write --out %s (%s)" % (a.out, e), file=sys.stderr)
            return 2

    # --- stop signals: SIGTERM (kill) and SIGINT (Ctrl-C) only set a flag. The loop sees
    # it before the next sample and stops; the script then waits for an attached workload
    # and prints the summary, so a stopped run still reports what it collected. Installed
    # before the pidfile is written, so a launcher that signals as soon as it reads the PID
    # cannot kill the sampler outright.
    stop = {"now": False}
    def _term(signum, frame):
        stop["now"] = True
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _term)
        except Exception:
            pass

    # --- pidfile: lets a launcher that detached this process find it and send SIGTERM to
    # end sampling (see the stop signals above).
    if a.pidfile:
        try:
            with open(a.pidfile, "w") as f:
                f.write("%d\n" % os.getpid())
        except Exception as e:
            if not workload and a.duration is None:
                # The PID is the only way to stop a run without a workload or --duration: without
                # it, sampling would never end. Stop before it starts, as when a workload cannot
                # start below.
                print("cannot write pidfile %s (%s)" % (a.pidfile, e), file=sys.stderr)
                if a.out:
                    sink.close()
                    if out_new:
                        os.remove(a.out)
                return 2
            print("warning: could not write pidfile %s: %s" % (a.pidfile, e), file=sys.stderr)

    # --- start the workload. If it cannot start, say so and remove the CSV this run
    # created; an existing CSV was opened without truncating and is left as it was.
    proc = None
    if workload:
        try:
            # Without --out the CSV goes to stdout, so send the workload's own output to
            # stderr; otherwise its messages would end up inside the CSV.
            proc = subprocess.Popen(workload, stdout=None if a.out else sys.stderr)
        except OSError as e:
            print("cannot start %s (%s)" % (workload[0], e), file=sys.stderr)
            if a.out:
                sink.close()
                if out_new:
                    os.remove(a.out)
            return 2

    # --- CSV stream.
    # Stream samples to disk as they are taken. An earlier version accumulated in memory
    # and wrote at the end, so a sampler that was killed -- which is the normal way a
    # sampler ends -- left a zero-byte file and no data at all. Never again: every sample
    # is flushed, so whatever was captured before the kill survives.
    # The header goes out with the first sample that has values, since only then is it
    # known whether amd-smi reports XCP partitions: MI gets an xcp column, Navi none.
    # rows keeps every value in memory as well, for the summary.
    rows = []
    if a.out:
        sink.truncate(0)  # the workload is running: now replace any earlier contents
    csv_xcp = None  # whether the CSV has an xcp column; None until the header is written

    # --- sampling loop: one amd-smi call per --interval until the workload exits,
    # --duration is reached, or a stop signal arrives. CSV t_rel is seconds since t0.
    t0 = time.time()
    warned = False  # only the first failed sample is reported
    last_err = None  # why the latest failed sample failed, for the final message
    dump = (a.out + ".amdsmi-dump.txt") if a.out else None  # raw output of a failed sample
    try:
        while not stop["now"]:
            now = time.time()
            if a.duration is not None and now - t0 >= a.duration:
                break
            if proc is not None and proc.poll() is not None:
                break  # the workload has exited
            vals, err = read_once(smi, a.gpu, a.use_json, a.sudo, debug_dump=dump)
            last_err = err or last_err
            # Report only the first failed sample. read_once rewrites the dump on every
            # failure, so the file holds the latest bad output.
            if err and not warned:
                print("warning: %s" % err, file=sys.stderr)
                if dump:
                    print("warning: raw amd-smi output saved to %s" % dump, file=sys.stderr)
                warned = True
            # First sample with values: write the header, with an xcp column only if
            # amd-smi reported XCP partitions.
            if vals and csv_xcp is None:
                csv_xcp = any(x is not None for x, _ in vals)
                sink.write("t_rel,xcp,block,engine,busy\n" if csv_xcp
                           else "t_rel,block,engine,busy\n")
            # One row per engine slot holding a value (N/A slots are not engines), flushed
            # after every sample so even a kill -9 keeps what was written, on stdout too.
            for (xcp, block), arr in vals.items():
                for i, v in enumerate(arr):
                    if v is not None:
                        rows.append((now - t0, xcp, block, i, v))
                        if csv_xcp:
                            sink.write("%.3f,%s,%s,%d,%.1f\n"
                                       % (now - t0, "" if xcp is None else xcp, block, i, v))
                        else:
                            sink.write("%.3f,%s,%d,%.1f\n" % (now - t0, block, i, v))
            sink.flush()
            # Wait out the rest of --interval, in naps of at most 0.5 s so that the
            # workload exiting, the end of --duration or a stop signal is noticed within
            # 0.5 s rather than only at the next sample.
            deadline = now + a.interval
            while not stop["now"]:
                left = deadline - time.time()
                if left <= 0:
                    break
                if proc is not None and proc.poll() is not None:
                    break
                if a.duration is not None and time.time() - t0 >= a.duration:
                    break
                time.sleep(min(left, 0.5))
    except KeyboardInterrupt:
        pass  # reached only if the SIGINT handler above could not be installed
    finally:
        if csv_xcp is None:
            sink.write("t_rel,block,engine,busy\n")  # no sample had values: header only
        if a.out:
            sink.close()
        # Sampling can stop before the workload does (--duration or a stop signal). Wait
        # for it to finish rather than leave it running unattended; the summary follows.
        # Stop signals only set the flag, so it is the workload exiting that ends this
        # wait (Ctrl-C in a terminal reaches the workload as well).
        if proc is not None and proc.poll() is None:
            proc.wait()

    # --- workload exit status. A workload that failed makes this script fail as well,
    # with the workload's own exit code (128 + N if signal N killed it, as shells report
    # it), so a launcher or CI job notices a failed decode even though sampling worked.
    # The CSV and summary are still written first.
    failed = None
    if proc is not None and proc.returncode:
        rc = proc.returncode
        failed = ((128 - rc, "workload was killed by signal %d" % -rc) if rc < 0
                  else (rc, "workload exited with code %d" % rc))

    # --- summary. No rows means no sample had a value: say why, and replace an earlier
    # run's <out>.summary.txt so it cannot pass for this run's result.
    if not rows:
        msg = "no samples collected: %s" % (last_err or "the run ended before the first sample")
        print(msg, file=sys.stderr)
        if a.out:
            with open(a.out + ".summary.txt", "w") as f:
                f.write(msg + "\n")
            json_summary(a.out + ".summary.json", {"samples": 0, "error": msg})
        if failed:
            print("warning: %s" % failed[1], file=sys.stderr)
            return failed[0]
        return 1

    # span is the time of the last sample. Rows from one sample share t_rel, so the
    # distinct t_rel values are the samples; the achieved rate is the number of intervals
    # between the first and the last of them over the time they span.
    span = rows[-1][0]
    ticks = sorted(set(r[0] for r in rows))
    gap = ticks[-1] - ticks[0]
    achieved = "%.1f Hz" % ((len(ticks) - 1) / gap) if gap > 0 else "n/a"

    # --- steady-state window: drop --warmup of the run at each end so start-up and
    # teardown don't drag the means down. If no sample falls inside the window, all samples
    # are used, and the summary says so rather than show the empty window.
    lo, hi = span * a.warmup, span * (1.0 - a.warmup)
    steady = [r for r in rows if lo <= r[0] <= hi]
    if steady:
        window = ("steady window %.1f-%.1f s, discarding %.0f%% at each end"
                  % (lo, hi, a.warmup * 100))
    else:
        steady = rows
        window = ("steady window empty after discarding %.0f%% at each end: using all samples"
                  % (a.warmup * 100))

    # The same summary for <out>.summary.json (see json_summary); groups are added below.
    data = {
        "samples": len(ticks),
        "span_s": span,
        "achieved_hz": (len(ticks) - 1) / gap if gap > 0 else None,
        "requested_hz": 1.0 / a.interval if a.interval else None,
        "steady_window_s": [lo, hi] if steady is not rows else None,
        "steady_samples": len(set(r[0] for r in steady)),
        "engaged_threshold": a.engaged_threshold,
        "groups": [],
    }

    # Group the steady-window values by (xcp, block), then by engine slot.
    per = {}
    for t, xcp, block, eng, v in steady:
        per.setdefault((xcp, block), {}).setdefault(eng, []).append(v)

    # Header lines: sample count and rate, the steady window, the engaged threshold.
    out = []
    out.append("samples %d over %.1f s  (%s achieved, %.1f Hz requested)"
               % (len(ticks), span, achieved, 1.0 / a.interval if a.interval else 0))
    out.append(window)
    out.append("engaged threshold: mean busy > %.1f%%" % a.engaged_threshold)
    out.append("")
    # Per group: each engine's mean over the steady window. An engine is engaged when its
    # mean exceeds --engaged-threshold; "mean busy of engaged" averages only those, and
    # peak is the highest single value in the window.
    for (xcp, block) in sorted(per, key=_order):
        eng = per[(xcp, block)]
        means = {i: _mean(v) for i, v in sorted(eng.items())}
        engaged = [i for i, m in means.items() if m > a.engaged_threshold]
        peak = max((max(v) for v in eng.values()), default=0.0)
        occ = _mean([means[i] for i in engaged]) if engaged else 0.0
        out.append("%s  %d of %d engaged   mean busy of engaged %.0f%%   peak %.0f%%"
                   % (_label(xcp, block), len(engaged), len(means), occ, peak))
        out.append("         per-engine mean: "
                   + ", ".join("%d:%.0f%%" % (i, means[i]) for i in sorted(means)))
        group = {"xcp": xcp, "block": block, "engines": len(means), "engaged": len(engaged),
                 "mean_busy": _mean(list(means.values())), "mean_busy_engaged": occ,
                 "peak": peak, "engine_means": {str(i): means[i] for i in sorted(means)},
                 "vcns": None, "vcns_reached": None}
        data["groups"].append(group)

        # Fold a JPEG row into per-VCN slices. The single XCP_0 row of an unpartitioned MI
        # GPU lists every JPEG core, VCN by VCN (MI300X: 4 VCNs x 8 cores), so which slice
        # lights up shows which VCN the work reached -- a device-to-engine binding no
        # interface reports directly. A partitioned GPU's rows each number their own cores
        # from 0, so there "VCN k" is the partition's k-th VCN. Only rows whose cores span
        # more than one VCN are folded.
        n = 0
        if block == "JPEG":
            n = a.cores_per_vcn
            if n is None:
                # Not given: this XCP's JPEG engines per VCN engine, e.g. 32 / 4 = 8 on
                # MI300X. Only when both rows have readings from slot 0 with no gaps (an
                # N/A slot inside a row would give the wrong ratio) and the counts divide
                # exactly; otherwise there is no breakdown.
                vcn = per.get((xcp, "VCN"), {})
                n = 0
                if (vcn and sorted(means) == list(range(len(means)))
                        and sorted(vcn) == list(range(len(vcn)))
                        and len(means) % len(vcn) == 0):
                    n = len(means) // len(vcn)
        # Core i belongs to VCN i // n, by its slot index rather than its position among
        # the cores with values, so an N/A core leaves a gap instead of shifting the
        # cores after it into the wrong VCN. A VCN with no core holding a value is left out.
        groups = {}
        if n > 0:
            for i in sorted(means):
                groups.setdefault(i // n, []).append(i)
        if len(groups) > 1:
            parts = []
            active = []  # VCNs with at least one engaged core: the ones this run reached
            group["vcns"] = []
            # Each VCN's cores: how many are engaged, and their mean busy.
            for v in sorted(groups):
                idx = groups[v]
                eng = [i for i in idx if means[i] > a.engaged_threshold]
                if eng:
                    active.append(v)
                mb = _mean([means[i] for i in eng]) if eng else 0.0
                parts.append("VCN%d cores %d-%d: %d/%d engaged, %.0f%%"
                             % (v, idx[0], idx[-1], len(eng), len(idx), mb))
                group["vcns"].append({"vcn": v, "first_core": idx[0], "last_core": idx[-1],
                                      "cores": len(idx), "engaged": len(eng),
                                      "mean_busy_engaged": mb})
            group["vcns_reached"] = active
            out.append("         by VCN -> " + "  |  ".join(parts))
            out.append("         VCNs reached: %s (%d of %d)"
                       % (",".join(str(v) for v in active) or "none", len(active),
                          len(groups)))
    # Print the summary to stderr (the CSV may be on stdout), save a copy next to the CSV,
    # and say where both files went.
    summary = "\n".join(out)
    print(summary, file=sys.stderr)
    if a.out:
        with open(a.out + ".summary.txt", "w") as f:
            f.write(summary + "\n")
        json_summary(a.out + ".summary.json", data)
        p = os.path.abspath(a.out)
        print("\nwrote %s, %s.summary.txt and %s.summary.json" % (p, p, p), file=sys.stderr)
    if failed:
        print("warning: %s" % failed[1], file=sys.stderr)
        return failed[0]
    return 0


if __name__ == "__main__":
    sys.exit(main())
