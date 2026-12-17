#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import argparse
import os
import subprocess
import sys
from datetime import datetime

# Edit these profiling options in this file. They are not command-line options.
# Empty COMPUTE_ARGS is complete: every metric block and replay pass.
COMPUTE_ARGS = []

# rocprofv3 has no --set. Edit this list for that profiler.
# --pmc is one pass. Extra --pmc groups replay the whole application.
ROCPROFV3_ARGS = [
    "--kernel-trace",
    "--pmc",
    "SQ_WAVES",
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "--output-format",
    "rocpd",
    "--marker-trace",
]


def load_framework_env(path="/opt/framework.env"):
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as env_file:
        for raw in env_file:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, separator, value = line.partition("=")
            if not separator:
                continue
            os.environ.setdefault(key.strip(), value)


def workload_defaults():
    return {
        "mode": os.environ.get("MODE", "offline"),
        "profiler": os.environ.get("PROFILER", "rocprof-compute"),
        "gpus": int(os.environ.get("GPUS", "1")),
        "multiprocessing": int(os.environ.get("MULTIPROCESSING", "0")),
        "model": os.environ.get("MODEL", "Qwen/Qwen3-Coder-30B-A3B-Instruct"),
        "model_weights": os.environ.get("MODEL_WEIGHTS", ""),
    }


def parse_args(argv=None):
    load_framework_env()
    defaults = workload_defaults()
    parser = argparse.ArgumentParser(
        usage=(
            "%(prog)s [--mode offline|online] [--profiler rocprof-compute|rocprofv3] "
            "[--gpus N] [--multiprocessing 0|1] [--model HF_ID] [--model-weights PATH]"
        )
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "online"),
        default=defaults["mode"],
    )
    parser.add_argument(
        "--profiler",
        choices=("rocprof-compute", "rocprofv3"),
        default=defaults["profiler"],
    )
    parser.add_argument("--gpus", type=_positive_int, default=defaults["gpus"])
    parser.add_argument(
        "--multiprocessing",
        type=int,
        choices=(0, 1),
        default=defaults["multiprocessing"],
    )
    parser.add_argument("--model", default=defaults["model"])
    parser.add_argument(
        "--model-weights",
        dest="model_weights",
        default=defaults["model_weights"],
    )
    args = parser.parse_args(argv)
    args.workload_defaults = defaults
    if args.mode == "offline" and args.multiprocessing == 0 and args.gpus != 1:
        print(
            "gpus must be 1: sglang_offline.py is profiled on one GPU",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return args


def _positive_int(value):
    if not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("gpus must be a positive integer")
    return int(value)


def workload_argv(args):
    root = os.path.dirname(os.path.abspath(__file__))
    if args.mode == "online":
        script = os.path.join(root, "sglang_online.py")
    elif args.multiprocessing == 1:
        script = os.path.join(root, "sglang_engine_offline.py")
    else:
        script = os.path.join(root, "sglang_offline.py")
    argv = [sys.executable, script, "--model", args.model, "--gpus", str(args.gpus)]
    if args.model_weights:
        argv.extend(["--model-weights", args.model_weights])
    return argv


def format_run_field(label, value, default):
    if str(value) == str(default):
        return "{}: {} (default)".format(label, value)
    return "{}: {}".format(label, value)


def write_run_header(args, workload, out_dir, log_path):
    defaults = args.workload_defaults
    if args.profiler == "rocprof-compute":
        if COMPUTE_ARGS:
            profiling_args = " ".join(COMPUTE_ARGS)
        else:
            profiling_args = "complete (all metric passes)"
    else:
        profiling_args = " ".join(ROCPROFV3_ARGS)

    lines = [
        format_run_field("mode", args.mode, defaults["mode"]),
        format_run_field("profiler", args.profiler, defaults["profiler"]),
        format_run_field("gpus", args.gpus, defaults["gpus"]),
        format_run_field(
            "multiprocessing",
            args.multiprocessing,
            defaults["multiprocessing"],
        ),
        format_run_field("model", args.model, defaults["model"]),
        format_run_field(
            "model-weights",
            args.model_weights,
            defaults["model_weights"],
        ),
        "profiling: {}".format(profiling_args),
        "workload: {}".format(" ".join(workload)),
        "tp_size: {}".format(args.gpus),
        "results: {}".format(out_dir),
    ]
    if args.gpus > 1:
        lines.append(
            "note: tp_size > 1 starts one worker per GPU; "
            "counter files are expected to be empty"
        )
    if args.mode == "online":
        lines.append(
            "note: online starts launch_server as a child; "
            "counter files are expected to be empty"
        )
    if args.mode == "offline" and args.multiprocessing == 1:
        lines.append(
            "note: multiprocessing 1 runs sglang_engine_offline.py; "
            "counter files are expected to be empty"
        )
    text = "\n".join(lines) + "\n"
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(text)
    sys.stdout.write(text)


def run_profiler(args, workload, out_dir, log_path):
    profile_dir = os.path.join(out_dir, "profile-output")
    if args.profiler == "rocprof-compute":
        cmd = [
            "rocprof-compute",
            "profile",
            "--output-directory",
            profile_dir,
            *COMPUTE_ARGS,
            "--",
            *workload,
        ]
    else:
        cmd = [
            "rocprofv3",
            "-d",
            profile_dir,
            *ROCPROFV3_ARGS,
            "--",
            *workload,
        ]
    try:
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        _append_captured(log_path, exc.stdout, exc.stderr)
        _print_captured(exc.stdout, exc.stderr)
        raise SystemExit(exc.returncode) from exc
    _append_captured(log_path, completed.stdout, completed.stderr)
    _print_captured(completed.stdout, completed.stderr)


def _append_captured(log_path, stdout, stderr):
    with open(log_path, "a", encoding="utf-8") as log_file:
        if stdout:
            log_file.write(stdout)
        if stderr:
            log_file.write(stderr)


def _print_captured(stdout, stderr):
    if stdout:
        sys.stdout.write(stdout)
    if stderr:
        sys.stderr.write(stderr)


def main():
    args = parse_args()
    workload = workload_argv(args)
    results = os.environ.get("BENCHMARK_RESULTS", "/results")
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = os.path.join(
        results, "sglang-{}-{}-{}".format(args.mode, args.profiler, stamp)
    )
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "run.log")
    write_run_header(args, workload, out_dir, log_path)
    run_profiler(args, workload, out_dir, log_path)


if __name__ == "__main__":
    main()
