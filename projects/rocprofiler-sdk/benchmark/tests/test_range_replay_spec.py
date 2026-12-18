#!/usr/bin/env python3
# MIT License
#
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
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN

"""
Checks on range-replay.yaml that need neither a GPU nor a range replay build.

The specification carries rules a run depends on but nothing enforces at parse time: the client
must be loaded by the jobs that replay a range and by no others, a pass count below 2 times the
application instead of the replay, and a job filtered by --filter-rocprofv3 has to find the label
it is meant to run under. A job that breaks one of them still runs and records a number.
"""

import os
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

BENCHMARK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SPEC = os.path.join(BENCHMARK_DIR, "range-replay.yaml")
MAIN_CPP = os.path.join(BENCHMARK_DIR, "source", "bin", "range-replay-perf", "main.cpp")
CLIENT = "librange-replay-perf-client.so"
KNOWN_OPTIONS = {
    "--frontend": {"roctx", "macro", "both"},
    "--mode": {"replay", "notool-fastpath", "all"},
    "--fastpath-iters": None,
    "--fastpath-warmup": None,
    "--output-json": None,
    "--output-csv": None,
}


def _split_command_args(command):
    """Split range-replay-perf args into (positional_ints, option_dict)."""
    positional = []
    options = {}
    args = [str(a) for a in command[1:]]
    idx = 0
    while idx < len(args):
        token = args[idx]
        if token.startswith("--"):
            if "=" in token:
                key, val = token.split("=", 1)
            else:
                key = token
                idx += 1
                if idx >= len(args):
                    raise AssertionError(f"missing value for {key}")
                val = args[idx]
            if key not in KNOWN_OPTIONS:
                raise AssertionError(f"unknown option {key}")
            allowed = KNOWN_OPTIONS[key]
            if allowed is not None and val not in allowed:
                raise AssertionError(f"invalid value {val!r} for {key}")
            options[key] = val
        else:
            positional.append(int(token))
        idx += 1
    return positional, options


@unittest.skipIf(yaml is None, "PyYAML is not installed")
class TestRangeReplaySpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SPEC, "r") as ifs:
            cls.spec = yaml.safe_load(ifs)
        cls.defaults = cls.spec["defaults"]
        cls.jobs = cls.spec["jobs"]

    def environment(self, job):
        return job.get("environment", self.defaults.get("environment", {}))

    def labels(self, job):
        config = job.get("rocprofv3", self.defaults["rocprofv3"])
        self.assertIsInstance(config, dict, job["name"])
        return set(config.keys())

    def is_reference(self, job):
        return "kernel-replay-reference" in job["group"]

    def is_fastpath(self, job):
        return "notool-fastpath" in job["group"]

    def is_ranged(self, job):
        return not self.is_reference(job) and not self.is_fastpath(job)

    def test_job_names_are_unique(self):
        names = [job["name"] for job in self.jobs]
        self.assertEqual(len(names), len(set(names)))

    def test_every_job_runs_the_range_replay_workload(self):
        for job in self.jobs:
            self.assertEqual(job["command"][0], "range-replay-perf", job["name"])
            positional, options = _split_command_args(job["command"])
            # ballast_mb dispatches ranges warmup
            self.assertEqual(len(positional), 4, job["name"])
            self.assertTrue(all(arg >= 0 for arg in positional), job["name"])
            self.assertGreaterEqual(positional[0], 1, job["name"])
            self.assertGreaterEqual(positional[1], 1, job["name"])
            self.assertGreaterEqual(positional[2], 1, job["name"])
            if "--fastpath-iters" in options:
                self.assertGreaterEqual(int(options["--fastpath-iters"]), 1, job["name"])

    def test_range_jobs_load_the_client_and_ask_for_at_least_two_passes(self):
        ranged = [job for job in self.jobs if self.is_ranged(job)]
        self.assertTrue(ranged)
        for job in ranged:
            env = self.environment(job)
            self.assertEqual(env.get("ROCP_TOOL_LIBRARIES"), CLIENT, job["name"])
            self.assertGreaterEqual(int(env["RR_PERF_PASSES"]), 2, job["name"])
            self.assertNotEqual(env.get("RR_PERF_USE_RANGE", "1"), "0", job["name"])

    def test_reference_jobs_open_no_range_and_do_not_load_the_client(self):
        reference = [job for job in self.jobs if self.is_reference(job)]
        self.assertTrue(reference)
        for job in reference:
            env = self.environment(job)
            self.assertEqual(env.get("RR_PERF_USE_RANGE"), "0", job["name"])
            self.assertNotIn("ROCP_TOOL_LIBRARIES", env, job["name"])
            args = job["rocprofv3"]["kernel_replay_1_group"]
            self.assertIn("--replay-mode", args)
            self.assertEqual(args[args.index("--replay-mode") + 1], "kernel")

    def test_notool_fastpath_job_loads_no_client_and_runs_baseline_only(self):
        fastpath = [job for job in self.jobs if self.is_fastpath(job)]
        self.assertTrue(fastpath)
        for job in fastpath:
            env = self.environment(job)
            _, options = _split_command_args(job["command"])
            self.assertEqual(options.get("--mode"), "notool-fastpath", job["name"])
            self.assertEqual(env.get("RR_PERF_MODE"), "notool-fastpath", job["name"])
            self.assertEqual(env.get("RR_PERF_USE_RANGE"), "0", job["name"])
            self.assertNotIn("ROCP_TOOL_LIBRARIES", env, job["name"])
            self.assertEqual(job.get("benchmark"), ["baseline"], job["name"])

    def test_default_frontend_is_roctx(self):
        self.assertEqual(self.defaults["environment"].get("RR_PERF_FRONTEND"), "roctx")
        for group in ("pass-sweep", "footprint-sweep", "dispatch-sweep"):
            group_jobs = [job for job in self.jobs if group in job["group"]]
            self.assertTrue(group_jobs, group)
            for job in group_jobs:
                env = self.environment(job)
                self.assertEqual(env.get("RR_PERF_FRONTEND"), "roctx", job["name"])

    def test_frontend_comparison_covers_roctx_macro_and_both(self):
        comparison = [job for job in self.jobs if "frontend-comparison" in job["group"]]
        self.assertEqual(len(comparison), 3)
        frontends = set()
        workloads = set()
        passes = set()
        for job in comparison:
            positional, options = _split_command_args(job["command"])
            env = self.environment(job)
            cli_frontend = options.get("--frontend")
            self.assertIn(cli_frontend, {"roctx", "macro", "both"}, job["name"])
            self.assertEqual(env.get("RR_PERF_FRONTEND"), cli_frontend, job["name"])
            self.assertEqual(env.get("ROCP_TOOL_LIBRARIES"), CLIENT, job["name"])
            frontends.add(cli_frontend)
            workloads.add(tuple(positional))
            passes.add(int(env["RR_PERF_PASSES"]))
        self.assertEqual(frontends, {"roctx", "macro", "both"})
        self.assertEqual(len(workloads), 1)
        self.assertEqual(len(passes), 1)

    def test_range_jobs_never_run_under_kernel_replay(self):
        for job in self.jobs:
            if not self.is_ranged(job):
                continue
            for label, args in job.get("rocprofv3", self.defaults["rocprofv3"]).items():
                self.assertNotIn("--replay-mode", args, f"{job['name']}: {label}")

    def test_reference_jobs_match_the_dispatch_sweep(self):
        def sweep(group):
            return sorted(
                tuple(_split_command_args(job["command"])[0])
                for job in self.jobs
                if group in job["group"]
            )

        self.assertEqual(sweep("kernel-replay-reference"), sweep("dispatch-sweep"))

    def test_sweeps_vary_one_term_at_a_time(self):
        by_group = {}
        for job in self.jobs:
            for group in job["group"]:
                by_group.setdefault(group, []).append(job)

        def column(jobs, index):
            return [_split_command_args(job["command"])[0][index] for job in jobs]

        # ballast_mb is index 0, dispatches 1, ranges 2, warmup 3
        footprint = by_group["footprint-sweep"]
        self.assertGreater(len(set(column(footprint, 0))), 1)
        self.assertEqual(len(set(column(footprint, 1))), 1)

        dispatches = by_group["dispatch-sweep"]
        self.assertGreater(len(set(column(dispatches, 1))), 1)
        self.assertEqual(len(set(column(dispatches, 0))), 1)

        passes = by_group["pass-sweep"]
        self.assertEqual(len(set(column(passes, 0))), 1)
        self.assertEqual(len(set(column(passes, 1))), 1)
        self.assertGreater(
            len({self.environment(job)["RR_PERF_PASSES"] for job in passes}), 1
        )

    def test_default_labels_are_the_ones_the_docs_name(self):
        self.assertEqual(set(self.defaults["rocprofv3"]), {"counters_1", "counters_4"})
        for job in self.jobs:
            if self.is_reference(job):
                self.assertEqual(self.labels(job), {"kernel_replay_1_group"})
            elif self.is_fastpath(job):
                self.assertEqual(self.labels(job), set())

    def test_benchmark_modes_are_ones_rocprofv3_benchmark_knows(self):
        known = {
            "baseline",
            "disabled-sdk-contexts",
            "sdk-buffer-overhead",
            "sdk-callback-overhead",
            "tool-runtime-overhead",
        }
        self.assertTrue(set(self.defaults["benchmark"]) <= known)
        for job in self.jobs:
            modes = job.get("benchmark", self.defaults["benchmark"])
            self.assertTrue(set(modes) <= known, job["name"])

    def test_workload_supports_roctx_primary_and_guarded_macro_comparison(self):
        with open(MAIN_CPP, "r") as ifs:
            src = ifs.read()
        self.assertIn("roctxRangePushA", src)
        self.assertIn("roctxRangePop", src)
        self.assertIn("roctxTrackHostMemory", src)
        self.assertIn("ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO", src)
        self.assertIn("macro_vs_roctx", src)
        self.assertIn("notool_fastpath", src)


if __name__ == "__main__":
    unittest.main()
