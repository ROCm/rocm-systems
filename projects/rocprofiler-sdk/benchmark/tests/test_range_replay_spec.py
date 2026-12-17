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

SPEC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "range-replay.yaml")
CLIENT = "librange-replay-perf-client.so"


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

    def test_job_names_are_unique(self):
        names = [job["name"] for job in self.jobs]
        self.assertEqual(len(names), len(set(names)))

    def test_every_job_runs_the_range_replay_workload(self):
        for job in self.jobs:
            self.assertEqual(job["command"][0], "range-replay-perf", job["name"])
            # ballast_mb dispatches ranges warmup
            self.assertEqual(len(job["command"]), 5, job["name"])
            self.assertTrue(all(int(arg) >= 0 for arg in job["command"][1:]), job["name"])
            self.assertGreaterEqual(int(job["command"][1]), 1, job["name"])
            self.assertGreaterEqual(int(job["command"][2]), 1, job["name"])
            self.assertGreaterEqual(int(job["command"][3]), 1, job["name"])

    def test_range_jobs_load_the_client_and_ask_for_at_least_two_passes(self):
        ranged = [job for job in self.jobs if not self.is_reference(job)]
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

    def test_range_jobs_never_run_under_kernel_replay(self):
        for job in self.jobs:
            if self.is_reference(job):
                continue
            for label, args in job.get("rocprofv3", self.defaults["rocprofv3"]).items():
                self.assertNotIn("--replay-mode", args, f"{job['name']}: {label}")

    def test_reference_jobs_match_the_dispatch_sweep(self):
        def sweep(group):
            return sorted(
                tuple(job["command"][1:]) for job in self.jobs if group in job["group"]
            )

        self.assertEqual(sweep("kernel-replay-reference"), sweep("dispatch-sweep"))

    def test_sweeps_vary_one_term_at_a_time(self):
        by_group = {}
        for job in self.jobs:
            for group in job["group"]:
                by_group.setdefault(group, []).append(job)

        def column(jobs, index):
            return [job["command"][index] for job in jobs]

        # ballast_mb is column 1, dispatches 2, ranges 3, warmup 4
        footprint = by_group["footprint-sweep"]
        self.assertGreater(len(set(column(footprint, 1))), 1)
        self.assertEqual(len(set(column(footprint, 2))), 1)

        dispatches = by_group["dispatch-sweep"]
        self.assertGreater(len(set(column(dispatches, 2))), 1)
        self.assertEqual(len(set(column(dispatches, 1))), 1)

        passes = by_group["pass-sweep"]
        self.assertEqual(len(set(column(passes, 1))), 1)
        self.assertEqual(len(set(column(passes, 2))), 1)
        self.assertGreater(
            len({self.environment(job)["RR_PERF_PASSES"] for job in passes}), 1
        )

    def test_default_labels_are_the_ones_the_docs_name(self):
        self.assertEqual(set(self.defaults["rocprofv3"]), {"counters_1", "counters_4"})
        for job in self.jobs:
            if self.is_reference(job):
                self.assertEqual(self.labels(job), {"kernel_replay_1_group"})

    def test_benchmark_modes_are_ones_rocprofv3_benchmark_knows(self):
        known = {
            "baseline",
            "disabled-sdk-contexts",
            "sdk-buffer-overhead",
            "sdk-callback-overhead",
            "tool-runtime-overhead",
        }
        self.assertTrue(set(self.defaults["benchmark"]) <= known)


if __name__ == "__main__":
    unittest.main()
