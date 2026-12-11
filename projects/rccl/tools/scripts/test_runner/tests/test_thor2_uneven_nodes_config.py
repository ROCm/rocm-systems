#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
"""Lock the MI355X + Thor2 uneven-node suites' launch shapes (AICOMRCCL-4266).

The tests behind them skip unless the comm spans two nodes holding different rank counts
(and, for the non-symmetric one, unless NCCL_WIN_ENABLE=0 and NCCL_RMA_EAGER_INIT=1 reach the
ranks). A suite that drifts to an even layout or loses an env var would keep reporting green
while testing nothing, so the shape and the env are pinned here.
"""

import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_FILES = ("mi355x_thor2_roce_func.json", "mi355x_thor2_roce.json")

# suite name fragment -> (test_filter, env that must be present, env that must be absent)
_EXPECTED = {
    "non-symmetric": (
        "CeRmaInternalCtxUnevenNodesTest.*",
        {"NCCL_RMA_EAGER_INIT": "1", "NCCL_WIN_ENABLE": "0", "NCCL_CTA_POLICY": "2"},
        set(),
    ),
    "symmetric": (
        "CeRmaInternalCtxUnevenNodesTest.AllRanksAgreeOnInternalContexts",
        {"NCCL_RMA_EAGER_INIT": "1", "NCCL_CTA_POLICY": "2"},
        {"NCCL_WIN_ENABLE"},
    ),
}


class UnevenNodesSuiteShapeTest(unittest.TestCase):
    def _suites(self, filename):
        proc = TestConfigProcessor(str(_CONFIGS / filename))
        return [
            s for s in proc.parse_test_suites()
            if "uneven nodes" in s["suite_details"]["name"]
        ]

    def test_each_config_registers_both_suites_enabled(self):
        for filename in _FILES:
            with self.subTest(config=filename):
                suites = self._suites(filename)
                self.assertEqual(len(suites), len(_EXPECTED))
                for suite in suites:
                    self.assertTrue(suite["suite_details"]["enabled"], suite["suite_details"]["name"])

    def test_launch_shape_is_eight_plus_four_on_two_nodes(self):
        # 12 ranks on 2 nodes at 8 slots per node: mpirun fills the first node, leaving 4 on
        # the second. Any other rank count makes the layout even or underfills a node.
        for filename in _FILES:
            for suite in self._suites(filename):
                for test in suite["tests"]:
                    with self.subTest(config=filename, test=test["name"]):
                        self.assertEqual((test["num_ranks"], test["num_nodes"], test["num_gpus"]),
                                         (12, 2, 8))
                        self.assertEqual(test["binary"], "rccl-UnitTestsMPI")

    def test_filters_and_env_select_the_intended_path(self):
        for filename in _FILES:
            suites = self._suites(filename)
            for key, (test_filter, present, absent) in _EXPECTED.items():
                matching = [
                    s for s in suites
                    if ("non-symmetric" in s["suite_details"]["name"]) == (key == "non-symmetric")
                ]
                with self.subTest(config=filename, path=key):
                    self.assertEqual(len(matching), 1)
                    tests = matching[0]["tests"]
                    self.assertEqual([t["test_filter"] for t in tests], [test_filter])
                    env = {**matching[0].get("env_variables", {}), **tests[0].get("env_variables", {})}
                    for name, value in present.items():
                        self.assertEqual(str(env.get(name)), value, name)
                    for name in absent:
                        self.assertNotIn(name, env)


if __name__ == "__main__":
    unittest.main()
