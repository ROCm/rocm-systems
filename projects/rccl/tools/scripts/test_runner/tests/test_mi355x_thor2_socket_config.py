#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
"""Lock mi355x_thor2_socket.json: the Ruby sockets suite must really run over NET/Socket and RMA/Socket.

A suite that silently picks up IB would still report green, so every effective environment is checked for the
settings that keep IB out and the GIN type that selects the PROXY backend (which aliases RMA/Socket).
"""

import json
import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor

_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "mi355x_thor2_socket.json"

# Suites that exercise GIN / RMA and so must select the PROXY backend (NCCL_GIN_TYPE=2).
_GIN_SUITE_PREFIX = "Sockets GIN - "
_COLLECTIVES_SUITE_PREFIX = "Sockets - rccl-tests Collectives"
# Within the GIN suites, the one test that is LSA-only (intra-node barrier, no GIN) and so sets no GIN type.
_GIN_TYPE_EXEMPT_TESTS = {"GIN_BarrierSession_LsaOnly"}
# GIN backends other than PROXY that must not be selected here: 6 = ROCSHMEM_GDA and 7 = ANVIL_SDMA
# (see NCCL_GIN_TYPE_* in nccl_device/core.h); neither can run over sockets.
_FORBIDDEN_GIN_TYPES = {"6", "7"}


class Mi355xThor2SocketConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = json.loads(_CONFIG.read_text())
        cls.proc = TestConfigProcessor(str(_CONFIG))
        cls.suites = cls.proc.parse_test_suites()

    def env(self, suite, test):
        return {**self.proc.get_env_variables(), **suite.get("env_variables", {}), **test.get("env_variables", {})}

    def suite(self, name_prefix):
        return next(s for s in self.suites if s["suite_details"]["name"].startswith(name_prefix))

    def each_test(self):
        for suite in self.suites:
            for test in suite["tests"]:
                yield suite, test

    def test_is_ruby_only(self):
        self.assertNotIn("system_env_variables", self.raw)
        self.assertNotIn("systems", self.raw)
        self.assertIn("Ruby", self.raw["system_configurations"]["description"])

    def test_every_suite_is_enabled(self):
        for suite in self.suites:
            self.assertTrue(suite["suite_details"]["enabled"], suite["suite_details"]["name"])

    def test_every_test_runs_over_sockets_with_ib_disabled(self):
        for suite, test in self.each_test():
            env = self.env(suite, test)
            where = f"{suite['suite_details']['name']} / {test['name']}"
            self.assertEqual(env.get("NCCL_NET"), "Socket", where)
            self.assertEqual(env.get("NCCL_IB_DISABLE"), "1", where)
            self.assertEqual(env.get("NCCL_NET_PLUGIN"), "none", where)

    def test_socket_ifname_leaves_the_mpi_oob_interface_alone(self):
        for suite, test in self.each_test():
            ifname = self.env(suite, test).get("NCCL_SOCKET_IFNAME", "")
            self.assertTrue(ifname, test["name"])
            self.assertNotIn("fenic0", ifname, test["name"])
        # MPI OOB / BTL stay on the management network.
        mpi_args = " ".join(self.raw["mpi_args"])
        self.assertIn("oob_tcp_if_include fenic0", mpi_args)
        self.assertIn("btl_tcp_if_include fenic0", mpi_args)
        self.assertNotRegex(mpi_args, r"\d+\.\d+\.\d+\.\d+")

    def test_socket_ifname_defaults_to_the_backend_netdevs(self):
        default = self.raw["env_variables"]["NCCL_SOCKET_IFNAME"]
        for i in range(1, 9):
            self.assertIn(f"benic{i}p1", default)

    def test_net_rccl_tests_disable_gin(self):
        suite = self.suite(_COLLECTIVES_SUITE_PREFIX)
        names = set()
        for test in suite["tests"]:
            names.add(test["name"])
            self.assertEqual(self.env(suite, test).get("NCCL_GIN_ENABLE"), "0", test["name"])
            self.assertEqual((test["num_ranks"], test["num_nodes"], test["num_gpus"]), (16, 2, 8), test["name"])
        self.assertTrue(
            {"Socket_SendRecv_2x8", "Socket_AllReduce_2x8", "Socket_AllToAll_2x8", "Socket_AllReduce_2x8_AllNet"}
            <= names
        )

    def test_net_rccl_tests_cap_message_size_at_1g(self):
        suite = self.suite(_COLLECTIVES_SUITE_PREFIX)
        args = suite["command_args"]
        self.assertRegex(args, r"(^|\s)-e 1G(\s|$)")
        for test in suite["tests"]:
            self.assertNotIn("command_args", test, test["name"])

    def test_all_net_variant_forces_intra_node_traffic_onto_sockets(self):
        suite = self.suite(_COLLECTIVES_SUITE_PREFIX)
        test = next(t for t in suite["tests"] if t["name"] == "Socket_AllReduce_2x8_AllNet")
        env = self.env(suite, test)
        self.assertEqual(env.get("NCCL_P2P_DISABLE"), "1")
        self.assertEqual(env.get("NCCL_SHM_DISABLE"), "1")

    def test_gin_suites_select_the_proxy_backend(self):
        seen = 0
        for suite, test in self.each_test():
            if not suite["suite_details"]["name"].startswith(_GIN_SUITE_PREFIX):
                continue
            seen += 1
            env = self.env(suite, test)
            if test["name"] in _GIN_TYPE_EXEMPT_TESTS:
                continue
            self.assertEqual(env.get("NCCL_GIN_TYPE"), "2", test["name"])
            # GIN_Disable_Error is the one test that turns GIN off on purpose.
            if test["name"] != "GIN_Disable_Error":
                self.assertEqual(env.get("NCCL_GIN_ENABLE"), "1", test["name"])
        self.assertGreater(seen, 0)

    def test_host_api_graph_replay_reaches_rma_socket_on_one_node(self):
        suite = self.suite("Sockets GIN - Host API Graph Replay")
        test = next(t for t in suite["tests"] if t["test_filter"] == "HostApiTest.GraphCaptureReplayPutWaitProxyPath")
        env = self.env(suite, test)
        self.assertEqual((test["num_ranks"], test["num_nodes"]), (2, 1))
        # Each rank is its own LSA team, so the put cannot take the CE path and the peer is reached over sockets.
        self.assertEqual(env.get("NCCL_LSA_TEAM_SIZE"), "1")
        self.assertEqual(env.get("NCCL_P2P_DISABLE"), "1")
        self.assertEqual(env.get("NCCL_SHM_DISABLE"), "1")
        # Without GDRCopy the persistent signal is host-backed, the case RMA/Socket must accept.
        self.assertEqual(env.get("NCCL_GDRCOPY_ENABLE"), "0")

    def test_no_gin_backend_other_than_proxy(self):
        for suite, test in self.each_test():
            gin_type = self.env(suite, test).get("NCCL_GIN_TYPE")
            self.assertNotIn(gin_type, _FORBIDDEN_GIN_TYPES, test["name"])

    def test_gin_device_api_runs_without_dmabuf(self):
        suite = next(s for s in self.suites if "Device API alltoall" in s["suite_details"]["name"])
        self.assertTrue(suite["tests"])
        for test in suite["tests"]:
            self.assertNotEqual(self.env(suite, test).get("NCCL_DMABUF_ENABLE"), "1", test["name"])
            self.assertIn("NoDmabuf", test["name"])

    def test_ib_only_message_cap_suite_is_not_carried_over(self):
        for suite, test in self.each_test():
            self.assertNotIn("RCCL_IB_MAX_MSG_SIZE", self.env(suite, test), test["name"])
        self.assertFalse(any("post cap" in s["suite_details"]["name"] for s in self.suites))

    def test_existing_socket_suites_are_included(self):
        filters = [t.get("test_filter") for _, t in self.each_test()]
        self.assertIn("NetSocketTests.*", filters)
        self.assertIn("SocketPollTimeout.*", filters)
        self.assertIn("NetTransportMPITest.*", filters)

    def test_build_enables_mpi_tests(self):
        self.assertIn("--enable-mpi-tests", self.proc.get_build_config()["install_flags"])


if __name__ == "__main__":
    unittest.main()
