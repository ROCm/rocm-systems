from pathlib import Path
import re
import unittest

from lib.test_config import TestConfigProcessor


_RCCL = Path(__file__).resolve().parents[4]
_FILTER = "ProfilerKernelChMPITest.GinAllGatherPhases"


class GinProfilerConfigTest(unittest.TestCase):
    def test_single_node_category_excludes_multi_node_case(self):
        categories = (_RCCL / "test/test_categories_mpi.yaml").read_text()
        category = re.search(r"(?ms)^  quick_env_profiler_kernelch:\n(.*?)(?=^  \w|\Z)", categories)
        self.assertIsNotNone(category)
        excluded = re.search(r"(?m)^    exclude:\n((?:      - .*\n)+)", category.group(1))
        self.assertIsNotNone(excluded)
        filters = re.findall(r'      - "([^"]+)"', excluded.group(1))
        self.assertIn(_FILTER, filters)
        self.assertIn("ProfilerKernelChMPITest.GinReduceScatterPhases", filters)
        self.assertIn("ProfilerKernelChMPITest.ShmTransportIsTimed", filters)

    def test_reduce_scatter_matrix(self):
        processor = TestConfigProcessor(str(
            _RCCL / "tools/scripts/test_runner/configs/mi355x_thor2_roce_func.json"))
        names = [entry["config"] for entry in processor.config["test_suites"]
                 if entry["config"].startswith("gin_reduce_scatter") and entry.get("enabled", True)]
        self.assertEqual(len(names), 8)
        cases = []
        for name in names:
            suite = processor.combine_configs(name)
            self.assertEqual(suite["num_nodes"] * suite["num_gpus"], suite["num_ranks"])
            cases.extend((suite["num_nodes"], suite["num_gpus"], test["test_filter"])
                         for test in suite["tests"])
        expected = [(nodes, gpus, "GinMPIDeviceTests.ReduceScatter_Symmetric" + suffix)
                    for nodes in (2, 3, 4) for gpus in (1, 2) for suffix in ("", "_Avg")]
        expected.extend([(2, 1, "GinMPIDeviceProfiledTests.ReduceScatter_Symmetric_Avg"),
                         (2, 2, "GinMPIDeviceProfiledTests.ReduceScatter_Symmetric"),
                         (2, 2, "GinMPIDeviceProfiledTests.ReduceScatter_Symmetric_Avg"),
                         (2, 2, "ProfilerKernelChMPITest.GinReduceScatterPhases")])
        self.assertCountEqual(cases, expected)

    def test_mi300x_allgather_still_runs_across_nodes(self):
        processor = TestConfigProcessor(str(
            _RCCL / "tools/scripts/test_runner/configs/mi300x_mellanox_ib.json"))
        enabled = [entry for entry in processor.config["test_suites"]
                   if entry["config"] == "gin_allgather_sym" and entry.get("enabled", True)]
        self.assertEqual(len(enabled), 1)
        suite = processor.combine_configs("gin_allgather_sym")
        self.assertEqual((suite["num_nodes"], suite["num_ranks"], suite["num_gpus"]), (2, 4, 2))
        self.assertIn("GinMPIDeviceTests.AllGather_Symmetric*",
                      [entry["test_filter"] for entry in suite["tests"]])
        self.assertEqual(suite["env_variables"]["NCCL_GIN_ENABLE"], "1")

    def test_multi_node_profiler_suite_remains_enabled(self):
        processor = TestConfigProcessor(str(
            _RCCL / "tools/scripts/test_runner/configs/mi355x_thor2_roce_func.json"))
        enabled = [entry for entry in processor.config["test_suites"]
                   if entry["config"] == "gin_profiler_2x2" and entry.get("enabled", True)]
        self.assertEqual(len(enabled), 1)
        suite = processor.combine_configs("gin_profiler_2x2")
        self.assertEqual([entry["test_filter"] for entry in suite["tests"]], [_FILTER])
        self.assertEqual((suite["num_nodes"], suite["num_ranks"], suite["num_gpus"]), (2, 4, 2))
        self.assertEqual(suite["binary"], "rccl-UnitTestsMPI")
        self.assertTrue(suite["is_gtest"])
        self.assertEqual(suite["timeout"], 300)
        for name, value in {"NCCL_GIN_ENABLE": "1", "NCCL_SYM_GIN_KERNELS_ENABLE": "1",
                            "NCCL_CUMEM_ENABLE": "1", "RCCL_DDA_ENABLE": "0"}.items():
            self.assertEqual(suite["env_variables"][name], value)


if __name__ == "__main__":
    unittest.main()
