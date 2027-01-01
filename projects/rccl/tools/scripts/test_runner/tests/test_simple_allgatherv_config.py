import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CASES = {
    "GroupCall.MultiRootBroadcast",
    "GroupCall.MultiRootBroadcastUnalignedSizes",
    "GroupCall.MultiRootBroadcastChannelCounts",
}


class SimpleAllGatherVConfigTest(unittest.TestCase):
    def test_each_case_uses_four_workers_and_its_own_timeout(self):
        processor = TestConfigProcessor(str(CONFIGS / "mi355x_thor2_roce_func.json"))
        config = processor.combine_configs("simple_allgatherv")
        self.assertTrue(config["is_gtest"])
        self.assertEqual(config["binary"], "rccl-UnitTests")
        self.assertEqual((config["num_nodes"], config["num_ranks"], config["num_gpus"]), (1, 1, 4))
        self.assertEqual(config["timeout"], 300)
        self.assertEqual({entry["test_filter"] for entry in config["tests"]}, CASES)
        self.assertEqual(len(config["tests"]), 3)
        expected = {
            "NCCL_ALLGATHERV_ENABLE": "1",
            "NCCL_PROTO": "Simple",
            "RCCL_DDA_ENABLE": "0",
            "NCCL_ENV_PLUGIN": "none",
            "UT_MIN_GPUS": "4",
            "UT_MAX_GPUS": "4",
            "UT_PROCESS_MASK": "2",
        }
        for name, value in expected.items():
            self.assertEqual(config["env_variables"][name], value)
        enabled = [entry for entry in processor.config["test_suites"]
                   if entry["config"] == "simple_allgatherv" and entry.get("enabled", True)]
        self.assertEqual(len(enabled), 1)


if __name__ == "__main__":
    unittest.main()
