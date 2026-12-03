import fnmatch
import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_CONFIGS = (
    "mi300_mellanox_ib_func.json",
    "mi300x_mellanox_ib.json",
    "mi355x_thor2_roce.json",
    "mi355x_thor2_roce_func.json",
)


def matches(name, pattern):
    positive, _, negative = pattern.partition("-")
    return any(fnmatch.fnmatchcase(name, part) for part in positive.split(":")) and not any(
        fnmatch.fnmatchcase(name, part) for part in negative.split(":") if part
    )


class DdaIpcLLConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processors = {
            name: TestConfigProcessor(str(_CONFIG_DIR / name)) for name in _CONFIGS
        }

    def selected(self, processor, case):
        selected = []
        for suite in processor.parse_test_suites():
            if not suite["suite_details"]["enabled"]:
                continue
            for entry in suite.get("tests", []):
                if entry.get("binary") != "rccl-UnitTestsMPI":
                    continue
                if not matches(case, entry.get("test_filter", "")):
                    continue
                environment = {
                    **processor.get_env_variables(),
                    **suite.get("env_variables", {}),
                    **entry.get("env_variables", {}),
                }
                self.assertEqual(
                    (entry["num_ranks"], entry["num_nodes"], entry["num_gpus"]),
                    (8, 1, 8),
                )
                selected.append(environment)
        self.assertTrue(selected, case)
        return selected

    def test_stale_scratch_runs_at_default_thresholds(self):
        for filename, processor in self.processors.items():
            with self.subTest(config=filename):
                for environment in self.selected(
                    processor, "DdaIpcMPI_IndexData.LLIgnoresStaleSimpleScratch"
                ):
                    for variable in ("RCCL_DDA_LL_THRESHOLD", "RCCL_DDA_IPC_LL_THRESHOLD"):
                        self.assertNotIn(variable, environment)

    def test_collective_and_graph_cases_run_with_the_raised_cap(self):
        for filename, processor in self.processors.items():
            for case in ("AllReduce", "ReduceScatter", "InterleavedCalls", "GraphReplays"):
                with self.subTest(config=filename, case=case):
                    for environment in self.selected(processor, f"DdaIpcMPI_LL.{case}"):
                        self.assertEqual(environment.get("RCCL_DDA_IPC_LL_THRESHOLD"), "2097152")

    def test_revoke_cases_run_with_the_raised_cap(self):
        for filename, processor in self.processors.items():
            for collective in ("AllReduce", "ReduceScatter"):
                with self.subTest(config=filename, collective=collective):
                    case = f"RevokeDdaIpcMPITest.IncompleteCollective_DdaIpcLL{collective}"
                    for environment in self.selected(processor, case):
                        self.assertEqual(environment.get("RCCL_DDA_IPC_LL_THRESHOLD"), "2097152")


if __name__ == "__main__":
    unittest.main()
