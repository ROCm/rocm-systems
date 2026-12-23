"""Tests for the single-node sglang family in test_madengine.py.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
import test_madengine as tm

WORKLOADS = [name for name, config in tm.WORKLOAD_CONFIGS.items()
             if config.get("family") == "sglang"]
RUBY = tm.CLUSTER_CONFIGS["ruby"]
MAD_DOCKERFILE = "ARG BASE_DOCKER=lmsysorg/sglang-rocm:x\nFROM ${BASE_DOCKER}\nRUN echo payload\n"


class TempWork(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        (self.work / "scripts" / "sglang" / "configs").mkdir(parents=True)

    def manifest(self, workload: str, phase: str = tm.CANDIDATE) -> dict:
        path = tm.generate_manifest(
            workload, tm.WORKLOAD_CONFIGS[workload], RUBY, f"image-{phase}", 1,
            self.work, run_dir=tm.prepare_phase_dir(self.work, phase),
            dockerfile_name=tm.OVERLAY_DOCKERFILES[phase])
        return json.loads(path.read_text())


class ConfigTest(unittest.TestCase):
    def test_the_gate_point_is_the_benchmarked_one(self):
        self.assertEqual(len(WORKLOADS), 2)
        for name in WORKLOADS:
            config = tm.WORKLOAD_CONFIGS[name]
            server = config["server"]
            with self.subTest(workload=name):
                self.assertEqual(config["precisions"], [
                    f"isl{server['inp']}_osl{server['out']}_con{server['max_concurrency']}"])
                self.assertEqual(config["multiple_results"],
                                 f"perf_{server['model'].split('/')[-1]}.csv")
                self.assertGreaterEqual(server["extra_args"]["--max-running-requests"],
                                        server["max_concurrency"])

    def test_the_weights_are_mounted_and_nothing_is_downloaded(self):
        for name in WORKLOADS:
            config = tm.WORKLOAD_CONFIGS[name]
            with self.subTest(workload=name):
                self.assertIn(config["env_vars"]["MAD_DATAHOME"],
                              config["model_mounts"].values())
                self.assertEqual(config["env_vars"]["HF_HUB_OFFLINE"], "1")
                self.assertEqual(config["server"]["bench_args"]["--dataset-name"],
                                 "random-ids")


class GenerateManifestTest(TempWork):
    def test_one_node_runs_in_place(self):
        for name in WORKLOADS:
            config = tm.WORKLOAD_CONFIGS[name]
            with self.subTest(workload=name):
                m = self.manifest(name)
                deployment = m["deployment_config"]
                self.assertEqual(deployment["target"], "docker")
                self.assertNotIn("slurm", deployment)
                self.assertEqual(deployment["gpus_per_node"], 8)
                self.assertEqual(deployment["distributed"]["launcher"], "sglang")
                self.assertEqual(deployment["distributed"]["nnodes"], 1)
                model = m["built_models"]["overlay"]
                self.assertEqual(model["scripts"], "scripts/sglang/run_infx.sh")
                self.assertIn(f"--config configs/{name}.yaml ", model["args"])
                for host, container in config["model_mounts"].items():
                    self.assertIn(f"-v {host}:{container}:ro",
                                  model["additional_docker_run_options"])

    def test_other_families_still_target_slurm(self):
        (self.work / "scripts" / "primus_megatron-lm").mkdir()
        name = "llama-3.1-70b-training"
        path = tm.generate_manifest(name, tm.WORKLOAD_CONFIGS[name], RUBY, "img", 2, self.work)
        deployment = json.loads(path.read_text())["deployment_config"]
        self.assertEqual(deployment["target"], "slurm")
        self.assertIn("slurm", deployment)

    def test_server_block_is_written_as_a_one_entry_list(self):
        name = WORKLOADS[0]
        config = tm.WORKLOAD_CONFIGS[name]
        path = tm.write_sglang_config(self.work, name, config)
        self.assertEqual(path, self.work / "scripts/sglang/configs" / f"{name}.yaml")
        self.assertEqual(json.loads(path.read_text()), [config["server"]])


class RecipeTest(TempWork):
    def test_overlay_uses_the_serving_dockerfile(self):
        mad = self.work / "MAD"
        (mad / "docker").mkdir(parents=True)
        (mad / tm.SGLANG_SERVING_MAD_DOCKERFILE).write_text(MAD_DOCKERFILE)
        text = tm.sglang_recipe(mad, "lmsysorg/sglang-rocm@sha256:abc",
                                tm.SGLANG_SERVING_MAD_DOCKERFILE)
        self.assertIn("\nFROM lmsysorg/sglang-rocm@sha256:abc\n", text)
        self.assertNotIn("${BASE_DOCKER}", text)


class NodesTest(unittest.TestCase):
    def main(self, *argv: str):
        with mock.patch.object(sys, "argv", ["test_madengine.py", *argv]):
            tm.main()

    def test_one_node_is_refused_for_multi_node_workloads(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
            self.main("--workload", "llama-3.1-70b-training", "--cluster", "ruby",
                      "--nodes", "1", "--artifact-dir", "a", "--baseline-artifact-dir", "b")
        self.assertEqual(caught.exception.code, 2)


class RowPointTest(unittest.TestCase):
    def test_point_comes_from_the_columns_when_the_name_has_none(self):
        columns = {"inp": "32768", "out": "256", "max_concurrency": "16"}
        self.assertEqual(tm._row_precision({"model": "sglang-x", "multi_results": columns}),
                         "isl32768_osl256_con16")
        self.assertEqual(tm._row_precision({"model": "sglang-x", "multi_results": {}}), "")


class PhaseScriptTest(TempWork):
    def test_the_phase_is_started_on_the_allocated_node(self):
        popen = mock.MagicMock()
        popen.return_value.wait.return_value = 0
        name = WORKLOADS[0]
        with mock.patch.object(tm.subprocess, "Popen", popen), \
                mock.patch.object(tm.subprocess, "run"):
            tm.run_ab_in_one_allocation(
                [(tm.BASELINE, self.work / "ab" / tm.BASELINE)], self.work, 1, name,
                tm.WORKLOAD_CONFIGS[name], RUBY, timeout_minutes=1)
        script = (self.work / "ab" / "run_phases.sh").read_text()
        self.assertRegex(script, r'(?m)^srun --nodes=1 --ntasks=1 --overlap bash '
                                 r'\S*/run_one_node\.sh "\$PWD" manifest\.json$')
        self.assertNotRegex(script, r"(?m)^madengine run")
        self.assertEqual((self.work / "ab" / "run_one_node.sh").read_text(), tm.RUN_ONE_NODE)

    def run_script(self, exit_code: int) -> tuple[subprocess.CompletedProcess, Path]:
        """Run RUN_ONE_NODE with a fake madengine that writes a result file."""
        run_dir = self.root / "phase"
        (run_dir / "slurm_output").mkdir(parents=True, exist_ok=True)
        (run_dir / "slurm_output" / "old").write_text("x")
        (run_dir / "manifest.json").write_text("{}")
        fake = self.root / "bin" / "madengine"
        fake.parent.mkdir(exist_ok=True)
        fake.write_text("#!/bin/bash\n"
                        "[ -e slurm_output ] && exit 99\n"
                        'echo "$PWD $* builds=$MAD_DOCKER_BUILDS rank=$RANK"\n'
                        "echo a,b > perf_x.csv\n"
                        f"exit {exit_code}\n")
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        script = self.root / "run_one_node.sh"
        script.write_text(tm.RUN_ONE_NODE)
        local = self.root / "local"
        local.mkdir(exist_ok=True)
        done = subprocess.run(
            ["bash", str(script), str(run_dir), "manifest.json"],
            capture_output=True, text=True,
            env={**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}",
                 "SLURM_JOB_ID": "42", "SLURM_TMPDIR": str(local),
                 "MAD_DOCKER_BUILDS": "/shared"})
        return done, run_dir

    def test_the_run_is_node_local_and_its_results_come_back(self):
        done, run_dir = self.run_script(0)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((run_dir / "perf_x.csv").read_text(), "a,b\n")
        log = (run_dir / "slurm_output" / "madengine_42_node_0.out").read_text()
        # The prefix CLEANUP_IMAGES removes from every node.
        self.assertTrue(log.startswith(f"{self.root}/local/madengine_job_42_"), log)
        self.assertIn("run --manifest-file manifest.json --live-output builds= rank=0", log)

    def test_a_failure_is_passed_on(self):
        self.assertEqual(self.run_script(3)[0].returncode, 3)


if __name__ == "__main__":
    unittest.main()
