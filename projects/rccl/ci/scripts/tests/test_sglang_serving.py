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


class InstallTest(TempWork):
    def git(self, *args: str, cwd: Path) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()

    def test_a_reused_work_dir_moves_to_the_workloads_pin(self):
        origin = self.root / "origin"
        run_sh = origin / "scripts" / "sglang" / "run_infx.sh"
        for path in (run_sh, origin / "scripts" / "common" / "infx_run_lib.sh",
                     origin / tm.SGLANG_SERVING_MAD_DOCKERFILE):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("old")
        self.git("init", "-q", cwd=origin)
        self.git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=origin)
        self.git("add", ".", cwd=origin)
        self.git("commit", "-qm", "old", cwd=origin)
        work = self.root / "reused"
        (work / "madengine").mkdir(parents=True)
        self.git("clone", "-q", str(origin), str(work / "MAD"), cwd=self.root)
        run_sh.write_text("new")
        self.git("commit", "-qam", "new", cwd=origin)
        pin = self.git("rev-parse", "HEAD", cwd=origin)
        copied = work / "scripts" / "sglang" / "run_infx.sh"
        copied.parent.mkdir(parents=True)
        copied.write_text("old")

        real_run = subprocess.run

        def run(cmd, **kwargs):
            if cmd[0] in ("git", "cp"):
                return real_run(cmd, **kwargs)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(tm.subprocess, "run", side_effect=run):
            tm.install_madengine(work, family="sglang", mad_ref=pin)
        self.assertEqual(self.git("rev-parse", "HEAD", cwd=work / "MAD"), pin)
        self.assertEqual(copied.read_text(), "new")


class NodesTest(unittest.TestCase):
    def main(self, *argv: str):
        with mock.patch.object(sys, "argv", ["test_madengine.py", *argv]):
            tm.main()

    def test_one_node_is_refused_for_multi_node_workloads(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as caught:
            self.main("--workload", "llama-3.1-70b-training", "--cluster", "ruby",
                      "--nodes", "1", "--artifact-dir", "a", "--baseline-artifact-dir", "b")
        self.assertEqual(caught.exception.code, 2)

    def test_one_node_workload_gets_its_own_mad_pin_and_config(self):
        class Stop(Exception):
            pass

        name = "glm-5.2-dcp-sglang"
        library = {"md5": "", "version": "2.30.4-HEAD:aaaaaaa", "size": 0}
        with mock.patch.object(tm, "find_rccl_library",
                               side_effect=lambda d: Path(d) / "librccl.so"), \
                mock.patch.object(tm, "get_rccl_fingerprint", return_value=library), \
                mock.patch.object(tm, "install_madengine") as install, \
                mock.patch.object(tm, "write_sglang_config") as config, \
                mock.patch.object(tm, "check_mad_knobs", side_effect=Stop), \
                self.assertRaises(Stop):
            self.main("--workload", name, "--cluster", "ruby", "--nodes", "1",
                      "--artifact-dir", "a", "--baseline-artifact-dir", "b",
                      "--work-dir", "/nonexistent")
        install.assert_called_once_with(Path("/nonexistent"), family="sglang",
                                        mad_ref=tm.SGLANG_SERVING_MAD_REF)
        config.assert_called_once_with(Path("/nonexistent"), name,
                                       tm.WORKLOAD_CONFIGS[name])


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
        """Run RUN_ONE_NODE with a fake madengine that writes its result files."""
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
                        "echo '[]' > perf_entry_super.json\n"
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
        # The file parse_perf_results reads first.
        self.assertEqual((run_dir / "perf_entry_super.json").read_text(), "[]\n")
        log = (run_dir / "slurm_output" / "madengine_42_node_0.out").read_text()
        # The prefix CLEANUP_IMAGES removes from every node.
        self.assertTrue(log.startswith(f"{self.root}/local/madengine_job_42_"), log)
        self.assertIn("run --manifest-file manifest.json --live-output builds= rank=0", log)

    def test_a_failure_is_passed_on(self):
        self.assertEqual(self.run_script(3)[0].returncode, 3)


if __name__ == "__main__":
    unittest.main()
