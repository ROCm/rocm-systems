"""Tests for the nccl.m2n vLLM weight-sync workload: the first correctness-scored one.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import csv
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
import test_madengine as tm

WORKLOAD = "nccl-m2n-vllm-weight-sync"
CONFIG = tm.WORKLOAD_CONFIGS[WORKLOAD]
REPO = Path(__file__).resolve().parents[5]
SCRIPTS = REPO / "projects" / "rccl" / "contrib" / "nccl_m2n" / "scripts"


class WorkloadShape(unittest.TestCase):

    def test_it_is_scored_as_a_verdict_not_a_ratio(self):
        self.assertTrue(tm.is_correctness(CONFIG))
        # No metric_key: there is no throughput number, and a key naming one would send
        # collect_phase_results() looking for rows the driver never writes.
        self.assertNotIn("metric_key", CONFIG)
        self.assertNotIn("precisions", CONFIG)

    def test_every_other_workload_is_still_an_ab(self):
        for name, config in tm.WORKLOAD_CONFIGS.items():
            if name == WORKLOAD:
                continue
            with self.subTest(workload=name):
                self.assertFalse(tm.is_correctness(config))
                self.assertIn("metric_key", config)

    def test_the_roles_fit_the_nodes(self):
        self.assertEqual(CONFIG["required_nodes"], 2)
        # On two nodes each role gets a node to itself, so neither may exceed one node.
        self.assertLessEqual(CONFIG["trainer_ranks"], CONFIG["gpus_per_node"])
        self.assertLessEqual(CONFIG["tensor_parallel"], CONFIG["gpus_per_node"])

    def test_it_is_ruby_only(self):
        # Crusoe's docker-authz plugin refuses --privileged, which this card needs.
        self.assertEqual(CONFIG["clusters"], ["ruby"])
        self.assertIn("--privileged", CONFIG["docker_run_options"])

    def test_the_gin_env_is_present(self):
        # Not tuning: the reshard window signals peers through proxy GIN on
        # cuMem/DMA-BUF buffers, so without these the transfer does not work.
        for key in ("NCCL_GIN_ENABLE", "NCCL_GIN_TYPE",
                    "NCCL_CUMEM_ENABLE", "NCCL_DMABUF_ENABLE"):
            self.assertEqual(CONFIG["env_vars"][key], "1" if key != "NCCL_GIN_TYPE" else "2")

    def test_launch_order_implicit_is_not_set(self):
        # Setting it makes vLLM's own serving nondeterministic on RCCL, which would
        # break the determinism precondition the whole check rests on.
        self.assertNotIn("NCCL_LAUNCH_ORDER_IMPLICIT", CONFIG["env_vars"])
        self.assertNotIn("NCCL_LAUNCH_ORDER_IMPLICIT", tm.m2n_vllm_launcher(CONFIG))


class PayloadRenders(unittest.TestCase):

    def test_every_placeholder_is_substituted(self):
        # The guard in m2n_vllm_payload() is the real check; this proves it passes for
        # the arch the workload runs on, so a new placeholder cannot ship unreplaced.
        payload = tm.m2n_vllm_payload(CONFIG["gpu_target"])
        self.assertNotIn("__", payload.replace("__init__", ""))
        self.assertIn(tm.VLLM_REF, payload)
        self.assertIn(tm.M2N_VLLM_MODEL_REVISION, payload)
        self.assertIn(CONFIG["gpu_target"], payload)

    def test_an_unknown_placeholder_is_refused(self):
        original = tm.M2N_VLLM_PAYLOAD
        tm.M2N_VLLM_PAYLOAD = original + "\nRUN echo __NOT_A_PIN__\n"
        self.addCleanup(setattr, tm, "M2N_VLLM_PAYLOAD", original)
        with self.assertRaisesRegex(RuntimeError, "__NOT_A_PIN__"):
            tm.m2n_vllm_payload("gfx950")

    def test_the_model_download_layer_turns_offline_off(self):
        # HF_HUB_OFFLINE is set for the run; the download layer must escape it or the
        # image build fails on a cache miss it is forbidden to fill.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertIn("HF_HUB_OFFLINE=0", payload)
        self.assertIn("ENV HF_HUB_OFFLINE=1", payload)

    def test_the_patch_is_applied_before_the_vllm_wheel_is_built(self):
        # Not "before the first pip wheel": the nccl4py and nccl-extensions wheels are
        # built earlier and have nothing to do with the patch.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertLess(payload.index(tm.VLLM_PATCH), payload.index("/opt/vllm_whl"))

    def test_the_wheels_are_built_after_the_librccl_swap(self):
        # They must link this run's library; built before the swap they would link the
        # image's own RCCL and the run would measure the wrong one.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertIn("libnccl_m2n.so", payload)
        self.assertLess(payload.index("COPY m2n_src/"), payload.index("libnccl_m2n.so"))


class PayloadFilesArePresent(unittest.TestCase):
    """The overlay copies these out of the checkout, so a rename must fail here."""

    def test_the_driver_and_patch_are_in_the_tree(self):
        for name in ("nccl_m2n_vllm_sync.py", "nccl_m2n_vllm_sitecustomize.py",
                     tm.VLLM_PATCH):
            with self.subTest(name=name):
                self.assertTrue((SCRIPTS / name).is_file(), SCRIPTS / name)

    def test_the_driver_takes_the_server_wrapper(self):
        # The containerised path depends on it: the built-in srun cannot start a
        # container, and a silently-ignored flag would run the server on the host.
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn("--server-wrapper", text)
        self.assertIn("args.server_wrapper", text)

    def test_the_wrapper_is_additive(self):
        # The CoCo lane passes no --server-wrapper and must keep its built-in srun.
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn('"--server-wrapper",\n        default="",', text)
        self.assertIn('if args.server_wrapper != "":', text)


class CollectVerdict(unittest.TestCase):

    def run_dir(self) -> Path:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        return tmp

    def write_perf(self, run_dir: Path, status: str, message: str = "") -> None:
        with open(run_dir / "perf.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["model", "performance", "metric", "status", "message"])
            writer.writerow([CONFIG["model_repo"], "1", tm.VERDICT_METRIC, status, message])

    def test_a_success_row_passes(self):
        run_dir = self.run_dir()
        self.write_perf(run_dir, "SUCCESS")
        verdict = tm.collect_verdict(run_dir)
        self.assertEqual(verdict["status"], "pass")
        self.assertEqual(verdict["source"], "structured")

    def test_a_failure_row_fails_and_keeps_its_message(self):
        run_dir = self.run_dir()
        self.write_perf(run_dir, "FAILURE", "FAIL round 1: 2/4 completions match")
        verdict = tm.collect_verdict(run_dir)
        self.assertEqual(verdict["status"], "fail")
        self.assertIn("round 1", verdict["message"])

    def test_the_driver_log_is_read_when_the_csv_is_missing(self):
        # A card killed before it wrote the CSV still said why in its stdout, and
        # "no results" would send the reader to the wrong place.
        run_dir = self.run_dir()
        (run_dir / "m2n_vllm_driver.log").write_text(
            "[driver] server ready in 98s\n"
            "FAIL round 0: 4/4 completions match the reference\n"
            "RESULT FAIL trainer exit 1\n"
        )
        verdict = tm.collect_verdict(run_dir)
        self.assertEqual(verdict["status"], "fail")
        self.assertEqual(verdict["source"], "driver_log")
        self.assertTrue(verdict["message"].startswith("FAIL round 0"))

    def test_a_passing_driver_log_passes(self):
        run_dir = self.run_dir()
        (run_dir / "m2n_vllm_driver.log").write_text(
            "[trainer] round 1: weights x0.5, 4/4 completions identical: PASS\n"
            "RESULT PASS\n"
        )
        self.assertEqual(tm.collect_verdict(run_dir)["status"], "pass")

    def test_nothing_at_all_is_a_failure(self):
        verdict = tm.collect_verdict(self.run_dir())
        self.assertEqual(verdict["status"], "fail")
        self.assertEqual(verdict["source"], "none")

    def test_a_pass_marker_with_a_fail_line_still_fails(self):
        # The driver prints its rounds before its verdict, so a run that printed both
        # is a run whose verdict cannot be trusted.
        run_dir = self.run_dir()
        (run_dir / "m2n_vllm_driver.log").write_text(
            "FAIL server is not deterministic before any sync\nRESULT PASS\n"
        )
        self.assertEqual(tm.collect_verdict(run_dir)["status"], "fail")


class Manifest(unittest.TestCase):

    def manifest(self, nodes: int = 2) -> dict:
        import json
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "scripts" / "nccl_m2n_vllm").mkdir(parents=True)
        path = tm.generate_manifest(
            WORKLOAD, CONFIG, tm.CLUSTER_CONFIGS["ruby"],
            "overlay:tag", nodes, tmp,
        )
        return json.loads(path.read_text())

    def test_it_asks_for_the_self_managed_launcher(self):
        distributed = self.manifest()["deployment_config"]["distributed"]
        self.assertEqual(distributed["launcher"], "slurm_multi")

    def test_the_node_fields_agree(self):
        # madengine sizes the allocation from slurm.nodes and the launcher from
        # distributed.nnodes; a mismatch makes sbatch and the workload disagree.
        config = self.manifest()["deployment_config"]
        self.assertEqual(config["slurm"]["nodes"], config["distributed"]["nnodes"])
        self.assertEqual(config["slurm"]["nodes"], 2)
        self.assertNotIn("nodelist", config["slurm"])

    def test_it_names_the_slurm_script_not_run_sh(self):
        model = self.manifest()["built_models"]["overlay"]
        self.assertTrue(model["scripts"].endswith("run.slurm"), model["scripts"])

    def test_the_launcher_gets_the_topology_from_the_env(self):
        manifest = self.manifest()
        env = manifest["context"]["docker_env_vars"]
        self.assertEqual(env["TRAINER_RANKS"], str(CONFIG["trainer_ranks"]))
        self.assertEqual(env["TP"], str(CONFIG["tensor_parallel"]))
        self.assertIn("--privileged", env["M2N_DOCKER_RUN_OPTIONS"])
        # args would land as ignored positional arguments on `bash run.slurm`.
        self.assertEqual(manifest["built_models"]["overlay"]["args"], "")

    def test_ib_is_on_in_both_env_blocks(self):
        # madengine's multi-node preset sets NCCL_IB_DISABLE=1, and a run that takes it
        # goes over TCP while still reporting a verdict.
        manifest = self.manifest()
        for block in (manifest["context"]["docker_env_vars"],
                      manifest["deployment_config"]["env_vars"]):
            self.assertEqual(block["NCCL_IB_DISABLE"], "0")
            self.assertEqual(block["NCCL_IB_HCA"],
                             tm.CLUSTER_CONFIGS["ruby"]["nccl_env"]["NCCL_IB_HCA"])


class Launcher(unittest.TestCase):

    def setUp(self):
        self.text = tm.m2n_vllm_launcher(CONFIG)

    def test_it_is_bash_and_names_the_model_directory(self):
        self.assertTrue(self.text.startswith("#!/bin/bash"))
        self.assertIn("/opt/models/" + tm.M2N_VLLM_MODEL_REPO.rsplit("/", 1)[-1],
                      self.text)
        self.assertNotIn("__MODEL_NAME__", self.text)

    def test_it_hard_codes_no_nodelist(self):
        # Bad nodes are excluded per job by RCCL_MADENGINE_SLURM_EXCLUDE, which reaches
        # salloc; a nodelist here would override that silently.
        self.assertNotIn("--nodelist", self.text)
        self.assertNotIn("c15-18", self.text)
        self.assertIn("scontrol show hostnames", self.text)

    def test_the_server_step_keeps_the_affinity_workaround(self):
        # Without the unsets plus --whole a one-task step gets only that task's CPUs and
        # RCCL fails to pin the GPU-local cores with sched_setaffinity EINVAL.
        self.assertIn("-u SLURM_CPUS_PER_TASK", self.text)
        self.assertIn("-u SLURM_TRES_PER_TASK", self.text)
        self.assertIn("--whole", self.text)
        self.assertIn("--cpu-bind=none", self.text)

    def test_the_port_is_below_the_ephemeral_floor(self):
        # 10000 + job_id % 10000 stays under 32768, where another socket could already
        # hold it, and clear of the nccl-m2n-py rendezvous band at 20000-29999.
        self.assertIn("10000 + ${SLURM_JOB_ID:-0} % 10000", self.text)

    def test_it_writes_the_full_perf_schema(self):
        # A self-managed card's CSV is read as-is, so it owes every column itself.
        self.assertIn("model,performance,metric,status,message", self.text)
        self.assertIn(tm.VERDICT_PASS, self.text)
        self.assertIn(tm.VERDICT_METRIC, self.text)

    def test_the_verdict_comes_from_the_driver_not_the_exit_code_alone(self):
        self.assertIn("RESULT PASS", self.text)
        self.assertIn("PIPESTATUS", self.text)


if __name__ == "__main__":
    unittest.main()
