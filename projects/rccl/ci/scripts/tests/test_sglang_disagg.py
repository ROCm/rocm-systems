"""Tests for the sglang-disagg family in test_madengine.py.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import contextlib
import json
import os
import subprocess
import re
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent.parent))
import test_madengine as tm

WORKLOAD = "deepseek-r1-sglang-disagg"
CONFIG = tm.WORKLOAD_CONFIGS[WORKLOAD]
RUBY = tm.CLUSTER_CONFIGS["ruby"]
MAD_DOCKERFILE = """\
# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
ARG BASE_DOCKER=rocm/sgl-dev:v0.5.16-rocm720-mi35x-20260807
FROM $BASE_DOCKER
RUN echo payload
"""


def sweep_row(point: str, metric: str, value: float, status: str = "SUCCESS") -> dict:
    return {"model": f"{CONFIG['model_repo']}_2p2d_{point}", "metric": metric,
            "performance": value, "training_precision": "",
            "multi_results": {"launcher": "sglang-disagg"}, "status": status}


class TempWork(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name) / "work"
        (self.work / "scripts" / "sglang_disagg").mkdir(parents=True)
        (self.work / "MAD" / "docker").mkdir(parents=True)
        (self.work / "MAD" / tm.SGLANG_MAD_DOCKERFILE).write_text(MAD_DOCKERFILE)

    def manifest(self, phase: str) -> dict:
        run_dir = tm.prepare_phase_dir(self.work, phase)
        path = tm.generate_manifest(
            WORKLOAD, CONFIG, RUBY, f"image-{phase}", CONFIG["required_nodes"],
            self.work, run_dir=run_dir,
            dockerfile_name=tm.OVERLAY_DOCKERFILES[phase],
        )
        return json.loads(path.read_text())


class SweepTest(unittest.TestCase):
    def test_every_gate_point_is_benchmarked(self):
        env = CONFIG["env_vars"]
        combos = set(env["BENCHMARK_COMBINATIONS"].split())
        levels = set(env["BENCHMARK_CONCURRENCY_LEVELS"].split())
        for point in CONFIG["precisions"]:
            isl, osl, con = re.fullmatch(r"isl(\d+)_osl(\d+)_con(\d+)", point).groups()
            self.assertIn(f"{isl}/{osl}", combos, point)
            self.assertIn(con, levels, point)


class GenerateManifestTest(TempWork):
    def test_launcher_and_layout(self):
        m = self.manifest(tm.CANDIDATE)
        dist = m["deployment_config"]["distributed"]
        self.assertEqual(dist["launcher"], "sglang-disagg")
        self.assertEqual(dist["sglang_disagg"], {"prefill_nodes": 2, "decode_nodes": 2})
        self.assertEqual(dist["nnodes"], 4)
        model = m["built_models"]["overlay"]
        self.assertEqual(model["scripts"], "scripts/sglang_disagg/run.sh")
        self.assertIn("--xp 2 --yd 2", model["args"])
        for env in (m["context"]["docker_env_vars"], m["deployment_config"]["env_vars"]):
            self.assertEqual(env["MOE_A2A_BACKEND"], "none")
            self.assertEqual(env["NCCL_DEBUG"], "INFO")
            self.assertEqual(env["SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"], "0")
            self.assertEqual(env["OMP_NUM_THREADS"], "8")

    def test_docker_options(self):
        opts = self.manifest(tm.CANDIDATE)["built_models"]["overlay"][
            "additional_docker_run_options"]
        self.assertTrue(opts.startswith("--init "), opts)
        self.assertIn("-v /apps/data/models:/models:ro", opts)
        self.assertNotIn("libibverbs", opts, "the image's own rdma-core must win")

    def test_every_cluster_mounts_the_model_path(self):
        """Otherwise run.sh downloads the weights into the container."""
        model_path = CONFIG["env_vars"]["MODEL_PATH"]
        self.assertIn(f"--model-path {model_path} ", CONFIG["model_args"])
        for name, cluster in tm.CLUSTER_CONFIGS.items():
            targets = list(cluster["model_mounts"].values())
            with self.subTest(cluster=name):
                self.assertTrue(any(model_path == t or model_path.startswith(t + "/")
                                    for t in targets), targets)

    def test_each_phase_gets_its_own_shared_run_logs(self):
        mounts = {}
        for phase in (tm.BASELINE, tm.CANDIDATE):
            opts = self.manifest(phase)["built_models"]["overlay"][
                "additional_docker_run_options"]
            run_logs = self.work / "ab" / phase / "slurm_output" / "run_logs"
            self.assertIn(f"-v {run_logs}:/run_logs", opts)
            self.assertEqual(stat.S_IMODE(run_logs.stat().st_mode), 0o1777)
            mounts[phase] = run_logs
        self.assertNotEqual(mounts[tm.BASELINE], mounts[tm.CANDIDATE])

    def test_megatron_keeps_host_ib_libs(self):
        config = tm.WORKLOAD_CONFIGS["llama-3.1-70b-training"]
        (self.work / "scripts" / "primus_megatron-lm").mkdir()
        path = tm.generate_manifest("llama-3.1-70b-training", config, RUBY, "img", 2,
                                    self.work)
        opts = json.loads(path.read_text())["built_models"]["overlay"][
            "additional_docker_run_options"]
        self.assertIn("libibverbs", opts)
        self.assertNotIn("/run_logs", opts)

    def test_repro_bundle_points_run_logs_at_the_submit_dir(self):
        m = tm.repro_manifest(self.manifest(tm.CANDIDATE), self.work)
        opts = m["built_models"]["overlay"]["additional_docker_run_options"]
        self.assertIn("-v ${SLURM_SUBMIT_DIR}/slurm_output/run_logs:/run_logs", opts)
        self.assertNotIn(str(self.work), opts)


class RecipeTest(TempWork):
    def test_base_pinned_and_patchelf_added(self):
        text = tm.sglang_recipe(self.work / "MAD", "rocm/sgl-dev@sha256:abc")
        self.assertIn("\nFROM rocm/sgl-dev@sha256:abc\n", text)
        self.assertNotIn("FROM $BASE_DOCKER", text)
        self.assertTrue(text.rstrip().endswith(tm.SGLANG_SWAP_TOOLS.rstrip()))
        self.assertLess(text.index("RUN echo payload"), text.index("patchelf"))

    def test_swap_keeps_a_dt_rpath_a_dt_rpath(self):
        snippet = tm._librccl_swap_snippet(kpack=True)
        self.assertIn("grep -qF '(RPATH)'; then tag=--force-rpath", snippet)
        self.assertIn('patchelf $tag --set-rpath "$rp" "$t"', snippet)

    def test_unexpected_recipe_fails(self):
        (self.work / "MAD" / tm.SGLANG_MAD_DOCKERFILE).write_text("FROM ubuntu\n")
        with self.assertRaisesRegex(RuntimeError, "FROM \\$BASE_DOCKER"):
            tm.sglang_recipe(self.work / "MAD", "x")


class CollectResultsTest(unittest.TestCase):
    def test_only_gate_points_keyed_by_point(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            rows = [
                sweep_row("isl1024_osl1024_con8", CONFIG["metric_key"], 217.2),
                sweep_row("isl1024_osl1024_con64", CONFIG["metric_key"], 1638.6),
                sweep_row("isl1024_osl1024_con64", "mean_itl_ms", 37.2),
                sweep_row("isl8192_osl1024_con64", CONFIG["metric_key"], 1229.3, "FAILURE"),
            ]
            (run_dir / "perf_entry_super.json").write_text(json.dumps(rows))
            results = tm.collect_phase_results(
                run_dir, CONFIG["metric_key"], only=CONFIG["precisions"])
        got = {(r["precision"], r["metric_value"], r["status"]) for r in results}
        self.assertEqual(got, {("isl1024_osl1024_con64", 1638.6, "pass"),
                               ("isl8192_osl1024_con64", 1229.3, "fail")})

    def test_training_rows_unaffected(self):
        row = {"model": "primus_x_Llama-3.1-70B", "metric": "tok_per_s_per_gpu_avg",
               "performance": 1519.5, "training_precision": "",
               "multi_results": {"precision": "BF16"}, "status": "SUCCESS"}
        self.assertEqual(tm._row_precision(row), "BF16")
        self.assertEqual(tm._row_precision({"model": "primus_x_Llama-3.1-70B"}), "")


class BannerLogsTest(unittest.TestCase):
    def test_server_logs_preferred_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            out = run_dir / "slurm_output"
            logs = out / "run_logs" / "79405"
            logs.mkdir(parents=True)
            (out / "madengine-x_79405_node_0.out").write_text("no banner here\n")
            banner = "h:1:1 [0] NCCL INFO RCCL version : 2.32.3-develop:2b88119\n"
            for name in ("prefill_NODE0.log", "prefill_NODE1.log",
                         "decode_NODE2.log", "decode_NODE3.log"):
                (logs / name).write_text(banner)
            (logs / "proxy_NODE0.log").write_text("router\n")
            self.assertEqual(tm.rccl_banner_logs(run_dir),
                             [out / "madengine-x_79405_node_0.out"])
            tm.snapshot_server_logs(run_dir, "79405")
            self.assertEqual([p.name for p in tm.rccl_banner_logs(run_dir)],
                             ["decode_NODE2.log", "decode_NODE3.log",
                              "prefill_NODE0.log", "prefill_NODE1.log"])
            self.assertTrue(all(p.parent == out / tm.SERVER_LOGS
                                for p in tm.rccl_banner_logs(run_dir)))
            snapshot = out / tm.SERVER_LOGS
            ok, msg = tm.verify_rccl_replacement(
                run_dir, {"version": "2.32.3-develop:2b88119"}, 4)
            self.assertTrue(ok, msg)
            (snapshot / "decode_NODE3.log").write_text("died before init\n")
            ok, _ = tm.verify_rccl_replacement(
                run_dir, {"version": "2.32.3-develop:2b88119"}, 4)
            self.assertFalse(ok)
            (snapshot / "decode_NODE3.log").unlink()
            ok, msg = tm.verify_rccl_replacement(
                run_dir, {"version": "2.32.3-develop:2b88119"}, 4)
            self.assertFalse(ok)
            self.assertIn("node(s) 3 of 4", msg)


class PlantedServerLogsTest(unittest.TestCase):
    """run_logs is world-writable; only what this run's job wrote is copied out."""

    BANNER = "h:1:1 [0] NCCL INFO RCCL version : 2.32.3-develop:2b88119\n"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.run_logs = self.run_dir / "slurm_output" / "run_logs"
        self.run_logs.mkdir(parents=True)

    def write_logs(self, job: str) -> Path:
        logs = self.run_logs / job
        logs.mkdir()
        for name in ("prefill_NODE0.log", "decode_NODE1.log"):
            (logs / name).write_text(self.BANNER)
        return logs

    def snapshot(self, job: str = "79405") -> list[str]:
        return [p.name for p in tm.snapshot_server_logs(self.run_dir, job)]

    def owned_by_someone_else(self, name: str):
        real_lstat, real_fstat = Path.lstat, os.fstat
        stranger = max(os.getuid(), 65534) + 1

        def foreign(st):
            fields = list(st)
            fields[stat.ST_UID] = stranger
            return os.stat_result(fields)

        def lstat(path):
            st = real_lstat(path)
            return foreign(st) if path.name == name else st

        def fstat(fd):
            st = real_fstat(fd)
            linked = os.readlink(f"/proc/self/fd/{fd}")
            return foreign(st) if os.path.basename(linked) == name else st

        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(Path, "lstat", lstat))
        stack.enter_context(mock.patch.object(tm.os, "fstat", fstat))
        return stack

    def test_the_copies_are_what_the_job_wrote(self):
        self.write_logs("79405")
        self.assertEqual(self.snapshot(), ["decode_NODE1.log", "prefill_NODE0.log"])
        snapshot = self.run_dir / "slurm_output" / tm.SERVER_LOGS
        self.assertEqual((snapshot / "decode_NODE1.log").read_text(), self.BANNER)
        self.assertEqual(stat.S_IMODE(snapshot.stat().st_mode) & 0o022, 0)
        self.assertEqual(stat.S_IMODE((snapshot / "decode_NODE1.log").stat().st_mode), 0o600)

    def test_another_jobs_logs_are_ignored(self):
        self.write_logs("11111")
        self.assertEqual(self.snapshot(), [])
        self.assertEqual(self.snapshot(""), [])

    def test_a_directory_another_user_created_is_ignored(self):
        self.write_logs("79405")
        with self.owned_by_someone_else("79405"):
            self.assertEqual(self.snapshot(), [])

    def test_a_log_another_user_wrote_is_ignored(self):
        self.write_logs("79405")
        with self.owned_by_someone_else("decode_NODE1.log"):
            self.assertEqual(self.snapshot(), ["prefill_NODE0.log"])

    def test_a_symlinked_job_directory_is_ignored(self):
        real = self.write_logs("elsewhere")
        (self.run_logs / "79405").symlink_to(real)
        self.assertEqual(self.snapshot(), [])

    def test_a_symlinked_log_is_not_followed(self):
        logs = self.write_logs("79405")
        secret = self.run_dir / "secret"
        secret.write_text("runner's own file\n")
        (logs / "decode_NODE1.log").unlink()
        (logs / "decode_NODE1.log").symlink_to(secret)
        self.assertEqual(self.snapshot(), ["prefill_NODE0.log"])
        ok, msg = tm.verify_rccl_replacement(
            self.run_dir, {"version": "2.32.3-develop:2b88119"}, 2)
        self.assertFalse(ok)
        self.assertIn("node(s) 1 of 2", msg)

    def test_a_fifo_does_not_block(self):
        logs = self.write_logs("79405")
        os.mkfifo(logs / "decode_NODE2.log")
        self.assertEqual(self.snapshot(), ["decode_NODE1.log", "prefill_NODE0.log"])

    def test_squash_never_writes_through_run_logs(self):
        logs = self.write_logs("79405")
        target = self.run_dir / "madengine_results.jsonl"
        target.write_text("results\n")
        spam = b"x NCCL WARN Please note that ncclFoo is deprecated\n" * 3
        (logs / "a.log").write_bytes(spam)
        (logs / "a.log.squash").symlink_to(target)
        tm.squash_log_spam(self.run_dir)
        self.assertEqual(target.read_text(), "results\n")
        self.assertEqual((logs / "a.log").read_bytes(), spam)

    def test_squash_shrinks_the_copies(self):
        logs = self.write_logs("79405")
        spam = b"x NCCL WARN Please note that ncclFoo is deprecated\n" * 3
        (logs / "decode_NODE1.log").write_bytes(self.BANNER.encode() + spam)
        self.snapshot()
        self.assertGreater(tm.squash_log_spam(self.run_dir), 0)
        copy = self.run_dir / "slurm_output" / tm.SERVER_LOGS / "decode_NODE1.log"
        self.assertEqual(copy.read_bytes().count(b"is deprecated'"), 1)
        self.assertEqual(stat.S_IMODE(copy.stat().st_mode), 0o600)
        self.assertEqual((logs / "decode_NODE1.log").read_bytes().count(b"x NCCL"), 3)


class AllocationScriptTest(TempWork):
    def run_allocation(self, workload: str, env: dict,
                       built_images: list[str] | None = None) -> tuple[list[str], str]:
        popen = mock.MagicMock()
        popen.return_value.wait.return_value = 0
        phases = [(tm.BASELINE, self.work / "ab" / tm.BASELINE)]
        with mock.patch.dict(os.environ, env), \
                mock.patch.object(tm.subprocess, "Popen", popen), \
                mock.patch.object(tm.os, "killpg"), \
                mock.patch.object(tm.subprocess, "run"):
            tm.run_ab_in_one_allocation(
                phases, self.work, 4, workload, tm.WORKLOAD_CONFIGS[workload],
                RUBY, timeout_minutes=1, built_images=built_images)
        cmd = popen.call_args.args[0]
        return cmd, (self.work / "ab" / "run_phases.sh").read_text()

    def test_built_images_removed_from_every_node_after_the_phases(self):
        images = ["rocm/sgl-dev:t-mad-36339bd8-run1-abc", "rocm/sgl-dev:t-rccl-gfx950-run1-abc"]
        _, script = self.run_allocation(WORKLOAD, {}, built_images=images)
        lines = script.splitlines()
        cleanup = next(i for i, line in enumerate(lines) if "cleanup_images.sh" in line)
        self.assertGreater(cleanup, max(i for i, line in enumerate(lines)
                                        if line.startswith("madengine run")))
        self.assertIn('--ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1', lines[cleanup])
        self.assertTrue(lines[cleanup].endswith(" ".join(images) + " || true"))
        self.assertTrue((self.work / "ab" / "cleanup_images.sh").is_file())
        # Node workspaces are cleaned up even when no image was built; the
        # stock base is only the helper, never removed.
        _, script = self.run_allocation(WORKLOAD, {})
        cleanup = next(line for line in script.splitlines() if "cleanup_images.sh" in line)
        self.assertTrue(cleanup.endswith(
            "cleanup_images.sh " + tm.WORKLOAD_CONFIGS[WORKLOAD]["base_image"] + " || true"))

    def test_dns_preflight_for_sglang_only(self):
        _, script = self.run_allocation(WORKLOAD, {})
        self.assertIn("preflight_dns.sh", script)
        self.assertTrue((self.work / "ab" / "preflight_dns.sh").is_file())
        _, script = self.run_allocation("llama-3.1-405b-maxtext", {})
        self.assertNotIn("preflight_dns.sh", script)

    def test_host_memory_released_before_each_sglang_phase(self):
        _, script = self.run_allocation(WORKLOAD, {})
        lines = script.splitlines()
        release = next(i for i, line in enumerate(lines) if "release_node.sh" in line)
        self.assertLess(release, next(i for i, line in enumerate(lines)
                                      if line.startswith("madengine run")))
        self.assertIn('--ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1', lines[release])
        self.assertTrue((self.work / "ab" / "release_node.sh").is_file())
        _, script = self.run_allocation("llama-3.1-405b-maxtext", {})
        self.assertNotIn("release_node.sh", script)

    def test_leftover_containers_removed_before_each_phase_and_at_the_end(self):
        images = ["ours:1", "ours:2"]
        _, script = self.run_allocation(WORKLOAD, {}, built_images=images)
        release = next(line for line in script.splitlines() if "release_node.sh" in line)
        self.assertTrue(release.endswith("release_node.sh ours:1 ours:2"))
        stubs, calls = self.work / "bin", self.work / "calls"
        stubs.mkdir()
        for name, body in {
            "docker": f'echo "$@" >> {calls}\n[ "$1" = ps ] && echo "c-${{4#ancestor=}}"; exit 0',
            "sudo": "exit 1",
        }.items():
            (stubs / name).write_text(f"#!/bin/bash\n{body}\n")
            (stubs / name).chmod(0o755)
        env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "SLURM_JOB_ID": ""}
        for name, args in (("release_node.sh", images), ("cleanup_images.sh", ["base:1", *images])):
            calls.write_text("")
            subprocess.run(["bash", str(self.work / "ab" / name), *args], env=env, check=True,
                           stdout=subprocess.DEVNULL, timeout=60)
            removed = [c for c in calls.read_text().splitlines() if c.startswith("rm ")]
            self.assertEqual(removed, ["rm -f c-ours:1", "rm -f c-ours:2"], name)

    def run_script(self, server_log_line: str) -> tuple[str, dict[str, str]]:
        """Run the generated script on stub commands: (output, phase exit codes).

        The stub madengine logs *server_log_line*, then runs until its step is
        cancelled or, when the line is no KV failure, ends by itself.
        """
        tenths = 200 if tm.KV_FAILURE.decode() in server_log_line else 40
        phases = [(p, self.work / "ab" / p) for p in (tm.BASELINE, tm.CANDIDATE)]
        for _, run_dir in phases:
            (run_dir / "slurm_output" / "run_logs").mkdir(parents=True)
        with mock.patch.object(tm.subprocess, "Popen") as popen, \
                mock.patch.object(tm.os, "killpg"), \
                mock.patch.object(tm.subprocess, "run"), \
                mock.patch.dict(os.environ, {"MADENGINE_SLURM_EXCLUDE": ""}):
            popen.return_value.wait.return_value = 0
            tm.run_ab_in_one_allocation(
                phases, self.work, 4, WORKLOAD, tm.WORKLOAD_CONFIGS[WORKLOAD],
                RUBY, timeout_minutes=1, built_images=["ours:1"])
        stubs, cancelled = self.work / "bin", self.work / "cancelled"
        stubs.mkdir()
        for name, body in {
            "srun": "exit 0",
            "squeue": 'printf "77.batch\\n77.extern\\n77.3\\n"',
            "scancel": f'echo "$@" >> {cancelled}',
            "madengine": (
                "d=slurm_output/run_logs/$SLURM_JOB_ID; mkdir -p $d\n"
                f"echo '{server_log_line}' > $d/decode_NODE3.log\n"
                f"for i in $(seq {tenths}); do [ -e {cancelled} ] && exit 3; sleep 0.1; done"),
        }.items():
            (stubs / name).write_text(f"#!/bin/bash\n{body}\n")
            (stubs / name).chmod(0o755)
        done = subprocess.run(
            ["bash", str(self.work / "ab" / "run_phases.sh")],
            env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "SLURM_JOB_ID": "77",
                 "SLURM_JOB_NODELIST": "n[1-4]", "SLURM_JOB_NUM_NODES": "4",
                 "KV_WATCH_INTERVAL": "0.2"},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        self.cancelled = cancelled.read_text().split() if cancelled.exists() else []
        return done.stdout, {p: (d / "exit_code").read_text().strip()
                             for p, d in phases if (d / "exit_code").exists()}

    def test_kv_transfer_failure_stops_the_phase_and_skips_the_next(self):
        out, codes = self.run_script("nixlBackendError: NIXL_ERR_BACKEND")
        self.assertEqual(self.cancelled, ["77.3"])  # the step, never the allocation
        self.assertEqual(codes, {tm.BASELINE: "3"})
        self.assertEqual((self.work / "ab" / "kv_transfer_failed").read_text(), tm.BASELINE)
        self.assertIn("::error::KV transfer failed (NIXL_ERR_BACKEND in decode_NODE3.log)", out)
        self.assertIn("skipped: KV transfer failed", out)
        self.assertIn("===== cleanup", out)

    def test_a_stopped_phase_fails_even_if_madengine_exited_zero(self):
        phases = [(p, self.work / "ab" / p) for p in (tm.BASELINE, tm.CANDIDATE)]
        for _, run_dir in phases:
            run_dir.mkdir(parents=True)
        marker = self.work / "ab" / "kv_transfer_failed"

        def allocation(timeout=None):
            for _, run_dir in phases:
                (run_dir / "exit_code").write_text("0\n")
            marker.write_text(tm.CANDIDATE)
            return 0

        with mock.patch.object(tm.subprocess, "Popen") as popen, \
                mock.patch.object(tm.os, "killpg"), \
                mock.patch.object(tm.subprocess, "run"), \
                mock.patch.dict(os.environ, {"MADENGINE_SLURM_EXCLUDE": ""}):
            popen.return_value.wait.side_effect = allocation
            result = tm.run_ab_in_one_allocation(
                phases, self.work, 4, WORKLOAD, tm.WORKLOAD_CONFIGS[WORKLOAD],
                RUBY, timeout_minutes=1)
        self.assertEqual(result["exit_codes"], {tm.BASELINE: 0, tm.CANDIDATE: 1})

    def test_a_failed_cancel_is_tried_again(self):
        def done(stdout=""):
            return subprocess.CompletedProcess([], 0, stdout=stdout)

        error = subprocess.CalledProcessError(1, "slurm")
        answers = [error,                         # squeue fails
                   done("77.batch\n77.extern\n"),  # no step to cancel yet
                   done("77.extern\n77.3\n"), error,  # scancel fails
                   subprocess.TimeoutExpired("squeue", 60),
                   done("77.3\n"), done()]
        failed = self.work / "failed"
        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "77"}), \
                mock.patch.object(tm, "kv_transfer_failure", return_value="decode_NODE3.log"), \
                mock.patch.object(tm.time, "sleep") as sleep, \
                mock.patch("sys.stdout"), \
                mock.patch.object(tm.subprocess, "run", side_effect=answers) as run:
            tm.watch_kv_transfer(self.work, failed, 60)
        self.assertEqual(run.call_count, len(answers))
        self.assertEqual(run.call_args.args[0], ["scancel", "77.3"])
        self.assertEqual(sleep.call_count, 5)  # the first look, then one per failure
        self.assertEqual(failed.read_text(), self.work.name)

    def test_a_log_this_run_did_not_write_stops_nothing(self):
        job_dir = self.work / "slurm_output" / "run_logs" / "77"
        job_dir.mkdir(parents=True)
        planted = self.work / "planted.log"
        planted.write_text("NIXL_ERR_BACKEND\n")
        (job_dir / "decode_NODE1.log").symlink_to(planted)
        os.mkfifo(job_dir / "decode_NODE2.log")
        self.assertIsNone(tm.kv_transfer_failure(self.work, "77"))
        log_file = job_dir / "decode_NODE3.log"
        log_file.write_text("NIXL_ERR_BACKEND\n")
        self.assertEqual(tm.kv_transfer_failure(self.work, "77"), log_file.name)
        with mock.patch.object(tm, "server_log_owners", return_value={os.getuid() + 1}):
            self.assertIsNone(tm.kv_transfer_failure(self.work, "77"))

    def test_a_prefill_log_can_report_the_failure(self):
        job_dir = self.work / "slurm_output" / "run_logs" / "77"
        job_dir.mkdir(parents=True)
        (job_dir / "decode_NODE1.log").write_text("Decode batch\n")
        (job_dir / "prefill_NODE0.log").write_text("NIXL_ERR_BACKEND\n")
        self.assertEqual(tm.kv_transfer_failure(self.work, "77"), "prefill_NODE0.log")

    def test_healthy_phases_both_run_to_the_end(self):
        out, codes = self.run_script("Decode batch, #running-req: 1")
        self.assertEqual(self.cancelled, [])
        self.assertEqual(codes, {tm.BASELINE: "0", tm.CANDIDATE: "0"})
        self.assertNotIn("KV transfer failed", out)
        self.assertNotIn("Killed", out)

    def test_kv_transfer_watched_for_sglang_only(self):
        _, script = self.run_allocation(WORKLOAD, {})
        self.assertIn("watch_kv_transfer", script)
        self.assertIn(f"export SLURM_WAIT={tm.SGLANG_SRUN_WAIT_SECONDS}", script)
        _, script = self.run_allocation("llama-3.1-405b-maxtext", {})
        self.assertNotIn("watch_kv_transfer", script)
        self.assertNotIn("SLURM_WAIT", script)

    def test_exclude_from_environment(self):
        cmd, _ = self.run_allocation(WORKLOAD, {"MADENGINE_SLURM_EXCLUDE": "n[01-02],n07"})
        self.assertEqual(cmd[cmd.index("--exclude") + 1], "n[01-02],n07")
        cmd, _ = self.run_allocation(WORKLOAD, {"MADENGINE_SLURM_EXCLUDE": ""})
        self.assertNotIn("--exclude", cmd)
        with self.assertRaises(RuntimeError):
            self.run_allocation(WORKLOAD, {"MADENGINE_SLURM_EXCLUDE": "n01; rm -rf /"})


if __name__ == "__main__":
    unittest.main()
