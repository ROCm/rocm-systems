"""Tests for the nccl.m2n vLLM weight-sync workload: the first correctness-scored one.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import csv
import os
import re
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

    def render_overlay(self) -> str:
        """The m2n-vllm Dockerfile as stage_rccl_overlay() actually writes it."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        artifact = tmp / "artifact"
        (artifact / "lib").mkdir(parents=True)
        (artifact / "include").mkdir(parents=True)
        (artifact / "include" / "nccl_device.h").write_text("/* stub */\n")
        lib = artifact / "lib" / "librccl.so"
        lib.write_bytes(b"\x7fELF" + b"\0" * 64)
        work = tmp / "work"
        work.mkdir()
        self.ctx = work / tm.OVERLAY_CTX
        tm.stage_rccl_overlay(
            lib, CONFIG["base_image"], CONFIG["gpu_target"], work,
            family="m2n-vllm", from_ref=CONFIG["base_image"],
        )
        return (self.ctx / tm.OVERLAY_DOCKERFILE).read_text()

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

    def test_the_vllm_source_is_pinned_and_unpatched(self):
        # #62853 merged, so the lane builds the upstream commit directly. A `git apply`
        # reappearing here would mean the vendored backport came back.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertIn(f"checkout --detach {tm.VLLM_REF}", payload)
        self.assertNotIn("git apply", payload)
        self.assertNotIn(".patch", payload)

    def test_the_build_proves_the_ref_carries_the_receiver(self):
        # The import check is what replaced `git apply` as the thing that fails loudly
        # when VLLM_REF moves off a commit that has the trainer API.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertIn("import vllm.distributed.weight_transfer.m2n_trainer", payload)
        self.assertLess(payload.index("/opt/vllm_whl"),
                        payload.index("import vllm.distributed.weight_transfer.m2n_trainer"))

    def test_the_wheel_is_not_labelled_as_the_old_tag(self):
        # The ref is 587 commits past v0.35.0rc0, so calling the wheel 0.33.0 would
        # misname what vllm.__version__ reports in every log.
        self.assertNotEqual(tm.VLLM_VERSION, "0.33.0")
        self.assertIn(tm.VLLM_VERSION, tm.m2n_vllm_payload("gfx950"))

    def test_the_wheels_are_built_after_the_librccl_swap(self):
        # Rendered through stage_rccl_overlay(), not m2n_vllm_payload(): the swap is
        # prepended there, so comparing two offsets inside the payload alone would still
        # pass if the swap moved after it.
        dockerfile = self.render_overlay()
        self.assertIn("SWAP GATE PASS", dockerfile)
        self.assertLess(dockerfile.index("SWAP GATE PASS"),
                        dockerfile.index("libnccl_m2n.so"))

    def test_patchelf_is_installed_before_the_swap_runs_it(self):
        # _librccl_swap_snippet() runs patchelf and readelf, and this base ships neither.
        dockerfile = self.render_overlay()
        self.assertLess(dockerfile.index("binutils patchelf"),
                        dockerfile.index("patchelf --print-rpath"))

    def test_this_builds_rccl_headers_are_staged(self):
        # Against the base image's headers libnccl_m2n compiles for the wrong RCCL.
        dockerfile = self.render_overlay()
        self.assertIn("COPY rccl_include/ /opt/rccl_install/include/", dockerfile)
        self.assertTrue((self.ctx / "rccl_include" / "nccl_device.h").is_file())

    def test_a_build_without_the_headers_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "lib").mkdir()
        lib = tmp / "lib" / "librccl.so"
        lib.write_bytes(b"\x7fELF")
        with self.assertRaisesRegex(RuntimeError, "nccl_device.h"):
            tm._stage_rccl_headers(tmp / "ctx", lib)

    def test_the_tag_cannot_collide_with_a_megatron_image(self):
        # Same base, same RCCL, same run token and same base digest: without the family in
        # the tag this lane and the three Megatron workloads on rocm/primus:v26.4 share
        # one tag for different images, and a node that kept theirs would serve it here.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "lib").mkdir(parents=True)
        (tmp / "include").mkdir(parents=True)
        (tmp / "include" / "nccl_device.h").write_text("/* stub */\n")
        lib = tmp / "lib" / "librccl.so"
        lib.write_bytes(b"\x7fELF" + b"\0" * 64)
        tags = {}
        for family in ("megatron", "m2n-vllm"):
            work = tmp / family
            work.mkdir()
            tags[family] = tm.stage_rccl_overlay(
                lib, CONFIG["base_image"], CONFIG["gpu_target"], work,
                family=family, from_ref=CONFIG["base_image"],
            )
        self.assertNotEqual(tags["megatron"], tags["m2n-vllm"])
        self.assertIn("m2n-vllm", tags["m2n-vllm"])
        # The megatron tag keeps its existing shape, so no other workload's image moves.
        self.assertNotIn("megatron", tags["megatron"])

    def test_the_startup_hooks_are_activated_not_only_copied(self):
        # Copying them into /opt/m2n_share/site does nothing unless both roles load them.
        payload = tm.m2n_vllm_payload("gfx950")
        self.assertIn("ENV PYTHONPATH=/opt/m2n_share/site", payload)
        self.assertIn("ENV NCCL_M2N_SITECUSTOMIZE=", payload)
        self.assertIn("/opt/hipdev", payload)


class PayloadFilesArePresent(unittest.TestCase):
    """The overlay copies these out of the checkout, so a rename must fail here."""

    def test_the_driver_and_hook_are_in_the_tree(self):
        for name in ("nccl_m2n_vllm_sync.py", "nccl_m2n_vllm_sitecustomize.py"):
            with self.subTest(name=name):
                self.assertTrue((SCRIPTS / name).is_file(), SCRIPTS / name)

    def test_the_vendored_backport_is_gone(self):
        # It existed only because #62853 was unmerged. Leaving it would invite someone
        # to apply it on top of a ref that already has the change.
        stale = list(SCRIPTS.glob("vllm-*-pr62853-*.patch"))
        self.assertEqual(stale, [], f"vendored backport still present: {stale}")

    def test_the_driver_uses_the_upstream_source_api(self):
        # ModuleSource replaced the backport's DTensorModuleSource, which never existed
        # upstream, and it takes the module alone.
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn("ModuleSource", text)
        self.assertIn("source=ModuleSource(model)", text)
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("DTensorModuleSource", code)
        self.assertNotIn("m2n_source", code)

    def test_the_driver_takes_the_server_wrapper(self):
        # The containerised path depends on it: the built-in srun cannot start a
        # container, and a silently-ignored flag would run the server on the host.
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn("--server-wrapper", text)
        self.assertIn("args.server_wrapper", text)

    def test_the_wrapper_is_additive(self):
        # Behaviour, not a source grep: the old assertion keyed on the indentation of
        # `default="",` and would have passed a driver that parsed the flag and ignored
        # it. Capture the server argv instead, both with and without a wrapper.
        module = load_driver()
        with_wrapper = capture_server_argv(
            module, server_node="node-b",
            server_wrapper="my-wrapper --node {node} --gpus {gpus} --")
        self.assertEqual(with_wrapper[:2], ["my-wrapper", "--node"])
        self.assertIn("node-b", with_wrapper)
        self.assertIn("--", with_wrapper)

        built_in = capture_server_argv(module, server_node="node-b", server_wrapper="")
        # Unchanged for the CoCo lane, which passes no wrapper.
        self.assertEqual(built_in[:6],
                         ["env", "-u", "SLURM_CPUS_PER_TASK", "-u", "SLURM_TRES_PER_TASK",
                          "srun"])
        self.assertIn("--whole", built_in)

    def test_the_wrapper_substitutes_the_node_and_gpus(self):
        module = load_driver()
        argv = capture_server_argv(
            module, server_node="node-b", server_wrapper="w {node} {gpus} --")
        self.assertEqual(argv[1], "node-b")
        # TP=8 with the server on its own node means GPUs 0..7.
        self.assertEqual(argv[2], "0,1,2,3,4,5,6,7")


def load_driver():
    """The weight-sync driver as a module. Its heavy imports are function-level."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "nccl_m2n_vllm_sync", SCRIPTS / "nccl_m2n_vllm_sync.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture_server_argv(module, server_node="", server_wrapper=""):
    """The argv `driver()` would spawn `vllm serve` with, without running anything."""
    import types

    captured = []

    class _Proc:
        pid = 1234

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _spawn_stub(cmd, *a, **k):
        captured.append(list(cmd))
        return _Proc()

    fake_requests = types.ModuleType("requests")
    fake_requests.RequestException = type("RequestException", (Exception,), {})
    sys.modules.setdefault("requests", fake_requests)

    module._spawn = _spawn_stub
    module._kill_tree = lambda *a, **k: None

    def _not_ready(*a, **k):
        raise RuntimeError("stop after the server is spawned")

    module._wait_ready = _not_ready

    args = module.argparse.Namespace(
        model="/opt/models/Qwen3-0.6B", trainer_ranks=8, tp=8, max_tokens=16,
        trainer=False, url=None, reference=None, mpirun="mpirun", preload="",
        trainer_node="node-a", server_node=server_node or None,
        server_wrapper=server_wrapper, port=12345, server_log="",
        gpu_memory_utilization=0.5, ready_timeout=1.0, trainer_timeout=1.0,
    )
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            module.driver(args)
        except SystemExit:
            pass
    assert captured, "driver() spawned nothing"
    return captured[0]


def run_driver_with_stubs(module, probe_results=None, ready_error="", trainer_times_out=False,
                          server_output=b""):
    """Run ``driver()`` with the server, the probes and the kills stubbed, and return stdout.

    Everything that would touch a GPU, a node or the network is replaced; what is left is
    the control flow that decides the verdict, which is the part worth testing.
    """
    import contextlib
    import io
    import types

    import subprocess as _sp

    class _Proc:
        pid = 1234
        returncode = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            # The second _spawn is the trainer mpirun; time it out when asked, so the
            # timeout branch runs for real instead of being read out of the source.
            if trainer_times_out and getattr(self, "is_trainer", False):
                raise _sp.TimeoutExpired(cmd="mpirun", timeout=timeout or 0)
            return 0

    spawned = []

    def _spawn_stub(*a, **k):
        proc = _Proc()
        proc.is_trainer = len(spawned) > 0     # first is the server, second the trainer
        if not proc.is_trainer and server_output:
            os.write(k["stdout"], server_output)
        spawned.append(proc)
        return proc

    # requests is imported inside driver(); give it a stub so the import resolves and the
    # except clause has a RequestException type to name.
    fake_requests = types.ModuleType("requests")
    fake_requests.RequestException = type("RequestException", (Exception,), {})
    sys.modules.setdefault("requests", fake_requests)

    module._spawn = _spawn_stub
    module._kill_tree = lambda *a, **k: None
    if ready_error:
        def _not_ready(*a, **k):
            raise RuntimeError(ready_error)
        module._wait_ready = _not_ready
    else:
        module._wait_ready = lambda *a, **k: None
    if probe_results is not None:
        calls = iter(probe_results)
        module.probe = lambda *a, **k: next(calls)
        module.PROMPTS = ["only one prompt"]

    args = module.argparse.Namespace(
        model="/opt/models/Qwen3-0.6B", trainer_ranks=8, tp=8, max_tokens=16,
        trainer=False, url=None, reference=None, mpirun="mpirun", preload="",
        trainer_node="node0", server_node=None, server_wrapper="", port=12345,
        server_log="", gpu_memory_utilization=0.5,
        ready_timeout=1.0, trainer_timeout=1.0,
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            module.driver(args)
        except SystemExit:
            pass
    return buf.getvalue()


class PinsAgreeAcrossRecipes(unittest.TestCase):
    """The CI overlay and the manual Dockerfile are separate recipes with the same pins.

    A one-sided bump of hip-python is an ABI mismatch between the nccl4py HIP shim and
    the interpreter's hip-python, which is why this is a test and not a comment.
    """

    def test_hip_python_matches_the_dockerfile(self):
        text = (SCRIPTS / "Dockerfile").read_text()
        m = re.search(r"^ARG HIP_PYTHON_VERSION=(\S+)", text, re.MULTILINE)
        self.assertIsNotNone(m, "the Dockerfile no longer declares HIP_PYTHON_VERSION")
        self.assertEqual(m.group(1), tm.M2N_HIP_PYTHON)

    def test_the_overlay_uses_that_pin(self):
        self.assertIn(f"hip-python=={tm.M2N_HIP_PYTHON}",
                      tm.m2n_vllm_payload("gfx950"))


class DriverCleanup(unittest.TestCase):
    """_kill_tree must reach the process group even when the leader has already gone.

    A crashed `vllm serve` leader with live TP workers is the case that matters: they
    hold their VRAM for the rest of the allocation, and on this lane the server runs on
    the second node where no session sweep reaches it.
    """

    def driver_module(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "nccl_m2n_vllm_sync", SCRIPTS / "nccl_m2n_vllm_sync.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_an_exited_leader_still_gets_the_group_signalled(self):
        module = self.driver_module()
        signals = []

        class _Proc:
            pid = 4321

            def poll(self):          # the leader is already gone
                return 1

            def wait(self, timeout=None):
                return 1

        def fake_killpg(pgid, sig):
            signals.append(sig)
            if len([s for s in signals if s != 0]) >= 2:
                raise ProcessLookupError

        self.addCleanup(setattr, module.os, "killpg", module.os.killpg)
        module.os.killpg = fake_killpg
        module._kill_tree(_Proc(), grace=0.01)
        self.assertIn(module.signal.SIGTERM, signals)
        self.assertIn(module.signal.SIGKILL, signals)

    def test_a_vanished_group_stops_immediately(self):
        module = self.driver_module()
        calls = []

        class _Proc:
            pid = 4321

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

        def fake_killpg(pgid, sig):
            calls.append(sig)
            raise ProcessLookupError

        self.addCleanup(setattr, module.os, "killpg", module.os.killpg)
        module.os.killpg = fake_killpg
        module._kill_tree(_Proc(), grace=0.01)
        self.assertEqual(calls, [module.signal.SIGTERM])


class DriverVerdictStrings(unittest.TestCase):
    """Every failure path owes a specific RESULT FAIL reason, and server lines are tagged."""

    def setUp(self):
        self.text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()

    def test_the_nondeterminism_path_reaches_a_result_line(self):
        # Behaviour, not a grep: asserting that "raise _DriverAbort(" appears somewhere
        # was satisfied by the _wait_ready handler alone, so putting `return 1` back on
        # this path -- the bug -- would still have passed. Run the driver with the
        # server stubbed and two differing probes, and read what it prints.
        module = load_driver()
        out = run_driver_with_stubs(
            module,
            probe_results=[
                [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}],
                [{"text": "b", "tokens": ["b"], "logprobs": [0.0]}],
            ],
        )
        self.assertIn("RESULT FAIL server not deterministic before any sync", out)
        self.assertNotIn("RESULT PASS", out)

    def test_a_ready_timeout_says_so_rather_than_trainer_exit(self):
        module = load_driver()
        out = run_driver_with_stubs(module, ready_error="vllm serve was not ready after 600s")
        self.assertIn("RESULT FAIL", out)
        self.assertIn("not ready", out)
        self.assertNotIn("trainer exit", out)

    def test_a_trainer_timeout_reaches_the_result_line(self):
        # Behaviour, not a grep: a reason that is set but never reaches the RESULT line
        # would pass a source search while still reporting the generic "trainer exit".
        same = [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}]
        module = load_driver()
        out = run_driver_with_stubs(
            module, probe_results=[same, same], trainer_times_out=True
        )
        self.assertIn("RESULT FAIL trainer timed out after", out)
        self.assertNotIn("RESULT FAIL trainer exit", out)

    def test_the_server_banner_is_repeated_for_the_harness(self):
        same = [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}]
        out = run_driver_with_stubs(
            load_driver(), probe_results=[same, same],
            server_output=b"(Worker_TP0) RCCL version : 2.30.7-develop:abc\n")
        self.assertIn("[server] (Worker_TP0) RCCL version : 2.30.7-develop:abc", out)

    def test_the_reason_is_specific_not_trainer_exit(self):
        for reason in ("server not deterministic before any sync",
                       "trainer timed out after"):
            self.assertIn(reason, self.text)

    def test_server_log_dumps_are_prefixed(self):
        # An unprefixed server line starting with "FAIL " would be picked up as the run's
        # verdict message by the launcher's grep.
        self.assertIn('f"[server] {line}" for line in errors', self.text)
        self.assertIn('f"[server] {line}" for line in _tail(log_fd).splitlines()',
                      self.text)

    def test_a_planted_symlink_is_neither_followed_nor_read_back(self):
        module = load_driver()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        private = tmp / "private"
        private.write_text("secret\n")
        log = tmp / "m2n_vllm_server_node_1.out"
        log.symlink_to(private)
        fd = module._open_log(log)
        self.addCleanup(os.close, fd)
        os.write(fd, b"RCCL version : 2.30.7\n")
        self.assertEqual(private.read_text(), "secret\n")
        self.assertFalse(log.is_symlink())
        # Swapped after the open: the tail still reads what the server wrote.
        log.unlink()
        log.symlink_to(private)
        self.assertEqual(module._tail(fd), "RCCL version : 2.30.7")

    def test_the_broad_catch_is_narrowed(self):
        # A KeyError or TypeError in this file is a driver bug, not a failed sync.
        self.assertNotIn("except Exception as exc:  # pylint: disable=broad-except",
                         self.text)
        self.assertIn("except (OSError, RuntimeError, requests.RequestException)",
                      self.text)

    def test_the_dead_pylint_disable_is_gone(self):
        self.assertNotIn("protected-access", self.text)


class SitecustomizeChaining(unittest.TestCase):

    def test_it_uses_runpy_not_exec(self):
        # exec(compile(...)) would run the chained file with this file's __file__ and
        # __name__, so a guard of its keyed on either would silently not apply.
        text = (SCRIPTS / "nccl_m2n_vllm_sitecustomize.py").read_text()
        self.assertIn("runpy.run_path(_next)", text)
        # Code lines only: the comment above the fix names the old call deliberately.
        code = "\n".join(line for line in text.splitlines()
                         if not line.lstrip().startswith("#"))
        self.assertNotIn("exec(compile(", code)

    def test_the_chained_file_still_needs_no_module_names(self):
        # runpy gives it a fresh namespace. If the in-tree hook ever reads __file__ or
        # __name__, this is the test that says so before a run does.
        chained = REPO / "projects/rccl/bindings/nccl_m2n/rocm/sitecustomize.py"
        text = chained.read_text()
        self.assertNotIn("__file__", text)
        self.assertNotIn("__name__", text)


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

    def test_the_m2n_plumbing_variables_are_set(self):
        # These decide where perf.csv lands, which image runs, and whether the GIN and IB
        # settings reach either container. None of them had a test.
        import json
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "scripts" / "nccl_m2n_vllm").mkdir(parents=True)
        run_dir = tmp / "ab" / "candidate"
        run_dir.mkdir(parents=True)
        path = tm.generate_manifest(
            WORKLOAD, CONFIG, tm.CLUSTER_CONFIGS["ruby"],
            "overlay:tag", 2, tmp, run_dir=run_dir,
        )
        env = json.loads(path.read_text())["context"]["docker_env_vars"]
        self.assertEqual(env["M2N_OUTPUT_DIR"], str(run_dir))
        self.assertEqual(env["M2N_IMAGE"], "overlay:tag")
        self.assertEqual(env["M2N_OVERLAY_CONTEXT"], str(tmp / tm.OVERLAY_CTX))
        flags = env["M2N_DOCKER_ENV_FLAGS"]
        self.assertIn("-e NCCL_GIN_ENABLE=1", flags)
        self.assertIn("NCCL_IB_DISABLE=0", flags)
        # The launcher's own plumbing must not be forwarded into the containers.
        self.assertNotIn("M2N_", flags)

    def test_ib_is_on_in_both_env_blocks(self):
        # madengine's multi-node preset sets NCCL_IB_DISABLE=1, and a run that takes it
        # goes over TCP while still reporting a verdict.
        manifest = self.manifest()
        for block in (manifest["context"]["docker_env_vars"],
                      manifest["deployment_config"]["env_vars"]):
            self.assertEqual(block["NCCL_IB_DISABLE"], "0")
            self.assertEqual(block["NCCL_IB_HCA"],
                             tm.CLUSTER_CONFIGS["ruby"]["nccl_env"]["NCCL_IB_HCA"])


class ArtifactFetchSuppliesHeaders(unittest.TestCase):
    """Run 48279507420 stopped at "no nccl_device.h beside ...": --rccl is lib only."""

    def test_the_workflow_fetches_the_dev_artifact(self):
        text = (REPO / ".github/workflows/therock-rccl-test-madengine.yml").read_text()
        self.assertIn("--rccl --dev", text)


class ReproBundlePaths(unittest.TestCase):
    """The bundle must not keep absolute CI paths the job deletes."""

    def rebased(self) -> dict:
        import json
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "scripts" / "nccl_m2n_vllm").mkdir(parents=True)
        run_dir = tmp / "ab" / "candidate"
        run_dir.mkdir(parents=True)
        path = tm.generate_manifest(
            WORKLOAD, CONFIG, tm.CLUSTER_CONFIGS["ruby"],
            "overlay:tag", 2, tmp, run_dir=run_dir,
        )
        return tm.repro_manifest(json.loads(path.read_text()), tmp)

    def test_the_context_is_relative_and_the_output_dir_is_dropped(self):
        # Not a ${SLURM_SUBMIT_DIR} placeholder: madengine shell-quotes exported values,
        # so a placeholder would reach the launcher as that literal string.
        for block in (self.rebased()["context"]["docker_env_vars"],
                      self.rebased()["deployment_config"]["env_vars"]):
            self.assertEqual(block["M2N_OVERLAY_CONTEXT"], f"../../{tm.OVERLAY_CTX}")
            self.assertNotIn("M2N_OUTPUT_DIR", block)

    def test_the_context_resolves_from_the_launchers_working_directory(self):
        # madengine cds into the card's script directory before running it, so the
        # launcher starts two levels below the bundle root where overlay_ctx lives.
        bundle = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, bundle)
        (bundle / tm.OVERLAY_CTX).mkdir()
        script_dir = bundle / "scripts" / "nccl_m2n_vllm"
        script_dir.mkdir(parents=True)
        value = self.rebased()["context"]["docker_env_vars"]["M2N_OVERLAY_CONTEXT"]
        resolved = (script_dir / value).resolve()
        self.assertEqual(resolved, (bundle / tm.OVERLAY_CTX).resolve())
        self.assertTrue(resolved.is_dir(), f"{value} does not reach overlay_ctx")

    def test_no_ci_path_and_no_unexpanded_placeholder_survives(self):
        for block in (self.rebased()["context"]["docker_env_vars"],
                      self.rebased()["deployment_config"]["env_vars"]):
            value = block["M2N_OVERLAY_CONTEXT"]
            self.assertFalse(value.startswith("/"), "context is still absolute")
            self.assertNotIn("$", value, "a shell placeholder would not expand")

    def test_the_launcher_resolves_a_relative_context(self):
        text = tm.m2n_vllm_launcher(CONFIG)
        self.assertIn("M2N_OVERLAY_CONTEXT=$PWD/${M2N_OVERLAY_CONTEXT}", text)


class LauncherBehaviour(unittest.TestCase):
    """Run the generated launcher with stub scontrol, srun and docker, and read perf.csv.

    Substring checks could not catch a flipped `-eq 0` or a dropped `^RESULT PASS` grep,
    which is how the verdict bug in the first round survived its tests.
    """

    def run_launcher(self, driver_log: str, driver_exit: int = 0):
        import stat
        import subprocess
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        bin_dir, out_dir = tmp / "bin", tmp / "out"
        bin_dir.mkdir()
        out_dir.mkdir()

        def stub(name: str, body: str) -> None:
            path = bin_dir / name
            path.write_text("#!/bin/bash\n" + body)
            path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

        stub("scontrol", 'printf "node-a\\nnode-b\\n"\n')
        # Drop srun's own options, then run the command it was given.
        stub("srun", """
for i in $(seq 1 $#); do
  case "${!i}" in bash|docker|env|sudo) exec "${@:$i}" ;; esac
done
exit 0
""")
        # `docker run` is the only call that produces output: it stands in for the driver.
        stub("docker", f"""
for a in "$@"; do
  if [ "$a" = run ]; then
    cat <<'LOGEOF'
{driver_log}
LOGEOF
    exit {driver_exit}
  fi
done
exit 0
""")
        script = tmp / "run.slurm"
        script.write_text(tm.m2n_vllm_launcher(CONFIG))
        env = {
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "M2N_IMAGE": "overlay:tag",
            "TRAINER_RANKS": "8",
            "TP": "8",
            "M2N_OUTPUT_DIR": str(out_dir),
            "SLURM_JOB_NODELIST": "node-[a-b]",
            "SLURM_JOB_ID": "4242",
        }
        proc = subprocess.run(["bash", str(script)], env=env, cwd=tmp,
                              capture_output=True, text=True, timeout=120)
        csv_path = out_dir / "perf.csv"
        row = {}
        if csv_path.is_file():
            with open(csv_path, newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
                row = rows[0] if rows else {}
        return proc, row

    def test_a_passing_driver_gives_a_success_row(self):
        proc, row = self.run_launcher("[driver] ok\nRESULT PASS")
        self.assertEqual(row.get("status"), "SUCCESS", proc.stdout[-400:])
        self.assertEqual(row.get("metric"), tm.VERDICT_METRIC)
        self.assertEqual(row.get("performance"), "1")
        self.assertEqual(proc.returncode, 0)

    def test_a_failing_round_gives_a_failure_row_and_its_message(self):
        proc, row = self.run_launcher(
            "FAIL round 1: 2/4 completions match the reference\nRESULT FAIL trainer exit 1",
            driver_exit=1,
        )
        self.assertEqual(row.get("status"), "FAILURE")
        self.assertEqual(row.get("performance"), "0")
        self.assertIn("round 1", row.get("message", ""))
        self.assertNotEqual(proc.returncode, 0)

    def test_a_fail_line_with_result_pass_is_still_a_failure(self):
        # The driver prints its rounds before its verdict, so a log carrying both is a
        # run whose verdict cannot be trusted. A flipped grep would pass here.
        proc, row = self.run_launcher(
            "FAIL server is not deterministic before any sync\nRESULT PASS")
        self.assertEqual(row.get("status"), "FAILURE")
        self.assertNotEqual(proc.returncode, 0)

    def test_a_nonzero_driver_exit_is_a_failure_even_with_result_pass(self):
        proc, row = self.run_launcher("RESULT PASS", driver_exit=3)
        self.assertEqual(row.get("status"), "FAILURE")
        self.assertNotEqual(proc.returncode, 0)

    def test_the_trainer_log_is_snapshotted_into_the_protected_directory(self):
        proc, _ = self.run_launcher("RESULT PASS")
        out = Path(proc.args[1]).parent / "out" / "slurm_output"
        self.assertTrue((out / "m2n_vllm_trainer_node_0.out").is_file())

    def test_each_node_log_carries_its_own_banner(self):
        proc, _ = self.run_launcher(
            "RCCL version : trainer-build\n[server] RCCL version : server-build\nRESULT PASS")
        out = Path(proc.args[1]).parent / "out" / "slurm_output"
        trainer = (out / "m2n_vllm_trainer_node_0.out").read_text()
        server = (out / "m2n_vllm_server_node_1.out").read_text()
        self.assertIn("RCCL version : trainer-build", trainer)
        self.assertNotIn("server-build", trainer)
        self.assertEqual(server.strip(), "RCCL version : server-build")


class ContainerLogsAreSeparated(unittest.TestCase):
    """slurm_output must not be world-writable: the snapshot copy would follow a symlink."""

    def setUp(self):
        self.text = tm.m2n_vllm_launcher(CONFIG)

    def test_only_the_container_subdirectory_is_world_writable(self):
        self.assertIn("chmod 1777 \"${OUT}/slurm_output/container_logs\"", self.text)
        self.assertNotIn("chmod 1777 \"${OUT}/slurm_output\"", self.text)

    def test_containers_mount_the_subdirectory(self):
        self.assertIn("${OUT}/slurm_output/container_logs:/slurm_output", self.text)
        self.assertNotIn("-v ${OUT}/slurm_output:/slurm_output", self.text)

    def test_nothing_is_read_back_from_the_shared_directory(self):
        after_run = self.text.split('tee "${LOG}"', 1)[1]
        self.assertNotIn("container_logs/", after_run)


class ResolveBaseline(unittest.TestCase):
    """The correctness --resolve-baseline branch, which the workflow's skips depend on."""

    def resolve(self, workload: str):
        """Run `--resolve-baseline` for *workload*. Returns (stdout, exit code)."""
        import contextlib
        import io
        argv = sys.argv
        sys.argv = ["test_madengine.py", "--resolve-baseline",
                    "--workload", workload, "--cluster", "ruby", "--nodes", "2"]
        env = {k: os.environ.pop(k) for k in ("GITHUB_REPOSITORY", "ARTIFACT_RUN_ID",
                                              "GITHUB_RUN_ID") if k in os.environ}
        buf = io.StringIO()
        code = None
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    tm.main()
                except SystemExit as exit_:
                    code = exit_.code
        finally:
            sys.argv = argv
            os.environ.update(env)
        return buf.getvalue(), code

    def test_a_correctness_workload_asks_for_no_baseline(self):
        # The workflow skips both baseline fetches on these outputs, so deleting the
        # branch would have it fetch a baseline this lane never reads.
        out, code = self.resolve(WORKLOAD)
        self.assertEqual(code, 0)
        self.assertIn("needs_baseline=false", out)
        self.assertIn("artifact_run_id=\n", out)
        self.assertIn("rccl_source=\n", out)

    def test_an_ab_workload_does_not_take_that_branch(self):
        # Asserted on output, not swallowed in a try: an A/B workload reaches the real
        # resolver, which cannot run here, but it must never claim needs_baseline=false.
        out, _ = self.resolve("llama-3.1-70b-training")
        self.assertNotIn("needs_baseline=false", out)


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

    def test_docker_is_resolved_per_node(self):
        # The preflight accepts `docker` OR `sudo -n docker` independently per node, so
        # a trainer with direct access and a server needing sudo both pass it. Resolving
        # once and reusing would then fail at the server's image load.
        self.assertIn("resolve_docker()", self.text)
        self.assertIn('DOCKER_SERVER=$(resolve_docker "${SERVER_NODE}")', self.text)
        self.assertIn("${DOCKER_SERVER} run --rm --name ${SERVER_CTR}", self.text)
        self.assertIn("${DOCKER_SERVER} load -i", self.text)

    def test_the_port_is_below_the_ephemeral_floor(self):
        # 10000 + job_id % 10000 stays under 32768, where another socket could already
        # hold it, and clear of the nccl-m2n-py rendezvous band at 20000-29999.
        self.assertIn("10000 + ${SLURM_JOB_ID:-0} % 10000", self.text)

    # The perf-schema and verdict-source checks that used to live here were substring
    # greps that a flipped comparison would have passed. LauncherBehaviour runs the
    # script and asserts the actual perf.csv row instead, which supersedes them.


class MainCorrectnessRun(unittest.TestCase):
    """main()'s correctness path: one phase, verdict gates the exit, one datastore row.

    Everything that touches a node is patched out, so what is left is the control flow
    that decides pass or fail -- the part the hardware run cannot isolate.
    """

    def run_main(self, verdict: dict):
        import io
        from unittest import mock

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        artifact = tmp / "build"
        (artifact / "lib").mkdir(parents=True)
        lib = artifact / "lib" / "librccl.so"
        lib.write_bytes(b"\x7fELF" + b"\0" * 64)

        argv = ["test_madengine.py", "--workload", WORKLOAD, "--cluster", "ruby",
                "--nodes", "2", "--artifact-dir", str(artifact),
                "--results-dir", str(tmp / "results"), "--work-dir", str(tmp / "work"),
                "--timeout-minutes", "1"]
        appended = []
        phases_seen = []

        def fake_manifest(name, wc, cc, image, nodes, work_dir, **kw):
            phases_seen.append(kw.get("run_dir"))
            path = (kw.get("run_dir") or work_dir) / "manifest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
            return path

        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
             mock.patch("sys.stdout", out), \
             mock.patch.object(tm, "find_rccl_library", return_value=lib), \
             mock.patch.object(tm, "get_rccl_fingerprint",
                               return_value={"md5": "m", "version": "2.32.7"}), \
             mock.patch.object(tm, "install_madengine"), \
             mock.patch.object(tm, "check_mad_knobs"), \
             mock.patch.object(tm, "resolve_base_digest", return_value="b@sha256:1"), \
             mock.patch.object(tm, "stage_rccl_overlay", return_value="img:tag"), \
             mock.patch.object(tm, "generate_manifest", side_effect=fake_manifest), \
             mock.patch.object(tm, "write_repro_bundle"), \
             mock.patch.object(tm, "run_ab_in_one_allocation",
                               return_value={"exit_codes": {tm.CANDIDATE: 0},
                                             "job_id": "1", "nodelist": "n[1-2]"}), \
             mock.patch.object(tm, "snapshot_server_logs", return_value=[]), \
             mock.patch.object(tm, "squash_log_spam", return_value=0), \
             mock.patch.object(tm, "verify_rccl_replacement", return_value=(True, "ok")), \
             mock.patch.object(tm, "collect_verdict", return_value=verdict), \
             mock.patch.object(tm, "runtime_rccl_versions", return_value=[]), \
             mock.patch.object(tm, "append_result",
                               side_effect=lambda *a, **k: appended.append((a, k))), \
             mock.patch.object(tm, "send_report"), \
             self.assertRaises(SystemExit) as caught:
            tm.main()
        return caught.exception.code, appended, phases_seen, out.getvalue()

    def test_a_passing_verdict_exits_zero_and_records_one_row(self):
        code, appended, phases, _ = self.run_main(
            {"status": "pass", "message": "", "source": "structured"})
        self.assertEqual(code, 0)
        self.assertEqual(len(phases), 1, "correctness must run a single phase")
        self.assertEqual(len(appended), 1, "exactly one datastore row")
        args, kwargs = appended[0]
        self.assertEqual(args[4], "pass")          # status
        self.assertEqual(args[3], 1.0)             # performance stands in for the verdict
        self.assertEqual(kwargs["extra"]["metric"], tm.VERDICT_METRIC)

    def test_a_failing_verdict_exits_nonzero_and_carries_its_message(self):
        code, appended, _, _ = self.run_main(
            {"status": "fail", "message": "FAIL round 1: 2/4 match", "source": "structured"})
        self.assertEqual(code, 1)
        args, kwargs = appended[0]
        self.assertEqual(args[4], "fail")
        self.assertEqual(args[3], 0.0)
        self.assertIn("round 1", kwargs["extra"]["verdict_message"])
        self.assertEqual(kwargs["extra"]["verdict"], "fail")

    def test_the_summary_claims_only_what_the_check_establishes(self):
        # The criterion is a greedy token match, which tolerates a nonzero logprob gap.
        # "bit-exact" would read as a byte comparison of the transferred weights and
        # belongs to a checksum check this lane does not do.
        import io
        from unittest import mock
        captured = {}
        real = tm.generate_summary_report

        def spy(*a, **k):
            captured["msg"] = a[3] if len(a) > 3 else k.get("regression_msg", "")
            return real(*a, **k)

        with mock.patch.object(tm, "generate_summary_report", side_effect=spy):
            self.run_main({"status": "pass", "message": "", "source": "structured"})
        self.assertIn("greedy tokens restored", captured["msg"])
        self.assertNotIn("bit-exact", captured["msg"])

    def test_no_baseline_phase_is_built(self):
        _, _, phases, _ = self.run_main({"status": "pass", "message": "", "source": "x"})
        self.assertTrue(all("baseline" not in str(p) for p in phases), phases)


if __name__ == "__main__":
    unittest.main()
