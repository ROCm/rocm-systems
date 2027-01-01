"""Tests for the nccl.m2n vLLM weight-sync workload: the first correctness-scored one.

Run from projects/rccl/ci/scripts:  python3 -m unittest discover -s tests
"""

import contextlib
import csv
import importlib.util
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
        # upstream, and it takes the module alone. The trainer's subclass only counts
        # the bytes of the shards it yields.
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn("class CountingSource(ModuleSource):", text)
        self.assertIn("source = CountingSource(model)", text)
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


@contextlib.contextmanager
def preserved_signal_handlers():
    """driver() installs SIGINT/SIGTERM handlers that os._exit(); put the test's back."""
    import signal
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


GITHUB_OUTPUTS = ("GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT")


def without_github_outputs() -> dict:
    """os.environ minus the files Actions collects, so a tm.main() in a test writes
    nothing into the summary or outputs of the CI job running these tests."""
    return {k: v for k, v in os.environ.items() if k not in GITHUB_OUTPUTS}


def load_route_auth(token: str | None):
    """nccl_m2n_route_auth as a module, with M2N_ROUTE_TOKEN set to *token* (None: unset)."""
    import importlib.util
    from unittest import mock
    env = {k: v for k, v in os.environ.items() if k != "M2N_ROUTE_TOKEN"}
    if token is not None:
        env["M2N_ROUTE_TOKEN"] = token
    spec = importlib.util.spec_from_file_location(
        "nccl_m2n_route_auth", SCRIPTS / "nccl_m2n_route_auth.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, mock.patch.dict(os.environ, env, clear=True)


def asgi_call(middleware_cls, env_patch, path, authorization=None, kind="http"):
    """Send one request through the middleware. Returns (status, reached_the_app)."""
    import asyncio
    reached = []

    async def app(scope, receive, send):
        reached.append(scope["path"])
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    headers = [(b"host", b"node-b")]
    if authorization is not None:
        headers.append((b"authorization", authorization.encode()))
    with env_patch:
        guard = middleware_cls(app)
    asyncio.run(guard({"type": kind, "path": path, "headers": headers}, receive, send))
    first = sent[0]
    status = first.get("status", first.get("code"))
    return status, bool(reached)


class RouteAuth(unittest.TestCase):
    """Every vLLM route but /health needs this run's token (nccl_m2n_route_auth.py)."""

    TOKEN = "a" * 64
    DEV_ROUTES = ("/collective_rpc", "/init_weight_transfer_engine", "/sleep", "/pause",
                  "/reset_prefix_cache", "/server_info", "/v1/completions", "/v1/models")

    def guard(self, token=TOKEN):
        module, env_patch = load_route_auth(token)
        return module.RequireToken, env_patch

    def test_no_token_and_a_wrong_token_get_401(self):
        cls, env = self.guard()
        for path in self.DEV_ROUTES:
            for header in (None, "Bearer wrong", f"Bearer {self.TOKEN}x", self.TOKEN):
                self.assertEqual(asgi_call(cls, env, path, header), (401, False),
                                 (path, header))

    def test_the_token_opens_every_route(self):
        cls, env = self.guard()
        for path in self.DEV_ROUTES:
            self.assertEqual(asgi_call(cls, env, path, f"Bearer {self.TOKEN}"), (200, True))

    def test_health_needs_no_token(self):
        cls, env = self.guard()
        self.assertEqual(asgi_call(cls, env, "/health"), (200, True))

    def test_an_empty_or_missing_token_fails_closed(self):
        for token in ("", None):
            cls, env = self.guard(token)
            for header in (None, "Bearer ", "Bearer"):
                self.assertEqual(asgi_call(cls, env, "/collective_rpc", header), (401, False))
            self.assertEqual(asgi_call(cls, env, "/health"), (200, True))

    def test_a_websocket_without_the_token_is_closed(self):
        cls, env = self.guard()
        self.assertEqual(asgi_call(cls, env, "/v1/realtime", None, kind="websocket"),
                         (1008, False))

    def test_the_compare_is_constant_time(self):
        self.assertIn("hmac.compare_digest", (SCRIPTS / "nccl_m2n_route_auth.py").read_text())

    def test_vllms_middleware_loader_takes_it(self):
        # The loop of vllm/entrypoints/serve/middleware/register.py at the pinned commit:
        # a class goes to app.add_middleware(cls), which builds it as cls(app).
        import importlib
        import inspect
        driver = load_driver()
        module_path, name = driver.ROUTE_AUTH.rsplit(".", 1)
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        sys.modules.pop(module_path, None)
        self.addCleanup(sys.modules.pop, module_path, None)
        imported = getattr(importlib.import_module(module_path), name)
        self.assertTrue(inspect.isclass(imported))
        _, env = load_route_auth(self.TOKEN)
        self.assertEqual(asgi_call(imported, env, "/collective_rpc"), (401, False))

    @unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("httpx"),
                         "fastapi/httpx not installed")
    def test_on_a_fastapi_app_loaded_the_way_vllm_loads_it(self):
        import importlib
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        driver = load_driver()
        module_path, name = driver.ROUTE_AUTH.rsplit(".", 1)
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        sys.modules.pop(module_path, None)
        self.addCleanup(sys.modules.pop, module_path, None)
        _, env = load_route_auth(self.TOKEN)
        with env:
            app = FastAPI()
            for path in ("/health", "/collective_rpc", "/init_weight_transfer_engine"):
                app.add_api_route(path, lambda: {"ok": True}, methods=["GET", "POST"])
            app.add_middleware(getattr(importlib.import_module(module_path), name))
            client = TestClient(app)
            self.assertEqual(client.get("/health").status_code, 200)
            for path in ("/collective_rpc", "/init_weight_transfer_engine"):
                self.assertEqual(client.post(path).status_code, 401)
                self.assertEqual(client.post(path, headers={
                    "Authorization": "Bearer nope"}).status_code, 401)
                self.assertEqual(client.post(path, headers={
                    "Authorization": f"Bearer {self.TOKEN}"}).status_code, 200)


class SetupFetchesOnlyWhatTheLaneUses(unittest.TestCase):
    """m2n-vllm installs madengine but reads nothing from MAD, so it must not clone MAD."""

    def test_no_mad_clone_for_m2n_vllm(self):
        import subprocess
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        calls = []

        def run(cmd, *a, **k):
            calls.append([str(c) for c in cmd])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        with mock.patch.object(tm.subprocess, "run", side_effect=run):
            tm.install_madengine(tmp, family="m2n-vllm", workload_name=WORKLOAD)
        flat = [" ".join(c) for c in calls]
        self.assertFalse([c for c in flat if tm.MAD_REPO in c or str(tmp / "MAD") in c], flat)
        self.assertTrue(any("pip install -e" in c and "madengine" in c for c in flat), flat)
        self.assertTrue((tmp / "scripts" / "nccl_m2n_vllm" / "run.slurm").is_file())


class TestsLeaveNoModules(unittest.TestCase):
    """The driver helpers' fake `requests` lives only for the driver call."""

    def test_the_fake_requests_does_not_outlive_the_helpers(self):
        before = sys.modules.get("requests")
        same = [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}]
        run_driver_with_stubs(load_driver(), probe_results=[same, same])
        capture_server_launch(load_driver(), "node-b", "w {node} {gpus} --")
        self.assertIs(sys.modules.get("requests"), before)


class RoundVerdicts(unittest.TestCase):
    """The criterion that gates the weight sync, on CPU: round_verdict and sync_exit_code,
    exactly as trainer() applies them over ROUNDS."""

    REF = [{"tokens": [p, "a"], "logprobs": [0.0, -0.5]} for p in ("w", "x", "y", "z")]

    def out(self, same: int):
        changed = [{"tokens": ["q", "q"], "logprobs": [0.0, 0.0]}] * (len(self.REF) - same)
        return self.REF[:same] + changed

    def run_rounds(self, driver, outs):
        verdicts = [driver.round_verdict(self.REF, out, expect)[0]
                    for (_, expect), out in zip(driver.ROUNDS, outs)]
        return verdicts, driver.sync_exit_code(verdicts)

    def test_the_rounds_are_change_then_restore(self):
        self.assertEqual(load_driver().ROUNDS, ((2.0, False), (0.5, True)))

    def test_unchanged_scaled_weights_fail_the_first_round(self):
        driver = load_driver()
        for same in (len(self.REF), 1):
            verdicts, code = self.run_rounds(driver, [self.out(same), self.out(len(self.REF))])
            self.assertEqual(verdicts, [False, True])
            self.assertEqual(code, 1)

    def test_a_partial_restore_fails_the_second_round(self):
        driver = load_driver()
        verdicts, code = self.run_rounds(driver, [self.out(0), self.out(2)])
        self.assertEqual(verdicts, [True, False])
        self.assertEqual(code, 1)
        self.assertEqual(driver.round_verdict(self.REF, self.out(2), True)[1], 2)

    def test_a_round_trip_passes(self):
        driver = load_driver()
        verdicts, code = self.run_rounds(driver, [self.out(0), self.out(len(self.REF))])
        self.assertEqual((verdicts, code), ([True, True], 0))

    def test_a_good_restore_does_not_undo_a_failed_first_round(self):
        driver = load_driver()
        verdicts, code = self.run_rounds(driver, [self.out(3), self.out(len(self.REF))])
        self.assertEqual(verdicts, [False, True])
        self.assertNotEqual(code, 0)

    def test_the_gap_counts_only_matching_completions(self):
        driver = load_driver()
        nudged = [dict(r, logprobs=[0.0, -0.75]) for r in self.REF]
        ok, same, gap = driver.round_verdict(self.REF, nudged, True)
        self.assertEqual((ok, same, gap), (True, 4, 0.25))

    def test_the_trainer_uses_them(self):
        text = (SCRIPTS / "nccl_m2n_vllm_sync.py").read_text()
        self.assertIn("enumerate(ROUNDS)", text)
        self.assertIn("ok, same, gap = round_verdict(ref, out, expect_match)", text)
        self.assertIn("return sync_exit_code(verdicts)", text)


class TestsLeaveNoTrace(unittest.TestCase):
    """A test run touches neither the CI job's summary and outputs nor its signal handlers."""

    def test_main_writes_nothing_to_the_jobs_summary_or_outputs(self):
        from unittest import mock
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        summary, output = tmp / "summary", tmp / "output"
        summary.write_text("")
        output.write_text("")
        with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary),
                                          "GITHUB_OUTPUT": str(output)}):
            MainCorrectnessRun.run_main(self, {"status": "pass", "message": "", "source": "x"})
            ResolveBaseline.resolve(self, WORKLOAD)
            # An A/B workload fails before its run there, which writes a report.
            ResolveBaseline.resolve(self, "llama-3.1-70b-training")
            self.assertEqual(os.environ["GITHUB_STEP_SUMMARY"], str(summary))
        self.assertEqual(summary.read_text(), "")
        self.assertEqual(output.read_text(), "")

    def test_driver_runs_restore_the_signal_handlers(self):
        import signal
        before = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        same = [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}]
        run_driver_with_stubs(load_driver(), probe_results=[same, same])
        capture_server_launch(load_driver(), "node-b", "w {node} {gpus} --")
        DriverBudget.worst_case_seconds(self, load_driver())
        self.assertEqual({sig: signal.getsignal(sig) for sig in before}, before)


class DriverBudget(unittest.TestCase):
    """budget_seconds() against the driver's own worst case, timed on a fake clock.

    Every wait takes its full timeout and every kill needs its SIGKILL pass; the real
    _wait_ready, check_route_auth, probe and _kill_tree run, so a wait that is missing
    from the budget shows up as a run longer than it.
    """

    def worst_case_seconds(self, module) -> float:
        import contextlib
        import io
        import subprocess as _sp
        import types
        from unittest import mock

        clock = [0.0]

        def advance(seconds):
            clock[0] += seconds

        fake_time = types.SimpleNamespace(
            time=lambda: clock[0], perf_counter=lambda: clock[0], sleep=advance)

        fake = types.ModuleType("requests")
        fake.RequestException = type("RequestException", (Exception,), {})
        polls = []

        class _Response:
            def __init__(self, status):
                self.status_code = status

            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"text": "t", "logprobs": {"tokens": ["t"],
                                                                "token_logprobs": [0.0]}}]}

        def get(url, headers=None, timeout=None):
            if url.endswith("/health"):
                # The first poll is short so a later one starts just before the deadline;
                # that one answers only after its full timeout.
                polls.append(clock[0])
                advance(timeout - 0.5 if len(polls) == 1 else timeout)
                if clock[0] - timeout < module.READY_TIMEOUT - module.READY_POLL:
                    raise fake.RequestException("not ready")
                return _Response(200)
            advance(timeout)
            return _Response(401)

        def post(url, json=None, headers=None, timeout=None):
            advance(timeout)
            return _Response(200)

        fake.get, fake.post = get, post

        class _Proc:
            pid = 4321
            returncode = None
            stdin = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                advance(timeout)
                raise _sp.TimeoutExpired(cmd="x", timeout=timeout)

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        args = module.argparse.Namespace(
            model="/opt/models/Qwen3-0.6B", trainer_ranks=8, tp=8, max_tokens=16,
            trainer=False, url=None, reference=None, mpirun="mpirun", preload="",
            trainer_node="node0", server_node=None, server_wrapper="", port=12345,
            server_log=str(tmp / "server.log"), gpu_memory_utilization=0.5,
            ready_timeout=module.READY_TIMEOUT, trainer_timeout=module.TRAINER_TIMEOUT)
        saved = os.environ.get(module.TOKEN_ENV)
        try:
            with mock.patch.dict(sys.modules, {"requests": fake}), \
                 mock.patch.object(module, "time", fake_time), \
                 mock.patch.object(module, "_spawn", lambda *a, **k: _Proc()), \
                 mock.patch.object(module.os, "killpg", lambda pid, sig: None), \
                 contextlib.redirect_stdout(io.StringIO()) as out, \
                 preserved_signal_handlers():
                module.driver(args)
        finally:
            os.environ.pop(module.TOKEN_ENV, None)
            if saved is not None:
                os.environ[module.TOKEN_ENV] = saved
        self.assertIn("RESULT FAIL trainer timed out", out.getvalue())
        self.assertGreater(polls[-1], module.READY_TIMEOUT - module.READY_POLL)
        return clock[0]

    def test_the_budget_covers_the_worst_case_and_nothing_more(self):
        module = load_driver()
        worst = self.worst_case_seconds(module)
        self.assertLessEqual(worst, module.budget_seconds())
        self.assertLess(module.budget_seconds() - worst, 1.0)


class SigtermLeavesNoServer(unittest.TestCase):
    """SIGTERM to a running driver takes its server down with it, then exits non-zero."""

    def test_no_server_is_left_after_sigterm(self):
        import signal
        import subprocess
        import time

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        pidfile = tmp / "server.pid"
        # The server: a sleeping shell, started through --server-wrapper in a process group
        # of its own by the driver. The driver's argv for vllm follows `--` and is ignored.
        wrapper = f"sh -c 'echo $$ > {pidfile}; exec sleep 300' --"
        runner = tmp / "run_driver.py"
        runner.write_text(f"""
import runpy, sys, types
fake = types.ModuleType("requests")
fake.RequestException = type("RequestException", (Exception,), {{}})
def refuse(*a, **k):
    raise fake.RequestException("no server")
fake.get = fake.post = refuse
sys.modules["requests"] = fake
sys.argv = ["driver", "--model", "m", "--server-node", "localhost",
            "--server-wrapper", {wrapper!r}, "--server-log", {str(tmp / 'server.log')!r}]
runpy.run_path({str(SCRIPTS / 'nccl_m2n_vllm_sync.py')!r}, run_name="__main__")
""")
        driver = subprocess.Popen([sys.executable, str(runner)], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT)
        self.addCleanup(lambda: driver.poll() is None and driver.kill())
        deadline = time.time() + 20
        while not (pidfile.exists() and pidfile.read_text().strip()) and time.time() < deadline:
            time.sleep(0.1)
        server = int(pidfile.read_text())
        self.addCleanup(self._reap, server)
        self.assertTrue(self._alive(server))

        driver.send_signal(signal.SIGTERM)
        out, _ = driver.communicate(timeout=60)
        self.assertNotEqual(driver.returncode, 0, out)
        self.assertIn(b"RESULT FAIL signal", out)
        self.assertFalse(self._alive(server), "the driver left its server running")
        with self.assertRaises(ProcessLookupError):
            os.killpg(server, 0)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split()[2]
        except OSError:
            return False
        return state != "Z"

    @staticmethod
    def _reap(pid: int) -> None:
        import signal
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass


class DriverSendsTheToken(unittest.TestCase):
    """The driver arms the server, hands it the token off the command line, and every
    client of the server sends it."""

    def launch(self, wrapper):
        from unittest import mock
        driver = load_driver()
        with mock.patch.object(driver.secrets, "token_hex", return_value="f" * 64):
            return driver, capture_server_launch(driver, "node-b", wrapper)

    def test_the_server_gets_the_middleware_and_no_token_on_its_command_line(self):
        for wrapper in ("w {node} {gpus} --", ""):
            driver, (argv, kwargs, stdin, token) = self.launch(wrapper)
            self.assertEqual(token, "f" * 64)
            i = argv.index("--middleware")
            self.assertEqual(argv[i + 1], driver.ROUTE_AUTH)
            self.assertFalse(any(token in a for a in argv), wrapper)

    def test_a_wrapper_gets_the_token_as_an_env_file_line_on_stdin(self):
        import subprocess
        _, (_, kwargs, stdin, token) = self.launch("w {node} {gpus} --")
        self.assertEqual(kwargs["stdin"], subprocess.PIPE)
        self.assertEqual(stdin.data, f"M2N_ROUTE_TOKEN={token}\n".encode())
        self.assertTrue(stdin.closed)

    def test_the_server_can_import_the_middleware_from_beside_the_driver(self):
        from unittest import mock
        for existing in ("/opt/m2n_share/site:/opt/hooks", ""):
            with mock.patch.dict(os.environ, {"PYTHONPATH": existing}):
                _, (_, kwargs, _, _) = self.launch("")
            parts = kwargs["env"]["PYTHONPATH"].split(os.pathsep)
            self.assertEqual(parts[-1], str(SCRIPTS))
            self.assertEqual(parts[:-1], [p for p in existing.split(os.pathsep) if p])
            self.assertTrue((Path(parts[-1]) / "nccl_m2n_route_auth.py").is_file())

    def test_probes_ask_for_token_ids(self):
        # Decoded token strings can collide; "token_id:<id>" cannot.
        from unittest import mock
        driver = load_driver()
        fake, calls = self.fake_requests()
        bodies = []
        real_post = fake.post

        def post(url, json=None, **kwargs):
            bodies.append(json)
            return real_post(url, json=json, **kwargs)

        fake.post = post
        with mock.patch.dict(sys.modules, {"requests": fake}):
            driver.probe("http://node-b:1", 4)
        self.assertEqual(len(bodies), len(driver.PROMPTS))
        for body in bodies:
            self.assertIs(body.get("return_tokens_as_token_ids"), True)
            self.assertEqual(body.get("logprobs"), 0)

    def test_the_built_in_srun_gets_it_in_the_environment(self):
        import subprocess
        _, (_, kwargs, stdin, token) = self.launch("")
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["env"]["M2N_ROUTE_TOKEN"], token)
        self.assertEqual(stdin.data, b"")

    def fake_requests(self, status=200):
        import types
        calls = []

        class _Response:
            status_code = status

            def raise_for_status(self):
                pass

            def json(self):
                return {"choices": [{"text": "t", "logprobs": {"tokens": ["t"],
                                                                "token_logprobs": [0.0]}}]}

        def record(method):
            def call(url, **kwargs):
                calls.append((method, url, kwargs.get("headers") or {}))
                return _Response()
            return call

        fake = types.ModuleType("requests")
        fake.RequestException = type("RequestException", (Exception,), {})
        fake.post, fake.get = record("post"), record("get")
        return fake, calls

    def test_probes_and_the_trainer_client_send_it(self):
        from unittest import mock
        driver = load_driver()
        fake, calls = self.fake_requests()

        class Upstream:
            def __init__(self, base_url, timeout=300):
                self.base_url, self.timeout = base_url, timeout

        with mock.patch.dict(sys.modules, {"requests": fake}), \
             mock.patch.dict(os.environ, {"M2N_ROUTE_TOKEN": "t0ken"}):
            driver.probe("http://node-b:1", 4)
            driver.authed_client(Upstream)("http://node-b:1")._post("start_weight_update")
        self.assertEqual(calls[-1][1], "http://node-b:1/start_weight_update")
        self.assertEqual(len(calls), len(driver.PROMPTS) + 1)
        for _, url, headers in calls:
            self.assertEqual(headers.get("Authorization"), "Bearer t0ken", url)

    def test_the_trainer_ranks_get_it_by_name_only_and_nothing_prints_it(self):
        from unittest import mock
        driver = load_driver()
        same = [{"text": "a", "tokens": ["a"], "logprobs": [0.0]}]
        cmds = []
        with mock.patch.object(driver.secrets, "token_hex", return_value="f" * 64):
            out = run_driver_with_stubs(driver, probe_results=[same, same], spawned_cmds=cmds)
        self.assertIn("RESULT PASS", out)
        self.assertNotIn("f" * 64, out)
        trainer = cmds[1]
        i = trainer.index("-x")
        self.assertEqual(trainer[i + 1], "M2N_ROUTE_TOKEN")
        self.assertFalse(any("f" * 64 in part for cmd in cmds for part in cmd))

    def test_the_lane_checks_that_a_route_refuses_it(self):
        from unittest import mock
        driver = load_driver()
        fake, calls = self.fake_requests(status=401)
        with mock.patch.dict(sys.modules, {"requests": fake}):
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                driver.check_route_auth("http://node-b:1")
        self.assertEqual([c[2] for c in calls], [{}, {"Authorization": "Bearer wrong"}])
        self.assertIn("route auth", buf.getvalue())
        for status in (200, 403, 404):
            fake, _ = self.fake_requests(status=status)
            with mock.patch.dict(sys.modules, {"requests": fake}), \
                 self.assertRaises(driver._DriverAbort) as caught:
                driver.check_route_auth("http://node-b:1")
            self.assertIn(f"answered {status}, not 401", str(caught.exception))


def load_driver():
    """The weight-sync driver as a module. Its heavy imports are function-level."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "nccl_m2n_vllm_sync", SCRIPTS / "nccl_m2n_vllm_sync.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Stdin:
    def __init__(self):
        self.data, self.closed = b"", False

    def write(self, data):
        self.data += data

    def close(self):
        self.closed = True


def capture_server_argv(module, server_node="", server_wrapper=""):
    """The argv `driver()` would spawn `vllm serve` with, without running anything."""
    return capture_server_launch(module, server_node, server_wrapper)[0]


def capture_server_launch(module, server_node="", server_wrapper=""):
    """`vllm serve`'s argv, its spawn kwargs, what the driver wrote on its stdin, and the
    token the driver generated -- without running anything."""
    import types
    from unittest import mock

    captured = []

    class _Proc:
        pid = 1234

        def __init__(self):
            self.stdin = _Stdin()

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _spawn_stub(cmd, *a, **k):
        proc = _Proc()
        captured.append((list(cmd), k, proc.stdin))
        return proc

    fake_requests = types.ModuleType("requests")
    fake_requests.RequestException = type("RequestException", (Exception,), {})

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
    saved = os.environ.get(module.TOKEN_ENV)
    try:
        with contextlib.redirect_stdout(io.StringIO()), preserved_signal_handlers(), \
             mock.patch.dict(sys.modules, {"requests": fake_requests}):
            try:
                module.driver(args)
            except SystemExit:
                pass
        token = os.environ.get(module.TOKEN_ENV, "")
    finally:
        os.environ.pop(module.TOKEN_ENV, None)
        if saved is not None:
            os.environ[module.TOKEN_ENV] = saved
    assert captured, "driver() spawned nothing"
    argv, kwargs, stdin = captured[0]
    return argv, kwargs, stdin, token


def run_driver_with_stubs(module, probe_results=None, ready_error="", trainer_times_out=False,
                          server_output=b"", spawned_cmds=None):
    """Run ``driver()`` with the server, the probes and the kills stubbed, and return stdout.

    Everything that would touch a GPU, a node or the network is replaced; what is left is
    the control flow that decides the verdict, which is the part worth testing.
    """
    import contextlib
    import io
    import types
    from unittest import mock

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
        if spawned_cmds is not None:
            spawned_cmds.append(list(a[0]))
        spawned.append(proc)
        return proc

    # requests is imported inside driver(); give it a stub so the import resolves and the
    # except clause has a RequestException type to name.
    fake_requests = types.ModuleType("requests")
    fake_requests.RequestException = type("RequestException", (Exception,), {})

    module._spawn = _spawn_stub
    module._kill_tree = lambda *a, **k: None
    module.check_route_auth = lambda url: None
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
    saved = os.environ.get(module.TOKEN_ENV)
    try:
        with contextlib.redirect_stdout(buf), preserved_signal_handlers(), \
             mock.patch.dict(sys.modules, {"requests": fake_requests}):
            try:
                module.driver(args)
            except SystemExit:
                pass
    finally:
        os.environ.pop(module.TOKEN_ENV, None)
        if saved is not None:
            os.environ[module.TOKEN_ENV] = saved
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
    printf '%s\\0' "$@" > "$0.run-args"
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

    def test_a_clean_exit_without_result_pass_is_a_failure(self):
        # A driver cut short before its verdict exits 0 with no FAIL line. Only the
        # RESULT PASS grep tells that apart from a pass.
        proc, row = self.run_launcher("[driver] server ready in 86s")
        self.assertEqual(row.get("status"), "FAILURE")
        self.assertNotEqual(proc.returncode, 0)

    def test_a_nonzero_driver_exit_is_a_failure_even_with_result_pass(self):
        proc, row = self.run_launcher("RESULT PASS", driver_exit=3)
        self.assertEqual(row.get("status"), "FAILURE")
        self.assertNotEqual(proc.returncode, 0)

    def rows(self, proc) -> list[dict]:
        out = Path(proc.args[1]).parent / "out"
        with open(out / "perf.csv", newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_sync_rows_sit_beside_the_verdict_with_its_status(self):
        log = RUN_48791057477_LOG.replace("RESULT PASS\n", NEW_FORMAT_ROUNDS + "RESULT PASS")
        for driver_exit, status in ((0, "SUCCESS"), (1, "FAILURE")):
            proc, _ = self.run_launcher(log, driver_exit=driver_exit)
            rows = self.rows(proc)
            self.assertEqual([r["metric"] for r in rows], [
                tm.VERDICT_METRIC, "weight_sync_round0_seconds",
                "weight_sync_round0_effective_GBps", "weight_sync_round1_seconds"])
            self.assertEqual({r["status"] for r in rows}, {status})
            self.assertEqual([r["performance"] for r in rows[1:]], ["0.4412", "2.703", "0.44"])
            verdict = tm.collect_verdict(Path(proc.args[1]).parent / "out")
            self.assertEqual(verdict["status"], "pass" if driver_exit == 0 else "fail")

    def test_a_log_without_figures_writes_only_the_verdict(self):
        proc, row = self.run_launcher("RESULT PASS")
        self.assertEqual([r["metric"] for r in self.rows(proc)], [tm.VERDICT_METRIC])
        self.assertEqual(row.get("status"), "SUCCESS")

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


class CancelRemovesTheContainers(unittest.TestCase):
    """Each docker run leg runs under REAP, which removes its container on SIGTERM.

    On Ruby a cancelled run left the server leg's `sudo -n docker run` step immune to
    Slurm's signals, and Slurm drained the node.
    """

    FAKE_DOCKER = """#!/bin/bash
if [ "$1" = rm ]; then shift 2; for n in "$@"; do touch "${0%/*}/removed_$n"; done; exit 0; fi
shift; while [ "$1" != --name ]; do shift; done; name=$2; shift 2
for _ in $(seq 1 $(( $1 * 10 ))); do
  [ -e "${0%/*}/removed_$name" ] && exit 137
  sleep 0.1
done
exit "$2"
"""

    def setUp(self):
        import re
        match = re.search(r"^REAP='(.*)'$", tm.m2n_vllm_launcher(CONFIG), re.MULTILINE)
        self.assertIsNotNone(match)
        self.reap = match.group(1)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.docker = self.tmp / "docker"
        self.docker.write_text(self.FAKE_DOCKER)
        self.docker.chmod(0o755)

    def leg(self, name: str, seconds: int, code: int):
        import subprocess
        return subprocess.Popen(
            ["bash", "-c", self.reap, "_", f"env {self.docker}", name,
             "env", str(self.docker), "run", "--rm", "--name", name, str(seconds), str(code)])

    def test_sigterm_to_the_leg_removes_its_container(self):
        import signal
        import time
        proc = self.leg("m2n-1-server", 60, 0)
        time.sleep(1)
        proc.send_signal(signal.SIGTERM)
        self.assertNotEqual(proc.wait(timeout=20), 0)
        self.assertTrue((self.tmp / "removed_m2n-1-server").exists())

    def test_a_normal_run_keeps_its_exit_code(self):
        self.assertEqual(self.leg("m2n-1-trainer", 0, 7).wait(timeout=20), 7)
        self.assertEqual(self.leg("m2n-2-trainer", 0, 0).wait(timeout=20), 0)
        self.assertFalse((self.tmp / "removed_m2n-1-trainer").exists())

    def test_the_token_line_on_stdin_reaches_docker_run(self):
        import subprocess
        docker = self.tmp / "docker-envfile"
        docker.write_text("""#!/bin/bash
[ "$1" = rm ] && exit 0
while [ $# -gt 0 ]; do
  [ "$1" = --env-file ] && cut -d= -f1 "$2" > "${0%/*}/env_names" && wc -c < "$2" > /dev/null
  shift
done
""")
        docker.chmod(0o755)
        proc = subprocess.run(
            ["bash", "-c", self.reap, "_", str(docker), "m2n-1-server",
             str(docker), "run", "--rm", "--name", "m2n-1-server", "--env-file", "/dev/stdin",
             "img"],
            input=b"M2N_ROUTE_TOKEN=" + b"e" * 64 + b"\n", capture_output=True, timeout=20)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual((self.tmp / "env_names").read_text().strip(), "M2N_ROUTE_TOKEN")
        self.assertNotIn(b"e" * 64, proc.stdout + proc.stderr)

    def test_both_legs_run_under_it(self):
        import shlex
        proc, _ = LauncherBehaviour.run_launcher(self, "RESULT PASS")
        args = (Path(proc.args[1]).parent / "bin" / "docker.run-args").read_bytes()
        args = args.decode().split("\0")
        wrapper = args[args.index("--server-wrapper") + 1]
        server = shlex.split(wrapper.format(node="node-b", gpus="0,1"))
        start = server.index("bash")
        self.assertEqual(server[start:start + 6],
                         ["bash", "-c", self.reap, "_", "docker", "m2n-4242-server"])
        self.assertEqual(server[start + 6:start + 11],
                         ["docker", "run", "--rm", "--name", "m2n-4242-server"])
        env_file = server.index("--env-file")
        self.assertEqual(server[env_file + 1], "/dev/stdin")
        self.assertLess(env_file, server.index("overlay:tag"))
        self.assertNotIn("M2N_ROUTE_TOKEN", wrapper)
        self.assertIn('step "${TRAINER_NODE}" bash -c "${REAP}" _ "${DOCKER}" "${TRAINER_CTR}"',
                      tm.m2n_vllm_launcher(CONFIG))


class CancelDuringStartup(unittest.TestCase):
    """REAP's trap keeps removing the container while the launch still runs, and stops."""

    # CREATE: seconds before the container exists. RUN: seconds it then runs (0: exit at
    # once). RM: ok | fail | hang. A removed container makes `run` exit 137.
    FAKE_DOCKER = """#!/bin/bash
D=${0%/*}
if [ "$1" = rm ]; then
  shift 2
  case "$RM" in fail) exit 1 ;; hang) exec sleep 600 ;; esac
  for n in "$@"; do [ -e "$D/exists_$n" ] && touch "$D/removed_$n"; done
  exit 0
fi
shift; while [ "$1" != --name ]; do shift; done; n=$2
sleep "$CREATE"; touch "$D/exists_$n"
for _ in $(seq 1 $(( RUN * 10 ))); do [ -e "$D/removed_$n" ] && exit 137; sleep 0.1; done
exit 0
"""

    def setUp(self):
        import re
        self.reap = re.search(r"^REAP='(.*)'$", tm.m2n_vllm_launcher(CONFIG), re.M).group(1)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.docker = self.tmp / "docker"
        self.docker.write_text(self.FAKE_DOCKER)
        self.docker.chmod(0o755)

    def leg(self, create, run, rm="ok"):
        import subprocess
        env = {**os.environ, "CREATE": str(create), "RUN": str(run), "RM": rm}
        proc = subprocess.Popen(
            ["bash", "-c", self.reap, "_", str(self.docker), "ctr",
             str(self.docker), "run", "--rm", "--name", "ctr", "img"],
            env=env, start_new_session=True)
        self.addCleanup(self._kill_group, proc)
        return proc

    @staticmethod
    def _kill_group(proc):
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait()

    def cancel(self, proc, after):
        import signal
        import time
        time.sleep(after)
        started = time.monotonic()
        proc.send_signal(signal.SIGTERM)
        return started

    def test_a_cancel_before_the_container_exists_still_removes_it(self):
        import time
        proc = self.leg(create=2, run=60)
        started = self.cancel(proc, 0.5)
        self.assertNotEqual(proc.wait(timeout=20), 0)
        self.assertLess(time.monotonic() - started, 8)
        self.assertTrue((self.tmp / "exists_ctr").exists())
        self.assertTrue((self.tmp / "removed_ctr").exists())

    def test_a_cancel_before_the_launch_forks_never_starts_it(self):
        # The gap between installing the trap and forking the launch, made certain by
        # the leg signalling itself there: bash runs the trap before the next statement.
        import subprocess
        self.assertEqual(self.reap.count("TERM INT; "), 1)
        reap = self.reap.replace("TERM INT; ", "TERM INT; kill -TERM $$; ")
        env = {**os.environ, "CREATE": "0", "RUN": "0", "RM": "ok"}
        proc = subprocess.run(
            ["bash", "-c", reap, "_", str(self.docker), "ctr",
             str(self.docker), "run", "--rm", "--name", "ctr", "img"],
            env=env, timeout=20)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse((self.tmp / "exists_ctr").exists())

    def test_a_cancel_after_a_normal_finish_does_not_wait(self):
        import time
        for delay in (0.0, 0.01, 0.05, 0.2):
            (self.tmp / "exists_ctr").unlink(missing_ok=True)
            proc = self.leg(create=0, run=0)
            started = self.cancel(proc, delay)
            proc.wait(timeout=20)
            self.assertLess(time.monotonic() - started, 2, delay)

    def test_a_failing_docker_ends_the_loop_with_the_launch(self):
        import time
        proc = self.leg(create=0, run=3, rm="fail")
        started = self.cancel(proc, 0.5)
        proc.wait(timeout=20)
        self.assertLess(time.monotonic() - started, 6)

    def test_the_loop_stops_for_an_unreaped_launch(self):
        # A cancel that lands after the launch exited but before bash reaped it: kill -0
        # still succeeds on the zombie, so only the /proc state ends the loop.
        import re
        import subprocess
        import time
        cond = re.search(r'while (.*?); do', self.reap).group(1).replace("\\", "")
        parent = subprocess.Popen(
            [sys.executable, "-c",
             "import os, sys, time\n"
             "pid = os.fork()\n"
             "if pid == 0: os._exit(0)\n"
             "print(pid, flush=True); time.sleep(30)"],
            stdout=subprocess.PIPE, text=True)
        self.addCleanup(parent.stdout.close)
        self.addCleanup(parent.wait)
        self.addCleanup(parent.kill)
        zombie = int(parent.stdout.readline())
        time.sleep(0.2)
        live = subprocess.Popen(["sleep", "30"])
        self.addCleanup(live.kill)

        def loops(pid):
            return subprocess.run(["bash", "-c", cond.replace("$!", str(pid))]).returncode == 0

        self.assertFalse(loops(zombie))
        self.assertTrue(loops(live.pid))
        self.assertFalse(loops(2 ** 22 + 7))

    def test_a_hung_docker_is_left_to_slurms_killwait(self):
        import signal
        import subprocess
        proc = self.leg(create=0, run=60, rm="hang")
        self.cancel(proc, 0.5)
        with self.assertRaises(subprocess.TimeoutExpired):
            proc.wait(timeout=2)
        os.killpg(proc.pid, signal.SIGKILL)  # what KillWait's SIGKILL does
        self.assertEqual(proc.wait(timeout=10), -signal.SIGKILL)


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

    def test_log_squashing_leaves_the_shared_directory_alone(self):
        spam = b"NCCL WARN Please note that ncclFoo is deprecated\n" * 3
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        private = tmp / "private.log"
        private.write_bytes(spam)
        shared = tmp / "run" / "slurm_output" / "container_logs"
        shared.mkdir(parents=True)
        (shared / "planted.out").symlink_to(private)
        own = tmp / "run" / "slurm_output" / "m2n_vllm_trainer_node_0.out"
        own.write_bytes(spam)
        tm.squash_log_spam(tmp / "run")
        self.assertTrue((shared / "planted.out").is_symlink())
        self.assertEqual(sorted(p.name for p in shared.iterdir()), ["planted.out"])
        self.assertEqual(private.read_bytes(), spam)
        self.assertLess(own.stat().st_size, len(spam))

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
                                              "GITHUB_RUN_ID", *GITHUB_OUTPUTS)
               if k in os.environ}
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

    def run_main(self, verdict: dict, driver_log: str = "", rccl_ok: bool = True):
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
            if driver_log:
                (path.parent / "m2n_vllm_driver.log").write_text(driver_log)
            return path

        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
             mock.patch.dict(os.environ, without_github_outputs(), clear=True), \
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
             mock.patch.object(tm, "verify_rccl_replacement",
                               return_value=(True, "ok") if rccl_ok else (False, "wrong lib")), \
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

    def test_the_row_carries_the_gate_result_not_only_the_drivers(self):
        # A passing driver on an RCCL that was not the one under test fails the gate, and
        # the row must say so; the driver's own verdict is kept beside it.
        code, appended, _, _ = self.run_main(
            {"status": "pass", "message": "", "source": "structured"}, rccl_ok=False)
        self.assertEqual(code, 1)
        args, kwargs = appended[0]
        self.assertEqual((args[3], args[4]), (0.0, "fail"))
        self.assertEqual(kwargs["extra"]["verdict"], "fail")
        self.assertEqual(kwargs["extra"]["driver_verdict"], "pass")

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

    def summary(self, verdict: dict, driver_log: str = "",
                rccl_ok: bool = True) -> tuple[int, str]:
        from unittest import mock
        written = []
        with mock.patch.object(tm, "write_github_summary", side_effect=written.append):
            code, _, _, _ = self.run_main(verdict, driver_log, rccl_ok)
        return code, written[-1]

    def test_the_summary_shows_the_verdict_and_the_sync_figures(self):
        code, report = self.summary({"status": "pass", "message": "", "source": "x"},
                                    RUN_48791057477_LOG + NEW_FORMAT_ROUNDS)
        self.assertEqual(code, 0)
        for absent in ("Baseline:", "Both numbers", "Throughput", "tok/s", "Regression:"):
            self.assertNotIn(absent, report)
        self.assertIn("Gate:            PASS\n", report)
        self.assertIn("Driver verdict:  PASS -- greedy tokens restored on every prompt", report)
        self.assertIn("Server startup:  86 s", report)
        self.assertIn("Round 0:         sync 0.4412 s, 1,192,378,368 bytes (1.19 GB), 2.70 GB/s",
                      report)
        self.assertIn("not link bandwidth", report)

    def test_the_summary_shows_why_the_gate_failed_when_the_driver_passed(self):
        code, report = self.summary({"status": "pass", "message": "", "source": "x"},
                                    RUN_48791057477_LOG, rccl_ok=False)
        self.assertEqual(code, 1)
        self.assertIn("Status:     FAILED", report)
        self.assertIn("Gate:            FAIL -- RCCL verification failed: wrong lib", report)
        self.assertIn("Driver verdict:  PASS -- greedy tokens restored on every prompt", report)
        self.assertNotIn("Verdict:         PASS", report)

    def test_a_failing_driver_is_the_gates_reason(self):
        code, report = self.summary({"status": "fail", "message": "FAIL round 1: 2/4",
                                     "source": "x"})
        self.assertEqual(code, 1)
        self.assertIn("Gate:            FAIL -- the driver's verdict", report)
        self.assertIn("Driver verdict:  FAIL -- FAIL round 1: 2/4", report)

    def test_missing_figures_are_reported_and_leave_the_verdict_alone(self):
        for verdict, want_code in (("pass", 0), ("fail", 1)):
            code, report = self.summary({"status": verdict, "message": "", "source": "x"})
            self.assertEqual(code, want_code)
            self.assertIn("Server startup:  not in the driver log", report)
            self.assertIn("Weight sync:     no round figures in the driver log", report)

    def test_ab_summaries_are_unchanged(self):
        report = tm.generate_summary_report(
            "llama-3.1-70b-training", "2N/16GPU", 0, "No regression", "abc", "ruby",
            builds={tm.BASELINE: "1", tm.CANDIDATE: "2"})
        for present in ("Baseline:   RCCL unknown (CI build 1)", "Both numbers below",
                        "Throughput in tok/s/GPU.",
                        "Throughput: N/A (workload did not produce metrics)",
                        "Regression:\n  No regression"):
            self.assertIn(present, report)
        self.assertNotIn("Verdict:", report)


# The driver's lines from run 48791057477 (gfx950, Ruby, 2026-12-11), as its log has them.
# That trainer printed no `pushed` line, so bytes and GB/s are missing from it.
RUN_48791057477_LOG = """\
[driver] vllm serve TP=8 on cv350-rck-g03-c15-08 GPUs 0,1,2,3,4,5,6,7; log /slurm_output/m2n_vllm_server_node_1.out
[driver] server ready in 86s
[driver] reference repeat: 4/4 identical, max |dlogprob| 0
[driver] ref 'The capital of France is' -> ' Paris. The capital of France is also the capital of the French Republic. The'
[driver] trainer: 8 ranks on cv350-rck-g03-e06-08 GPUs 0,1,2,3,4,5,6,7
[trainer] round 0: weights x2.0, sync 0.44s, 0/4 completions identical to the reference, max |dlogprob| 0, expected none: PASS
[trainer] round 0 'The capital of France is' -> ">T0gnr\\tToken've蚩erman ,3.danianチャーensiveete ч"
[trainer] round 1: weights x0.5, sync 0.44s, 4/4 completions identical to the reference, max |dlogprob| 0, expected all: PASS
[trainer] round 1 'The capital of France is' -> ' Paris. The capital of France is also the capital of the French Republic. The'
RESULT PASS
"""

NEW_FORMAT_ROUNDS = (
    "[trainer] round 0: pushed 1192378368 bytes in 0.4412 s, effective end-to-end "
    "weight-sync bandwidth 2.70 GB/s (local shards summed over 8 trainer ranks, "
    "HTTP control calls included)\n"
)


class WeightSyncFigures(unittest.TestCase):
    """Sync time, bytes and GB/s per round: what the trainer prints and the harness reads."""

    def figures(self, log: str) -> dict:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "m2n_vllm_driver.log").write_text(log)
        return tm.collect_weight_sync(tmp)

    def test_the_run_48791057477_log_gives_its_times_and_no_bytes(self):
        figures = self.figures(RUN_48791057477_LOG)
        self.assertEqual(figures["server_ready_s"], 86)
        self.assertEqual(figures["rounds"], [
            {"round": 0, "seconds": 0.44, "bytes": None},
            {"round": 1, "seconds": 0.44, "bytes": None},
        ])
        lines = tm.correctness_report_lines(
            {"status": "pass", "message": ""}, figures)
        self.assertIn("Round 1:         sync 0.44 s, bytes not in the driver log, "
                      "GB/s not available", lines)

    def test_the_trainer_line_is_what_the_harness_reads(self):
        line = load_driver().sync_line(0, 1192378368, 0.4412, 8)
        figures = self.figures(RUN_48791057477_LOG + line + "\n")
        self.assertEqual(figures["rounds"][0],
                         {"round": 0, "seconds": 0.4412, "bytes": 1192378368})
        self.assertIn("2.70 GB/s", line)
        self.assertIn("HTTP control calls included", line)

    def test_a_zero_time_gives_no_rate(self):
        self.assertIn("n/a", load_driver().sync_line(0, 10, 0.0, 8))
        lines = tm.correctness_report_lines(
            {"status": "pass"}, {"server_ready_s": 1,
                                 "rounds": [{"round": 0, "seconds": 0.0, "bytes": 10}]})
        self.assertIn("GB/s not available", lines[-1])


if __name__ == "__main__":
    unittest.main()
