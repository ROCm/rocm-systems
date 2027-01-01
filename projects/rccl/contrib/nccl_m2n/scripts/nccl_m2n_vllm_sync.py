# ************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
# ************************************************************************
"""Trainer -> vLLM generator weight sync over nccl_m2n, checked by greedy output.

Driver (default): start ``vllm serve`` with the model loaded from disk on the generator
GPUs, record its greedy completions twice (the reference, and a check that the server
repeats itself), then run the trainer ranks under ``mpirun`` and wait for them.

Trainer (``--trainer``, one rank per GPU): load the same model, FSDP2-shard it over the
trainer ranks and send it to the server through vLLM's nccl_m2n trainer engine, in two
rounds: every weight x2 (the completions must change), then x0.5 (the weights are the
ones on disk again, so the completions must equal the reference token for token).
Rank 0 drives the server over its weight-transfer HTTP routes and probes it.

Prints ``RESULT PASS`` when both rounds pass; exits non-zero otherwise.

Runs in the nccl_m2n_vllm venv, not CoCo's: torch, transformers, vLLM and requests are
imported where they are used, and only exist there.
"""

# pylint: disable=import-error,import-outside-toplevel

from __future__ import annotations

import argparse
import json
import os
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "The three primary colors are",
    "Water boils at a temperature of",
]
SERVED_NAME = "m2n"
# Every route but /health needs this run's token (nccl_m2n_route_auth.py). It travels in
# the environment, or on the server step's stdin, never on a command line.
TOKEN_ENV = "M2N_ROUTE_TOKEN"
ROUTE_AUTH = "nccl_m2n_route_auth.RequireToken"
# The driver's own budget. The harness SIGTERMs a test that overruns its ``timeout_seconds``,
# so these defaults have to leave that limit unreached: see :func:`budget_seconds`.
PROBE_TIMEOUT = 45
READY_TIMEOUT = 600
READY_POLL = 5
HEALTH_TIMEOUT = 5
ROUTE_AUTH_TIMEOUT = 10
TRAINER_TIMEOUT = 600
TRAINER_KILL_GRACE = 30
KILL_GRACE = 60
SIGKILL_WAIT = 10


def budget_seconds() -> float:
    """The longest a defaulted driver runs before it gives its own verdict.

    The lane's ``timeout_seconds`` must exceed this, or the harness kills the driver where
    it stands instead of letting it report and clean up. Each term is one wait of the
    driver's worst case, in the order it meets them.
    """
    return (
        READY_TIMEOUT + HEALTH_TIMEOUT  # the last health poll may start just before the deadline
        + 2 * ROUTE_AUTH_TIMEOUT
        + 2 * len(PROMPTS) * PROBE_TIMEOUT
        + TRAINER_TIMEOUT + TRAINER_KILL_GRACE + SIGKILL_WAIT
        + KILL_GRACE + SIGKILL_WAIT
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("", 0))
        return int(sock.getsockname()[1])


class _DriverAbort(RuntimeError):
    """A failure the driver detected itself, carrying the reason for the RESULT line.

    Raised rather than returned so every failure path leaves through the one ``finally``
    that kills the server, and reaches the single ``RESULT FAIL <reason>`` after it.
    """


_SPAWNED: list[subprocess.Popen] = []


def _spawn(cmd: list[str], **kwargs) -> subprocess.Popen:
    """Start *cmd* as the leader of a new process group, so its whole tree can be signalled.

    A new group, not a new session: the harness sweeps stragglers by session id, and that
    backstop has to keep reaching everything started here.
    """
    # pylint: disable=consider-using-with,subprocess-popen-preexec-fn
    proc = subprocess.Popen(cmd, preexec_fn=os.setpgrp, **kwargs)
    _SPAWNED.append(proc)
    return proc


def _kill_tree(proc: subprocess.Popen, grace: float) -> None:
    """SIGTERM the process group *proc* leads, then SIGKILL whatever is still in it.

    ``vllm serve`` keeps its VRAM in worker processes of its own, which a signal to the
    group leader alone does not reach.

    The leader's own state is deliberately NOT a reason to stop: a process group stays
    addressable while any member lives, so a crashed ``vllm serve`` leader with live
    workers is exactly the case that needs the signal most. Returning early there -- on
    ``proc.poll()`` or on any ``OSError`` -- threw away the one call that reaches them,
    and left a TP8 server holding its VRAM for the rest of the allocation. Only
    ``ProcessLookupError`` means the group is gone.
    """
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, SIGKILL_WAIT)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            # Not ours to signal; waiting on the leader is all that is left.
            pass
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            pass
        # Reaped the leader, but the group is what holds the VRAM: a worker can
        # outlive it. Signal 0 asks whether anything is still in the group, so the
        # SIGKILL pass runs when it has to and is skipped when the group is gone.
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass


def _on_signal(signum: int, _frame: object) -> None:
    """Kill what the driver started, then leave: a default SIGTERM skips ``finally`` blocks.

    Without this the harness's timeout leaves ``vllm serve`` alive on the allocation, and
    the next test in it hits OOM or hangs at rank init.
    """
    print(f"FAIL driver: killed by signal {signum}")
    print(f"RESULT FAIL signal {signum}")
    sys.stdout.flush()
    for proc in reversed(_SPAWNED):
        _kill_tree(proc, grace=10.0)
    os._exit(128 + signum)


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {os.environ.get(TOKEN_ENV, '')}"}


def authed_client(base: type) -> type:
    """*base* (upstream's HTTPVLLMWeightSyncClient) sending this run's token on every call.

    Every weight-transfer route goes through its _post, which sends no headers of its own.
    """

    class AuthedClient(base):
        def _post(self, path, json=None):
            import requests  # type: ignore[import-untyped]

            response = requests.post(f"{self.base_url}/{path}", json=json,
                                     headers=auth_headers(), timeout=self.timeout)
            response.raise_for_status()
            return response.json()

    return AuthedClient


def probe(url: str, max_tokens: int) -> list[dict]:
    """Greedy completions with per-token logprobs, one record per prompt.

    One request per prompt, one after another: a batch of one has the same shapes every
    time, so the server's numerics do not depend on what it happened to batch together.
    """
    import requests  # type: ignore[import-untyped]

    records = []
    for prompt in PROMPTS:
        response = requests.post(
            f"{url}/v1/completions",
            json={
                "model": SERVED_NAME,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "seed": 0,
                "logprobs": 0,
                # "token_id:<id>" in logprobs.tokens: decoded strings can collide (two
                # byte-fallback tokens print alike) and pass a restore that did not happen.
                "return_tokens_as_token_ids": True,
            },
            headers=auth_headers(),
            timeout=PROBE_TIMEOUT,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        records.append(
            {
                "text": choice["text"],
                "tokens": choice["logprobs"]["tokens"],
                "logprobs": choice["logprobs"]["token_logprobs"],
            }
        )
    return records


def sync_line(round_id: int, sent_bytes: int, seconds: float, ranks: int) -> str:
    """The round's weight-sync figures, in the form the CI harness parses.

    The time spans send_weights() between two barriers, including the HTTP control
    calls to the server, so the rate is end-to-end and not the link's.
    """
    rate = f"{sent_bytes / seconds / 1e9:.2f} GB/s" if seconds > 0 else "n/a"
    return (
        f"[trainer] round {round_id}: pushed {sent_bytes} bytes in {seconds:.4f} s, "
        f"effective end-to-end weight-sync bandwidth {rate} "
        f"(local shards summed over {ranks} trainer ranks, HTTP control calls included)"
    )


def compare(ref: list[dict], out: list[dict]) -> tuple[int, float]:
    """How many prompts produced the reference tokens, and the largest logprob gap among them."""
    same, gap = 0, 0.0
    for r, o in zip(ref, out):
        if r["tokens"] == o["tokens"]:
            same += 1
            gap = max([gap, *(abs(a - b) for a, b in zip(r["logprobs"], o["logprobs"]))])
    return same, gap


# Each round scales every weight, pushes it, and says whether the completions must now
# equal the reference: x2 must change all of them, and x0.5 restores the weights on disk.
ROUNDS = ((2.0, False), (0.5, True))


def round_verdict(ref: list[dict], out: list[dict], expect_match: bool) -> tuple[bool, int, float]:
    """One round's verdict: (ok, completions identical to the reference, max |dlogprob|)."""
    same, gap = compare(ref, out)
    return (same == len(ref)) if expect_match else (same == 0), same, gap


def sync_exit_code(verdicts: list[bool]) -> int:
    """The trainer's exit code: any failed round fails the sync, whatever came after it."""
    return 0 if all(verdicts) else 1


# --------------------------------------------------------------------------- driver


def _wait_ready(url: str, server: subprocess.Popen, timeout: float) -> None:
    import requests  # type: ignore[import-untyped]

    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with {server.returncode} before it was ready")
        try:
            if requests.get(f"{url}/health", timeout=HEALTH_TIMEOUT).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(READY_POLL)
    raise RuntimeError(f"vllm serve was not ready after {timeout:.0f}s")


def _open_log(path: Path) -> int:
    """A fresh *path* for the server's output, opened read-write; returns the descriptor.

    The harness passes a path in a world-writable directory, so whatever is there may
    have been planted, including a symlink to a file this root process can write. It is
    removed and the name created exclusively without following links, and every later
    read goes through this descriptor: a name swapped afterwards is never reopened.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)


def check_route_auth(url: str) -> None:
    """Abort unless a dev-mode route refuses a request without this run's token."""
    import requests  # type: ignore[import-untyped]

    for label, headers in (("without a token", {}),
                           ("with a wrong token", {"Authorization": "Bearer wrong"})):
        code = requests.get(f"{url}/server_info", headers=headers,
                            timeout=ROUTE_AUTH_TIMEOUT).status_code
        if code != 401:
            raise _DriverAbort(f"route auth: /server_info {label} answered {code}, not 401")
    print("[driver] route auth: /server_info without a token and with a wrong token -> 401")


def _tail(fd: int, lines: int = 60) -> str:
    try:
        data = os.pread(fd, os.fstat(fd).st_size, 0)
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", errors="replace").splitlines()[-lines:])


def driver(args: argparse.Namespace) -> int:
    # Here and not at module scope for the reason the module docstring gives: the file is
    # also run as a trainer rank, and these packages only exist in the vLLM venv. Needed
    # by name in this function because the except clause below names its exception type.
    import requests  # type: ignore[import-untyped]

    if args.server_node is not None and args.server_node == "":
        print("FAIL driver: --server-node is empty (no second node in the allocation?)")
        print("RESULT FAIL no server node")
        return 1
    work = Path(tempfile.mkdtemp(prefix="nccl_m2n_vllm_"))
    # A temporary directory by default, as before. A caller that needs the server's own
    # stdout to outlive the run -- a container that is removed, or a log the harness
    # reads the RCCL banner out of -- names a path that survives it.
    server_log = Path(args.server_log) if args.server_log != "" else work / "vllm_serve.log"
    server_log.parent.mkdir(parents=True, exist_ok=True)
    trainer_node = args.trainer_node or socket.gethostname()
    host = args.server_node or trainer_node
    port = args.port or _free_port()
    url = f"http://{host}:{port}"
    trainer_gpus = ",".join(str(i) for i in range(args.trainer_ranks))
    first = 0 if args.server_node is not None else args.trainer_ranks
    server_gpus = ",".join(str(first + i) for i in range(args.tp))
    # The interpreter's own libstdc++ goes first: a preloaded librccl would otherwise bind the
    # system one, older than what a conda interpreter's sqlite3 (imported by vLLM) needs.
    libstdcxx = Path(sys.base_prefix, "lib", "libstdc++.so.6")
    preloads = [str(libstdcxx)] if libstdcxx.exists() else []
    # Keep what the machine or test env preloads (an FFM interposer, say) for both workloads.
    inherited = os.environ.get("LD_PRELOAD", "")
    preloads += [inherited] if inherited != "" else []
    preloads += [args.preload] if args.preload != "" else []
    preload = {"LD_PRELOAD": " ".join(preloads)} if len(preloads) > 0 else {}

    server_cmd = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", args.model,
        "--served-model-name", SERVED_NAME, "--host", "0.0.0.0", "--port", str(port),
        "--tensor-parallel-size", str(args.tp), "--enforce-eager", "--disable-custom-all-reduce",
        "--no-enable-prefix-caching", "--seed", "0", "--max-model-len", "2048",
        "--max-num-seqs", "8", "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--weight-transfer-config", json.dumps({"backend": "nccl_m2n"}),
        "--middleware", ROUTE_AUTH,
    ]  # fmt: skip
    # Inherited by the server, the trainer ranks (mpirun -x) and this process's probes.
    os.environ[TOKEN_ENV] = secrets.token_hex(32)
    if args.server_node is not None:
        if args.server_wrapper != "":
            # A caller that runs the server in a container supplies the whole remote
            # launch itself: the srun below cannot start one. `{node}` and `{gpus}` are
            # substituted; everything else, including the SLURM_CPUS_PER_TASK unsets and
            # --whole that the note below explains, is the wrapper's to get right.
            prefix = shlex.split(
                args.server_wrapper.format(node=args.server_node, gpus=server_gpus)
            )
        else:
            prefix = [
                # The whole node: a one-task step gets only that task's CPUs, and RCCL
                # fails to pin the GPU-local cores outside them (sched_setaffinity
                # EINVAL). --whole is ignored while the job's --cpus-per-task is in the
                # environment.
                "env", "-u", "SLURM_CPUS_PER_TASK", "-u", "SLURM_TRES_PER_TASK",
                "srun", "--overlap", "--whole", "--cpu-bind=none", "-N1", "-n1",
                "-w", args.server_node, "--export=ALL",
                "env", f"HIP_VISIBLE_DEVICES={server_gpus}",
                *(f"{k}={v}" for k, v in preload.items()),
            ]  # fmt: skip
        server_cmd = [*prefix, *server_cmd]
    env = {
        **os.environ,
        **preload,
        "HIP_VISIBLE_DEVICES": server_gpus,
        "VLLM_SERVER_DEV_MODE": "1",
        "PYTHONUNBUFFERED": "1",
        # The server imports ROUTE_AUTH from beside this file. Appended, so the entries
        # already there (the sitecustomize hooks) keep their order.
        "PYTHONPATH": os.pathsep.join(
            [p for p in (os.environ.get("PYTHONPATH", ""),
                         os.path.dirname(os.path.abspath(__file__))) if p]),
    }
    print(f"[driver] vllm serve TP={args.tp} on {host} GPUs {server_gpus}; log {server_log}")
    sys.stdout.flush()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _on_signal)
    started = time.time()
    log_fd = _open_log(server_log)
    # A wrapper's `docker run` does not see this environment (`sudo -n docker` resets it),
    # so it gets the token as an --env-file line on stdin, which srun forwards.
    wrapped = args.server_node is not None and args.server_wrapper != ""
    server = _spawn(server_cmd, env=env, stdout=log_fd, stderr=subprocess.STDOUT,
                    stdin=subprocess.PIPE if wrapped else subprocess.DEVNULL)
    if wrapped:
        try:
            server.stdin.write(f"{TOKEN_ENV}={os.environ[TOKEN_ENV]}\n".encode())
            server.stdin.close()
        except BrokenPipeError:
            pass  # the leg already died, which _wait_ready reports

    status = 1
    # Set at each failure point, and printed once after the finally. The harness reports
    # this string as the run's verdict_message, so "trainer exit 1" for a server that
    # never started is the one sentence a human reads on a weekly failure being wrong.
    reason = ""
    try:
        try:
            _wait_ready(url, server, args.ready_timeout)
        except RuntimeError as exc:
            raise _DriverAbort(str(exc)) from exc
        print(f"[driver] server ready in {time.time() - started:.0f}s")
        check_route_auth(url)
        ref = probe(url, args.max_tokens)
        again = probe(url, args.max_tokens)
        same, gap = compare(ref, again)
        print(f"[driver] reference repeat: {same}/{len(ref)} identical, max |dlogprob| {gap:.3g}")
        for prompt, r in zip(PROMPTS, ref):
            print(f"[driver] ref {prompt!r} -> {r['text']!r}")
        if same != len(ref):
            # Was a bare `return 1`, which left through the finally and printed no
            # RESULT line at all.
            raise _DriverAbort(
                f"server not deterministic before any sync ({same}/{len(ref)} repeated)"
            )
        ref_path = work / "reference.json"
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        trainer_host = trainer_node
        rank_shell = " ".join(
            [
                'ulimit -n "$(ulimit -Hn)" &&',
                "exec env",
                *(f"{k}={shlex.quote(v)}" for k, v in preload.items()),
                f"HIP_VISIBLE_DEVICES={trainer_gpus}",
                f"MASTER_ADDR={trainer_host}",
                f"MASTER_PORT={_free_port()}",
                shlex.quote(sys.executable),
                shlex.quote(os.path.abspath(__file__)),
                "--trainer",
                f"--model {shlex.quote(args.model)}",
                f"--url {url}",
                f"--reference {shlex.quote(str(ref_path))}",
                f"--tp {args.tp}",
                f"--trainer-ranks {args.trainer_ranks}",
                f"--max-tokens {args.max_tokens}",
            ]
        )
        trainer_cmd = [
            *shlex.split(args.mpirun),
            "-np", str(args.trainer_ranks), "--host", f"{trainer_host}:{args.trainer_ranks}",
            "-x", TOKEN_ENV,
            "bash", "-c", rank_shell,
        ]  # fmt: skip
        print(f"[driver] trainer: {args.trainer_ranks} ranks on {trainer_host} GPUs {trainer_gpus}")
        sys.stdout.flush()
        ranks = _spawn(trainer_cmd, stdin=subprocess.DEVNULL)
        try:
            status = ranks.wait(timeout=args.trainer_timeout)
        except subprocess.TimeoutExpired:
            # Waiting on mpirun alone would leave the ranks it launched on their GPUs.
            print(f"FAIL driver: the trainer did not finish in {args.trainer_timeout:.0f}s")
            _kill_tree(ranks, grace=TRAINER_KILL_GRACE)
            reason = f"trainer timed out after {args.trainer_timeout:.0f}s"
        else:
            if status != 0:
                reason = f"trainer exit {status}"
    except _DriverAbort as exc:
        print(f"FAIL driver: {exc}")
        reason = str(exc)
    # Narrowed from `except Exception`: a KeyError or a TypeError in this file is a bug
    # in the driver, and swallowing it here reported a code defect to the datastore as a
    # failed weight sync. Those now escape and are seen as what they are.
    except (OSError, RuntimeError, requests.RequestException) as exc:
        print(f"FAIL driver: {exc!r}")
        reason = f"{type(exc).__name__}: {exc}"
    finally:
        _kill_tree(server, grace=KILL_GRACE)
        server_lines = _tail(log_fd, 100000).splitlines()
        # The harness builds the server node's RCCL banner log out of this output's
        # "[server] " lines, so it never reads the server log back from the shared directory.
        banner = [line for line in server_lines if "RCCL version" in line]
        print("\n".join(f"[server] {line}" for line in banner))
        plan = [
            line
            for line in server_lines
            if "destination plan" in line or "nccl_m2n" in line and "rror" in line
        ]
        print("\n".join(f"[server] {line}" for line in plan[:10]))
        if status != 0 or reason != "":
            errors = [line for line in server_lines if "Error" in line or "error:" in line]
            # Every dumped server line is prefixed: an unprefixed one beginning with
            # "FAIL " would otherwise be picked up as this run's verdict message by the
            # launcher's grep, attributing the server's text to the driver.
            print("[driver] vllm serve errors:")
            print("\n".join(f"[server] {line}" for line in errors[:20]))
            print("[driver] vllm serve log tail:")
            print("\n".join(f"[server] {line}" for line in _tail(log_fd).splitlines()))
        os.close(log_fd)
    if status == 0 and reason == "":
        print("RESULT PASS")
        return 0
    print(f"RESULT FAIL {reason or f'trainer exit {status}'}")
    return status or 1


# --------------------------------------------------------------------------- trainer


def trainer(args: argparse.Namespace) -> int:
    import torch  # type: ignore[import-not-found]
    import torch.distributed as dist  # type: ignore[import-not-found]
    from torch.distributed.fsdp import fully_shard  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM  # type: ignore[import-not-found]
    from vllm.distributed.weight_transfer import (  # type: ignore[import-not-found]
        HTTPVLLMWeightSyncClient,
        ModuleSource,
        WeightTransferTrainerFactory,
    )
    from vllm.distributed.weight_transfer.m2n_trainer import (  # type: ignore[import-not-found]
        M2NTrainerInitInfo,
    )

    class CountingSource(ModuleSource):
        """ModuleSource that adds up the bytes of every local shard the engine consumes.

        The nccl_m2n engine pulls each rank's shards through iter_local() and hands them
        to reshard(), so this counts what the rank actually sent. A parameter that is
        not sharded is yielded on every rank that owns it, and is counted on each.
        """

        sent_bytes = 0

        def iter_local(self):
            for name, shard in super().iter_local():
                self.sent_bytes += shard.numel() * shard.element_size()
                yield name, shard

    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    world = int(os.environ["OMPI_COMM_WORLD_SIZE"])
    local = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local)
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)

    port: list[int | None] = [_free_port() if rank == 0 else None]
    dist.broadcast_object_list(port, src=0)
    # MASTER_ADDR, not socket.gethostname(): in a container with host networking but its
    # own UTS namespace the hostname is the container id, which the server on the other
    # node cannot resolve, and the workers would never reach the rendezvous. The rank
    # shell sets MASTER_ADDR to the trainer node, so prefer it where it is set.
    master_address = os.environ.get("MASTER_ADDR", "") or socket.gethostname()
    source = CountingSource(model)
    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=M2NTrainerInitInfo(
            master_address=master_address,
            master_port=int(port[0] or 0),
            world_size=world + args.tp,
            num_trainer_ranks=world,
            dst_mesh_dims=(1, args.tp),
            rank=rank,
        ),
        client=authed_client(HTTPVLLMWeightSyncClient)(args.url),
        # Upstream's ModuleSource, which replaced the backport's DTensorModuleSource
        # when #62853 merged. It takes no rank count: a plain, non-DTensor parameter
        # is declared with `ParamMeta.owners=None`, which upstream defines as "every
        # rank" and the engine resolves against num_trainer_ranks above. The
        # backport needed `world` only because it had to build an explicit mesh for
        # those parameters, having no such sentinel.
        source=source,
    )
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8")) if rank == 0 else []
    verdicts: list[bool] = []
    for round_id, (scale, expect_match) in enumerate(ROUNDS):
        with torch.no_grad():
            for param in model.parameters():
                param.mul_(scale)
        source.sent_bytes = 0
        dist.barrier()
        started = time.perf_counter()
        engine.send_weights()
        dist.barrier()
        elapsed = time.perf_counter() - started
        sent = torch.tensor([source.sent_bytes], dtype=torch.int64, device="cuda")
        dist.all_reduce(sent)
        verdict: list[bool | None] = [None]
        if rank == 0:
            out = probe(args.url, args.max_tokens)
            ok, same, gap = round_verdict(ref, out, expect_match)
            print(
                f"[trainer] round {round_id}: weights x{scale}, sync {elapsed:.2f}s, "
                f"{same}/{len(ref)} completions identical to the reference, "
                f"max |dlogprob| {gap:.3g}, expected {'all' if expect_match else 'none'}: "
                f"{'PASS' if ok else 'FAIL'}"
            )
            print(sync_line(round_id, int(sent.item()), elapsed, world))
            for prompt, o in zip(PROMPTS, out):
                print(f"[trainer] round {round_id} {prompt!r} -> {o['text']!r}")
            if not ok:
                print(f"FAIL round {round_id}: {same}/{len(ref)} completions match the reference")
            sys.stdout.flush()
            verdict = [ok]
        dist.broadcast_object_list(verdict, src=0)
        verdicts.append(bool(verdict[0]))
    engine.shutdown()
    dist.destroy_process_group()
    return sync_exit_code(verdicts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--trainer-ranks", type=int, default=4)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--trainer", action="store_true", help="run as a trainer rank")
    parser.add_argument("--url", help="trainer: the server's base URL")
    parser.add_argument("--reference", help="trainer: the driver's reference completions")
    parser.add_argument("--mpirun", default="mpirun", help="driver: mpirun and its options")
    parser.add_argument("--preload", default="", help="driver: LD_PRELOAD for server and ranks")
    parser.add_argument("--trainer-node", help="driver: the node the trainer ranks run on")
    parser.add_argument("--server-node", help="driver: run the server on this node (srun)")
    parser.add_argument(
        "--server-wrapper",
        default="",
        help="driver: the remote launch to put in front of the server, with {node} and "
        "{gpus} substituted. Empty (the default) uses the built-in srun, which is what a "
        "natively built stack wants; a containerised one passes its own srun/docker run. "
        f"Its stdin carries one line, {TOKEN_ENV}=<token>, for `docker run --env-file "
        "/dev/stdin`: the server refuses every route but /health without it.",
    )
    parser.add_argument("--port", type=int, default=0, help="driver: server port (0: any free)")
    parser.add_argument(
        "--server-log",
        default="",
        help="driver: write the server's stdout here instead of a temporary directory, "
        "for a caller that needs it after the run",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--ready-timeout", type=float, default=READY_TIMEOUT)
    parser.add_argument("--trainer-timeout", type=float, default=TRAINER_TIMEOUT)
    args = parser.parse_args()
    return trainer(args) if args.trainer else driver(args)


if __name__ == "__main__":
    sys.exit(main())
