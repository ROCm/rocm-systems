#!/usr/bin/env python3
"""Run MADEngine AI workloads against CI-built RCCL and track performance.

This script handles:
  1. Installing madengine from source into the CI Python environment
  2. Staging two overlays of one base image: the RCCL of the reference CI
     build (baseline) and the RCCL of this CI build (candidate)
  3. Generating a manifest.json per A/B phase
  4. Running both phases back to back inside one SLURM allocation
  5. Scoring the candidate against the baseline measured on the same nodes
  6. Appending both absolute values and their ratio to a JSONL datastore

The reference build is the previous scheduled CI build of the workload's
schedule, nightly or weekly (``--resolve-baseline``), or the one a dispatch
names.

Usage from GitHub Actions (on ruby-linux-slurm-scale-runner):
  python3 rocm-systems/projects/rccl/ci/scripts/test_madengine.py \
      --artifact-dir ./build \
      --workload llama-3.1-70b-training \
      --cluster ruby \
      --nodes 2 \
      --results-dir /apps/rccl-ci/madengine/perf \
      --work-dir /apps/rccl-ci/madengine/workdir/${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}
"""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import filecmp
import hashlib
import http.client
import json
import logging
import math
import os
import pwd
import random
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import NoReturn

import fetch_rccl_build
from rccl_ci_utils import (
    SetupFailureReport,
    find_rccl_library,
    send_email_report,
    send_teams_webhook,
    set_github_output,
    write_github_summary,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PERF_DATASTORE = "madengine_results.jsonl"

setup_report = SetupFailureReport("RCCL MADEngine")

# madengine's perf_entry_super.json uses short metric names that differ
# from our canonical workload-config keys.  Map each config key to the
# set of madengine metric names we accept as a match.
#
# Score the ``_avg`` rows (Megatron's running mean over measured iterations),
# matching parse_live_log_metrics(); the plain rows are one noisy sample.
_METRIC_ALIASES: dict[str, set[str]] = {
    "tokens_per_second_per_gpu": {"tok_per_s_per_gpu_avg"},
}
_TFLOPS_METRICS = {"TFLOPS_per_gpu_avg"}

# Applied to the candidate/baseline ratio of one same-node A/B pair.
REGRESSION_THRESHOLD_TRAINING = 0.03  # 3%
REGRESSION_THRESHOLD_INFERENCE = 0.05  # 5%

BASELINE = "baseline"
CANDIDATE = "candidate"

# Its own directory because it is also the nodes' build context: WORK_DIR has
# live sbatch logs, and tarring a file that is still growing fails the build.
OVERLAY_CTX = "overlay_ctx"
OVERLAY_DOCKERFILE = "Dockerfile.rccl-overlay"
# Both phases are overlays, each of its own RCCL build, so each needs its own
# recipe and library directory in the shared context.
OVERLAY_DOCKERFILES = {
    CANDIDATE: OVERLAY_DOCKERFILE,
    BASELINE: "Dockerfile.rccl-overlay-baseline",
}
OVERLAY_LIBS = {CANDIDATE: "rccl_libs", BASELINE: "rccl_libs_baseline"}
SGLANG_MAD_DOCKERFILE = "docker/sglang_disagg_inference_full_overlay.ubuntu.amd.Dockerfile"

# Must not predate ROCm/madengine#213: the A/B runs madengine inside salloc.
# Nor #246: before it every container got --cap-add SYS_ADMIN, which
# docker-authz on Crusoe refuses.
MADENGINE_REPO = "https://github.com/ROCm/madengine.git"
MADENGINE_REF = "32b9f30a609be88020a7083097700541a158d451"  # develop, has #190, #213 and #246
MAD_REPO = "https://github.com/ROCm/MAD.git"
MAD_REF = "36339bd825f9c3772e35a54adfeba9635d6765da"  # mad-rccl, has MAD#279, #280 and #284
MAD_BRANCH = "mad-rccl"

# Primus is not vendored in MAD; tools/fetch_primus.sh checks it out into
# scripts/Primus, and the MaxText images COPY that tree in. Pinned rather than
# left to the script's default so a default change cannot move the image under
# the benchmark.
#
# v26.7.0 and not jax-maxtext-v26.8: both ship primus-cli and the MI355X 405B
# config, but AMD-AGI/Primus#999 retired examples/run_pretrain.sh and v26.8 no
# longer carries it.  We gate on primus-cli, which is in both (and ROCm/MAD#280
# moved MAD's own overlay to the same check), so this pin is the only thing
# tying us to v26.7.0.
PRIMUS_URL = "https://github.com/AMD-AGI/Primus"
PRIMUS_REF = "v26.7.0"

# The M2N weight-sync lane's vLLM: the upstream commit that carries
# vllm-project/vllm#62853, the multi-group nccl_m2n trainer and receiver the driver
# imports. Merged (squashed, one parent) on 2026-12-08, which retired the vendored
# backport this lane used to apply to v0.33.0.
#
# A commit on main rather than a release tag, because no tag contains it yet. The
# first tag that does should replace this. Torch is why that is safe: both
# requirements/cuda.txt here and at v0.33.0 pin torch==2.14.0, and
# requirements/rocm.txt pins no torch at all, so this commit expects exactly the
# torch the base image already carries.
VLLM_URL = "https://github.com/vllm-project/vllm"
VLLM_REF = "bf95372cc25937dc9767d09f104cd04059b47579"
# `git describe` at that commit: v0.35.0rc0-587-gbf95372cc2. setuptools-scm cannot
# read it in the build (the context is a detached checkout), so the wheel is labelled
# by hand -- and labelling a post-0.35 commit "0.33.0", as this did while the backport
# was vendored, would misname what any log reports as vllm.__version__.
VLLM_VERSION = "0.35.0rc0.post587+gbf95372cc2"
# Pinned to a revision, not a branch: the check asserts bit-exactness against
# completions this model produced, so a re-upload would read as a failed sync.
M2N_VLLM_MODEL_REPO = "Qwen/Qwen3-0.6B"
M2N_VLLM_MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
# The CI overlay and contrib/nccl_m2n/scripts/Dockerfile are separate recipes, so this
# value is declared in both: there as ARG HIP_PYTHON_VERSION. A one-sided bump is an ABI
# mismatch between the nccl4py HIP shim and the interpreter's hip-python, so
# test_m2n_vllm.py asserts the two agree rather than leaving it to a comment.
M2N_HIP_PYTHON = "7.2.2.562.43"
# setuptools-scm has no tag to read in this checkout, so the wheel needs the version
# told to it; contrib/nccl_m2n/scripts/build.sh uses the same default.
NCCL4PY_VERSION = "0.2.0+rocm"
# Scored as a verdict rather than a throughput ratio; see WORKLOAD_CONFIGS below
# and run_correctness_phase().
CORRECTNESS = "correctness"

WORKLOAD_CONFIGS = {
    "llama-3.1-70b-training": {
        "type": "training",
        # The run therock-rccl-ci-linux.yml gives it, and with that its A/B
        # baseline: the previous scheduled build of this schedule.
        "schedule": "nightly",
        "model_repo": "primus_pyt_megatron_lm_train_llama-3.1-70b",
        "model_repo_aliases": [
            "primus_pyt_megatron_lm_train_llama-3.1-70b_overlay",
            "primus_pyt_megatron_lm_train_llama-3.1-70b_scaleout",
        ],
        "base_image": "rocm/primus:v26.4",
        "gpu_target": "gfx950",
        "metric_key": "tokens_per_second_per_gpu",
        "multiple_results": "perf_primus-megatron-Llama-3.1-70B.csv",
        "precisions": ["BF16", "FP8"],  # what MAD's run.sh trains on gfx950
        "reference_values": {
            "2N": 1685,
            "4N": 1600,
            "16N": 1685,
            "32N": 1485,
            "44N": 1432,
        },
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        "time_limit": "04:00:00",  # one allocation, two runs, plus image staging
        "docker_mounts": {"/dev/infiniband": "/dev/infiniband"},
        "docker_run_options": "--privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK "
            "--ulimit memlock=-1 -v /sys:/sys:ro -v /run/udev:/run/udev:ro",
    },
    # The same model and image with the parallel layout swapped from FSDP2 to
    # TP1 x PP4 x DP4, so pipeline point-to-point traffic is what RCCL carries.
    # Its own key because its numbers are a different baseline. Megatron
    # rejects FSDP2 together with PP > 1, hence the three overrides together
    # (ROCm/MAD#284).
    "llama-3.1-70b-pp4-training": {
        "type": "training",
        "schedule": "weekly",
        "model_repo": "primus_pyt_megatron_lm_train_llama-3.1-70b",
        "base_image": "rocm/primus:v26.4",
        "gpu_target": "gfx950",
        "metric_key": "tokens_per_second_per_gpu",
        "multiple_results": "perf_primus-megatron-Llama-3.1-70B.csv",
        "precisions": ["BF16", "FP8"],
        "env_vars": {
            "PRIMUS_EXTRA_ARGS": "--pipeline_model_parallel_size 4 "
                "--use_torch_fsdp2 false --use_distributed_optimizer true",
        },
        # PP4 on 16 GPUs is DP4; another scale is another layout.
        "required_nodes": 2,
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        "time_limit": "04:00:00",  # one allocation, two runs, plus image staging
        "docker_mounts": {"/dev/infiniband": "/dev/infiniband"},
        "docker_run_options": "--privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK "
            "--ulimit memlock=-1 -v /sys:/sys:ro -v /run/udev:/run/udev:ro",
    },
    "gpt-oss-120b-training": {
        "type": "training",
        "schedule": "weekly",
        "model_repo": "primus_pyt_megatron_lm_train_gpt-oss-120b",
        "base_image": "rocm/primus:v26.4",
        "gpu_target": "gfx950",
        "metric_key": "tokens_per_second_per_gpu",
        "multiple_results": "perf_primus-megatron-GPT-OSS-120B.csv",
        "precisions": ["BF16", "FP8"],  # what MAD's run.sh trains on gfx950
        # The shipped config profiles iterations 6-7, which at 2 nodes cost
        # 3.2x (BF16) and 3.7x (FP8) a steady iteration and leave the next two
        # elevated. Primus averages from iteration 3, so 15 iterations give 13
        # measured ones at ~65 s (BF16) and ~116 s (FP8) each.
        "env_vars": {
            "PRIMUS_TRAIN_ITERS": "15",
            "PRIMUS_DISABLE_PROFILE": "1",
        },
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        "time_limit": "04:00:00",  # one allocation, two runs, plus image staging
        "docker_mounts": {"/dev/infiniband": "/dev/infiniband"},
        "docker_run_options": "--privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK "
            "--ulimit memlock=-1 -v /sys:/sys:ro -v /run/udev:/run/udev:ro",
    },
    # The first JAX workload here, and the first one whose base image is not
    # rocm/primus. That drives the "family" dispatch in install_madengine(),
    # stage_rccl_overlay() and generate_manifest(): a different MAD
    # script directory, a Primus checkout baked into both A/B images, and a
    # launcher that takes a Primus config rather than a model repo name.
    #
    # Settings that look arbitrary are each a failure mode found during the MAD
    # enabling (ROCm/MAD#228):
    #   XLA_GPU_AUTOTUNE_LEVEL=0  Primus defaults to 4, which at 32 ranks
    #       presents as a dead hang -- no steps, no NCCL output, one thread
    #       spinning in libhsa-runtime64 -- rather than a slow start. The
    #       MAD-native XLA_AUTOTUNE_LEVEL is a silent no-op here.
    #   per_device_batch_size=1   the shipped config OOMs at 241.25 GiB for
    #       jit_train_step at 4 nodes; that is activation memory and does not
    #       move with the parallelism overrides.
    #   nofile=1048576            a 32-device clique exhausts the default and
    #       stalls silently at "Initialize clique".
    "llama-3.1-405b-maxtext": {
        "type": "training",
        "schedule": "weekly",
        "family": "maxtext",
        # MAD's models.json calls this "jax-maxtext/maxtext_MI355X_...", but the
        # directory prefix must NOT travel into the manifest: madengine builds
        # its sbatch script path as
        #   <output_dir>/madengine_{model_info[name]}.sh
        # (deployment/slurm.py), so a slash in the name points the write at a
        # subdirectory that was never created and the whole deployment dies
        # with "Failed to generate script: No such file or directory" before
        # anything is submitted. Verified against the pinned madengine and
        # v2.2.1 -- both carry that line. The name is only an identifier here;
        # `scripts` is what actually locates run.sh.
        "model_repo": "maxtext_MI355X_llama3.1_405B-fp8-pretrain",
        "base_image": "rocm/jax-training:maxtext-v26.6",
        "gpu_target": "gfx950",
        "metric_key": "tokens_per_second_per_gpu",
        # extract_maxtext_perf.py emits tok_per_s_per_gpu / TFLOPS_per_gpu /
        # seconds_per_step, and madengine copies those names through unchanged.
        # The global alias accepts only `tok_per_s_per_gpu_avg`, which this
        # extractor never writes -- its `tok_per_s_per_gpu` IS the average, of
        # the last 10 steps. Accepted here and not in _METRIC_ALIASES because
        # Megatron emits both names with different meanings, and widening the
        # global table would score Llama-3.1-70B on its final iteration again.
        "metric_aliases": {"tok_per_s_per_gpu"},
        "tflops_aliases": {"TFLOPS_per_gpu"},
        "multiple_results": "primus_perf_output.csv",
        "training_precision": "fp8",
        "primus_config": "examples/maxtext/configs/MI355X/llama3.1_405B-fp8-pretrain.yaml",
        "model_args_extra": "per_device_batch_size=1",
        "tags": ["maxtext", "jax", "MI355X", "llama3.1_405B-fp8-pretrain",
                 "fp8", "training"],
        "env_vars": {
            # INFO, not the WARN every other workload inherits, and it is
            # verify_rccl_replacement() that needs it rather than anyone
            # reading the log. RCCL prints its version banner from
            #   if ((levelMask & (1u << NCCL_LOG_INFO)) ||
            #       ((levelMask & (1u << NCCL_LOG_VERSION)) && myrank == 0))
            # (src/init.cc, the showVersion call_once), so at WARN only global
            # rank 0 prints it. MaxText runs one communicator across all 32
            # GPUs, so rank 0 sits on exactly one node and the other three
            # produce no banner -- while the check requires one per node and
            # would fail a run that trained perfectly. Megatron escapes this
            # because PyTorch builds several process groups, so some rank 0
            # lands on every node; that is luck, not design, and it is why the
            # setting is scoped to this workload.
            #
            # SUBSYS keeps the volume down: INIT and NET are what the banner
            # and the "NET/IB ... GDRDMA" confirmation live in. Both match
            # ROCm/MAD#228's validated template.
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_SUBSYS": "INIT,NET",
            "XLA_GPU_AUTOTUNE_LEVEL": "0",
            # In MAD#228's validated template. The Megatron workloads are green
            # without it on the same cluster, so this is "explicitly no plugin"
            # rather than a known fix.
            "NCCL_NET_PLUGIN": "none",
        },
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        # Enforced in main() before the allocation is taken: 4 is the scale
        # MAD#228 validated, and per_device_batch_size=1 already sits at the
        # memory ceiling there.
        "required_nodes": 4,
        # MAD#228's template asks for 12:00:00 for a single run. 05:00:00 for
        # the A/B pair instead: a 4-node exclusive request with a 12 h limit
        # backfills badly on a shared partition, the measured 4N FP8 run is
        # ~17 min of training (MAD#228 reports 17.40 s/step) plus prep, and
        # 300 min stays inside the step's own 330 so the script still reports.
        "time_limit": "05:00:00",
        "docker_mounts": {"/dev/infiniband": "/dev/infiniband"},
        "docker_run_options": "--privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK "
            "--ulimit memlock=-1 --ulimit nofile=1048576 "
            "-v /sys:/sys:ro -v /run/udev:/run/udev:ro",
    },
    # The first inference workload: DeepSeek-R1 served disaggregated, two
    # prefill and two decode nodes, KV cache moved by nixl. MoE all-to-all is
    # left to RCCL (MOE_A2A_BACKEND=none) rather than MoRI, so expert traffic
    # is what the candidate library carries.
    #
    # Both A/B images are MAD's sglang Dockerfile; see
    # stage_sglang_baseline().
    "deepseek-r1-sglang-disagg": {
        "type": "inference",
        "schedule": "weekly",
        "family": "sglang-disagg",
        # madengine names each result row <this>_2p2d_isl<I>_osl<O>_con<C>.
        "model_repo": "sglang-disagg-deepseek-r1",
        # A ROCm SDK (TheRock) base, not a rocm7xx one: the candidate librccl
        # is kpack-split, and a pre-kpack HIP runtime segfaults on it in
        # ncclInitKernelsForDevice. No newer than sglang 0.5.18: 0.5.19 split
        # --cuda-graph-bs into -decode/-prefill, and argparse rejects the
        # plain flag MAD's models.yaml passes as ambiguous.
        "base_image": "rocm/sgl-dev:v0.5.18-rocm10-mi35x-20260904",
        "gpu_target": "gfx950",
        "metric_key": "output_token_throughput_tok_s",
        "metric_unit": "output tok/s of the whole 2P+2D deployment",
        "multiple_results": "perf_sglang-disagg-DeepSeek-R1.csv",
        # The sweep points that are scored, in place of precisions; the rest of
        # the sweep is run and ignored. Only the highest concurrency: the lower
        # ones are latency-bound and say little about the collectives.
        "precisions": ["isl1024_osl1024_con64", "isl8192_osl1024_con64"],
        "tags": ["pyt", "sglang", "disagg", "inference", "deepseek-r1"],
        "model_args": "--model-name DeepSeek-R1 --model-path /models/DeepSeek-R1-0528 "
            "--run-mori 1 --dp-mode 1 --xp 2 --yd 2 --gpus-per-node 8 "
            "--kv-transfer-backend nixl",
        "disagg": {"prefill_nodes": 2, "decode_nodes": 2},
        "env_vars": {
            "MODEL_NAME": "DeepSeek-R1",
            "MODEL_PATH": "/models/DeepSeek-R1-0528",
            "RUN_MORI": "1",
            "DP_MODE": "1",
            "MOE_A2A_BACKEND": "none",
            "xP": "2",
            "yD": "2",
            "GPUS_PER_NODE": "8",
            "KV_TRANSFER_BACKEND": "nixl",
            # INFO for the same reason as the MaxText entry: at WARN only a
            # communicator's rank 0 prints the version banner, and a server
            # spanning two nodes has it on one of them.
            "NCCL_DEBUG": "INFO",
            "NCCL_DEBUG_SUBSYS": "INIT,NET",
            # Thor2 settings the sglang stack runs with, over the cluster's.
            "NCCL_IB_QPS_PER_CONNECTION": "1",
            "NCCL_IB_USE_INLINE": "0",
            "NCCL_IB_MERGE_NICS": "0",
            "NCCL_IB_SPLIT_DATA_ON_QPS": "0",
            "NCCL_IB_ADAPTIVE_ROUTING": "0",
            "NCCL_GDR_FLUSH_DISABLE": "1",
            "NCCL_DMABUF_ENABLE": "0",
            "NCCL_IB_ROCE_VERSION_NUM": "2",
            "IB_DEVICES": "bnxt_re0,bnxt_re1,bnxt_re2,bnxt_re3,"
                "bnxt_re4,bnxt_re5,bnxt_re6,bnxt_re7",
            "MORI_RDMA_DEVICES": "bnxt_re0,bnxt_re1,bnxt_re2,bnxt_re3,"
                "bnxt_re4,bnxt_re5,bnxt_re6,bnxt_re7",
            "MORI_SOCKET_IFNAME": "fenic0",
            "MORI_IB_GID_INDEX": "3",
            "MORI_JIT_CACHE_DIR": "/tmp/mori_jit",
            "MORI_SHMEM_HEAP_SIZE": "17179869184",
            "RDMAV_DRIVERS": "bnxt_re",
            "IBV_DRIVERS": "bnxt_re",
            "GPU_MAX_HW_QUEUES": "2",
            "HSA_ENABLE_SDMA": "0",
            "HSA_FORCE_FINE_GRAIN_PCIE": "1",
            # The common OMP/TORCH_NCCL settings reach only the deployment
            # env, not the container, and without OMP_NUM_THREADS each of the
            # eight server processes per node sizes its pool to every core.
            "OMP_NUM_THREADS": "8",
            "TORCH_NCCL_HIGH_PRIORITY": "1",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
            # Part of meta64 has less VRAM per GPU, and sglang refuses a TP
            # group spanning both kinds ("The memory capacity is unbalanced").
            # Off, it warns and sizes the KV pool by the smaller GPU; both A/B
            # phases share the nodes, so the ratio is unaffected.
            "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK": "0",
            # A hang otherwise holds four nodes for two hours before failing.
            "BARRIER_TIMEOUT_SECONDS": "1800",
            "IP_SYNC_TIMEOUT": "1800",
            "SMOKE": "0",
            # A point is only 2 x concurrency requests, and one pass at
            # isl1024 con64 moved 6.8% between two A/A phases on the same
            # nodes. The parser keeps each point's best iteration, so three
            # passes of just the gated points cost about what the full sweep
            # did.
            "BENCHMARK_ITR": "3",
            "BENCHMARK_COMBINATIONS": "1024/1024 8192/1024",
            "BENCHMARK_CONCURRENCY_LEVELS": "64",
            "BENCHMARK_PRECHECK": "0",
            "BENCHMARK_FAIL_FAST": "1",
        },
        # The image builds its own rdma-core 63 for Thor2; the host's 61
        # mounted over it would put nixl and MoRI on a stack never run here.
        "mount_host_ib_libs": False,
        # The Thor2 NIC names above are Ruby's only.
        "clusters": ["ruby"],
        "required_nodes": 4,
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        # One phase took 31 min by hand with the image cached; each phase here
        # also builds, saves and loads it.
        "time_limit": "03:00:00",
        "docker_mounts": {
            "/dev/infiniband": "/dev/infiniband",
            "/sys/class/infiniband": "/sys/class/infiniband",
        },
        # --init: the launcher polls its servers with `kill -0`, which succeeds
        # on a zombie, and without a reaping PID 1 every node exits 1 after a
        # complete sweep.
        "docker_run_options": "--init --privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1 "
            "--ulimit nofile=1048576:1048576 "
            "-v /sys:/sys:ro -v /run/udev:/run/udev:ro -e SLURM_JOB_ID",
    },
    # The first workload scored as a VERDICT rather than an A/B ratio, and the
    # first with two different roles in one container image: an FSDP2 trainer on
    # node 1 pushes weights into a vLLM server on node 2 through nccl.m2n, and
    # the test is whether the weights arrive bit-exact.
    #
    # `type: correctness` is what takes it off the A/B path. There is no
    # `metric_key`: the run has no throughput number to compare, and the
    # previous build is not a baseline for "did it match". main() runs the
    # candidate once and reads the driver's own verdict; see
    # run_correctness_phase(). A regression here is a FAIL line, not a ratio.
    #
    # `family: m2n-vllm` selects the self-managed launcher. The two roles sit on
    # different nodes with different HIP_VISIBLE_DEVICES and different argv, and
    # no templated madengine launcher expresses that -- its `vllm` launcher means
    # one server per node, data-parallel. See generate_manifest().
    "nccl-m2n-vllm-weight-sync": {
        "type": CORRECTNESS,
        "schedule": "weekly",
        "family": "m2n-vllm",
        # Not a MAD model repo: this workload's driver is in this repository, at
        # contrib/nccl_m2n/scripts, and install_madengine() stages it instead of
        # copying a MAD scripts directory. The name is only an identifier, and it
        # must stay free of '/' -- madengine builds its sbatch path from it.
        "model_repo": "nccl_m2n_vllm_weight_sync",
        # The same base the M2N container already uses
        # (contrib/nccl_m2n/scripts/Dockerfile) and the same one the Megatron
        # workloads overlay, so the librccl swap path below is the known one.
        "base_image": "rocm/primus:v26.4",
        "gpu_target": "gfx950",
        # The launcher writes it next to the manifest; madengine reads a self-managed
        # card's CSV as-is rather than recomputing status from a performance number.
        "multiple_results": "perf.csv",
        "tags": ["pyt", "vllm", "nccl_m2n", "weight_sync", "correctness"],
        # FSDP8 trainer on the first node, TP8 server on the second. The driver also
        # supports a 1-node split (FSDP4 -> TP4 on one node's eight GPUs), but THIS
        # entry does not reach it: required_nodes below is 2, which main() enforces
        # before the allocation, and these two role sizes fill a node each. A 1-node
        # lane would be a second entry with its own trainer_ranks and tensor_parallel.
        "trainer_ranks": 8,
        "tensor_parallel": 8,
        "required_nodes": 2,
        # Ruby only: the server step's srun and the bnxt_re settings in
        # CLUSTER_CONFIGS["ruby"] are what this was validated against, and
        # Crusoe's docker-authz plugin refuses --privileged outright.
        "clusters": ["ruby"],
        "slurm_partition": "meta64",
        "gpus_per_node": 8,
        # The run itself is 3-4 minutes (server start-up is 95-120 s of it).
        # The budget is for the cold overlay build on the nodes: rdma-core,
        # the RCCL-linked M2N wheels and vLLM from source, which took 7:13
        # natively. Both A/B phases are gone, so this is one build and one run.
        "time_limit": "03:00:00",
        "env_vars": {
            # Not tuning. The reshard window path signals peers through proxy
            # GIN on cuMem/DMA-BUF buffers, so the first four are what makes
            # the transfer work at all.
            "NCCL_GIN_ENABLE": "1",
            "NCCL_GIN_TYPE": "2",
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_DMABUF_ENABLE": "1",
            "NCCL_ENV_PLUGIN": "none",
            "HSA_NO_SCRATCH_RECLAIM": "1",
            # NCCL_LAUNCH_ORDER_IMPLICIT is deliberately NOT set: the trainer is
            # a single source group, so #62853 does not require it, and setting
            # it makes vLLM's own serving nondeterministic on RCCL -- which would
            # fail the determinism precondition this test rests on.
        },
        "docker_mounts": {"/dev/infiniband": "/dev/infiniband"},
        # nofile: Slurm hands a 1024 soft limit and ncclDevCommCreate then hangs
        # or fails on 8 ranks. The driver re-raises it per rank as well.
        "docker_run_options": "--privileged --group-add render --shm-size 64G "
            "--device=/dev/infiniband --cap-add IPC_LOCK "
            "--ulimit memlock=-1 --ulimit nofile=1048576:1048576 "
            "-v /sys:/sys:ro -v /run/udev:/run/udev:ro -e SLURM_JOB_ID",
    },
}

CLUSTER_CONFIGS = {
    "ruby": {
        "gpu_target": "gfx950",
        "slurm_partition": "meta64",
        "slurm_qos": "",
        "slurm_no_gres": True,  # Ruby SLURM has no GPU GRES configured
        "mount_host_ib_libs": True,
        "nccl_env": {
            "NCCL_NET": "IB",
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "bnxt_re0:1,bnxt_re1:1,bnxt_re2:1,bnxt_re3:1,bnxt_re4:1,bnxt_re5:1,bnxt_re6:1,bnxt_re7:1",
            "NCCL_IB_GID_INDEX": "3",
            "NCCL_IB_TC": "104",
            "NCCL_IB_QPS_PER_CONNECTION": "4",
            "NCCL_SOCKET_IFNAME": "fenic0",
            "NCCL_DEBUG": "WARN",
        },
        "results_base": "/apps/rccl-ci/madengine/perf",
        # Host path -> container path, mounted read-only for the inference
        # workloads; each workload's MODEL_PATH must fall under one of them.
        "model_mounts": {"/apps/data/models": "/models"},
    },
    "crusoe": {
        "gpu_target": "gfx950",
        "scheduler": "spur",
        "slurm_partition": "amd-spur-v2",
        "slurm_qos": "amd-collectives-qos",
        "slurm_account": "amd-collectives",
        "slurm_no_gres": False,
        # The images' own rdma-core carries the ionic provider.
        "mount_host_ib_libs": False,
        # The nodes' docker-authz plugin refuses the whole run over either one.
        "docker_run_options_denied": ["--privileged", "-v /run/udev:/run/udev:ro"],
        # Bind-mounted read-only at the same path.
        "docker_ro_mounts": ["/etc/crusoe/rccl_topo"],
        "nccl_env": {
            "NCCL_IB_DISABLE": "0",
            "NCCL_IB_HCA": "ionic_0:1,ionic_1:1,ionic_2:1,ionic_3:1,ionic_4:1,ionic_5:1,ionic_6:1,ionic_7:1",
            "NCCL_IB_GID_INDEX": "1",
            # P2P connections otherwise get a single QP, and 4-node all-to-all
            # then fails with ibv receive-completion errors.
            "RCCL_IB_QPS_PER_P2P": "4",
            "NCCL_SOCKET_IFNAME": "ens3",
            "NCCL_DEBUG": "WARN",
            "RCCL_AINIC_ROCE": "1",
            "RCCL_USE_AMD_SMI_LIB": "1",
            # The VMs flatten PCIe: without the hosts' topology file every
            # GPU-NIC path looks like it crosses the host bridge, and RCCL
            # builds 2 rings across nodes instead of 64 channels.
            "NCCL_TOPO_FILE": "/etc/crusoe/rccl_topo/mi355x-288gb-ib.xml",
            "NCCL_DMABUF_ENABLE": "1",
            "NCCL_NET_GDR_LEVEL": "SYS",
            "RDMAV_DRIVERS": "ionic",
            "IBV_DRIVERS": "ionic",
            # HIP init narrows the process CPU mask to cores 0-7 on these
            # 236-vCPU VMs, and RCCL pins every rank's threads there: 2N
            # bus bandwidth falls from 56 to 2.4 GB/s.
            "NCCL_IGNORE_CPU_AFFINITY": "1",
        },
        "results_base": "/shared_nfs/rccl-ci/madengine/perf",
        # The cluster's shared Hugging Face cache. A snapshot's files are
        # relative links into ../../blobs, so the blobs are mounted where
        # those links land from /models/DeepSeek-R1-0528.
        "model_mounts": {
            "/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1-0528/snapshots/"
            "4236a6af538feda4548eca9ab308586007567f52": "/models/DeepSeek-R1-0528",
            "/mnt/hf_cache/models--deepseek-ai--DeepSeek-R1-0528/blobs": "/blobs",
        },
    },
}


def _shell_code(text: str) -> str:
    """*text* without what bash does not expand: comments, '...' and \\-escapes.

    A lexer, not a parser: heredoc bodies are read as code, and an unbalanced
    quote in one hides the rest of the file, which fails loudly rather than
    passing.
    """
    out: list[str] = []
    quote = ""  # "", "'", '"' or "$'"
    i = 0
    while i < len(text):
        c = text[i]
        if quote == "'":
            if c == "'":
                quote = ""
        elif quote == "$'":
            if c == "\\":
                i += 1
            elif c == "'":
                quote = ""
        elif c == "\\":
            i += 1
        elif quote == '"':
            if c == '"':
                quote = ""
            out.append(c)
        elif c == "'":
            if out and out[-1] == "$":
                out.pop()
                quote = "$'"
            else:
                quote = "'"
        elif c == "#" and (not out or out[-1] in " \t\n;&|()"):
            end = text.find("\n", i)
            i = len(text) if end < 0 else end
            continue
        else:
            if c == '"':
                quote = '"'
            out.append(c)
        i += 1
    return "".join(out)


def check_mad_knobs(work_dir: Path, workload_config: dict) -> None:
    """Fail if the MAD pin's Megatron script never expands a PRIMUS_* knob we set.

    An unknown knob is simply ignored there, and the run measures the shipped
    config under this workload's name -- the PP=4 key would score FSDP.
    Expanding it is necessary, not sufficient: ignored_mad_knobs() catches a
    model whose launch path bypasses it.
    """
    if workload_config.get("family", "megatron") != "megatron":
        return
    knobs = [k for k in workload_config.get("env_vars", {}) if k.startswith("PRIMUS_")]
    if not knobs:
        return
    script = (work_dir / "scripts" / "primus_megatron-lm"
              / "primus_megatron-lm_benchmark_report.sh")
    text = _shell_code(script.read_text(errors="replace")) if script.is_file() else ""
    missing = [k for k in knobs
               if not re.search(rf"\$\{{?{re.escape(k)}\b", text)]
    if missing:
        raise RuntimeError(
            f"MAD pin {MAD_REF[:12]} does not read {', '.join(missing)} "
            f"({script}) -- the run would ignore it"
        )


def fetch_primus(mad_dir: Path) -> Path:
    """Check Primus out into MAD's scripts/Primus and return the path.

    Both MaxText images COPY this tree, so it has to exist before either build.
    MAD ships tools/fetch_primus.sh for exactly this and it is idempotent, so
    prefer it; the fallback only matters if the MAD pin predates the script.
    """
    primus_dir = mad_dir / "scripts" / "Primus"
    fetch_script = mad_dir / "tools" / "fetch_primus.sh"

    env = os.environ.copy()
    env["PRIMUS_URL"] = PRIMUS_URL
    env["PRIMUS_REF"] = PRIMUS_REF

    if fetch_script.is_file():
        log.info("Checking Primus out at %s via tools/fetch_primus.sh...", PRIMUS_REF)
        subprocess.run(["bash", str(fetch_script)], check=True,
                       cwd=str(mad_dir), env=env)
    else:
        log.info("No tools/fetch_primus.sh in this MAD pin; cloning Primus directly")
        primus_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth=1", "--branch", PRIMUS_REF,
             PRIMUS_URL, str(primus_dir)],
            check=True,
        )

    # Checked here rather than four layers into a docker build, where it
    # surfaces as a bare "no such file".
    if not (primus_dir / "primus-cli").is_file():
        raise RuntimeError(
            f"Primus checkout at {primus_dir} has no primus-cli -- "
            f"PRIMUS_REF={PRIMUS_REF} is wrong or the checkout failed"
        )
    config_rel = "examples/maxtext/configs/MI355X"
    if not (primus_dir / config_rel).is_dir():
        raise RuntimeError(
            f"Primus checkout at {primus_dir} has no {config_rel} -- "
            f"PRIMUS_REF={PRIMUS_REF} does not carry the MI355X MaxText configs"
        )
    log.info("Primus ready at %s (%s)", primus_dir, PRIMUS_REF)
    return primus_dir


def install_madengine(
    work_dir: Path, family: str = "megatron", workload_name: str = ""
) -> Path:
    """Clone and install madengine into the current Python environment."""
    madengine_dir = work_dir / "madengine"
    mad_dir = work_dir / "MAD"

    if not madengine_dir.exists():
        log.info("Cloning madengine at %s...", MADENGINE_REF[:12])
        subprocess.run(
            ["git", "clone", "--depth=1", MADENGINE_REPO, str(madengine_dir)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(madengine_dir), "fetch", "--depth=1", "origin", MADENGINE_REF],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(madengine_dir), "checkout", MADENGINE_REF],
            check=True,
        )

    # m2n-vllm stages its own launcher and reads nothing from MAD, so a MAD fetch that
    # fails must not fail its setup.
    if family != "m2n-vllm" and not mad_dir.exists():
        log.info("Cloning MAD (%s) at %s...", MAD_BRANCH, MAD_REF[:12])
        subprocess.run(
            ["git", "clone", "--depth=1", "--branch", MAD_BRANCH, MAD_REPO, str(mad_dir)],
            check=True,
        )
        # Verify the clone landed on the expected SHA. The --branch clone
        # gives us the branch tip; fetch+checkout is only needed if the
        # pinned ref differs from the tip (e.g. after the branch moves).
        head = subprocess.run(
            ["git", "-C", str(mad_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if not head.startswith(MAD_REF[:12]):
            log.info("MAD HEAD %s != pinned %s, fetching...", head[:12], MAD_REF[:12])
            subprocess.run(
                ["git", "-C", str(mad_dir), "fetch", "--depth=1", "origin", MAD_REF],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(mad_dir), "checkout", MAD_REF],
                check=True,
            )
        else:
            log.info("MAD HEAD matches pinned ref: %s", head[:12])

    log.info("Installing madengine...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(madengine_dir)],
        check=True,
    )

    log.info("madengine installed to: %s", madengine_dir)

    if family == "m2n-vllm":
        # No MAD scripts directory: this workload's driver and launcher are this
        # repository's, so MAD supplies nothing and its pin does not gate the lane.
        scripts_dst = work_dir / "scripts" / "nccl_m2n_vllm"
        scripts_dst.mkdir(parents=True, exist_ok=True)
        launcher = scripts_dst / "run.slurm"
        launcher.write_text(m2n_vllm_launcher(WORKLOAD_CONFIGS[workload_name]))
        launcher.chmod(0o755)
        log.info("Wrote the self-managed launcher to %s", launcher)
        return madengine_dir

    if family == "maxtext":
        scripts_src = mad_dir / "scripts" / "jax-maxtext"
        scripts_name = "jax-maxtext"
    elif family == "sglang-disagg":
        scripts_src = mad_dir / "scripts" / "sglang_disagg"
        scripts_name = "sglang_disagg"
    else:
        scripts_src = mad_dir / "scripts" / "primus_megatron-lm"
        if not scripts_src.is_dir():
            scripts_src = mad_dir / "scripts" / "primus" / "megatron-lm"
        scripts_name = "primus_megatron-lm"

    scripts_dst = work_dir / "scripts" / scripts_name
    if scripts_src.is_dir() and not scripts_dst.exists():
        scripts_dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-r", str(scripts_src), str(scripts_dst)], check=True)
        log.info("Copied MAD %s scripts to %s", scripts_name, scripts_dst)
    elif not scripts_src.is_dir():
        # Fatal for maxtext and sglang: the manifest points `scripts` at
        # run.sh, and a missing one surfaces as a container-side "no such
        # file" on every node instead of here. The megatron path keeps its
        # historical warning.
        if family == "maxtext":
            raise RuntimeError(
                f"MAD jax-maxtext scripts not found at {scripts_src} -- "
                f"MAD pin {MAD_REF[:12]} predates ROCm/MAD#228"
            )
        if family == "sglang-disagg":
            raise RuntimeError(
                f"MAD sglang_disagg scripts not found at {scripts_src} -- "
                f"MAD pin {MAD_REF[:12]} does not carry them"
            )
        log.error("MAD primus scripts not found — expected at %s", scripts_src)

    if family == "maxtext":
        fetch_primus(mad_dir)
    if family == "sglang-disagg" and not (mad_dir / SGLANG_MAD_DOCKERFILE).is_file():
        raise RuntimeError(
            f"MAD pin {MAD_REF[:12]} has no {SGLANG_MAD_DOCKERFILE}"
        )

    result = subprocess.run(
        ["madengine", "--version"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        log.info("madengine version: %s", result.stdout.strip())
    else:
        log.warning("madengine --version failed, but install may still be usable")

    return madengine_dir


def repo_root() -> Path:
    """The rocm-systems checkout this script was run from.

    ``ci/scripts`` is four levels below the root. Derived from ``__file__`` rather than
    cwd: the workflow runs this from the TheRock checkout with rocm-systems beside it.
    """
    root = Path(__file__).resolve().parents[4]
    if not (root / "projects" / "rccl").is_dir():
        raise RuntimeError(f"{root} does not look like a rocm-systems checkout")
    return root


def get_rccl_commit(rccl_lib: Path | None = None) -> str:
    """Derive a unique identifier for the RCCL build.

    Checks, in order: RCCL_COMMIT_HASH env, GITHUB_RUN_ID env, sha256 of
    the librccl.so binary.  Does NOT fall back to ``git rev-parse HEAD``
    because in CI the checkout is TheRock (not RCCL), which would produce
    a constant tag and cause stale cache hits on persistent runners.
    """
    commit = os.environ.get("RCCL_COMMIT_HASH", "")
    if commit:
        return commit[:12]

    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_id:
        return f"run{run_id}"

    if rccl_lib and rccl_lib.exists():
        h = hashlib.sha256(rccl_lib.read_bytes()).hexdigest()
        return h[:12]

    return "unknown"


def _rccl_uses_kpack(rccl_lib: Path) -> bool:
    """Check if librccl.so uses kpack (GPU kernels in separate .kpack files).

    TheRock builds with kpack produce a small .so (~4MB) with a
    .rocm_kpack_ref section and an empty (NOBITS) .hip_fatbin section.
    These libraries crash on base images whose HIP runtime pre-dates
    kpack support.
    """
    try:
        result = subprocess.run(
            ["readelf", "-S", str(rccl_lib)],
            capture_output=True, text=True, timeout=10,
        )
        return ".rocm_kpack_ref" in result.stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def get_rccl_fingerprint(rccl_lib: Path) -> dict:
    """Extract identifying information from a librccl.so artifact.

    Returns a dict with ``md5``, ``version`` (e.g. ``2.30.4-HEAD:e711c9e``),
    and ``size`` that can be compared against runtime output.
    """
    fp: dict = {"md5": "", "version": "", "size": 0}
    if not rccl_lib or not rccl_lib.exists():
        return fp
    resolved = rccl_lib.resolve()
    fp["size"] = resolved.stat().st_size
    # usedforsecurity=False: this md5 tells one librccl.so from another in the
    # logs and the A/B report, it guards nothing. Without it the repository's
    # bandit gate fails the file on B324.
    fp["md5"] = hashlib.md5(resolved.read_bytes(), usedforsecurity=False).hexdigest()
    try:
        result = subprocess.run(
            ["strings", str(resolved)],
            capture_output=True, text=True, timeout=10,
        )
        # The banner is assembled at run time: init.cc formats VERSION_STRING
        # and rcclGitHash together, while git_version.cmake emits the hash as its
        # own `<branch>:<7 hex><+ if dirty>` literal. So the two halves live in
        # the binary separately and have to be recombined here -- without the
        # hash the fingerprint cannot tell this build from the image's bundled
        # copy of the same version.
        semver = ""
        git_ref = ""
        for line in result.stdout.splitlines():
            if not semver:
                # RCCL 2.28 (ROCm 7.13) has it only inside the banner's literal.
                m = re.match(r"^(?:RCCL version : )?(\d+\.\d+\.\d+)$", line)
                if m:
                    semver = m.group(1)
            if not git_ref:
                m = re.match(r"^([\w./-]+:[0-9a-fA-F]{7}\+?)$", line)
                if m:
                    git_ref = m.group(1)
            if semver and git_ref:
                break
        if semver and git_ref:
            fp["version"] = f"{semver}-{git_ref}"
        elif semver:
            fp["version"] = semver
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return fp


def _split_rccl_version(version: str) -> tuple[str, str, bool]:
    """Split into semver, commit and dirty flag.

    `2.30.7`, `2.30.7-HEAD:e711c9e`, `2.30.7-develop:1b64803+`. The trailing `+`
    is kept apart from the hash: a build with uncommitted changes is not the
    same library as a clean one at that commit, and hashes may be abbreviated
    to different lengths.
    """
    m = re.match(r"(\d+\.\d+\.\d+)(?:-\S*?:([0-9a-fA-F]{6,})(\+?))?", version)
    if not m:
        return version, "", False
    return m.group(1), (m.group(2) or "").lower(), m.group(3) == "+"


# RCCL prints this on EVERY call of a deprecated API name (src/misc/api_trace.cc),
# at WARN, so NCCL_DEBUG=WARN keeps it. GPT-OSS-120B's MoE all-to-all makes it
# 97% of each node log, which madengine keeps three copies of.
_LOG_SPAM_RE = re.compile(rb"NCCL WARN Please note that (\w+) is deprecated")


def squash_log_spam(run_dir: Path) -> int:
    """Drop the repeats of _LOG_SPAM_RE lines from one phase's logs, in place.

    The first occurrence of each stays where it was, and one line at the end
    of the file says how many repeats went. Files with no repeats are left
    untouched. run_logs and container_logs are skipped: any user can write
    there, so a log may be a planted symlink, and nothing is uploaded from
    them. run_logs's server logs are squashed in their snapshot_server_logs
    copies instead. Returns the number of bytes saved.
    """
    log_dir = run_dir / "slurm_output"
    if not log_dir.is_dir():
        return 0
    saved = 0
    for path in sorted(
        p for p in log_dir.rglob("*")
        if p.suffix in (".out", ".err", ".log") and p.is_file()
        and not {"run_logs", "container_logs"} & set(p.relative_to(log_dir).parts)
    ):
        dropped: dict[bytes, int] = {}
        tmp = path.with_name(path.name + ".squash")
        try:
            st = path.stat()
            before = st.st_size
            tmp.unlink(missing_ok=True)
            # os.replace() gives the log the temporary file's mode, and a
            # snapshot_server_logs copy must stay the runner's alone.
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IMODE(st.st_mode))
            with os.fdopen(fd, "wb") as dst, path.open("rb") as src:
                for line in src:
                    m = _LOG_SPAM_RE.search(line)
                    if m:
                        api = m.group(1)
                        if api in dropped:
                            dropped[api] += 1
                            continue
                        dropped[api] = 0
                    dst.write(line)
                for api, count in dropped.items():
                    if count:
                        dst.write(
                            b"[rccl-ci] dropped %d repeats of 'NCCL WARN Please note "
                            b"that %s is deprecated'\n" % (count, api)
                        )
            if not any(dropped.values()):
                tmp.unlink()
                continue
            os.replace(tmp, path)
            saved += before - path.stat().st_size
        except OSError as exc:
            log.warning("Could not squash %s: %s", path, exc)
            tmp.unlink(missing_ok=True)
    return saved


# What MAD's Megatron script prints when the model launches primus-cli itself
# and the PRIMUS_* knobs never reach it.
_KNOBS_IGNORED_MARK = "rather than through run_primus()"


def ignored_mad_knobs(work_dir: Path) -> list[str]:
    """Node logs of one phase in which MAD reports the PRIMUS_* knobs ignored."""
    log_dir = work_dir / "slurm_output"
    return [
        log_file.name
        for log_file in (sorted(log_dir.glob("*node_*.out")) if log_dir.is_dir() else [])
        if _KNOBS_IGNORED_MARK in log_file.read_text(errors="replace")
    ]


SERVER_LOGS = "server_logs"


def snapshot_server_logs(run_dir: Path, slurm_job_id: str) -> list[Path]:
    """Copy *slurm_job_id*'s sglang server logs out of run_logs; returns the copies.

    run_logs is world-writable so the container's root, squashed to nobody on
    NFS, can write there, and MAD's job directory inside it is too. Anything
    later read or uploaded from there could have been planted, or swapped for
    a symlink to a file of the runner's. So each log is opened without
    following links, must be a regular file owned by the runner, root or
    nobody, and is copied into slurm_output/server_logs, which only the runner
    can write; nothing reads run_logs after this.
    """
    log_dir = run_dir / "slurm_output"
    job_dir = log_dir / "run_logs" / slurm_job_id
    if not slurm_job_id or not job_dir.is_dir():
        return []
    owners = {os.getuid(), 0}
    try:
        owners.add(pwd.getpwnam("nobody").pw_uid)
    except KeyError:
        pass
    job_stat = job_dir.lstat()
    if not stat.S_ISDIR(job_stat.st_mode) or job_stat.st_uid not in owners:
        log.warning("Ignoring %s: not a directory this run created", job_dir)
        return []
    dest_dir = log_dir / SERVER_LOGS
    dest_dir.mkdir(mode=0o755, exist_ok=True)
    copies = []
    for path in sorted(job_dir.glob("*.log")):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            log.warning("Ignoring %s: %s", path, exc)
            continue
        with os.fdopen(fd, "rb") as src:
            src_stat = os.fstat(src.fileno())
            if not stat.S_ISREG(src_stat.st_mode) or src_stat.st_uid not in owners:
                log.warning("Ignoring %s: not a file this run wrote", path)
                continue
            dest = dest_dir / path.name
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
            with os.fdopen(os.open(dest, flags, 0o600), "wb") as dst:
                shutil.copyfileobj(src, dst)
        copies.append(dest)
    return copies


def rccl_banner_logs(work_dir: Path) -> list[Path]:
    """One log per node of a phase, the one its RCCL version banner lands in.

    madengine's per-node logs, unless the phase has sglang server logs: that
    launcher sends the servers' output, and with it the banner, to /run_logs
    (one prefill or decode log per node) instead, read from their
    snapshot_server_logs copies.
    """
    log_dir = work_dir / "slurm_output"
    if not log_dir.is_dir():
        return []
    server_logs = sorted(
        p for p in (log_dir / SERVER_LOGS).glob("*_NODE*.log")
        if p.name.startswith(("prefill_", "decode_"))
    )
    return server_logs or sorted(log_dir.glob("*node_*.out"))


def runtime_rccl_versions(work_dir: Path) -> list[str]:
    """Distinct ``RCCL version :`` banners across one phase's node logs."""
    versions: list[str] = []
    for log_file in rccl_banner_logs(work_dir):
        for v in re.findall(r"RCCL version\s*:\s*(\S+)", log_file.read_text(errors="replace")):
            if v not in versions:
                versions.append(v)
    return versions


def verify_rccl_replacement(
    work_dir: Path,
    expected: dict,
    nodes: int,
    slurm_job_id: str = "",
) -> tuple[bool, str]:
    """Verify that every node used the CI-built RCCL, not its bundled copy.

    Requires a banner log (rccl_banner_logs) from each of the *nodes* nodes;
    a library that reached only some of them fails.

    Returns (ok, message).  Generic across frameworks — any RCCL-based
    application prints the version string during init.
    """
    if not expected.get("version"):
        return True, "No RCCL version to verify"

    node_logs = rccl_banner_logs(work_dir)
    if not node_logs:
        return False, "No node logs found — cannot verify RCCL"
    logged = {
        int(m.group(1))
        for log_file in node_logs
        if (m := re.search(r"_(?:node_|NODE)(\d+)\.(?:out|log)$", log_file.name))
    }
    missing = sorted(set(range(nodes)) - logged)
    if missing:
        return False, (
            f"no log from node(s) {', '.join(map(str, missing))} of {nodes} — "
            f"cannot verify RCCL there"
        )

    verified_nodes: list[str] = []
    for log_file in node_logs:
        node_label = log_file.name
        log_text = log_file.read_text(errors="replace")

        rccl_versions = re.findall(r"RCCL version\s*:\s*(.+)", log_text)
        if not rccl_versions:
            return False, (
                f"{node_label}: no 'RCCL version :' found — "
                f"RCCL may not have initialized on this node"
            )

        # The container spells the build out further than the artifact does:
        # `2.30.7-develop:1b64803+` against a bare `2.30.7`. The commit is what
        # tells the CI build from the image's bundled copy, so it decides
        # whenever the artifact carries one; against a bare fingerprint the two
        # are indistinguishable and this degrades to a version check.
        runtime_version = rccl_versions[0].strip()
        exp_semver, exp_commit, exp_dirty = _split_rccl_version(expected["version"])
        run_semver, run_commit, run_dirty = _split_rccl_version(runtime_version)
        same_commit = (
            exp_commit
            and run_commit
            and (run_commit.startswith(exp_commit) or exp_commit.startswith(run_commit))
            and exp_dirty == run_dirty
        )
        if run_semver != exp_semver or (exp_commit and not same_commit):
            return False, (
                f"{node_label}: RCCL version mismatch: "
                f"expected '{expected['version']}' (from artifact), "
                f"got '{runtime_version}' (from container)"
            )
        verified_nodes.append(node_label)

    return True, (
        f"RCCL verified on {len(verified_nodes)} node(s): "
        f"version={expected['version']}, "
        f"artifact_md5={expected.get('md5', 'N/A')}"
    )


def _soname_bridge(dirs: str, sonames: str) -> str:
    """Shell that links each missing soname in *dirs* onto the copy already there."""
    if not sonames:
        return ""
    return (
        f'    for d in {dirs}; do \\\n'
        f'        for so in {sonames}; do \\\n'
        '            [ -e "$d/$so" ] && continue; \\\n'
        '            base=${so%%.so.*}.so; \\\n'
        '            have=$(for f in "$d/$base".*; do \\\n'
        '                [ -e "$f" ] && [ "$f" != "$d/$so" ] && echo "$f"; \\\n'
        '            done | sort -V | tail -1); \\\n'
        '            [ -n "$have" ] && ln -sfn "$(basename "$have")" "$d/$so"; \\\n'
        '        done; \\\n'
        '    done; \\\n'
    )


def _needed_sonames(lib: Path) -> list[str]:
    """DT_NEEDED entries of *lib* that are safe to bridge across ROCm versions.

    Only `libamd_smi`: RCCL touches a narrow part of it, and it is the one that
    actually skews. Bridging a core runtime like `libamdhip64` would trade a
    clear load failure for an unresolved symbol somewhere deeper.
    """
    try:
        result = subprocess.run(
            ["readelf", "-d", str(lib)], capture_output=True, text=True, timeout=10
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        log.warning("readelf unusable (%s); not reconciling dependencies", exc)
        return []
    if result.returncode != 0:
        log.warning("readelf failed on %s; not reconciling dependencies", lib)
        return []
    sonames = re.findall(r"\(NEEDED\).*\[([^\]]+)\]", result.stdout)
    return [s for s in sonames if s.startswith("libamd_smi.")]


def _soname_bridge_discovered(sonames: str) -> str:
    """Shell that bridges each missing soname beside every copy of that library.

    The directories are discovered from the library being bridged, not from
    librccl: every directory that already holds some version of it, which is
    exactly the set any RPATH or RUNPATH pointing at that library can reach.

    _soname_bridge() links only inside the directories that received a librccl,
    which is the wrong set. A librccl resolves its dependencies through an
    RPATH that reaches directories holding no librccl at all -- in the Primus
    image, ``_rocm_sdk_libraries/lib/librccl.so.1`` reaches
    ``_rocm_sdk_core/lib``, which carries libamd_smi and nothing else of ours.
    A soname missing there is not bridged, and the CDLL of librccl in
    ``rocm_sdk.preload_libraries()`` fails at import. The build gate does not
    catch it either: ``ldd`` on that copy reports nothing either way.
    """
    if not sonames:
        return ""
    return (
        f'    for so in {sonames}; do \\\n'
        '      base=${so%%.so.*}.so; \\\n'
        '      for d in $(find / -xdev -name "${base}.*" -printf "%h\\n" \\\n'
        '                 2>/dev/null | sort -u); do \\\n'
        '        [ -e "$d/$so" ] && continue; \\\n'
        '        have=$(for f in "$d/$base".*; do \\\n'
        '          [ -e "$f" ] && [ "$f" != "$d/$so" ] && echo "$f"; \\\n'
        '        done | sort -V | tail -1); \\\n'
        '        if [ -n "$have" ]; then \\\n'
        '          ln -sfn "$(basename "$have")" "$d/$so"; \\\n'
        '          echo "  bridged: $d/$so -> $(basename "$have")"; \\\n'
        '        fi; \\\n'
        '      done; \\\n'
        '    done; \\\n'
    )


def _librccl_swap_snippet(bridge: str = "", kpack: bool = False) -> str:
    """A RUN layer installing /tmp/rccl_ci/librccl.so over every librccl on disk.

    Ported from ROCm/MAD#228's primus_maxtext_rccl_overlay Dockerfile. Unlike
    the hardcoded SDK-venv branch below it discovers its targets, which is what
    makes it work on a base that is not the Primus image.

    Two properties are load-bearing and easy to lose in a rewrite:

    * **Each destination keeps its own RUNPATH**, including an empty one. A
      librccl inside the ROCm pip wheels resolves libamd_smi through a RUNPATH
      reaching a sibling wheel; the artifact carries a different one. Dropping
      the bytes in verbatim leaves a library that cannot resolve its own
      dependencies and init dies before step 0. Restoring an *empty* RUNPATH
      matters for the same reason in reverse: that destination resolves through
      the loader's search path, and leaving ours behind would silently change
      where its dependencies come from.

      The tag is kept too: patchelf writes DT_RUNPATH unless told otherwise,
      and DT_RPATH, which the SDK wheels' librccl carries, outranks
      LD_LIBRARY_PATH while DT_RUNPATH does not. In the rocm10 sgl-dev image,
      LD_LIBRARY_PATH names _rocm_sdk_devel/lib, which holds its own copy of
      libamd_smi.so.27. As a RUNPATH the swapped library loads that copy next
      to the _rocm_sdk_core one amdsmi uses. The two interpose on each other,
      amdsmi then reports no GPUs, and so does torch.cuda.device_count().
    * **The gate compares unresolved sonames by LIBRARY, not by exact name**,
      per target, before and after. Counts alone are not enough -- dropping one
      missing soname while introducing another leaves the count unchanged. An
      absolute "must resolve everything" test would fail a good build instead:
      the pristine _rocm_sdk_devel copy already reports unresolved deps because
      it is only ever dlopen'd where they are already loaded. The rule is that
      the swap must not make linkage worse than it found it.

      Comparing exact names is too strict. Where the artifact needs
      libamd_smi.so.27 and the base ships .26, a target whose RUNPATH is a row
      of empty entries never searches its own directory, so the bridge's
      symlink cannot help it: .26 was unresolved before the swap and .27 is
      unresolved after -- the same library, equally absent, under a different
      version. Linkage is no worse, yet a set comparison reads it as new
      breakage. So a newly unresolved soname is tolerated only when some
      version of the same library was already unresolved on that target; a
      library that resolved before and does not now still fails.

    *bridge* runs after the copy and before the post-swap measurement, so a
    soname the artifact needs and the base predates (libamd_smi .27 against
    .26) is reconciled rather than tripping the gate it would otherwise fail.
    """
    kpack_block = ""
    if kpack:
        # Generalises what the SDK-venv branch does for two known directories:
        # every directory that received a library gets the archives too, since
        # we do not know which copy the runtime will load.
        #
        # ONE LEVEL ABOVE the library, not beside it. TheRock's packer puts the
        # archives at the artifact root and embeds `../.kpack` in a library that
        # sits under `lib/`, so a copy at `<x>/lib/librccl.so.1` resolves them
        # at `<x>/.kpack`. The two hardcoded paths elsewhere in this file agree
        # -- both name `_rocm_sdk_libraries/.kpack` for a library in
        # `_rocm_sdk_libraries/lib/` -- as does the artifact-side search, which
        # looks in `rccl_lib.parent.parent`. Writing `$d/.kpack` instead leaves
        # the device code where nothing looks for it, and nothing fails until
        # the library is actually loaded.
        kpack_block = (
            '    if ls /tmp/rccl_ci/.kpack/*.kpack >/dev/null 2>&1; then \\\n'
            '      for d in $(cut -f2 /opt/RCCL_PRESWAP.txt | xargs -r -n1 dirname \\\n'
            '                 | xargs -r -n1 dirname | sort -u); do \\\n'
            '        mkdir -p "$d/.kpack" && cp /tmp/rccl_ci/.kpack/*.kpack "$d/.kpack/"; \\\n'
            '      done; \\\n'
            '      echo "kpack staged into: $(cut -f2 /opt/RCCL_PRESWAP.txt \\\n'
            '            | xargs -r -n1 dirname | xargs -r -n1 dirname | sort -u | tr "\\\\n" " ")"; \\\n'
            '    fi; \\\n'
        )
    return f"""\
RUN set -e; \\
    SRC=/tmp/rccl_ci/librccl.so; \\
    [ -s "$SRC" ] || {{ echo "GATE FAIL: no librccl staged at $SRC"; exit 1; }}; \\
    canon_src="$(readlink -f "$SRC")"; \\
    find / -xdev -type f -name 'librccl.so*' -not -path '/tmp/rccl_ci/*' \\
      2>/dev/null > /opt/RCCL_TARGETS.txt || true; \\
    [ -s /opt/RCCL_TARGETS.txt ] || {{ echo "GATE FAIL: no librccl found in base image"; exit 1; }}; \\
    : > /opt/RCCL_PRESWAP.txt; \\
    mkdir -p /tmp/rcclswap; n=0; \\
    while read -r t; do \\
      n=$((n+1)); \\
      ldd "$t" 2>/dev/null | awk '/not found/ {{print $1}}' | sort -u > "/tmp/rcclswap/pre.$n"; \\
      printf '%s\\t%s\\n' "$n" "$t" >> /opt/RCCL_PRESWAP.txt; \\
    done < /opt/RCCL_TARGETS.txt; \\
    while read -r t; do \\
      [ "$(readlink -f "$t")" = "$canon_src" ] && continue; \\
      rp="$(patchelf --print-rpath "$t" 2>/dev/null || true)"; \\
      if readelf -d "$t" 2>/dev/null | grep -qF '(RPATH)'; then tag=--force-rpath; else tag=; fi; \\
      echo "  overwrite: $t (rpath: ${{rp:-none}}${{tag:+, kept as DT_RPATH}})"; \\
      cp -fL --remove-destination "$SRC" "$t"; \\
      if [ -n "$rp" ]; then patchelf $tag --set-rpath "$rp" "$t" || \\
        {{ echo "GATE FAIL: could not restore RUNPATH on $t"; exit 1; }}; \\
      else patchelf --remove-rpath "$t" || \\
        {{ echo "GATE FAIL: could not clear RUNPATH on $t"; exit 1; }}; fi; \\
    done < /opt/RCCL_TARGETS.txt; \\
{kpack_block}{bridge}    ldconfig || true; \\
    while IFS="$(printf '\\t')" read -r n t; do \\
      if ldd "$t" > /tmp/rcclswap/ldd.$n 2>/dev/null; then lddok=yes; else lddok=NO; fi; \\
      awk '/not found/ {{print $1}}' /tmp/rcclswap/ldd.$n | sort -u > "/tmp/rcclswap/post.$n"; \\
      sed 's/\\.so\\..*/.so/' "/tmp/rcclswap/pre.$n" | sort -u > "/tmp/rcclswap/prefam.$n"; \\
      echo "  unresolved sonames before=$(wc -l < "/tmp/rcclswap/pre.$n") after=$(wc -l < "/tmp/rcclswap/post.$n") ldd_ok=$lddok  $t"; \\
      if [ "$lddok" = NO ]; then \\
        echo "    NOTE: ldd could not read this copy, so the counts above prove nothing"; \\
      fi; \\
      regressed=""; \\
      for s in $(comm -13 "/tmp/rcclswap/pre.$n" "/tmp/rcclswap/post.$n"); do \\
        fam="$(printf '%s' "$s" | sed 's/\\.so\\..*/.so/')"; \\
        if grep -qxF "$fam" "/tmp/rcclswap/prefam.$n"; then \\
          echo "    tolerated: $s (${{fam}}.* was already unresolved here)"; \\
        else regressed="$regressed $s"; fi; \\
      done; \\
      if [ -n "$regressed" ]; then \\
        echo "GATE FAIL: the swap left a library unresolved that resolved before on $t:"; \\
        printf '    %s\\n' $regressed; \\
        echo "  The candidate was installed without the RUNPATH this location needs;"; \\
        echo "  loading it would fail at import time, before any step runs."; exit 1; \\
      fi; \\
    done < /opt/RCCL_PRESWAP.txt; \\
    rm -rf /tmp/rcclswap /tmp/rccl_ci; \\
    echo "SWAP GATE PASS: $(wc -l < /opt/RCCL_TARGETS.txt) librccl replaced, no new unresolved sonames"
"""


# Both MaxText images share everything except the RCCL swap, so the baseline
# is this prefix alone and the candidate is this plus the swap layer.
MAXTEXT_PRIMUS_PAYLOAD = """\
# patchelf carries each replaced library's own RUNPATH across the swap;
# binutils/ldd back the soname gate. Installed in the baseline too, so the two
# images differ by the swap and nothing else.
RUN apt-get -o Acquire::ForceIPv4=true -o Acquire::Retries=5 update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \\
      binutils libatomic1 patchelf \\
 && rm -rf /var/lib/apt/lists/*

# The base may ship /workspace/Primus as a git clone, and COPY cannot replace
# a .git directory with a plain tree.
RUN rm -rf /workspace/Primus
COPY Primus/ /workspace/Primus/

# Gated on primus-cli, NOT examples/run_pretrain.sh as MAD#228's dockerfile
# does: AMD-AGI/Primus#999 retired that file and scripts/jax-maxtext/run.sh
# drives `primus-cli direct` instead.
RUN test -f /workspace/Primus/primus-cli
RUN test -f /workspace/Primus/requirements-jax.txt

# Prove the base really carries MaxText, so a wrong base fails the build
# instead of step 0 of a 4-node training run.
RUN test -f /workspace/maxtext/pyproject.toml \\
 || (echo "ERROR: no MaxText at /workspace/maxtext -- wrong base image" >&2 && exit 1)

# Installed here, not per run: run.sh sets PRIMUS_SKIP_PIP=1 so a launch stays
# off the network.
RUN pip3 install --no-cache-dir -r /workspace/Primus/requirements-jax.txt

ENV WORKSPACE_DIR=/workspace
# The Primus repo root, not /workspace: run.sh resolves examples/ against it.
ENV PRIMUS_ROOT=/workspace/Primus
# Pin the base's tree; Primus would otherwise default to
# $PRIMUS_ROOT/third_party/maxtext, which this image does not ship.
ENV MAXTEXT_PATH=/workspace/maxtext
WORKDIR /workspace

# Same label as MAD's primus_maxtext, so madengine treats this image the same.
LABEL mad.launcher=primus
"""


# The M2N stack on top of the swapped librccl, built on the allocation's nodes.
#
# Layered on rocm/primus:v26.4, the base contrib/nccl_m2n/scripts/Dockerfile already
# targets and the same one the Megatron workloads overlay, so the librccl swap below is
# the SDK-venv path those workloads use rather than a new one.
#
# Four things the host cannot supply:
#   rdma-core v61  Ruby's bnxt_re kernel provider is ABI rdmav59; the image ships 50.
#   the wheels     nccl4py and nccl-extensions must link THIS run's librccl, so they are
#                  built here from the checkout rather than installed from an index.
#   vLLM           built from VLLM_REF, the upstream commit carrying #62853. The import
#                  check at the end of that layer fails the build if the ref moves off it.
#   the model      baked in, so the run needs no Hugging Face access on the nodes and a
#                  re-upload cannot change what "bit-exact" compares against.
# _librccl_swap_snippet() runs patchelf and readelf, and this base does not carry them --
# contrib/nccl_m2n/scripts/Dockerfile apt-installs patchelf on the same image. Without
# this the swap ends in GATE FAIL, so it goes BEFORE the swap, as MAXTEXT_PRIMUS_PAYLOAD
# and SGLANG_SWAP_TOOLS do for their bases.
M2N_SWAP_TOOLS = (
    "RUN apt-get update && apt-get install -y binutils patchelf"
    " && rm -rf /var/lib/apt/lists/*\n"
)

M2N_VLLM_PAYLOAD = r"""
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
      build-essential cmake pkg-config ninja-build git ca-certificates patchelf \
      libnl-3-dev libnl-route-3-dev libudev-dev libsystemd-dev libcap-dev \
      python3-docutils pandoc iproute2 \
 && rm -rf /var/lib/apt/lists/*

ARG RDMA_CORE_TAG=v61.0
RUN git clone --depth=1 --branch ${RDMA_CORE_TAG} \
        https://github.com/linux-rdma/rdma-core.git /tmp/rdma-core \
 && cd /tmp/rdma-core \
 && cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr -DCMAKE_INSTALL_LIBDIR=lib/x86_64-linux-gnu \
        -DCMAKE_INSTALL_SYSCONFDIR=/etc -DNO_PYVERBS=1 -DNO_MAN_PAGES=1 \
 && ninja -C build && ninja -C build install && ldconfig && rm -rf /tmp/rdma-core

# cuda-python's cuda.core shadows the HIP shim of the nccl4py port and wants libcuda.so.1.
# hip-python dlopens an unversioned libamdhip64.so, which torch's _rocm_sdk_core lacks.
RUN /opt/venv/bin/python -m pip uninstall -y \
      cuda-python cuda-bindings cuda-core cuda-pathfinder || true
RUN /opt/venv/bin/python -m pip install --no-cache-dir \
      mpi4py "hip-python==__HIP_PYTHON__" "setuptools>=80,<82" "setuptools-scm>=10.2,<11" \
      "Cython>=3.1" auditwheel requests transformers \
 && mkdir -p /opt/hipdev \
 && ln -sf /opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/libamdhip64.so.7 \
      /opt/hipdev/libamdhip64.so

COPY m2n_src/ /opt/m2n_src/
# This run's RCCL headers, staged beside its library. The base image's
# _rocm_sdk_devel/include carries the RCCL the image shipped, and nccl_m2n.h gates on
# the version while Makefile.rocm needs nccl_device.h, so building against those
# compiles the extension for a different RCCL than the one swapped in.
COPY rccl_include/ /opt/rccl_install/include/
# The wheels link the librccl swapped in above, which is this run's build.
#
# The ln -s below is not tidiness. Makefile.rocm links $(RCCL_LIBDIR)/librccl.so by its
# UNVERSIONED name, the SDK libraries wheel ships librccl.so.1 with no dev namelink (the
# same gap the libamdhip64.so symlink above works around), and the swap only overwrites
# names that already exist. Without it `make lib` stops at link time.
RUN set -e; \
    R=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel; \
    export ROCM_PATH="$R" PATH="/opt/openmpi/bin:$R/bin:$R/llvm/bin:/opt/venv/bin:$PATH"; \
    export SRC=/opt/m2n_src WORK=/opt/m2n_build RCCL_INSTALL=/opt/rccl_install; \
    mkdir -p "$WORK/logs" "$RCCL_INSTALL/lib"; \
    [ -f "$RCCL_INSTALL/include/nccl_device.h" ] || { \
        echo "GATE FAIL: the artifact's nccl_device.h was not staged"; exit 1; }; \
    for so in /opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib/librccl.so*; do \
        cp -a "$so" "$RCCL_INSTALL/lib/" 2>/dev/null || true; done; \
    [ -e "$RCCL_INSTALL/lib/librccl.so" ] || ln -s librccl.so.1 "$RCCL_INSTALL/lib/librccl.so"; \
    [ -e "$RCCL_INSTALL/lib/librccl.so" ] || { \
        echo "GATE FAIL: no librccl.so for the link step"; exit 1; }; \
    make -f "$SRC/projects/rccl/contrib/nccl_m2n/Makefile.rocm" -j32 \
        -C "$SRC/projects/rccl/contrib/nccl_m2n" \
        ROCM_PATH="$ROCM_PATH" NCCL_HOME="$RCCL_INSTALL" RCCL_LIBDIR="$RCCL_INSTALL/lib" \
        MPI_HOME=/opt/openmpi OFFLOAD_ARCH="__GPU_ARCH__" BUILDDIR="$WORK/mk" lib

# The two wheels, with libnccl_m2n.so packed into the second.
RUN set -e; \
    S=/opt/venv/lib/python3.12/site-packages; \
    export PATH="/opt/venv/bin:$PATH"; \
    T=/opt/m2n_py; W=/opt/m2n_whl; rm -rf "$T" "$W"; mkdir -p "$T" "$W"; \
    cp -r --no-preserve=all /opt/m2n_src/projects/rccl/bindings/nccl4py "$T/nccl4py"; \
    cp -r --no-preserve=all /opt/m2n_src/projects/rccl/bindings/nccl_m2n "$T/nccl_m2n"; \
    (cd "$T/nccl4py" && SETUPTOOLS_SCM_PRETEND_VERSION=__NCCL4PY_VERSION__ \
       python -m pip wheel -q --no-build-isolation --no-deps -w "$W" .); \
    python -m pip install -q --no-deps --target "$T/site" "$W"/nccl4py-*.whl; \
    L="$T/nccl_m2n/nccl/m2n/lib/rocm"; mkdir -p "$L" "$T/nccl_m2n/nccl/m2n/include"; \
    cp /opt/m2n_build/mk/lib/libnccl_m2n.so /opt/m2n_build/mk/lib/gpu_archs.txt "$L/"; \
    patchelf --set-rpath '$ORIGIN' "$L/libnccl_m2n.so"; \
    cp /opt/m2n_build/mk/include/nccl_m2n.h "$T/nccl_m2n/nccl/m2n/include/"; \
    (cd "$T/nccl_m2n" && PYTHONPATH="$T/site" NCCL_EXTENSIONS_REQUIRE_NATIVE_LIBS=1 \
       python -m pip wheel -q --no-build-isolation --no-deps -w "$W" .); \
    python -m zipfile -l "$W"/nccl_extensions-*.whl \
       | grep -q 'nccl/m2n/lib/rocm/libnccl_m2n.so'; \
    python -m pip install -q --no-deps "$W"/nccl4py-*.whl "$W"/nccl_extensions-*.whl

# vLLM from source. Last, because it is the longest layer and the one least likely to
# be invalidated: it depends on none of the above except torch. No patch step since
# #62853 merged -- the import check at the end of the payload is what proves the ref
# really carries the receiver.
# --no-build-isolation skips the [build-system] requires, and setup.py imports
# setuptools_rust at the top: requirements/build/rust.txt is vLLM's own list for it.
RUN set -e; \
    export PATH="/opt/venv/bin:$PATH"; \
    git clone --filter=blob:none __VLLM_URL__ /opt/vllm_src; \
    git -C /opt/vllm_src checkout --detach __VLLM_REF__; \
    python -m pip install -q -r /opt/vllm_src/requirements/common.txt; \
    python -m pip install -q -r /opt/vllm_src/requirements/build/rust.txt; \
    python -m pip uninstall -y -q cuda-python cuda-bindings cuda-core cuda-pathfinder || true; \
    python -c "import importlib.metadata as m,sys; v=m.version('torch'); \
sys.exit(None if '+rocm' in v else f'common.txt replaced torch with {v}')"; \
    /opt/venv/bin/rocm-sdk init; \
    ROCM_PATH="$(/opt/venv/bin/rocm-sdk path --root)"; \
    export ROCM_PATH ROCM_HOME="$ROCM_PATH" HIP_PATH="$ROCM_PATH"; \
    (cd /opt/vllm_src && SETUPTOOLS_SCM_PRETEND_VERSION=__VLLM_VERSION__ \
       VLLM_TARGET_DEVICE=rocm PYTORCH_ROCM_ARCH="__GPU_ARCH__" MAX_JOBS=32 \
       python -m pip wheel --no-build-isolation --no-deps -w /opt/vllm_whl .); \
    python -m pip install -q --no-deps /opt/vllm_whl/vllm-*.whl

# The driver, the server's route-token middleware, the amdsmi-priming sitecustomize and
# the in-tree one-librccl one it chains.
RUN set -e; \
    D=/opt/m2n_src/projects/rccl/contrib/nccl_m2n/scripts; \
    mkdir -p /opt/m2n_share/site; \
    cp "$D/nccl_m2n_vllm_sync.py" /opt/m2n_share/; \
    cp "$D/nccl_m2n_route_auth.py" /opt/m2n_share/site/; \
    cp "$D/nccl_m2n_vllm_sitecustomize.py" /opt/m2n_share/site/sitecustomize.py; \
    cp /opt/m2n_src/projects/rccl/bindings/nccl_m2n/rocm/sitecustomize.py \
       /opt/m2n_share/site/nccl_m2n_sitecustomize.py

ENV HF_HUB_OFFLINE=1
RUN HF_HOME=/opt/hf /opt/venv/bin/python -c \
      "import sys; from huggingface_hub import snapshot_download; \
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" \
      __MODEL_REPO__ __MODEL_REVISION__ /opt/models/__MODEL_NAME__

# Copying the startup hooks is not enough: both roles have to load them, and they only
# do through PYTHONPATH. Order matters -- the amdsmi-priming sitecustomize first (vLLM
# imports torch before it probes the platform, and TheRock's amdsmi then reports
# AMDSMI_STATUS_NOT_INIT), then TheRock's amdsmi package itself.
# /opt/hipdev carries the unversioned libamdhip64.so that hip-python dlopens, which
# torch's _rocm_sdk_core does not ship; contrib/nccl_m2n/scripts/py_env.sh does the same.
ENV PYTHONPATH=/opt/m2n_share/site:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/share/amd_smi
ENV NCCL_M2N_SITECUSTOMIZE=/opt/m2n_share/site/nccl_m2n_sitecustomize.py
ENV NCCL_M2N_RCCL_LIBRARY=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib/librccl.so.1
ENV LD_LIBRARY_PATH=/opt/openmpi/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/rocm_sysdeps/lib:/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/llvm/lib:/opt/hipdev

# After the ENV lines, not inside the vLLM layer. `import vllm` dlopens libtorch_cpu.so
# before torch's own preload, and without this LD_LIBRARY_PATH that resolves ROCm from
# _rocm_sdk_devel, so a second libLLVM loads and the process aborts with "Option
# 'spirv-expand-step' registered more than once".
RUN /opt/venv/bin/python -c "import vllm.distributed.weight_transfer.m2n_trainer"
"""


# The self-managed launcher madengine runs on the head node for a slurm_multi card.
#
# It runs on BAREMETAL, which is the whole point of the launcher: the driver's two legs
# are containers on two different nodes, and only the head node can srun them. In driver
# mode the script itself needs nothing but `requests` -- torch, vLLM and transformers are
# imported inside the trainer path, which runs in the container -- so the job's own conda
# env can host it.
#
# $1 is the image; madengine appends the card's `args` after it.
M2N_VLLM_LAUNCHER = r"""#!/bin/bash
# Generated by test_madengine.py. Runs the nccl.m2n weight-sync driver for a slurm_multi
# card: the driver on this node, the vLLM server and the trainer ranks in containers.
set -uo pipefail

# DOCKER_IMAGE_NAME is what madengine exports for a self-managed card; there is no
# MAD_DOCKER_IMAGE in it. M2N_IMAGE is what this file's own manifest sets, and it wins so
# the card still works when madengine is handed a manifest rather than doing a build.
IMAGE=${M2N_IMAGE:-${DOCKER_IMAGE_NAME:?no image: set M2N_IMAGE or DOCKER_IMAGE_NAME}}
DRIVER=/opt/m2n_share/nccl_m2n_vllm_sync.py
TRAINER_RANKS=${TRAINER_RANKS:?}
TP=${TP:?}
RUN_OPTS=${M2N_DOCKER_RUN_OPTIONS:-}
ENV_FLAGS=${M2N_DOCKER_ENV_FLAGS:-}
# madengine cd's into the card's script directory before running this (slurm.py:1186),
# so $PWD is scripts/nccl_m2n_vllm and not the phase directory collect_verdict() reads.
# The manifest names the phase directory explicitly for that reason.
OUT=${M2N_OUTPUT_DIR:-$PWD}
# A relative context comes from the repro bundle, which has no idea where it will be
# unpacked. Resolved against the directory this runs from, never by expanding a value
# out of the environment.
case "${M2N_OVERLAY_CONTEXT:-}" in
  ""|/*) ;;
  *) M2N_OVERLAY_CONTEXT=$PWD/${M2N_OVERLAY_CONTEXT} ;;
esac

# slurm_output keeps the runner's umask and holds only files this script wrote. The
# containers get container_logs instead, which is 1777 for the reason the sglang path
# makes its run_logs so: they run as root, a root-squashed export maps root to nobody,
# and nobody cannot create a log in a directory at the runner's umask.
#
# Split rather than one 1777 directory because anyone else with access to the work tree
# could otherwise pre-create m2n_vllm_trainer_node_0.out as a symlink, and the write
# below would follow it and overwrite the target with the runner's permissions.
mkdir -p "${OUT}/slurm_output"
mkdir -p "${OUT}/slurm_output/container_logs" && chmod 1777 "${OUT}/slurm_output/container_logs"
LOG=${OUT}/m2n_vllm_driver.log

mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null || true)
if [ "${#NODES[@]}" -eq 0 ]; then NODES=("$(hostname -s)"); fi
TRAINER_NODE=${NODES[0]}
SERVER_NODE=${NODES[1]:-}
echo "nccl-m2n-vllm: trainer=${TRAINER_NODE} server=${SERVER_NODE:-<same node>} image=${IMAGE}"

# Below Linux's ephemeral floor (32768) so no socket on the node already holds it, and
# clear of the 20000-29999 band the nccl-m2n-py rendezvous derives from the same job id.
PORT=$(( 10000 + ${SLURM_JOB_ID:-0} % 10000 ))

# One container per node, each holding its role's GPUs. --overlap so both steps share the
# allocation; --whole with the per-task CPU limits unset so RCCL can pin the GPU-local
# cores (sched_setaffinity returns EINVAL outside a one-task step's CPUs).
step() {
  local node=$1; shift
  env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
    srun --overlap --whole --cpu-bind=none -N1 -n1 -w "${node}" --export=ALL "$@"
}

# Which docker to call, resolved PER NODE. The allocation's preflight accepts each node
# independently on `docker info` OR `sudo -n docker info`, and passwordless sudo is not
# uniform across this pool, so a trainer with direct access and a server needing sudo both
# pass preflight. Resolving once on the trainer and reusing it on the server would then
# fail at the server's image load or launch.
resolve_docker() {
  local node=$1
  if step "$node" bash -c 'docker info >/dev/null 2>&1'; then
    echo docker
  elif step "$node" bash -c 'sudo -n docker info >/dev/null 2>&1'; then
    echo sudo -n docker
  else
    echo ""
  fi
}
DOCKER=$(resolve_docker "${TRAINER_NODE}")
if [ -z "${DOCKER}" ]; then
  echo "::error::docker is not usable on ${TRAINER_NODE}, with or without sudo -n"
  exit 1
fi
DOCKER_SERVER=$DOCKER
if [ -n "${SERVER_NODE}" ]; then
  DOCKER_SERVER=$(resolve_docker "${SERVER_NODE}")
  if [ -z "${DOCKER_SERVER}" ]; then
    echo "::error::docker is not usable on ${SERVER_NODE}, with or without sudo -n"
    exit 1
  fi
fi
echo "nccl-m2n-vllm: docker on ${TRAINER_NODE} is '${DOCKER}', on ${SERVER_NODE:-<none>} is '${DOCKER_SERVER}'"

# Named containers, removed from a trap. --rm only fires when a container exits on its
# own, and the driver's _kill_tree signals the LOCAL srun or docker client: killing that
# leaves the remote container running with its eight GPUs for the rest of the allocation.
# A name is the only handle that reaches it from here. Per job, so two runs sharing a node
# cannot remove each other's.
SERVER_CTR=m2n-${SLURM_JOB_ID:-0}-server
TRAINER_CTR=m2n-${SLURM_JOB_ID:-0}-trainer
# shellcheck disable=SC2317  # reached through the trap below, which shellcheck cannot see
cleanup_containers() {
  step "${TRAINER_NODE}" bash -c \
    "${DOCKER} rm -f ${SERVER_CTR} ${TRAINER_CTR} >/dev/null 2>&1" >/dev/null 2>&1 || true
  if [ -n "${SERVER_NODE}" ]; then
    step "${SERVER_NODE}" bash -c \
      "${DOCKER_SERVER} rm -f ${SERVER_CTR} ${TRAINER_CTR} >/dev/null 2>&1" >/dev/null 2>&1 || true
  fi
}
trap cleanup_containers EXIT

# Each `docker run` leg runs under this, as `bash -c "${REAP}" _ <docker> <name> <docker run argv>`.
# A cancel that SIGKILLs this script skips the EXIT trap above, and `scancel` alone
# cannot end the leg: under `sudo -n docker` the step's tasks are root-owned, so
# slurmstepd's SIGTERM and SIGKILL never reach the CLI, the container keeps its GPUs, and
# Slurm drains the node as "Kill task failed". This bash is the job owner's, so the
# step's SIGTERM reaches it and it removes the container by name within KillWait.
# No braces: the server leg's copy goes through str.format in the driver.
# <&0: a background command otherwise gets /dev/null, and the server leg reads its
# route token from stdin.
# The trap retries the removal while the launch still runs: a cancel during start-up
# finds no container yet, and one created after a single rm would keep its GPUs. A launch
# that has exited (or is a zombie not yet reaped) ends the loop; a hung docker leaves
# Slurm's KillWait as the outer limit. It then exits: a cancel that lands before the
# launch has forked finds no $!, and returning would start the container after it.
REAP='d=$1 n=$2; shift 2; trap "while kill -0 \$! 2>/dev/null && ! grep -qs \" Z \" /proc/\$!/stat; do $d rm -f $n >/dev/null 2>&1; sleep 1; done; exit 143" TERM INT; "$@" <&0 & wait $!; s=$?; wait $! 2>/dev/null; exit $s'

# Nothing else builds it. A self-managed card bypasses madengine's node-side container
# runner, which is what builds or loads a local_image on each node, so without this a
# cold run reaches `docker run` with no such image. Built once on the trainer node,
# saved to the shared work tree, loaded on the server node -- the nodes do not share a
# Docker daemon. Skipped where the image is already present, so a warm node is cheap.
ensure_image() {
  local node=$1 docker=$2
  step "${node}" bash -c "${docker} image inspect ${IMAGE} >/dev/null 2>&1" && return 0
  if [ -n "${M2N_OVERLAY_CONTEXT:-}" ] && [ -f "${M2N_OVERLAY_CONTEXT}/${M2N_OVERLAY_DOCKERFILE:-Dockerfile.rccl-overlay}" ]; then
    echo "nccl-m2n-vllm: building ${IMAGE} on ${node}"
    step "${node}" bash -c "${docker} build --network=host \
      -t ${IMAGE} -f ${M2N_OVERLAY_CONTEXT}/${M2N_OVERLAY_DOCKERFILE:-Dockerfile.rccl-overlay} \
      ${M2N_OVERLAY_CONTEXT}" || return 1
    return 0
  fi
  echo "::error::${IMAGE} is absent on ${node} and no overlay context was given"
  return 1
}

# The driver runs in the trainer node's container: it bakes its own interpreter and script
# path into the trainer rank shell, so those must already be container paths.
ensure_image "${TRAINER_NODE}" "${DOCKER}" || exit 1
if [ -n "${SERVER_NODE}" ]; then
  if ! step "${SERVER_NODE}" bash -c "${DOCKER_SERVER} image inspect ${IMAGE} >/dev/null 2>&1"; then
    TAR=${OUT}/overlay.tar
    step "${TRAINER_NODE}" bash -c "${DOCKER} save ${IMAGE} > ${TAR}" || exit 1
    step "${SERVER_NODE}" bash -c "${DOCKER_SERVER} load -i ${TAR}" || exit 1
    rm -f "${TAR}"
  fi
fi

# --env-file /dev/stdin: the route token, which the driver writes on this step's stdin
# so it is on no command line, in no environment `sudo -n docker` would drop, and in no
# file on the shared filesystem.
#
# VLLM_SERVER_DEV_MODE gates the weight-transfer control routes the trainer drives, and
# the driver sets it in ITS subprocess environment -- which a `docker run` on another
# node does not inherit. Forwarded here with the workload and cluster variables, which
# `srun --export=ALL` likewise carries only to the host command, not into the container.
#
# The driver sruns that leg from inside the trainer container, through the trainer
# node's own root filesystem rather than a slurm client mounted piecemeal: this script
# runs on the submit host, whose slurm layout need not be the compute node's (on Ruby
# the login node is Ubuntu with /usr/lib/x86_64-linux-gnu/slurm, the nodes CentOS with
# /usr/lib64/slurm, auth/slurm through /run/slurm/sack.socket and a configless
# conf-cache), and srun also needs the host's passwd for SlurmUser and its libjwt.
# --userspec: a step in this job may only be created by the job's owner, not by the
# container's root. LD_PRELOAD names container paths the host's binaries cannot load.
SERVER_WRAPPER=""
if [ -n "${SERVER_NODE}" ]; then
  SERVER_WRAPPER="env -u LD_PRELOAD chroot --userspec=$(id -u):$(id -g) /host \
env -u SLURM_CPUS_PER_TASK -u SLURM_TRES_PER_TASK \
srun --overlap --whole --cpu-bind=none -N1 -n1 -w ${SERVER_NODE} --export=ALL \
bash -c '${REAP}' _ '${DOCKER_SERVER}' ${SERVER_CTR} \
${DOCKER_SERVER} run --rm --name ${SERVER_CTR} --network host ${RUN_OPTS} ${ENV_FLAGS} \
-v ${OUT}/slurm_output/container_logs:/slurm_output \
-e VLLM_SERVER_DEV_MODE=1 -e PYTHONUNBUFFERED=1 --env-file /dev/stdin \
-e HIP_VISIBLE_DEVICES={gpus} ${IMAGE}"
fi

# --network host: the driver reaches the server by node name and port, and the trainer's
# own rendezvous ports are picked inside the container.
# /host: the trainer node's root, for the server leg's srun above. The SLURM job is passed
# by value: `sudo -n docker` resets the environment, so a bare `-e SLURM_JOB_ID` forwards
# nothing and that srun queues a new allocation instead of a step in this one.
# --allow-run-as-root: the container is root and OpenMPI refuses root without it. The
# manual flow (start-m2n-container.sh) runs as the user instead, which is why the lane's
# own mpi_options do not carry it.
# shellcheck disable=SC2086  # DOCKER, RUN_OPTS and ENV_FLAGS are several words, split on purpose
step "${TRAINER_NODE}" bash -c "${REAP}" _ "${DOCKER}" "${TRAINER_CTR}" \
  ${DOCKER} run --rm --name "${TRAINER_CTR}" --network host ${RUN_OPTS} ${ENV_FLAGS} \
  ${SERVER_NODE:+-v /:/host:ro} \
  -v "${OUT}/slurm_output/container_logs:/slurm_output" \
  -e SLURM_JOB_ID="${SLURM_JOB_ID}" -e SLURM_JOB_NODELIST="${SLURM_JOB_NODELIST}" \
  -e VLLM_SERVER_DEV_MODE=1 -e PYTHONUNBUFFERED=1 \
  -e HIP_VISIBLE_DEVICES="$(seq -s, 0 $((TRAINER_RANKS - 1)))" \
  "${IMAGE}" \
  /opt/venv/bin/python "${DRIVER}" \
    --model "/opt/models/__MODEL_NAME__" \
    --trainer-ranks "${TRAINER_RANKS}" --tp "${TP}" \
    --preload /opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib/librccl.so.1 \
    --mpirun 'mpirun --allow-run-as-root --bind-to none --mca pml ob1 --mca btl ^openib' \
    --trainer-node "${TRAINER_NODE}" \
    --server-log /slurm_output/m2n_vllm_server_node_1.out \
    ${SERVER_NODE:+--server-node "${SERVER_NODE}" --port "${PORT}"} \
    ${SERVER_WRAPPER:+--server-wrapper "${SERVER_WRAPPER}"} \
  2>&1 | tee "${LOG}"
status=${PIPESTATUS[0]}

# verify_rccl_replacement() reads the RCCL banner out of slurm_output/*node_<rank>.out.
# Both come out of the driver log, which this script owns: the driver repeats the
# server's banner as "[server] " lines. Nothing is read back from container_logs, which
# is world-writable, so a name there swapped for a symlink cannot reach an upload.
grep -v '^\[server\] ' "${LOG}" > "${OUT}/slurm_output/m2n_vllm_trainer_node_0.out" || true
if [ -n "${SERVER_NODE}" ]; then
  sed -n 's/^\[server\] //p' "${LOG}" > "${OUT}/slurm_output/m2n_vllm_server_node_1.out"
fi

# The card's own results row: a self-managed script writes the full perf schema, which
# madengine then reads as-is rather than recomputing status from a performance number.
# Any FAIL line rejects the run, not only a non-zero exit or a missing PASS. The driver
# prints its rounds before its verdict, so a log carrying both is a run whose verdict
# cannot be trusted -- and collect_verdict() takes this row at its word.
message=$(grep -m1 -E '^(FAIL |RESULT FAIL)' "${LOG}" | tr -d ',"' || true)
verdict=FAILURE
if [ "${status}" -eq 0 ] && grep -q '^RESULT PASS' "${LOG}" && [ -z "${message}" ]; then
  verdict=SUCCESS
fi
{
  echo "model,performance,metric,status,message"
  echo "nccl_m2n_vllm_weight_sync,$([ "${verdict}" = SUCCESS ] && echo 1 || echo 0),verdict,${verdict},${message}"
} > "${OUT}/perf.csv"
# Each round's sync time and effective GB/s, as rows beside the verdict. They carry the
# verdict's status: madengine sorts every row into its successful or failed runs and
# sets its exit code from the failed ones, so a row with its own status could turn a
# failed verdict into a pass or the other way round. collect_verdict() reads only the
# verdict row. A round the log has no figure for gets no row.
awk -v st="${verdict}" '
/^\[trainer\] round [0-9]+: weights x[0-9.]+, sync [0-9.]+s,/ {
  r = $3; sub(/:$/, "", r); s = $7; sub(/s,$/, "", s)
  if (!(r in secs)) secs[r] = s
}
/^\[trainer\] round [0-9]+: pushed [0-9]+ bytes in [0-9.]+ s,/ {
  r = $3; sub(/:$/, "", r); secs[r] = $8; bytes[r] = $5
}
END {
  for (r = 0; r in secs; r++) {
    printf "nccl_m2n_vllm_weight_sync,%s,weight_sync_round%d_seconds,%s,\n", secs[r], r, st
    if ((r in bytes) && secs[r] > 0)
      printf "nccl_m2n_vllm_weight_sync,%.3f,weight_sync_round%d_effective_GBps,%s,\n", bytes[r] / secs[r] / 1e9, r, st
  }
}' "${LOG}" >> "${OUT}/perf.csv"
echo "nccl-m2n-vllm: ${verdict} (driver exit ${status})"
[ "${verdict}" = SUCCESS ] || exit 1
exit 0
"""


def m2n_vllm_launcher(workload_config: dict) -> str:
    """:data:`M2N_VLLM_LAUNCHER` with the model directory substituted."""
    return M2N_VLLM_LAUNCHER.replace(
        "__MODEL_NAME__", M2N_VLLM_MODEL_REPO.rsplit("/", 1)[-1]
    )


def m2n_vllm_payload(gpu_target: str) -> str:
    """:data:`M2N_VLLM_PAYLOAD` with this build's pins substituted.

    Placeholders rather than an f-string: the recipe is full of ``${...}`` and ``{}`` that
    bash and Docker own, and escaping every one of them hides the pins among the braces.
    """
    model_name = M2N_VLLM_MODEL_REPO.rsplit("/", 1)[-1]
    # HF_HUB_OFFLINE is set before the download layer, so turn it off for that RUN only.
    payload = M2N_VLLM_PAYLOAD.replace(
        "RUN HF_HOME=/opt/hf", "RUN HF_HUB_OFFLINE=0 HF_HOME=/opt/hf"
    )
    for placeholder, value in (
        ("__HIP_PYTHON__", M2N_HIP_PYTHON),
        ("__GPU_ARCH__", gpu_target),
        ("__NCCL4PY_VERSION__", NCCL4PY_VERSION),
        ("__VLLM_URL__", VLLM_URL),
        ("__VLLM_REF__", VLLM_REF),
        ("__VLLM_VERSION__", VLLM_VERSION),
        ("__MODEL_REPO__", M2N_VLLM_MODEL_REPO),
        ("__MODEL_REVISION__", M2N_VLLM_MODEL_REVISION),
        ("__MODEL_NAME__", model_name),
    ):
        payload = payload.replace(placeholder, value)
    leftover = re.findall(r"__[A-Z0-9_]+__", payload)
    if leftover:
        raise RuntimeError(f"unsubstituted placeholders in the M2N payload: {leftover}")
    return payload


def _stage_m2n_sources(ctx_dir: Path, repo_root: Path) -> None:
    """Copy the checkout's M2N sources into the overlay build context as ``m2n_src``.

    Only what the recipe builds from: ``contrib/nccl_m2n`` (the library, its Makefiles and
    the staged scripts) and ``bindings`` (the two wheels). The whole checkout would put
    every project's sources into a context the nodes tar up and ship.
    """
    dest = ctx_dir / "m2n_src" / "projects" / "rccl"
    for rel in ("contrib/nccl_m2n", "bindings"):
        src = repo_root / "projects" / "rccl" / rel
        if not src.is_dir():
            raise RuntimeError(
                f"the M2N overlay needs {src}, which this checkout does not have -- "
                "the job must check out projects/rccl, not only ci/scripts"
            )
        target = dest / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-r", str(src), str(target)], check=True)


def _stage_rccl_headers(ctx_dir: Path, rccl_lib: Path) -> None:
    """Copy this build's RCCL headers into the overlay context as ``rccl_include``.

    ``libnccl_m2n`` compiles against them, and the base image's own
    ``_rocm_sdk_devel/include`` describes the RCCL the image shipped, not the one the
    swap put in. ``nccl_m2n.h`` gates on the version and ``Makefile.rocm`` needs
    ``nccl_device.h``, so the wrong headers build the extension for the wrong library.
    """
    dest = ctx_dir / "rccl_include"
    if dest.exists():
        return
    # The artifact is <dir>/lib/librccl.so with <dir>/include beside it.
    for candidate in (rccl_lib.parent.parent / "include", rccl_lib.parent / "include"):
        if (candidate / "nccl_device.h").is_file():
            subprocess.run(["cp", "-r", str(candidate), str(dest)], check=True)
            log.info("Staged this build's RCCL headers from %s", candidate)
            return
    raise RuntimeError(
        f"no nccl_device.h beside {rccl_lib}: the M2N overlay would compile "
        "libnccl_m2n against the base image's RCCL headers instead of this build's"
    )


def _stage_primus_context(ctx_dir: Path, primus_dir: Path) -> None:
    """Copy the Primus tree into *ctx_dir* so both image builds can COPY it.

    Copied rather than referenced in place because the manifest advertises the
    Dockerfile to the compute nodes so they can rebuild the image themselves,
    and their build context is this directory. .git is excluded: it is most of
    the tree's size and nothing reads it.
    """
    ctx_primus = ctx_dir / "Primus"
    if ctx_primus.exists():
        return
    log.info("Staging Primus into the build context...")
    ctx_primus.mkdir(parents=True)
    src = subprocess.Popen(
        ["tar", "-C", str(primus_dir), "--exclude=.git", "-cf", "-", "."],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-C", str(ctx_primus), "-xf", "-"],
                   stdin=src.stdout, check=True)
    src.stdout.close()
    if src.wait() != 0:
        raise RuntimeError(f"failed to stage Primus from {primus_dir}")


# What `docker pull` accepts, so the digest is the one a pull by tag would
# record in RepoDigests: the index for a multi-arch tag, else the manifest.
_MANIFEST_MEDIA_TYPES = ", ".join((
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
))


# Docker Hub rate-limits anonymous pulls per source address (100;w=3600 from
# the ruby runners, 2026-12-15), and the compute nodes' image builds pull
# through the same egress as this host. This lookup is a HEAD, which the limit
# does not count, but once the pulls have spent it the lookup is refused too,
# and the job fails before any workload runs. Waiting helps only if part of
# the window frees up meanwhile, so each refusal logs the ratelimit headers to
# show whether it did. Jitter stops jobs refused in one burst from colliding
# again, and the budget keeps setup inside the job's own time limit.
REGISTRY_RETRIES = 4
REGISTRY_BACKOFF_S = 30.0
REGISTRY_BACKOFF_CAP_S = 240.0
REGISTRY_WAIT_BUDGET_S = 900.0
# Not docker-ratelimit-source: that is the egress address, and these logs are
# public.
_RATELIMIT_HEADERS = ("ratelimit-limit", "ratelimit-remaining")


def _registry_retry_delay(exc: Exception, attempt: int) -> float | None:
    """Backoff for *exc* before jitter, or None when retrying cannot help.

    A rate limit, a 5xx, a transport failure and a token reply cut short can
    pass later; a 404, a 401 the caller could not satisfy and any other
    malformed reply cannot. A reply cut short raises IncompleteRead when it
    has a length or is chunked, and a JSONDecodeError when it ends with the
    connection.
    """
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code != 429 and exc.code < 500:
            return None
    elif (isinstance(exc, (ValueError, KeyError))
          and not isinstance(exc, json.JSONDecodeError)):
        return None
    delay = min(REGISTRY_BACKOFF_S * 2 ** attempt, REGISTRY_BACKOFF_CAP_S)
    # Retry-After wins, but only in delta-seconds; a date leaves the backoff.
    after = getattr(exc, "headers", None)
    if after is not None:
        try:
            delay = max(delay, float(after.get("Retry-After") or 0))
        except (TypeError, ValueError):
            pass
    return delay


def _registry_error(exc: Exception) -> str:
    """*exc* for the log, with the rate-limit state the registry reported."""
    headers = getattr(exc, "headers", None) or {}
    limits = ", ".join(f"{h} {headers.get(h)}" for h in _RATELIMIT_HEADERS
                       if headers.get(h))
    return f"{exc} ({limits})" if limits else str(exc)


def registry_digest(image: str, timeout: int = 60,
                    retries: int = REGISTRY_RETRIES) -> str:
    """*image* pinned by digest as its registry serves it now, or "" on failure.

    Asks the registry for the manifest digest and downloads no layer: the
    runner host's disk is shared by every runner on it and has no room for a
    base image (the sgl-dev one is 27 GB compressed), and nothing there would
    use it.

    A failure that can pass later is retried up to *retries* times, while the
    wait still ends within REGISTRY_WAIT_BUDGET_S of the first request; 0
    makes one attempt.
    """
    if "@sha256:" in image:
        return image
    name, _, tag = image.rpartition(":")
    if not name or "/" in tag:
        name, tag = image, "latest"
    first, _, rest = name.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        host, path = first, rest
    else:
        host, path = "registry-1.docker.io", name if rest else f"library/{name}"
    url = f"https://{host}/v2/{path}/manifests/{tag}"
    headers = {"Accept": _MANIFEST_MEDIA_TYPES}
    start = time.monotonic()
    for attempt in range(retries + 1):
        try:
            try:
                req = urllib.request.Request(url, headers=headers, method="HEAD")
                resp = urllib.request.urlopen(req, timeout=timeout)
            except urllib.error.HTTPError as exc:
                challenge = exc.headers.get("WWW-Authenticate", "")
                if exc.code != 401 or not challenge.startswith("Bearer "):
                    raise
                params = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
                realm = params.pop("realm")
                params.setdefault("scope", f"repository:{path}:pull")
                token_url = f"{realm}?{urllib.parse.urlencode(params)}"
                with urllib.request.urlopen(token_url, timeout=timeout) as tok:
                    body = json.load(tok)
                headers["Authorization"] = (
                    f"Bearer {body.get('token') or body.get('access_token')}"
                )
                req = urllib.request.Request(url, headers=headers, method="HEAD")
                resp = urllib.request.urlopen(req, timeout=timeout)
            with resp:
                digest = resp.headers.get("Docker-Content-Digest", "")
        # IncompleteRead, from a truncated token reply, is an HTTPException
        # and not an OSError, so it has to be named here.
        except (OSError, http.client.HTTPException, ValueError, KeyError) as exc:
            error = _registry_error(exc)
            delay = (None if attempt == retries
                     else _registry_retry_delay(exc, attempt))
            if delay is None:
                log.warning("Could not get the registry digest of %s: %s",
                            image, error)
                return ""
            # Against the clock, so the time spent in requests counts too, and
            # before the jitter, so whether to retry is not left to the draw.
            left = REGISTRY_WAIT_BUDGET_S - (time.monotonic() - start)
            if delay > left:
                log.warning("Could not get the registry digest of %s: %s; "
                            "waiting %.0f s more would overrun the %.0f s budget",
                            image, error, delay, REGISTRY_WAIT_BUDGET_S)
                return ""
            delay += random.uniform(0, min(delay / 2, left - delay))
            log.warning("Registry digest of %s: %s; retrying in %.0f s "
                        "(attempt %d of %d)",
                        image, error, delay, attempt + 1, retries)
            time.sleep(delay)
            continue
        return f"{name}@{digest}" if digest.startswith("sha256:") else ""
    # Not reached: the last attempt returns from inside the loop. Kept so the
    # function cannot fall through to None if the loop changes.
    return ""


def resolve_base_digest(base_image: str) -> str:
    """*base_image* pinned by digest, for both A/B Dockerfiles.

    Both A/B images must come from the same base, and a tag cannot promise
    that: each phase builds its own image on the compute nodes, and
    `rocm/jax-training:maxtext-v26.6` is mutable. A digest is immutable, so
    resolving it once and writing it into both Dockerfiles closes it.

    Raises RuntimeError when the registry cannot tell: on the tag, a push
    between the two phases' builds would split the pair unnoticed.
    """
    digest = registry_digest(base_image)
    if not digest:
        raise RuntimeError(f"the registry gave no digest for {base_image}")
    log.info("Base pinned for both A/B images: %s", digest)
    return digest


def base_identity(from_ref: str) -> str:
    """Short, stable token for the exact base an A/B image was built from.

    Both A/B tags carry it so the tag changes whenever the base does.
    Without it the run id alone identified the images, and a workflow *re-run*
    keeps GITHUB_RUN_ID: on the second attempt resolve_base_digest() could pick
    up a moved tag, the baseline would rebuild on it, and the candidate's
    `docker image inspect` would still hit the first attempt's image and skip
    its build. The pair would then straddle two base images while every
    Dockerfile prefix still matched. Compute nodes match on the tag too, so the
    same staleness reaches them.
    """
    return hashlib.sha256(from_ref.encode()).hexdigest()[:10]


# MAD's Dockerfile ends with `dpkg -r --force-all` on the distro rdma-core,
# which leaves apt unusable, so the swap's patchelf has to come from pip.
# Pinned to the version the MaxText swap gets from apt: the 0.19.1 the
# rocm10 sgl-dev venv ships refuses to set a RUNPATH on the kpack-split
# librccl ("section content is not naturally aligned").
SGLANG_SWAP_TOOLS = "RUN pip install --no-cache-dir patchelf==0.18.0.0\n"


def sglang_recipe(mad_dir: Path, from_ref: str) -> str:
    """MAD's sglang Dockerfile on *from_ref*, plus what the RCCL swap needs.

    The base becomes a literal FROM rather than the ARG default, so no build
    argument can move it off the digest both A/B images were pinned to.
    """
    text = (mad_dir / SGLANG_MAD_DOCKERFILE).read_text()
    pinned, count = re.subn(
        r"(?m)^FROM \$\{?BASE_DOCKER\}?\s*$", f"FROM {from_ref}", text
    )
    if count != 1:
        raise RuntimeError(
            f"{SGLANG_MAD_DOCKERFILE} at MAD {MAD_REF[:12]} has {count} "
            f"`FROM $BASE_DOCKER` lines, expected 1"
        )
    return f"{pinned}\n{SGLANG_SWAP_TOOLS}"


def stage_rccl_overlay(
    rccl_lib: Path,
    base_image: str,
    gpu_target: str,
    work_dir: Path,
    family: str = "megatron",
    primus_dir: Path | None = None,
    from_ref: str = "",
    phase: str = CANDIDATE,
) -> str:
    """Stage one A/B phase's image (base + *rccl_lib*) under ``overlay_ctx``.

    Returns the tag. Nothing is built here; the allocation's nodes build it.
    Both phases go through here with the same base and recipe, so the pair
    differs by the RCCL build alone.

    *family* selects the recipe. ``megatron`` keeps the two layout-specific
    branches that target the Primus image; ``maxtext`` layers the Primus
    payload and then a discovery-based swap, because its base has neither
    Primus nor the SDK venv paths those branches write to.
    """
    rccl_commit = get_rccl_commit(rccl_lib)
    # The run token is this test run's, shared by both phases; the phase keeps
    # their tags apart. The library's hash keeps apart one phase's builds that
    # share the token: on Saturdays the nightly and weekly jobs run in one
    # workflow run with different baselines, and a node that kept the
    # nightly's image would otherwise serve it to the weekly as its own.
    lib_id = hashlib.sha256(rccl_lib.read_bytes()).hexdigest()[:12]
    tag = f"{base_image}-rccl-{gpu_target}-{rccl_commit}-{phase}-{lib_id}"
    # The recipe, not just its inputs. Two families sharing a base image build DIFFERENT
    # images from the same RCCL, the same base digest and the same run token, so without
    # this they share a tag: m2n-vllm is the second family on rocm/primus:v26.4, and a
    # node that kept a Megatron image from earlier in the same weekly run would serve it
    # here -- passing an image check and then running a container with no /opt/m2n_share.
    # Only appended off the megatron path, so existing tags are unchanged.
    if family != "megatron":
        tag = f"{tag}-{family}"
    if from_ref:
        # The run id alone survives a re-run, so without this a phase could hit
        # the previous attempt's image and skip its build while the other was
        # rebuilt on a base that had moved.
        tag = f"{tag}-{base_identity(from_ref)}"

    ctx_dir = work_dir / OVERLAY_CTX
    ctx_dir.mkdir(exist_ok=True)
    dockerfile = ctx_dir / OVERLAY_DOCKERFILES[phase]
    libs = OVERLAY_LIBS[phase]
    rccl_lib_dir = rccl_lib.parent
    uses_kpack = _rccl_uses_kpack(rccl_lib)

    staging_dir = ctx_dir / libs
    staging_dir.mkdir(exist_ok=True)
    for so_file in rccl_lib_dir.glob("librccl*"):
        dest = staging_dir / so_file.name
        if not dest.exists():
            subprocess.run(["cp", "-L", str(so_file), str(dest)], check=True)

    # The CI RCCL is built against a newer ROCm than the base image, so it can
    # name a soname the image predates -- `libamd_smi.so.27` against its `.26` --
    # and then fail to load at all. Reconciled in the image by symlink, the way
    # reconcile_soname_versions() does it for the bind-mount path; copying the
    # artifact's own copy instead would drag in the rocm_sysdeps that
    # quarantine_rocm_sysdeps() exists to keep out of the loader path.
    rccl_needed = " ".join(_needed_sonames(rccl_lib))
    if rccl_needed:
        log.info("RCCL needs: %s", rccl_needed)
    bridge_sdk = _soname_bridge('"$SDK_LIB" "$SDK_DEV"', rccl_needed)
    bridge_dep = _soname_bridge('"$DEP_DIR"', rccl_needed)

    # Staged for every family: the maxtext swap places them next to each
    # target it discovers rather than into two known directories.
    has_kpack_files = False
    if uses_kpack:
        kpack_files = list(rccl_lib_dir.rglob("*.kpack"))
        if not kpack_files:
            kpack_files = list(rccl_lib.parent.parent.rglob("rccl*.kpack"))
        has_kpack_files = len(kpack_files) > 0
        if has_kpack_files:
            kpack_staging = staging_dir / ".kpack"
            kpack_staging.mkdir(exist_ok=True)
            for kp in kpack_files:
                dest = kpack_staging / kp.name
                if not dest.exists():
                    subprocess.run(["cp", "-L", str(kp), str(dest)], check=True)
            log.info("Found %d kpack file(s): %s",
                     len(kpack_files), [f.name for f in kpack_files])
        else:
            # The image keeps its own RCCL's .kpack under the same kernel name,
            # so the library would load and run the base image's kernels.
            raise RuntimeError(
                f"{rccl_lib} loads its GPU kernels from a .kpack, and none was "
                f"found next to it or under {rccl_lib.parent.parent}"
            )

    if family == "maxtext":
        if primus_dir is None or not (primus_dir / "primus-cli").is_file():
            raise RuntimeError(
                f"maxtext overlay needs a Primus checkout with primus-cli; got {primus_dir!r}"
            )
        _stage_primus_context(ctx_dir, primus_dir)
        # Bridge beside every copy of the library itself, not beside librccl --
        # the directory an RPATH reaches for it is usually neither.
        swap = _librccl_swap_snippet(
            bridge=_soname_bridge_discovered(rccl_needed),
            kpack=has_kpack_files,
        )
        # The payload is byte-identical across the two phases, so the second
        # build takes those layers from the cache and only builds the swap.
        # Staged AFTER it so anything those layers drop on disk -- a wheel
        # vendoring its own librccl, say -- is caught by the sweep too.
        # The same pinned digest for both phases. A tag here would let the
        # two images build from different versions of a mutable base and the
        # ratio would then be measuring more than RCCL.
        dockerfile.write_text(
            f"FROM {from_ref or base_image}\n\n{MAXTEXT_PRIMUS_PAYLOAD}\n"
            f"COPY {libs}/ /tmp/rccl_ci/\n{swap}\nENV NCCL_DEBUG=WARN\n"
        )
    elif family == "m2n-vllm":
        # The Primus SDK-venv swap, then the M2N stack on top of the swapped library:
        # the wheels have to link THIS run's librccl, so they are built after it.
        _stage_m2n_sources(ctx_dir, repo_root())
        _stage_rccl_headers(ctx_dir, rccl_lib)
        dockerfile.write_text(
            f"FROM {from_ref or base_image}\n"
            + M2N_SWAP_TOOLS
            + f"COPY {libs}/ /tmp/rccl_ci/\n"
            + _librccl_swap_snippet(
                bridge=_soname_bridge_discovered(rccl_needed), kpack=has_kpack_files
            )
            + m2n_vllm_payload(gpu_target)
            + "\nENV NCCL_DEBUG=WARN\n"
        )
    elif family == "sglang-disagg":
        # MAD's recipe plus the swap, as for MaxText: the sgl-dev base does
        # not have the Primus image's layout, so the targets are discovered
        # rather than assumed.
        swap = _librccl_swap_snippet(
            bridge=_soname_bridge_discovered(rccl_needed),
            kpack=has_kpack_files,
        )
        dockerfile.write_text(
            f"{sglang_recipe(work_dir / 'MAD', from_ref or base_image)}\n"
            f"COPY {libs}/ /tmp/rccl_ci/\n{swap}\nENV NCCL_DEBUG=WARN\n"
        )
    elif uses_kpack:
        log.info(
            "CI-built librccl.so uses kpack (%.1f MB .so). "
            "Building overlay with SDK venv layout for %s.",
            rccl_lib.stat().st_size / 1e6,
            base_image,
        )
        dockerfile.write_text(f"""\
FROM {from_ref or base_image}
COPY {libs}/ /tmp/rccl_ci/
RUN set -e; \\
    SDK_LIB="/opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib"; \\
    SDK_DEV="/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib"; \\
    SDK_KPACK="/opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/.kpack"; \\
    cp /tmp/rccl_ci/librccl.so "$SDK_LIB/librccl.so.1"; \\
    cp /tmp/rccl_ci/librccl.so "$SDK_LIB/librccl.so.1.0" 2>/dev/null || true; \\
    cp /tmp/rccl_ci/librccl.so "$SDK_DEV/librccl.so.1"; \\
    cp /tmp/rccl_ci/librccl.so "$SDK_DEV/librccl.so.1.0"; \\
    if [ -d /tmp/rccl_ci/.kpack ] && ls /tmp/rccl_ci/.kpack/*.kpack >/dev/null 2>&1; then \\
        mkdir -p "$SDK_KPACK"; \\
        cp /tmp/rccl_ci/.kpack/*.kpack "$SDK_KPACK/"; \\
    fi; \\
{bridge_sdk}    rm -rf /tmp/rccl_ci
ENV NCCL_DEBUG=WARN
""")
    else:
        log.info(
            "CI-built librccl.so has embedded GPU kernels (%.1f MB)",
            rccl_lib.stat().st_size / 1e6,
        )
        dockerfile.write_text(f"""\
FROM {from_ref or base_image}
COPY {libs}/ /tmp/rccl_ci/
RUN set -e; \\
    RCCL_REAL=$(readlink -f /opt/rocm/lib/librccl.so 2>/dev/null || \\
                find /opt/rocm*/lib -name 'librccl.so.*.*' -not -type l 2>/dev/null | head -1); \\
    cp /tmp/rccl_ci/librccl.so "$RCCL_REAL"; \\
    DEP_DIR=$(dirname "$RCCL_REAL"); \\
{bridge_dep}    rm -rf /tmp/rccl_ci
ENV NCCL_DEBUG=WARN
""")

    log.info("%s (RCCL %s), built on the nodes: %s", phase, rccl_lib, tag)
    return tag


def slurm_time_seconds(limit: str) -> int:
    """Seconds in a SLURM ``HH:MM:SS`` time limit."""
    hours, minutes, seconds = (int(part) for part in limit.split(":"))
    return (hours * 60 + minutes) * 60 + seconds


def drop_docker_run_options(opts: str, denied: list[str]) -> str:
    """*opts* without each of *denied*, matched only as whole options."""
    for option in denied:
        opts = " ".join(re.sub(
            rf"(?:^|\s){re.escape(option)}(?=\s|$)", " ", opts).split())
    return opts


def salloc_cluster_args(cluster_config: dict, workload_config: dict) -> list[str]:
    """The salloc options a cluster needs beyond nodes, partition and time."""
    args = []
    qos = cluster_config.get("slurm_qos", "")
    if qos:
        args += ["--qos", qos]
    account = cluster_config.get("slurm_account", "")
    if account:
        args += ["--account", account]
    if cluster_config.get("scheduler") == "spur":
        args += ["--gpus-per-node", str(workload_config["gpus_per_node"])]
    return args


def generate_manifest(
    workload_name: str,
    workload_config: dict,
    cluster_config: dict,
    overlay_image: str,
    nodes: int,
    work_dir: Path,
    rccl_lib: Path | None = None,
    run_dir: Path | None = None,
    dockerfile_name: str = OVERLAY_DOCKERFILE,
) -> Path:
    """Generate a madengine manifest.json for the workload.

    Structure follows the reference template from the mad-rccl branch:
    deployment config under ``deployment_config``, env vars inside both
    ``context.docker_env_vars`` and ``deployment_config.env_vars``, mounts
    in ``context.docker_mounts``.

    *run_dir*: madengine's working directory for this phase; gets the manifest.
    """
    gpus_per_node = workload_config["gpus_per_node"]

    nccl_env = dict(cluster_config.get("nccl_env", {}))
    if nodes == 1:
        nccl_env.pop("NCCL_NET", None)
        ifname = nccl_env.get("NCCL_SOCKET_IFNAME", "")
        if "," in ifname:
            nccl_env["NCCL_SOCKET_IFNAME"] = ifname.split(",")[0]

    # Last over everything below, socket interfaces included.
    workload_env = workload_config.get("env_vars", {})
    socket_ifname = workload_env.get(
        "NCCL_SOCKET_IFNAME", nccl_env.get("NCCL_SOCKET_IFNAME", "")
    )

    # HF_TOKEN is passed via MAD_SECRETS_HFTOKEN in the process environment
    # (set in the workflow). Do NOT write it into the manifest — the manifest
    # is uploaded as a CI artifact and would leak the credential.

    model_repo = workload_config["model_repo"]
    family = workload_config.get("family", "megatron")
    if family == "m2n-vllm":
        scripts_dir = work_dir / "scripts" / "nccl_m2n_vllm"
    elif family == "maxtext":
        scripts_dir = work_dir / "scripts" / "jax-maxtext"
    elif family == "sglang-disagg":
        scripts_dir = work_dir / "scripts" / "sglang_disagg"
    else:
        scripts_dir = work_dir / "scripts" / "primus_megatron-lm"
        if not scripts_dir.is_dir():
            scripts_dir = work_dir / "scripts" / "primus" / "megatron-lm"

    # Megatron's run.sh selects the model by repo name; MaxText's takes the
    # Primus YAML plus any `key=value` overrides, which it strips from the
    # --config_path position and forwards to primus-cli.
    if family == "maxtext":
        model_args = f"--config_path {workload_config['primus_config']}"
        extra_args = workload_config.get("model_args_extra", "")
        if extra_args:
            model_args += f" {extra_args}"
    elif family == "sglang-disagg":
        model_args = workload_config["model_args"]
    elif family == "m2n-vllm":
        # A slurm_multi card's `args` are appended to `bash <model>.slurm`, not passed to
        # sbatch and not passed to a containerised run.sh. The launcher reads its topology
        # from the environment instead, so this stays empty rather than carrying flags
        # that would land as ignored positional arguments.
        model_args = ""
    else:
        model_args = f"--model_repo {model_repo}"

    image_key = "overlay"
    gpu_indices = ",".join(str(i) for i in range(gpus_per_node))
    render_ds = [128 + i for i in range(gpus_per_node)]

    docker_env_vars = {
        **nccl_env,
        "NCCL_DEBUG": "WARN",
        # madengine's multi-node SLURM preset sets NCCL_IB_DISABLE=1 for a run
        # that leaves it unset, and RCCL then runs over TCP sockets.
        "NCCL_IB_DISABLE": "0",
        "NCCL_TIMEOUT": "900",
        "IBV_SHOW_WARNINGS": "1",
        **workload_env,
    }
    if socket_ifname and "GLOO_SOCKET_IFNAME" not in workload_env:
        docker_env_vars["GLOO_SOCKET_IFNAME"] = socket_ifname

    docker_mounts = dict(workload_config.get("docker_mounts", {}))
    docker_run_opts = drop_docker_run_options(
        workload_config.get("docker_run_options", ""),
        cluster_config.get("docker_run_options_denied", []))

    # Mount the host's rdma-core stack into the container.
    # The host's libibverbs has a compiled-in provider search path of
    # /usr/lib64/libibverbs/ so the providers must appear there.
    # The library itself replaces the container's copy so the linker
    # picks it up from the standard search path.
    if cluster_config.get("mount_host_ib_libs") and workload_config.get(
        "mount_host_ib_libs", True
    ):
        docker_run_opts += (
            " -v /usr/lib64/libibverbs.so.1"
            ":/usr/lib/x86_64-linux-gnu/libibverbs.so.1:ro"
            " -v /usr/lib64/libibverbs:/usr/lib64/libibverbs:ro"
            " -v /usr/lib64/libibumad.so.3"
            ":/usr/lib/x86_64-linux-gnu/libibumad.so.3:ro"
        )
    for path in cluster_config.get("docker_ro_mounts", ()):
        docker_run_opts += f" -v {path}:{path}:ro"

    if family == "sglang-disagg":
        # The launcher writes its server logs, and the RCCL banner the
        # candidate is verified by, to /run_logs/$SLURM_JOB_ID. Both phases
        # share one job id, so each gets its own directory. It must be shared
        # storage and world-writable: Docker runs as root, which a
        # root-squashed NFS maps to nobody, and nobody cannot chmod it itself.
        # Sticky, so no other user can rename or replace what the job writes.
        run_logs = (run_dir or work_dir) / "slurm_output" / "run_logs"
        run_logs.mkdir(parents=True, exist_ok=True)
        run_logs.chmod(0o1777)
        docker_run_opts += f" -v {run_logs}:/run_logs"
        # Read-only: run.sh downloads the weights into MODEL_PATH when they
        # look incomplete, and that must fail rather than fill shared storage.
        for host_path, container_path in cluster_config["model_mounts"].items():
            docker_run_opts += f" -v {host_path}:{container_path}:ro"

    # When --skip-overlay-build is used the base image still has its
    # bundled RCCL.  Bind-mount the CI-built librccl.so (and kpack
    # files if present) over the container's copies so we actually
    # test the artifact, not the image default.
    if rccl_lib is not None:
        # These are the Primus image's SDK venv paths. On the MaxText base they
        # do not exist, and `docker run -v` CREATES a missing source as an empty
        # root-owned directory rather than refusing -- so the run would look
        # healthy while measuring the image's own RCCL. Refuse instead.
        if family in ("maxtext", "sglang-disagg"):
            raise RuntimeError(
                f"--skip-overlay-build is not supported for the {family} family: "
                "the bind-mount targets are Primus-image paths absent from "
                + workload_config["base_image"] + ", and Docker would silently "
                "mount empty directories over nothing. Build the overlay."
            )
        host_so = str(rccl_lib.resolve())
        sdk_lib = "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/lib"
        sdk_dev = "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib"
        docker_run_opts += (
            f" -v {host_so}:{sdk_lib}/librccl.so.1:ro"
            f" -v {host_so}:{sdk_lib}/librccl.so.1.0:ro"
            f" -v {host_so}:{sdk_dev}/librccl.so.1:ro"
            f" -v {host_so}:{sdk_dev}/librccl.so.1.0:ro"
        )
        kpack_dir = rccl_lib.resolve().parent.parent / ".kpack"
        if not kpack_dir.is_dir():
            kpack_dir = rccl_lib.resolve().parent / ".kpack"
        if kpack_dir.is_dir():
            sdk_kpack = "/opt/venv/lib/python3.12/site-packages/_rocm_sdk_libraries/.kpack"
            for kp in kpack_dir.glob("rccl*.kpack"):
                docker_run_opts += f" -v {kp}:{sdk_kpack}/{kp.name}:ro"
            log.info("Bind-mounting RCCL kpack from %s", kpack_dir)
        log.info("Bind-mounting CI-built RCCL: %s", host_so)

    if family == "m2n-vllm":
        # What the self-managed launcher reads. The role split lives in WORKLOAD_CONFIGS,
        # so the generated script carries no topology of its own. Set here, after the
        # cluster has had its say on the run options, because the launcher starts both
        # containers itself and needs the options the templated path would have handed
        # to madengine.
        docker_env_vars["TRAINER_RANKS"] = str(workload_config["trainer_ranks"])
        docker_env_vars["TP"] = str(workload_config["tensor_parallel"])
        docker_env_vars["M2N_DOCKER_RUN_OPTIONS"] = docker_run_opts
        # The image, named here rather than left to madengine: this manifest declares a
        # local_image the self-managed path never registers, so DOCKER_IMAGE_NAME can be
        # unset. The launcher prefers this and falls back to DOCKER_IMAGE_NAME.
        docker_env_vars["M2N_IMAGE"] = overlay_image
        # Where to build it, for the same reason: nothing else builds a self-managed
        # card's image, so the launcher needs the context and the recipe by name.
        docker_env_vars["M2N_OVERLAY_CONTEXT"] = str(work_dir / OVERLAY_CTX)
        docker_env_vars["M2N_OVERLAY_DOCKERFILE"] = dockerfile_name
        # madengine cd's into the script directory before running the card, so $PWD is
        # not the phase directory collect_verdict() reads. Name it explicitly.
        docker_env_vars["M2N_OUTPUT_DIR"] = str(run_dir or work_dir)
        # `srun --export=ALL` exports to the host command, not into a container, so the
        # GIN/cuMem/DMA-BUF settings and the cluster's IB configuration would not reach
        # either role. Rendered once here as `docker run -e` flags for both.
        docker_env_vars["M2N_DOCKER_ENV_FLAGS"] = " ".join(
            f"-e {shlex.quote(f'{k}={v}')}"
            for k, v in sorted(docker_env_vars.items())
            if not k.startswith("M2N_")
        )

    slurm_config = {
        "partition": cluster_config.get("slurm_partition", workload_config["slurm_partition"]),
        "qos": cluster_config.get("slurm_qos", ""),
        "nodes": nodes,
        "gpus_per_node": gpus_per_node,
        "time": workload_config["time_limit"],
        "output_dir": "./slurm_output",
        "exclusive": True,
        "enable_node_check": False,
        "network_interface": socket_ifname,
        "skip_gpus_directive": cluster_config.get("slurm_no_gres", False),
    }

    overlay_dockerfile = work_dir / OVERLAY_CTX / dockerfile_name

    image_entry = {
        "docker_image": overlay_image,
        "local_image": True,
        "registry_image": None,
        "registry": None,
        "base_docker": workload_config["base_image"],
        "build_status": "SKIPPED",
        "build_duration": 0,
        "gpu_vendor": "AMD",
        # Lets a compute node build the image it can neither find nor
        # pull; the context is this file's own directory, overlay_ctx.
        # Advertised only when it exists: --skip-overlay-build writes no
        # Dockerfile, and a dead path would turn madengine's fallback
        # into a guaranteed failure.
        **(
            {"dockerfile": str(overlay_dockerfile)}
            if overlay_dockerfile.is_file()
            else {}
        ),
    }

    manifest = {
        "built_images": {image_key: image_entry},
        "built_models": {
            image_key: {
                "name": model_repo,
                "tags": workload_config.get("tags", ["pyt", "pretrain", "training"]),
                "dockerfile": "N/A (overlay image)",
                # A self-managed card names its own .slurm, which madengine runs on the
                # head node; every other family names the containerised run.sh.
                "scripts": f"scripts/{scripts_dir.name}/"
                + ("run.slurm" if family == "m2n-vllm" else "run.sh"),
                "n_gpus": "-1",
                "owner": "",
                "training_precision": workload_config.get("training_precision", ""),
                # Named for every family: without it madengine does not know which CSV a
                # self-managed card wrote, and the verdict row would not be collected.
                "multiple_results": workload_config.get("multiple_results", ""),
                "args": model_args,
                "additional_docker_run_options": docker_run_opts,
                "data": "",
                "cred": "",
                # None falls back to madengine's 2h default, which would stop a
                # phase early; the allocation's own limit is the real cap.
                "timeout": slurm_time_seconds(workload_config["time_limit"]),
            },
        },
        "context": {
            "gpu_vendor": "AMD",
            "guest_os": "UBUNTU",
            "docker_gpus": gpu_indices,
            "gpu_renderDs": render_ds,
            "docker_env_vars": docker_env_vars,
            "docker_mounts": docker_mounts,
            "docker_build_arg": {},
        },
        "deployment_config": {
            "target": "slurm",
            "slurm": slurm_config,
            "distributed": {
                # slurm_multi runs the card's own .slurm on the head node: two roles on
                # two nodes with different argv, which no templated launcher expresses.
                "launcher": {
                    "sglang-disagg": "sglang-disagg",
                    "m2n-vllm": "slurm_multi",
                }.get(family, "primus"),
                "backend": "nccl",
                "port": 29500,
                "nnodes": nodes,
                # 8 even for JAX. Do not "fix" this to 1 on the theory that
                # JAX runs one process per node: MAD#228's template is from
                # validated 4N runs and uses 8.
                "nproc_per_node": gpus_per_node,
                # MaxText needs the launcher told which Primus config and
                # backend to drive; the Megatron path carries neither.
                **(
                    {
                        "primus": {
                            "config_path": workload_config["primus_config"],
                            "backend": "MaxText",
                        }
                    }
                    if family == "maxtext"
                    else {}
                ),
                **(
                    {"sglang_disagg": workload_config["disagg"]}
                    if family == "sglang-disagg"
                    else {}
                ),
            },
            "env_vars": {
                **docker_env_vars,
                "OMP_NUM_THREADS": "8",
                # PyTorch/MIOpen knobs: inert under JAX, and leaving them out
                # of the MaxText manifest avoids implying they do something.
                **(
                    {}
                    if family == "maxtext"
                    else {
                        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
                        "TORCH_NCCL_HIGH_PRIORITY": "1",
                        "MIOPEN_FIND_MODE": "1",
                    }
                ),
            },
            "debug": False,
            "docker_gpus": gpu_indices,
        },
    }

    manifest_path = (run_dir or work_dir) / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to: %s", manifest_path)
    return manifest_path


def prepare_phase_dir(work_dir: Path, phase: str) -> Path:
    """Create one phase's madengine working directory, with its own scripts copy.

    madengine writes its outputs under fixed names relative to its cwd.

    Recreated from scratch: on a reused --work-dir an earlier run's exit_code,
    perf files and node logs would otherwise still be there, and an allocation
    that never ran a phase would be scored on them as if it had. Fails if the
    old directory cannot be removed rather than run on top of it.
    """
    run_dir = work_dir / "ab" / phase
    if run_dir.exists():
        try:
            shutil.rmtree(run_dir)
        except OSError as exc:
            raise RuntimeError(
                f"{run_dir} holds an earlier run's results and cannot be removed "
                f"({exc}); use a fresh --work-dir"
            ) from exc
    run_dir.mkdir(parents=True)

    scripts_src = work_dir / "scripts"
    scripts_dst = run_dir / "scripts"
    if scripts_src.is_dir() and not scripts_dst.exists():
        subprocess.run(["cp", "-r", str(scripts_src), str(scripts_dst)], check=True)

    return run_dir


# Uploaded as its own artifact so a night's result can be rerun by hand: the
# phase manifests alone name a local-only image whose build context lives in
# WORK_DIR, which the cleanup step deletes.
REPRO_DIR = "repro"
REPRO_MANIFESTS = {
    CANDIDATE: "manifest.repro.json",
    BASELINE: "manifest.baseline.repro.json",
}
# TheRock's bucket for runs of a ROCm/* repo that are not from a fork.
THEROCK_ARTIFACT_BUCKET = "therock-ci-artifacts-external"


def repro_manifest(manifest: dict, work_dir: Path) -> dict:
    """*manifest* with its build paths made relative to the bundle root.

    The CI manifest names the Dockerfile by an absolute path under WORK_DIR and
    gives no build context, so madengine falls back to ``./docker`` whenever the
    invocation directory has one -- which a MAD ``MODEL_DIR`` checkout does, and
    the build then fails on ``COPY rccl_libs/``. In the bundle both point into its
    own ``overlay_ctx/``; madengine resolves them against the directory it runs
    from, and on every node against the node-local copy of that directory.
    """
    out = copy.deepcopy(manifest)
    ctx = work_dir / OVERLAY_CTX
    for key, image in out.get("built_images", {}).items():
        dockerfile = image.get("dockerfile")
        if not dockerfile:
            continue
        try:
            rel = Path(dockerfile).relative_to(ctx)
        except ValueError:
            continue
        image["dockerfile"] = f"{OVERLAY_CTX}/{rel.as_posix()}"
        model = out.get("built_models", {}).get(key)
        if model is not None:
            model["dockercontext"] = OVERLAY_CTX
    # The CI phase directory is gone by then; a rerun salloc's from its copy.
    for model in out.get("built_models", {}).values():
        if "additional_docker_run_options" in model:
            model["additional_docker_run_options"] = re.sub(
                r"-v \S+/slurm_output/run_logs:/run_logs",
                "-v ${SLURM_SUBMIT_DIR}/slurm_output/run_logs:/run_logs",
                model["additional_docker_run_options"],
            )

    # The M2N launcher reads its build context and its output directory from the
    # environment, and both are absolute paths under the CI WORK_DIR that the job
    # deletes. Left alone, a rerun from the bundle finds no overlay context and
    # writes its results into a directory that no longer exists. Rebased onto the
    # bundle, which a rerun unpacks and salloc's from.
    # Relative, and dropped, rather than a ${SLURM_SUBMIT_DIR} placeholder: madengine
    # shell-quotes every exported value, so a placeholder reaches the launcher as that
    # literal string and never expands. The launcher resolves a relative context against
    # the directory it runs from, and falls back to that directory when M2N_OUTPUT_DIR is
    # absent, so the bundle needs no absolute path and no shell evaluation.
    #
    # Relative to the LAUNCHER's cwd, not to the bundle root: madengine changes into the
    # card's script directory before running it, so the launcher starts two levels below
    # the bundle, where write_repro_bundle() puts overlay_ctx. A bare "overlay_ctx" here
    # would be looked for inside scripts/nccl_m2n_vllm and never found.
    context_from_script_dir = f"../../{OVERLAY_CTX}"
    for block in (out.get("context", {}).get("docker_env_vars", {}),
                  out.get("deployment_config", {}).get("env_vars", {})):
        if "M2N_OVERLAY_CONTEXT" in block:
            block["M2N_OVERLAY_CONTEXT"] = context_from_script_dir
        block.pop("M2N_OUTPUT_DIR", None)
    return out


def copy_overlay_ctx(src: Path, dst: Path) -> None:
    """Copy the build context without the duplicate librccl names.

    stage_rccl_overlay() stages every ``librccl*`` the artifact carries,
    but each recipe reads only ``<libs>/librccl.so`` and ``<libs>/.kpack``,
    and the other names are byte-identical copies of the same library.
    """
    libs = {src / name: src / name / "librccl.so" for name in OVERLAY_LIBS.values()}

    def ignore(dirpath: str, names: list[str]) -> list[str]:
        lib = libs.get(Path(dirpath))
        if lib is None or not lib.is_file():
            return []
        return [
            n for n in names
            if n.startswith("librccl") and n != lib.name
            and (lib.parent / n).is_file()
            and filecmp.cmp(lib, lib.parent / n, shallow=False)
        ]

    shutil.copytree(src, dst, symlinks=True, ignore=ignore)


def repro_env(
    workload_name: str,
    workload_config: dict,
    cluster_config: dict,
    nodes: int,
    rccl_fingerprint: dict,
    images: dict[str, str],
    base_digest: str,
    env: dict,
    baseline_fingerprint: dict | None = None,
) -> dict[str, str]:
    """Provenance of this run, plus the cluster setting the manifest cannot carry."""
    repo = env.get("GITHUB_REPOSITORY", "")
    run_id = env.get("GITHUB_RUN_ID", "")
    artifact_run_id = env.get("ARTIFACT_RUN_ID", "") or run_id
    baseline_run_id = env.get("BASELINE_ARTIFACT_RUN_ID", "")
    baseline_fingerprint = baseline_fingerprint or {}

    def bucket_url(build: str) -> str:
        if not (repo and build):
            return ""
        return (f"https://{THEROCK_ARTIFACT_BUCKET}.s3.amazonaws.com/"
                f"{repo.replace('/', '-')}/{build}-linux/")

    s3_prefix = (
        f"{repo.replace('/', '-')}/{artifact_run_id}-linux/"
        if repo and artifact_run_id else ""
    )
    family = workload_config.get("family", "megatron")
    values = {
        "WORKLOAD": workload_name,
        # REPRO_*, not SLURM_*: srun reads SLURM_PARTITION and friends as input.
        "REPRO_NODES": str(nodes),
        "CI_RUN_URL": (
            f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{repo}/actions/runs/{run_id}"
            if repo and run_id else ""
        ),
        "CI_RUN_ID": run_id,
        "CI_RUN_ATTEMPT": env.get("GITHUB_RUN_ATTEMPT", ""),
        "CI_SHA": env.get("GITHUB_SHA", ""),
        "THEROCK_ARTIFACT_RUN_ID": artifact_run_id,
        # Provenance only: the library itself is in overlay_ctx/rccl_libs.
        "RCCL_ARTIFACTS_S3": f"s3://{THEROCK_ARTIFACT_BUCKET}/{s3_prefix}" if s3_prefix else "",
        "RCCL_ARTIFACTS_URL": (
            f"https://{THEROCK_ARTIFACT_BUCKET}.s3.amazonaws.com/{s3_prefix}" if s3_prefix else ""
        ),
        "RCCL_MD5": rccl_fingerprint.get("md5", ""),
        "RCCL_VERSION": rccl_fingerprint.get("version", ""),
        # Provenance only, as above: the library is in overlay_ctx/rccl_libs_baseline.
        "BASELINE_ARTIFACT_RUN_ID": baseline_run_id,
        "BASELINE_RCCL_ARTIFACTS_URL": bucket_url(baseline_run_id),
        "BASELINE_RCCL_SOURCE": env.get("BASELINE_RCCL_SOURCE", ""),
        "BASELINE_RCCL_MD5": baseline_fingerprint.get("md5", ""),
        "BASELINE_RCCL_VERSION": baseline_fingerprint.get("version", ""),
        "CANDIDATE_IMAGE": images.get(CANDIDATE, ""),
        "BASELINE_IMAGE": images.get(BASELINE, ""),
        "BASE_IMAGE": workload_config["base_image"],
        "BASE_DIGEST": base_digest,
        "MADENGINE_REPO": MADENGINE_REPO,
        "MADENGINE_REF": MADENGINE_REF,
        "MAD_REPO": MAD_REPO,
        "MAD_BRANCH": MAD_BRANCH,
        "MAD_REF": MAD_REF,
        "PRIMUS_REF": PRIMUS_REF if family == "maxtext" else "",
        "REPRO_PARTITION": cluster_config.get(
            "slurm_partition", workload_config["slurm_partition"]
        ),
        "REPRO_TIME_LIMIT": workload_config["time_limit"],
        "REPRO_SALLOC_ARGS": " ".join(salloc_cluster_args(cluster_config, workload_config)),
        # ruby's per-job /tmp is invisible to the Docker daemon; the workflow
        # sets this, and a run by hand has to as well.
        "SLURM_TMPDIR": env.get("SLURM_TMPDIR", ""),
    }
    return {k: v for k, v in values.items() if v}


REPRO_README = """\
# Reproduce `{WORKLOAD}` from CI run {CI_RUN_ID}

{CI_RUN_URL}

Everything the run needs is in this directory: the images' build context with
both RCCL builds (`overlay_ctx/rccl_libs` for the candidate,
`overlay_ctx/rccl_libs_baseline` for the baseline), the MAD model scripts
(`scripts/`), and one manifest per A/B phase with paths relative to this
directory. `repro.env` holds
the refs, image digests and cluster settings. The run's own numbers are in the
`madengine-results-*` artifact of the same CI run.

1. Unpack this directory on storage that every compute node sees, `cd` into it,
   and `source repro.env`. The artifact download drops execute bits, and the MAD
   scripts run each other directly: `find scripts -name '*.sh' -exec chmod +x {{}} +`
2. In a Python 3.10+ environment the nodes can also see (conda on shared storage):
   `pip install "git+$MADENGINE_REPO@$MADENGINE_REF"`
3. `export MAD_DOCKER_BUILDS=<shared dir>` and `chmod 0777` it: node 0 saves the
   image there for the others through `sudo docker`, which a root-squashed NFS
   maps to `nobody`.
4. `salloc -p "$REPRO_PARTITION" -N "$REPRO_NODES" --exclusive -t "$REPRO_TIME_LIMIT" $REPRO_SALLOC_ARGS`
   (unquoted: the cluster's QoS, account and GPU options, if it needs any),
   then inside it: `madengine run --manifest-file manifest.repro.json --live-output`
   madengine runs in place in the allocation; node 0 builds the image from
   `overlay_ctx/` and the other nodes load it.

- The baseline phase is `manifest.baseline.repro.json`. Run it from a second copy
  of this directory: each phase writes `perf.csv` and `slurm_output/` to its cwd.
- An sglang-disagg run also needs `mkdir -m 1777 -p slurm_output/run_logs` in
  each copy before `salloc`, and the weights under `/models` as the manifest
  mounts them.
- To shorten a Megatron run, add `"PRIMUS_TRAIN_ITERS": "15"` to both
  `context.docker_env_vars` and `deployment_config.env_vars`.
- `BASE_DIGEST` is what `BASE_IMAGE` pointed to when CI ran; both phases'
  images build from it.
"""


def write_repro_bundle(
    work_dir: Path,
    phase_dirs: dict[str, Path],
    workload_name: str,
    workload_config: dict,
    cluster_config: dict,
    nodes: int,
    rccl_fingerprint: dict,
    images: dict[str, str],
    base_digest: str,
    env: dict | None = None,
    baseline_fingerprint: dict | None = None,
) -> Path | None:
    """Write ``WORK_DIR/repro``: what a rerun by hand needs once WORK_DIR is gone.

    The CI manifests are left exactly as the run uses them; the bundle carries
    rewritten copies.

    Writes nothing when the phases bind-mount their RCCL from this host, as
    with --skip-overlay-build: the bundle carries neither those libraries nor
    a way to rewrite the mounts, so it could not reproduce the pair anywhere
    else. CI always builds the overlays; that mode is for local runs.
    """
    bundle = work_dir / REPRO_DIR
    if bundle.exists():
        shutil.rmtree(bundle)
    candidate = (phase_dirs[CANDIDATE] / "manifest.json").read_text()
    if re.search(r"-v \S+:\S+/librccl\.so", candidate):
        log.info("No repro bundle: the candidate bind-mounts its RCCL from this host")
        return None
    bundle.mkdir(parents=True)

    ctx = work_dir / OVERLAY_CTX
    if ctx.is_dir():
        copy_overlay_ctx(ctx, bundle / OVERLAY_CTX)
    if (work_dir / "scripts").is_dir():
        shutil.copytree(work_dir / "scripts", bundle / "scripts", symlinks=True)

    for phase, run_dir in phase_dirs.items():
        manifest = json.loads((run_dir / "manifest.json").read_text())
        (bundle / REPRO_MANIFESTS[phase]).write_text(
            json.dumps(repro_manifest(manifest, work_dir), indent=2) + "\n"
        )

    values = repro_env(
        workload_name, workload_config, cluster_config, nodes,
        rccl_fingerprint, images, base_digest,
        os.environ if env is None else env,
        baseline_fingerprint=baseline_fingerprint,
    )
    (bundle / "repro.env").write_text(
        "# Source before running; see REPRO.md.\n"
        + "".join(f"export {k}={shlex.quote(v)}\n" for k, v in values.items())
    )
    readme_values = {"CI_RUN_URL": "", "CI_RUN_ID": "(local run)", **values}
    (bundle / "REPRO.md").write_text(REPRO_README.format(**readme_values))
    log.info("Repro bundle written to: %s", bundle)
    return bundle


# The sglang launcher reaches every node at the address DNS gives its name and
# binds its barrier to the node's own one, so a stale record leaves rank 0
# waiting out BARRIER_TIMEOUT_SECONDS for a node that is up and never answers.
PREFLIGHT_DNS = """\
#!/bin/bash
h=$(hostname -s)
ip=$(getent ahostsv4 "$h" | awk 'NR==1 {print $1}')
if [ -n "$ip" ] && hostname -I | tr ' ' '\\n' | grep -qxF "$ip"; then
    echo "  ok   $h -> $ip"
else
    echo "  BAD  $h -> ${ip:-unresolved}, not an address of this node"
    exit 1
fi
"""

# sglang's nixl backend registers every KV-cache buffer with every RDMA NIC,
# and each bnxt_re registration needs physically contiguous host memory (an
# order-9 allocation). On a node whose RAM is nearly all page cache those fail
# -- "bnxt_re3: Failed to register user MR - rc = -12" in dmesg -- and the
# server that hits one dies at startup with NIXL_ERR_BACKEND. The nodes are
# held exclusively, so drop the clean page cache and compact before each phase.
# Best effort: without passwordless sudo the phase runs as before.
RELEASE_HOST_MEMORY = """\
#!/bin/bash
if sudo -n sh -c 'sync; echo 1 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory'; then
    echo "  ok   $(hostname -s) free=$(free -g | awk '/^Mem:/ {print $4}')G"
else
    echo "  skip $(hostname -s): no passwordless sudo"
fi
exit 0
"""

# Run on every node after both phases. Container output is root-owned, so the
# workspace is removed from inside a local image (never pulled); $1 is kept.
CLEANUP_IMAGES = """\
#!/bin/bash
helper="$1"; shift
if [ -n "${SLURM_JOB_ID}" ]; then
    for ws in "${SLURM_TMPDIR:-/tmp}"/madengine_job_"${SLURM_JOB_ID}"_* \\
              /tmp/madengine_job_"${SLURM_JOB_ID}"_*; do
        [ -d "$ws" ] || continue
        rm -rf "$ws" 2>/dev/null || sudo -n rm -rf "$ws" 2>/dev/null
        for image in "$helper" "$@"; do
            [ -e "$ws" ] || break
            [ -n "$image" ] || continue
            args=(run --rm --pull never -u 0 -v "$(dirname "$ws"):/w"
                  --entrypoint rm "$image" -rf "/w/$(basename "$ws")")
            docker "${args[@]}" >/dev/null 2>&1 \\
                || sudo -n docker "${args[@]}" >/dev/null 2>&1
        done
        if [ -e "$ws" ]; then
            echo "  could not remove $(hostname -s) $ws"
        else
            echo "  removed $(hostname -s) $ws"
        fi
    done
fi
for image in "$@"; do
    if docker image rm -f "$image" >/dev/null 2>&1 \\
        || sudo -n docker image rm -f "$image" >/dev/null 2>&1; then
        echo "  removed $(hostname -s) $image"
    fi
done
exit 0
"""


def _raise_on_term(signum, frame):  # noqa: ARG001 - signal handler signature
    """Make SIGTERM unwind the stack the way SIGINT already does."""
    raise KeyboardInterrupt(f"signal {signum}")


def run_ab_in_one_allocation(
    phases: list[tuple[str, Path]],
    work_dir: Path,
    nodes: int,
    workload_name: str,
    workload_config: dict,
    cluster_config: dict,
    timeout_minutes: int,
    built_images: list[str] | None = None,
) -> dict:
    """Run every phase back to back inside one SLURM allocation, on the same nodes.

    *built_images* are removed from every node afterwards (not on a timeout).

    Returns ``{"exit_codes": {phase: int}, "job_id": str, "nodelist": str}``.
    """
    alloc_info = work_dir / "allocation.txt"
    alloc_info.unlink(missing_ok=True)

    script_lines = [
        "#!/bin/bash",
        "# Generated by test_madengine.py. No `set -e`: a failed baseline must",
        "# still let the candidate run.",
        'echo "Allocation: job=${SLURM_JOB_ID} nodes=${SLURM_JOB_NODELIST}"',
        'printf "%s\\n%s\\n" "${SLURM_JOB_ID}" "${SLURM_JOB_NODELIST}" > '
        + shlex.quote(str(alloc_info)),
        "",
        # Every node must be able to reach the Docker daemon before either
        # phase starts. Not every node in this partition has it up, and the
        # failure is otherwise unrecognisable: the nodes that do have it start
        # their container and sit in the launcher's rendezvous until it times
        # out, so the log blames the distributed runtime --
        #
        #   F client.h:80] Terminating process because the JAX distributed
        #   service detected fatal errors ... DEADLINE_EXCEEDED
        #
        # -- on the healthy nodes, while the real message ("dial unix
        # /var/run/docker.sock: connect: no such file or directory") sits in a
        # different node's log. The wider the job, the likelier it is to catch
        # at least one such node.
        #
        # Try to start it, then check. Reported per node and failed fast, so
        # the allocation is released instead of burning its time limit.
        'echo "===== preflight: docker daemon on every allocated node ====="',
        'srun --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 '
        '--overlap bash -c \''
        'sudo -n systemctl start docker >/dev/null 2>&1; '
        'if docker info >/dev/null 2>&1 || sudo -n docker info >/dev/null 2>&1; then '
        'echo "  ok   $(hostname -s)"; '
        'else echo "  DOWN $(hostname -s)"; exit 1; fi\' || {',
        '  echo "::error::Docker is unreachable on at least one allocated '
        'node (see DOWN above). Releasing the allocation rather than letting '
        'the launcher time out."',
        "  exit 3",
        "}",
    ]
    if workload_config.get("family") == "sglang-disagg":
        dns_check = work_dir / "ab" / "preflight_dns.sh"
        dns_check.parent.mkdir(parents=True, exist_ok=True)
        dns_check.write_text(PREFLIGHT_DNS)
        script_lines += [
            'echo "===== preflight: every node resolves to an address it owns ====="',
            'srun --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 '
            f"--overlap bash {shlex.quote(str(dns_check))} || {{",
            '  echo "::error::At least one allocated node resolves to an address '
            'it does not have (see BAD above); the sglang barrier would wait for '
            'it until timeout. Exclude it via MADENGINE_SLURM_EXCLUDE."',
            "  exit 3",
            "}",
        ]
        release_memory = work_dir / "ab" / "release_host_memory.sh"
        release_memory.write_text(RELEASE_HOST_MEMORY)
    for phase, run_dir in phases:
        script_lines += ["", f'echo "===== phase: {phase} ====="']
        if workload_config.get("family") == "sglang-disagg":
            script_lines.append(
                'srun --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 '
                f"--overlap bash {shlex.quote(str(release_memory))}"
            )
        script_lines += [
            f"cd {shlex.quote(str(run_dir))} || exit 1",
            "madengine run -m manifest.json -o perf.csv --live-output --verbose",
            "echo $? > " + shlex.quote(str(run_dir / "exit_code")),
        ]
    cleanup = work_dir / "ab" / "cleanup_images.sh"
    cleanup.parent.mkdir(parents=True, exist_ok=True)
    cleanup.write_text(CLEANUP_IMAGES)
    script_lines += [
        "",
        'echo "===== cleanup: this run\'s workspaces and images on every node ====="',
        'srun --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 '
        f"--overlap bash {shlex.quote(str(cleanup))} "
        + " ".join(
            shlex.quote(i) for i in [workload_config["base_image"], *(built_images or [])]
        )
        + " || true",
    ]

    script_path = work_dir / "ab" / "run_phases.sh"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text("\n".join(script_lines) + "\n")

    # Unique per run, because cancelling by name is the only way to reach a
    # request that is still queued: it has no job id in allocation.txt yet,
    # and SIGKILL, which salloc cannot handle, leaves it queued to start later
    # with nothing attached (InactiveLimit is 0 on ruby). Recorded before
    # salloc starts so the workflow's release step can read it too.
    run_tag = (
        f"{os.environ['GITHUB_RUN_ID']}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}"
        if os.environ.get("GITHUB_RUN_ID") else f"local-{os.getpid()}"
    )
    job_name = f"rccl-ab-{workload_name}-{run_tag}"
    (work_dir / "allocation.name").write_text(job_name + "\n")

    # SPUR's salloc has no --ntasks-per-node (it starts one task per node
    # anyway), binds no GPUs unless asked to, and takes no command: it runs
    # what its shell reads on stdin.
    spur = cluster_config.get("scheduler") == "spur"
    cmd = ["salloc", "--nodes", str(nodes)]
    if not spur:
        cmd += ["--ntasks-per-node", "1"]
    cmd += [
        "--exclusive",
        "--partition",
        cluster_config.get("slurm_partition", workload_config["slurm_partition"]),
        "--time", workload_config["time_limit"],
        "--job-name", job_name,
    ]
    cmd += salloc_cluster_args(cluster_config, workload_config)
    # Set from a repository variable by the workflow: the nodes to avoid are
    # the cluster's business and their names do not belong in this file.
    exclude = os.environ.get("MADENGINE_SLURM_EXCLUDE", "").strip()
    if exclude:
        if not re.fullmatch(r"[A-Za-z0-9_.,\[\]-]+", exclude):
            raise RuntimeError(
                f"MADENGINE_SLURM_EXCLUDE is not a SLURM hostlist: {exclude!r}"
            )
        cmd += ["--exclude", exclude]
    shell_input = None
    if spur:
        shell_input = f"exec bash {shlex.quote(str(script_path))}\n"
    else:
        cmd += ["bash", str(script_path)]

    log.info("Running: %s", " ".join(cmd))
    if shell_input:
        log.info("  its shell reads: %s", shell_input.strip())
    log.info("Phases: %s", ", ".join(p for p, _ in phases))
    log.info("Timeout: %d minutes (includes time spent queueing)", timeout_minutes)

    # Pre-warm the bytecode cache: madengine runs `madengine --version` itself,
    # and a cold import of its dependencies off NFS is slow.
    try:
        subprocess.run(["madengine", "--version"], capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        log.warning("madengine --version pre-warm timed out (non-fatal)")
    except Exception:
        pass

    env = os.environ.copy()
    docker_builds_dir = work_dir / "docker_builds"
    docker_builds_dir.mkdir(exist_ok=True)
    env["MAD_DOCKER_BUILDS"] = str(docker_builds_dir)

    # Own process group: killing salloc alone leaves run_phases.sh and its
    # madengine/srun children running on the allocation.
    proc = subprocess.Popen(cmd, cwd=work_dir, env=env, start_new_session=True,
                            stdin=subprocess.PIPE if shell_input else None, text=True)
    if shell_input:
        proc.stdin.write(shell_input)
        proc.stdin.close()
    setup_report.tests_started()

    def release_allocation(reason: str) -> None:
        """Give the nodes back: cancel the job, then kill the whole group.

        The group is in a session of its own, so nothing the caller is killed
        by reaches it. Whatever ends this function has to do it explicitly or
        the allocation keeps the nodes until its own --time expires -- four
        exclusive ones for five hours, in the 405B case.
        """
        log.error("Releasing the allocation: %s", reason)
        try:
            # By name, not by the id in allocation.txt: the name also reaches
            # a request that is still queued, which has no id there yet.
            # --user rather than --me, which SPUR's scancel lacks.
            user = pwd.getpwuid(os.getuid()).pw_name
            try:
                subprocess.run(["scancel", "--user", user, "--name", job_name], timeout=60)
            except (OSError, subprocess.SubprocessError) as exc:
                log.warning("scancel --name %s failed: %s", job_name, exc)
        finally:
            # A second signal during scancel raises out of this function; the
            # group must still be killed and reaped.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    # Actions cancels a run with SIGINT and escalates to SIGTERM. SIGINT
    # already arrives as KeyboardInterrupt, but SIGTERM ends the interpreter
    # without unwinding, so neither `except` nor `finally` would run: turn it
    # into the same exception. SIGKILL, which follows, cannot be caught at
    # all -- the allocation's own --time is the only backstop left for it.
    previous_term = signal.signal(signal.SIGTERM, _raise_on_term)
    try:
        proc.wait(timeout=timeout_minutes * 60)
    except subprocess.TimeoutExpired:
        release_allocation(f"timed out after {timeout_minutes} minutes")
    except BaseException:
        release_allocation("the driver was interrupted")
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_term)

    exit_codes = {}
    for phase, run_dir in phases:
        marker = run_dir / "exit_code"
        try:
            exit_codes[phase] = int(marker.read_text().strip())
        except (OSError, ValueError):
            # No marker means the phase never ran: salloc never got the nodes,
            # or the timeout above cut it short.
            log.error("Phase %s produced no exit code — it did not run", phase)
            exit_codes[phase] = 124
        else:
            log.info("Phase %s exit code: %d", phase, exit_codes[phase])

    job_id, granted_nodes = "", ""
    try:
        job_id, granted_nodes = alloc_info.read_text().splitlines()[:2]
    except (OSError, ValueError):
        log.warning("Could not read allocation details from %s", alloc_info)
    else:
        log.info("Allocation: job=%s nodes=%s", job_id, granted_nodes)

    return {"exit_codes": exit_codes, "job_id": job_id, "nodelist": granted_nodes}


def parse_perf_results(work_dir: Path) -> list[dict]:
    """Parse madengine performance results.

    Prefers ``perf_entry_super.json`` (31 fixed columns, per-precision rows
    with ``multi_results``).  Falls back to ``perf.csv`` (variable-width,
    long-format).  Returns a list of result dicts — one per row.
    """
    super_json = work_dir / "perf_entry_super.json"
    if super_json.exists():
        try:
            entries = json.loads(super_json.read_text())
            if entries:
                log.info("Parsed %d result(s) from perf_entry_super.json", len(entries))
                for e in entries:
                    log.info("  model=%s perf=%s metric=%s status=%s precision=%s",
                             e.get("model"), e.get("performance"),
                             e.get("metric"), e.get("status"),
                             e.get("training_precision"))
                return entries
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("Could not parse %s: %s", super_json, exc)

    csv_path = work_dir / "perf.csv"
    if csv_path.exists():
        rows = []
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                log.info("perf.csv row: %s", dict(row))
                rows.append(dict(row))
        if rows:
            log.info("Parsed %d row(s) from perf.csv", len(rows))
            return rows

    log.warning("No perf results found in %s", work_dir)
    return []


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_ITER_RE = re.compile(
    r"iteration\s+(?P<iter>\d+)/\s*(?P<total>\d+)"
    r".*throughput per GPU \(TFLOP/s/GPU\):\s*[\d.]+/(?P<tflops_avg>[\d.]+)"
    r".*tokens per GPU \(tokens/s/GPU\):\s*[\d.]+/(?P<tps_avg>[\d.]+)"
)
_RUN_HEADER_RE = re.compile(r"Running:\s+(.+)\s+-\s+(\w+)\s+-\s+(\w+)\s*$")


def parse_live_log_metrics(work_dir: Path) -> list[dict]:
    """Parse madengine live logs for training metrics.

    Detects multiple runs within a single log (e.g. BF16 then FP8) by
    watching for "Running: Model - Precision - Mode" header lines.

    Returns a list of run dicts with keys:
      model, precision, mode, iter, total, tflops_avg,
      tokens_per_second_per_gpu, completed, log_file
    """
    logs = sorted(work_dir.glob("*.run.live.log"))
    if not logs:
        return []

    runs = []
    for log_path in logs:
        current = None
        with open(log_path) as f:
            for raw_line in f:
                line = _ANSI_RE.sub("", raw_line)

                hdr = _RUN_HEADER_RE.search(line)
                if hdr:
                    if current:
                        current.setdefault("iter", 0)
                        current.setdefault("total", 0)
                        current["completed"] = (
                            current["iter"] > 0
                            and current["iter"] == current["total"]
                        )
                        runs.append(current)
                    current = {
                        "model": hdr.group(1).strip(),
                        "precision": hdr.group(2),
                        "mode": hdr.group(3),
                        "log_file": str(log_path),
                    }
                    continue

                m = _ITER_RE.search(line)
                if m:
                    if current is None:
                        current = {"log_file": str(log_path)}
                    current.update({
                        "iter": int(m.group("iter")),
                        "total": int(m.group("total")),
                        "tflops_avg": float(m.group("tflops_avg")),
                        "tokens_per_second_per_gpu": float(m.group("tps_avg")),
                    })

        if current:
            current.setdefault("iter", 0)
            current.setdefault("total", 0)
            current["completed"] = (
                current["iter"] > 0
                and current["iter"] == current["total"]
            )
            runs.append(current)

    return runs


_SWEEP_POINT_RE = re.compile(r"_(isl\d+_osl\d+_con\d+)$")


def _row_precision(row: dict) -> str:
    """The key a result row is paired on: its precision, or its sweep point.

    An inference sweep has no precision; its rows are named
    ``<model>_<xPyD>_isl<I>_osl<O>_con<C>``, and the point is what the two
    phases have in common.
    """
    precision = (row.get("training_precision")
                 or row.get("multi_results", {}).get("precision", ""))
    if precision:
        return precision
    point = _SWEEP_POINT_RE.search(row.get("model", ""))
    return point.group(1) if point else ""


def _usable_metric(val: float) -> bool:
    """Whether a throughput can be scored; NaN would pass any threshold."""
    return math.isfinite(val) and val > 0


def collect_phase_results(
    run_dir: Path,
    metric_key: str,
    extra_aliases: set[str] | None = None,
    extra_tflops_aliases: set[str] | None = None,
    only: list[str] | None = None,
) -> list[dict]:
    """Per-precision metrics for one phase: structured output, else the live log.

    *only* keeps the rows of those precisions (sweep points) and drops the rest.
    """
    perf_results = parse_perf_results(run_dir)
    results: list[dict] = []

    if perf_results:
        # perf_entry_super.json rows are long-format: metric name is a
        # value in the ``metric`` column, performance in ``performance``.
        # Filter to the configured metric_key (or its madengine alias)
        # and key by precision.
        accepted_metrics = set(_METRIC_ALIASES.get(metric_key, {metric_key}))
        # Per-workload, deliberately not merged into _METRIC_ALIASES: the
        # MaxText extractor emits `tok_per_s_per_gpu`, already an average of
        # the last 10 steps, while Megatron emits a per-iteration
        # `tok_per_s_per_gpu` and an averaged `tok_per_s_per_gpu_avg`. Putting
        # the un-suffixed name back in the global table would silently score
        # Llama-3.1-70B on its final iteration again.
        if extra_aliases:
            accepted_metrics |= set(extra_aliases)
        for row in perf_results:
            if row.get("metric") not in accepted_metrics:
                continue
            perf_val = row.get("performance", "")
            precision = _row_precision(row)
            if only is not None and precision not in only:
                continue
            row_status = row.get("status", "")
            if not perf_val:
                continue
            try:
                val = float(perf_val)
            except (ValueError, TypeError):
                continue
            if not _usable_metric(val):
                log.warning("Ignoring structured result: %s %s = %r",
                            precision, metric_key, val)
                continue
            results.append({
                "precision": precision,
                "metric_value": val,
                "status": ("pass" if row_status.upper() in ("", "PASS", "SUCCESS")
                           else "fail"),
                "source": "structured",
            })
            log.info("Structured result: %s %s = %.1f (status=%s)",
                     precision, metric_key, val, row_status)

        # Attach TFLOPS from companion rows, keyed by precision. Same
        # per-workload widening as the throughput metric above, and for the
        # same reason: this extractor writes `TFLOPS_per_gpu` where Megatron
        # writes `TFLOPS_per_gpu_avg`, so without it every MaxText row records
        # a null and the report simply omits TFLOPS.
        accepted_tflops = set(_TFLOPS_METRICS) | set(extra_tflops_aliases or ())
        tflops_by_precision: dict[str, float] = {}
        for row in perf_results:
            if row.get("metric") not in accepted_tflops:
                continue
            prec = _row_precision(row)
            try:
                tflops_by_precision[prec] = float(row["performance"])
            except (KeyError, ValueError, TypeError):
                pass
        for pr in results:
            if "tflops_avg" not in pr:
                pr["tflops_avg"] = tflops_by_precision.get(pr["precision"])

    if not results:
        for run in parse_live_log_metrics(run_dir):
            val = run.get("tokens_per_second_per_gpu")
            if val is None:
                continue
            if not _usable_metric(val):
                log.warning("Ignoring live-log result: %s = %r",
                            run.get("precision"), val)
                continue
            results.append({
                "precision": run.get("precision"),
                "metric_value": val,
                "tflops_avg": run.get("tflops_avg"),
                "status": "pass" if run.get("completed", False) else "fail",
                "source": "live_log",
                "iter": run.get("iter", 0),
                "total": run.get("total", 0),
                "log_file": run.get("log_file"),
            })
            log.info("Live-log result: %s = %.1f (completed=%s)",
                     run.get("precision"), val, run.get("completed"))

    return results


def is_correctness(workload_config: dict) -> bool:
    """Whether this workload reports a verdict instead of a throughput ratio."""
    return workload_config.get("type") == CORRECTNESS


# What the launcher writes into the results CSV, and what a pass looks like there.
VERDICT_METRIC = "verdict"
VERDICT_PASS = "SUCCESS"


def collect_verdict(run_dir: Path) -> dict:
    """The verdict row of a correctness phase: ``{"status", "message", "source"}``.

    Read from the results CSV the card wrote, which for a self-managed card is the full
    perf schema rather than a narrow one madengine merged. Falling back to the driver log
    matters because a card that died before writing the CSV still said why in its stdout,
    and a run reported as "no results" sends the reader to the wrong place.
    """
    for row in parse_perf_results(run_dir):
        if row.get("metric") != VERDICT_METRIC:
            continue
        status = str(row.get("status", "")).upper()
        return {
            "status": "pass" if status == VERDICT_PASS else "fail",
            "message": str(row.get("message", "")).strip(),
            "source": "structured",
        }

    log_file = run_dir / "m2n_vllm_driver.log"
    text = log_file.read_text(errors="replace") if log_file.is_file() else ""
    if text:
        failures = [
            line.strip()
            for line in text.splitlines()
            if line.lstrip().startswith(("FAIL ", "RESULT FAIL"))
        ]
        passed = any(line.startswith("RESULT PASS") for line in text.splitlines())
        return {
            "status": "pass" if passed and not failures else "fail",
            "message": failures[0] if failures else "",
            "source": "driver_log",
        }
    return {"status": "fail", "message": "the workload wrote no result", "source": "none"}


_SERVER_READY_RE = re.compile(r"^\[driver\] server ready in (\d+)s", re.MULTILINE)
_ROUND_SYNC_RE = re.compile(
    r"^\[trainer\] round (\d+): weights x[\d.]+, sync ([\d.]+)s,", re.MULTILINE)
_ROUND_PUSH_RE = re.compile(
    r"^\[trainer\] round (\d+): pushed (\d+) bytes in ([\d.]+) s,", re.MULTILINE)


def collect_weight_sync(run_dir: Path) -> dict:
    """Server start-up and per-round sync figures from a correctness phase's driver log.

    Returns ``{"server_ready_s", "rounds": [{"round", "seconds", "bytes"}]}``. A figure
    the log does not carry is None, for the summary to report as missing; none of it
    feeds the verdict. A round's ``pushed`` line, when the trainer printed one, gives
    the more precise time; older trainers print only the ``sync`` one.
    """
    log_file = run_dir / "m2n_vllm_driver.log"
    text = log_file.read_text(errors="replace") if log_file.is_file() else ""
    rounds: dict[int, dict] = {}
    for m in _ROUND_SYNC_RE.finditer(text):
        rounds.setdefault(int(m[1]), {"seconds": float(m[2]), "bytes": None})
    for m in _ROUND_PUSH_RE.finditer(text):
        rounds[int(m[1])] = {"seconds": float(m[3]), "bytes": int(m[2])}
    ready = _SERVER_READY_RE.search(text)
    return {
        "server_ready_s": int(ready[1]) if ready else None,
        "rounds": [{"round": r, **v} for r, v in sorted(rounds.items())],
    }


def correctness_report_lines(verdict: dict, weight_sync: dict,
                             gate_failures: list[str] | None = None) -> list[str]:
    """The verdict and weight-sync block of a correctness workload's summary.

    *gate_failures* are the reasons the gate failed besides the driver's own verdict,
    such as an RCCL that was not the one under test; the driver can pass while they
    fail the run.
    """
    message = verdict.get("message") or (
        "greedy tokens restored on every prompt" if verdict.get("status") == "pass"
        else "no reason given")
    driver_ok = verdict.get("status") == "pass"
    ready = weight_sync.get("server_ready_s")
    gate = ("PASS" if driver_ok and not gate_failures
            else "FAIL -- " + "; ".join(gate_failures) if gate_failures
            else "FAIL -- the driver's verdict")
    lines = [
        "A pass/fail check with no baseline. GB/s is the effective end-to-end",
        "weight-sync rate: bytes the trainer ranks pushed over the time of the whole",
        "sync, HTTP control calls included. It is not link bandwidth.",
        "",
        f"Gate:            {gate}",
        f"Driver verdict:  {'PASS' if driver_ok else 'FAIL'} -- {message}",
        "Server startup:  " + (f"{ready} s" if ready is not None
                               else "not in the driver log"),
    ]
    rounds = weight_sync.get("rounds") or []
    if not rounds:
        lines.append("Weight sync:     no round figures in the driver log")
    for r in rounds:
        seconds, sent = r["seconds"], r["bytes"]
        if sent is None:
            pushed = "bytes not in the driver log, GB/s not available"
        else:
            rate = f"{sent / seconds / 1e9:.2f} GB/s" if seconds > 0 else "GB/s not available"
            pushed = f"{sent:,} bytes ({sent / 1e9:.2f} GB), {rate}"
        lines.append(f"Round {r['round']}:         sync {seconds:g} s, {pushed}")
    return lines


def check_ab_regression(
    baseline: float,
    candidate: float,
    workload_type: str,
) -> tuple[bool, str]:
    """Score the candidate against the baseline measured on the same nodes.

    Returns (is_regression, message).
    """
    if baseline <= 0:
        return False, "Baseline is not a positive number — cannot compare"

    threshold = (
        REGRESSION_THRESHOLD_TRAINING
        if workload_type == "training"
        else REGRESSION_THRESHOLD_INFERENCE
    )
    ratio = candidate / baseline
    msg = (
        f"candidate {candidate:.1f} vs baseline {baseline:.1f} = "
        f"{ratio:.4f} ({ratio - 1:+.1%}), threshold: -{threshold:.0%}"
    )

    # Not `ratio - 1 < -threshold`: the subtraction rounds, so a loss of
    # exactly the threshold failed for some inputs and passed for others.
    if ratio < 1 - threshold:
        return True, f"REGRESSION DETECTED — {msg}"

    return False, f"No regression — {msg}"


# The scheduled producer of the RCCL builds, and the weekday its weekly run
# falls on (plan_rccl_ci.py sets test_scope=all on Saturdays, UTC).
CI_WORKFLOW = "therock-rccl-ci.yml"
CI_BRANCH = "develop"
WEEKLY_WEEKDAY = 5


def _github_json(path: str, env: dict, timeout: int = 30) -> dict:
    """GET *path* from the Actions API of this repository."""
    request = urllib.request.Request(
        f"{env.get('GITHUB_API_URL', 'https://api.github.com')}"
        f"/repos/{env['GITHUB_REPOSITORY']}{path}",
        headers={"Accept": "application/vnd.github+json",
                 **({"Authorization": f"Bearer {env['GITHUB_TOKEN']}"}
                    if env.get("GITHUB_TOKEN") else {})},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def artifact_build(build: str, env: dict | None = None) -> dict:
    """``{"event", "sha", "created_at"}`` of the run that built *build*'s RCCL.

    A run testing its own build knows the first two already. Anything else
    asks the Actions API; a lookup that fails leaves the fields empty.
    """
    env = os.environ if env is None else env
    if build and build == env.get("GITHUB_RUN_ID"):
        known = {"event": env.get("GITHUB_EVENT_NAME", ""), "sha": env.get("GITHUB_SHA", "")}
    else:
        known = {"event": "", "sha": ""}
    # A release or nightly (fetch_rccl_build.py) was not built by a run.
    if not (build.isdigit() and env.get("GITHUB_REPOSITORY")):
        return {**known, "created_at": ""}
    try:
        run = _github_json(f"/actions/runs/{build}", env)
    except (OSError, ValueError) as exc:
        log.warning("Could not look up run %s: %s", build, exc)
        return {**known, "created_at": ""}
    return {"event": run.get("event", ""), "sha": run.get("head_sha", ""),
            "created_at": run.get("created_at", "")}


def rccl_artifact_url(build: str, gpu_target: str, repo: str) -> str:
    """Where TheRock keeps *build*'s RCCL runtime for *gpu_target*."""
    return (f"https://{THEROCK_ARTIFACT_BUCKET}.s3.amazonaws.com/"
            f"{repo.replace('/', '-')}/{build}-linux/rccl_lib_{gpu_target}.tar.zst")


def rccl_artifact_exists(build: str, gpu_target: str, repo: str, timeout: int = 30) -> bool:
    return fetch_rccl_build.url_exists(rccl_artifact_url(build, gpu_target, repo), timeout)


def previous_scheduled_build(
    candidate: str,
    schedule: str,
    gpu_target: str,
    env: dict | None = None,
) -> str | None:
    """The newest scheduled CI build of *schedule* older than *candidate*.

    Nightly means the previous scheduled run, weekly the previous Saturday's.
    Runs whose RCCL is not in the bucket are skipped; whether a run passed
    does not matter.
    """
    env = os.environ if env is None else env
    query = {"event": "schedule", "branch": CI_BRANCH, "per_page": "100"}
    if candidate:
        # Without it the newest scheduled build would win, newer than an
        # older candidate a dispatch names, and the ratio would run backwards.
        created = artifact_build(candidate, env)["created_at"]
        if not created:
            raise RuntimeError(f"could not tell when candidate build {candidate} ran")
        query["created"] = f"<{created}"
    runs = _github_json(
        f"/actions/workflows/{CI_WORKFLOW}/runs?{urllib.parse.urlencode(query)}", env,
    ).get("workflow_runs", [])
    for run in sorted(runs, key=lambda r: r["created_at"], reverse=True):
        build = str(run["id"])
        if build == candidate:
            continue
        started = datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
        if schedule == "weekly" and started.weekday() != WEEKLY_WEEKDAY:
            continue
        if rccl_artifact_exists(build, gpu_target, env["GITHUB_REPOSITORY"]):
            return build
        log.info("Scheduled build %s has no rccl_lib_%s in the bucket; skipping",
                 build, gpu_target)
    return None


def append_result(
    results_dir: Path,
    workload_name: str,
    scale: str,
    metric_value: float | None,
    status: str,
    rccl_commit: str,
    extra: dict | None = None,
    precision: str | None = None,
    tflops: float | None = None,
    tokens_per_sec: float | None = None,
) -> None:
    """Append a result entry to the JSONL datastore."""
    results_dir.mkdir(parents=True, exist_ok=True)
    datastore = results_dir / PERF_DATASTORE

    entry = {
        "run_id": os.environ.get("GITHUB_RUN_ID", "local"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "commit": rccl_commit,
        "workload": workload_name,
        "scale": scale,
        "precision": precision,
        "tflops_per_gpu": tflops,
        "tokens_per_sec_per_gpu": tokens_per_sec,
        "metric_value": metric_value,
        "status": status,
    }
    if extra:
        entry.update(extra)

    # Matrix legs append in parallel on a shared filesystem.
    with open(datastore, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(entry) + "\n")
    log.info("Result appended to %s", datastore)

    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)


def metrics_prove_completion(family: str, phase_results: dict) -> bool:
    """Whether the phases' results show training that ran to completion.

    madengine can report failure (exit code 3) when its perf collector can't
    parse the output format, even though training ran to completion; passing
    rows with metrics from every phase then outweigh its exit code. Not for
    MaxText: its wrapper parses a crashed run's partial steps too and exits
    with the training's own code, so metrics do not prove completion. Nor for
    sglang-disagg: MAD's benchmark keeps the points of the iterations that
    finished when a later one fails, and its parser marks them SUCCESS.
    """
    if family in ("maxtext", "sglang-disagg") or not phase_results:
        return False
    rows = [r for phase_rows in phase_results.values() for r in phase_rows]
    return (
        all(phase_results.values())
        and all(r["status"] == "pass" for r in rows)
        and all(r.get("metric_value") is not None for r in rows)
    )


def pair_by_precision(
    baseline_results: list[dict],
    candidate_results: list[dict],
    expected: list[str] | None = None,
) -> list[dict]:
    """Join the two phases into one comparison row per precision.

    A precision missing from a phase, or *expected* but absent from both, keeps
    a row with None so the gate fails instead of skipping it.
    """
    comparisons: dict[str, dict] = {
        precision: {"precision": precision, BASELINE: None, CANDIDATE: None}
        for precision in expected or []
    }
    for phase, rows in ((BASELINE, baseline_results), (CANDIDATE, candidate_results)):
        for row in rows:
            precision = row.get("precision") or ""
            entry = comparisons.setdefault(
                precision,
                {"precision": precision, BASELINE: None, CANDIDATE: None},
            )
            entry[phase] = row

    for entry in comparisons.values():
        base, cand = entry[BASELINE], entry[CANDIDATE]
        entry["ratio"] = None
        if base and cand:
            base_val, cand_val = base.get("metric_value"), cand.get("metric_value")
            if base_val and cand_val:
                entry["ratio"] = cand_val / base_val

    return [comparisons[p] for p in sorted(comparisons)]


def score_comparisons(
    comparisons: list[dict],
    workload_type: str,
    report_only: bool = False,
) -> tuple[list[str], bool]:
    """One regression line per precision, and whether they fail the run.

    A missing side always fails; a regression does not when *report_only*.
    """
    msgs = []
    failed = False
    for c in comparisons:
        prec = c["precision"] or "?"
        base, cand = c[BASELINE], c[CANDIDATE]
        if c["ratio"] is None:
            # A missing side is a job failure, not evidence about RCCL.
            msgs.append(
                f"[{prec}] no comparison — baseline={_format_phase(base)}, "
                f"candidate={_format_phase(cand)}"
            )
            log.error("No comparison possible for %s", prec)
            failed = True
            continue
        reg, msg = check_ab_regression(
            base["metric_value"], cand["metric_value"], workload_type,
        )
        msgs.append(f"[{prec}] {msg}")
        if reg:
            log.warning(msg)
            failed = failed or not report_only
        else:
            log.info(msg)

    if not comparisons:
        msgs.append("no metrics from either phase — nothing to compare")
        failed = True
    return msgs, failed


def _format_phase(row: dict | None) -> str:
    """One side of a comparison line, or why it is absent."""
    if not row:
        return "missing"
    val = row.get("metric_value")
    if val is None:
        return "no metric"
    tflops = row.get("tflops_avg")
    suffix = f" ({tflops:.1f} TFLOP/s/GPU)" if tflops else ""
    return f"{val:.1f}{suffix} [{row['status']}]"


def generate_summary_report(
    workload_name: str,
    scale: str,
    exit_code: int,
    regression_msg: str,
    rccl_commit: str,
    cluster: str,
    comparisons: list[dict] | None = None,
    nodelist: str = "",
    job_id: str = "",
    phase_rccl: dict[str, str] | None = None,
    unit: str = "tok/s/GPU",
    builds: dict[str, str] | None = None,
    report_only: bool = False,
    correctness: list[str] | None = None,
) -> str:
    """Generate a plain-text summary report.

    *correctness* is a correctness workload's own block (correctness_report_lines()). It
    replaces the baseline, throughput and regression parts, which an A/B run alone has.
    """
    status = "PASSED" if exit_code == 0 else "FAILED"
    if report_only:
        status += " (report only: a regression does not fail the run)"
    phase_rccl = phase_rccl or {}
    builds = builds or {}

    def build_label(build: str) -> str:
        return f"CI build {build}" if build.isdigit() else build

    lines = [
        "RCCL MADEngine Workload Test Report",
        "=" * 40,
        f"Status:     {status}",
        f"Date:       {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        f"Workload:   {workload_name}",
        f"Scale:      {scale}",
        f"Cluster:    {cluster}",
    ]
    candidate_line = (
        f"Candidate:  RCCL {phase_rccl.get(CANDIDATE) or 'unknown'} "
        f"({build_label(builds.get(CANDIDATE) or rccl_commit)})")
    nodes_line = f"Nodes:      {nodelist or 'unknown'} (job {job_id or 'unknown'})"
    if correctness is not None:
        lines += [candidate_line, nodes_line, "", *correctness, ""]
    else:
        lines += [
            f"Baseline:   RCCL {phase_rccl.get(BASELINE) or 'unknown'} "
            f"({build_label(builds.get(BASELINE) or 'unknown')})",
            candidate_line,
            nodes_line,
            "",
            "Both numbers below were measured on those same nodes, back to back,",
            "inside one allocation, with the two builds' RCCL laid over the",
            f"same base image. Throughput in {unit}.",
            "",
        ]

    if correctness is None:
        if comparisons:
            for c in comparisons:
                ratio = c.get("ratio")
                ratio_s = f"{ratio:.4f} ({ratio - 1:+.1%})" if ratio else "N/A"
                lines.append(f"{c['precision'] or '?':>5}:  ratio {ratio_s}")
                lines.append(f"        baseline  {_format_phase(c[BASELINE])}")
                lines.append(f"        candidate {_format_phase(c[CANDIDATE])}")
        else:
            lines.append("Throughput: N/A (workload did not produce metrics)")

        lines.append("")
        lines.append("Regression:")
        lines.extend(f"  {line}" for line in regression_msg.splitlines())
        lines.append("")

    run_url = os.environ.get("GITHUB_SERVER_URL", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if run_url and repo and run_id:
        lines.append(f"CI run: {run_url}/{repo}/actions/runs/{run_id}")

    return "\n".join(lines)


def baseline_source(env: dict | None = None) -> str:
    """The published build this run's baseline is, as a fetch_rccl_build spec, or ''.

    BASELINE_ARTIFACT_RUN_ID carries one in place of a run ID. Raises
    RuntimeError on a spec fetch_rccl_build.py does not take.
    """
    env = os.environ if env is None else env
    chosen = env.get("BASELINE_ARTIFACT_RUN_ID", "").strip()
    if ":" not in chosen:
        return ""
    try:
        fetch_rccl_build.parse_source(chosen)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    return chosen


def resolve_baseline(
    workload_name: str,
    gpu_target: str,
    env: dict | None = None,
) -> str:
    """This run's baseline build: the dispatcher's, else previous_scheduled_build()'s.

    Raises RuntimeError when there is neither.
    """
    env = os.environ if env is None else env
    chosen = env.get("BASELINE_ARTIFACT_RUN_ID", "").strip()
    if chosen:
        if not chosen.isdigit():
            raise RuntimeError(
                f"baseline_artifact_run_id must be a run ID, got {chosen!r}")
        log.info("Baseline build %s, as dispatched", chosen)
        return chosen
    schedule = WORKLOAD_CONFIGS[workload_name]["schedule"]
    candidate = env.get("ARTIFACT_RUN_ID", "")
    try:
        build = previous_scheduled_build(candidate, schedule, gpu_target, env)
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"could not look up the scheduled CI builds: {exc}") from exc
    if build is None:
        raise RuntimeError(
            f"no {schedule} CI build before {candidate or 'now'} has its RCCL in "
            f"the bucket; dispatch with baseline_artifact_run_id"
        )
    log.info("Baseline build %s: the %s build before %s", build, schedule,
             candidate or "now")
    return build


def report_subject(args: argparse.Namespace) -> str:
    """Subject prefix of this run's reports; two clusters run the same workload."""
    return f"RCCL MADEngine {args.workload} on {args.cluster}"


def leg_artifacts_dir(results_dir: Path, run_id: str, workload: str, phase: str) -> Path:
    """Where one phase of this leg keeps its perf files."""
    # Matrix legs share GITHUB_RUN_ID, so the workload keeps them apart,
    # and RUN_LABEL legs of one workload.
    run_label = os.environ.get("RUN_LABEL", "")
    leg = f"{workload}-{run_label}" if run_label else workload
    return results_dir / "runs" / run_id / leg / phase


def send_report(args: argparse.Namespace, report: str, exit_code: int) -> None:
    """Send *report* to the email and Teams channel the run was given."""
    status = "PASSED" if exit_code == 0 else "FAILED"
    subject_prefix = report_subject(args)
    if args.notify_email:
        send_email_report(report, args.notify_email, status,
                          subject_prefix=subject_prefix)
    if args.teams_webhook:
        send_teams_webhook(report, args.teams_webhook, status,
                           subject_prefix=subject_prefix)


def fail_before_run(args: argparse.Namespace, scale: str, reason: str) -> NoReturn:
    """Exit 1 for a run stopped before its phases, reporting it like one that ran.

    A scheduled night that fails here still sends its report.
    """
    log.error("%s", reason)
    report = generate_summary_report(
        args.workload, scale, 1, f"not run: {reason}", "", args.cluster,
        builds={CANDIDATE: os.environ.get("ARTIFACT_RUN_ID", ""),
                BASELINE: os.environ.get("BASELINE_ARTIFACT_RUN_ID", "")
                or os.environ.get("BASELINE_RCCL_SOURCE", "")},
    )
    log.info("\n%s", report)
    write_github_summary(report)
    set_github_output("madengine_status", "fail")
    send_report(args, report, 1)
    setup_report.failure_reported()
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        help="RCCL artifacts of the CI build under test (the candidate)",
    )
    parser.add_argument(
        "--baseline-artifact-dir",
        type=Path,
        help="RCCL artifacts of the reference CI build (the baseline)",
    )
    parser.add_argument(
        "--resolve-baseline",
        action="store_true",
        help="Print the baseline build as artifact_run_id=<id> and "
             "rccl_source=<spec>, for $GITHUB_OUTPUT, and exit. "
             "BASELINE_ARTIFACT_RUN_ID, when set, is taken as is: a run ID, "
             "or a fetch_rccl_build.py spec of a published build; otherwise "
             "the previous scheduled build of the workload's schedule.",
    )
    parser.add_argument(
        "--workload",
        type=str,
        required=True,
        choices=list(WORKLOAD_CONFIGS.keys()),
        help="Workload to run",
    )
    parser.add_argument(
        "--cluster",
        type=str,
        required=True,
        choices=list(CLUSTER_CONFIGS.keys()),
        help="Target cluster",
    )
    parser.add_argument(
        "--nodes",
        type=int,
        default=2,
        help="Number of nodes to allocate (default: 2)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory for JSONL datastore and run artifacts (default: cluster-specific path)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working directory for madengine install, overlay build, etc.",
    )
    parser.add_argument(
        "--timeout-minutes",
        type=int,
        default=330,
        help="Timeout for the whole allocation, queueing included, in minutes "
             "(default: 330 — a 4h allocation plus 90min of queueing)",
    )
    parser.add_argument(
        "--notify-email",
        type=str,
        default="",
        help="Send summary report to this email address",
    )
    parser.add_argument(
        "--teams-webhook",
        type=str,
        default="",
        help="Send summary report to this Teams webhook URL",
    )
    parser.add_argument(
        "--skip-overlay-build",
        action="store_true",
        help="Skip Docker overlay build: run both phases on --overlay-image, "
             "each with its RCCL bind-mounted",
    )
    parser.add_argument(
        "--overlay-image",
        type=str,
        default="",
        help="Pre-built overlay image to use (requires --skip-overlay-build)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Report and record a regression without failing on it; a phase "
             "that fails or runs the wrong RCCL still fails the run",
    )

    args = parser.parse_args()
    setup_report.notify(args.notify_email, args.teams_webhook, report_subject(args))
    setup_report.step("Check arguments")

    workload_config = WORKLOAD_CONFIGS[args.workload]
    cluster_config = CLUSTER_CONFIGS[args.cluster]
    correctness = is_correctness(workload_config)

    # madengine runs inside our allocation only for multi-node workloads; a
    # single-node phase gets its own sbatch, possibly on other nodes. A
    # correctness workload is exempt: it runs through the self-managed launcher,
    # which madengine runs in place at any size.
    if args.nodes < 2 and not correctness:
        parser.error("--nodes must be at least 2 for a same-node A/B")

    # Before anything takes an allocation. The workflow's `nodes` input
    # defaults to 2, so a hand dispatch that picks a workload validated at a
    # single scale and leaves the rest alone would otherwise burn exclusive
    # cluster time and OOM in step 0.
    required_nodes = workload_config.get("required_nodes")
    if required_nodes is not None and args.nodes != required_nodes:
        log.error(
            "%s is only supported at %d nodes (got %d): its parallelism and "
            "per_device_batch_size were validated at that scale and the memory "
            "headroom does not survive a different one.",
            args.workload, required_nodes, args.nodes,
        )
        sys.exit(1)
    clusters = workload_config.get("clusters")
    if clusters is not None and args.cluster not in clusters:
        log.error("%s runs only on %s, not on %s.",
                  args.workload, ", ".join(clusters), args.cluster)
        sys.exit(1)

    scale = f"{args.nodes}N/{args.nodes * workload_config['gpus_per_node']}GPU"

    results_dir = args.results_dir or Path(cluster_config["results_base"])
    if args.resolve_baseline:
        setup_report.step("Resolve A/B baseline")
        # A verdict has no baseline to resolve: "did the weights arrive bit-exact" is not
        # a quantity, and the previous build is not a reference for it. Reported as an
        # output so the workflow skips both artifact fetches rather than needing to know
        # which workloads are which.
        if correctness:
            print("artifact_run_id=")
            print("rccl_source=")
            print("needs_baseline=false")
            found = artifact_build(os.environ.get("ARTIFACT_RUN_ID", ""))
            print(f"artifact_event={found['event']}")
            print(f"artifact_sha={found['sha']}")
            print("baseline_artifact_event=")
            print("baseline_artifact_sha=")
            sys.exit(0)
        try:
            source = baseline_source()
            build = "" if source else resolve_baseline(args.workload, cluster_config["gpu_target"])
        except RuntimeError as exc:
            fail_before_run(args, scale, f"No A/B baseline: {exc}")
        print(f"artifact_run_id={build}")
        print(f"rccl_source={source}")
        # Looked up here: the run step installs and runs third-party code, so
        # it gets no GITHUB_TOKEN and reads these from the env instead.
        for prefix, looked_up in (
            ("artifact", os.environ.get("ARTIFACT_RUN_ID", "")),
            ("baseline_artifact", build),
        ):
            found = artifact_build(looked_up)
            print(f"{prefix}_event={found['event']}")
            print(f"{prefix}_sha={found['sha']}")
        sys.exit(0)
    if not args.artifact_dir:
        parser.error("--artifact-dir is required")
    if not (correctness or args.baseline_artifact_dir):
        parser.error("--baseline-artifact-dir is required for an A/B workload")
    work_dir = args.work_dir or Path(tempfile.mkdtemp(prefix="madengine_ci_"))
    log.info("Work directory: %s", work_dir)
    log.info("Results directory: %s", results_dir)

    # Step 1: Find the RCCL libraries and fingerprint them. A correctness workload has
    # the candidate only: there is no second phase to measure it against.
    setup_report.step("Discover RCCL libraries")
    rccl_lib = find_rccl_library(args.artifact_dir)
    if correctness:
        libs = {CANDIDATE: rccl_lib}
    else:
        baseline_lib = find_rccl_library(args.baseline_artifact_dir)
        libs = {BASELINE: baseline_lib, CANDIDATE: rccl_lib}
    rccl_commit = get_rccl_commit(rccl_lib)
    log.info("Run token: %s", rccl_commit)
    published_baseline = os.environ.get("BASELINE_RCCL_SOURCE", "")
    builds = {
        CANDIDATE: os.environ.get("ARTIFACT_RUN_ID", ""),
        BASELINE: os.environ.get("BASELINE_ARTIFACT_RUN_ID", "") or published_baseline,
    }
    sources = {
        phase: {"event": os.environ.get(f"{prefix}_EVENT", ""),
                "sha": os.environ.get(f"{prefix}_SHA", "")}
        for phase, prefix in ((CANDIDATE, "ARTIFACT"), (BASELINE, "BASELINE_ARTIFACT"))
    }
    fingerprints = {}
    for phase, lib in libs.items():
        fingerprints[phase] = get_rccl_fingerprint(lib)
        log.info("%s: %s from build %s (%s at %s), md5=%s version=%s",
                 phase, lib, builds[phase] or "?", sources[phase]["event"] or "?",
                 sources[phase]["sha"][:12] or "?", fingerprints[phase]["md5"],
                 fingerprints[phase]["version"])
    # Without a version, verify_rccl_replacement() cannot tell a phase's build
    # from the image's own RCCL, and that phase would be measured unverified.
    unreadable = [phase for phase in libs if not fingerprints[phase]["version"]]
    if unreadable:
        fail_before_run(args, scale, (
            f"Could not read the RCCL version of the {' and '.join(unreadable)} "
            "library, so its phase could not be verified to run it"))
    rccl_fingerprint = fingerprints[CANDIDATE]
    if (
        BASELINE in fingerprints
        and rccl_fingerprint["md5"]
        and rccl_fingerprint["md5"] == fingerprints[BASELINE]["md5"]
    ):
        log.info("Both builds carry the same librccl: this run is an A/A")

    # Step 2: Install madengine
    setup_report.step("Install madengine")
    family = workload_config.get("family", "megatron")
    install_madengine(work_dir, family=family, workload_name=args.workload)
    check_mad_knobs(work_dir, workload_config)

    primus_dir = work_dir / "MAD" / "scripts" / "Primus" if family == "maxtext" else None

    # Resolved once and written into both A/B Dockerfiles, so the pair cannot
    # straddle a push to the mutable base tag between the two builds.
    base_ref = ""
    if not args.skip_overlay_build:
        try:
            base_ref = resolve_base_digest(workload_config["base_image"])
        except RuntimeError as exc:
            fail_before_run(args, scale, f"Cannot pin the A/B base image: {exc}")

    # Step 3: Stage both phases' images (or use pre-built). Images are built on
    # the allocation's nodes, never here: this host's disk is shared by runners.
    setup_report.step("Stage A/B images")
    if args.skip_overlay_build:
        if not args.overlay_image:
            log.error("--skip-overlay-build requires --overlay-image")
            sys.exit(1)
        images = {phase: args.overlay_image for phase in libs}
    else:
        try:
            images = {
                phase: stage_rccl_overlay(
                    lib,
                    workload_config["base_image"],
                    cluster_config["gpu_target"],
                    work_dir,
                    family=family,
                    primus_dir=primus_dir,
                    from_ref=base_ref,
                    phase=phase,
                )
                for phase, lib in libs.items()
            }
        except RuntimeError as exc:
            fail_before_run(args, scale, f"Cannot stage the A/B images: {exc}")

    # Step 4: Generate one manifest per phase. A correctness workload has only the
    # candidate, so the loop runs once and the "A/B" below is a single run.
    setup_report.step("Generate manifests")
    phases: list[tuple[str, Path]] = []
    for phase in ([CANDIDATE] if correctness else [BASELINE, CANDIDATE]):
        run_dir = prepare_phase_dir(work_dir, phase)
        generate_manifest(
            args.workload,
            workload_config,
            cluster_config,
            images[phase],
            args.nodes,
            work_dir,
            # The bind-mount is what puts each phase's library into a
            # --skip-overlay-build image.
            rccl_lib=libs[phase] if args.skip_overlay_build else None,
            run_dir=run_dir,
            # Each phase must advertise ITS OWN dockerfile. A shared one would
            # have a node build one phase's RCCL under the other's tag -- an
            # A/B comparing a build against itself.
            dockerfile_name=OVERLAY_DOCKERFILES[phase],
        )
        phases.append((phase, run_dir))

    phase_dirs = dict(phases)

    # Step 4b: before the run, so a failing night can be rerun by hand too. It
    # only copies what the run already produced, and a failure here must not
    # cost the gate its result.
    try:
        write_repro_bundle(
            work_dir, phase_dirs, args.workload, workload_config, cluster_config,
            args.nodes, rccl_fingerprint,
            images=images,
            # One attempt: the retries are for pinning, and a wait here would
            # hold up the run for a record.
            base_digest=base_ref or registry_digest(
                workload_config["base_image"], retries=0),
            baseline_fingerprint=fingerprints.get(BASELINE, {}),
        )
    except Exception:
        log.exception("Could not write the repro bundle; continuing without it")

    # Step 5: Run both phases on the same nodes, in one allocation
    setup_report.step("Start A/B allocation")
    allocation = run_ab_in_one_allocation(
        phases,
        work_dir,
        args.nodes,
        args.workload,
        workload_config,
        cluster_config,
        args.timeout_minutes,
        # A --skip-overlay-build image is not ours to remove.
        built_images=[] if args.skip_overlay_build else list(images.values()),
    )
    exit_code = max(allocation["exit_codes"].values(), default=1)

    # Step 5a: Shrink the node logs before anything reads or uploads them.
    for phase, run_dir in phases:
        snapshot_server_logs(run_dir, allocation["job_id"])
        saved = squash_log_spam(run_dir)
        if saved:
            log.info("%s: dropped %.1f MB of repeated RCCL warnings from the node logs",
                     phase, saved / 1e6)

    # Step 5b: Verify RCCL replacement in both phases: each must have run its
    # own build's library, not the image's bundled copy.
    rccl_verification_failed = False
    # Why the gate failed apart from what a correctness driver itself said, for its summary.
    gate_failures = [] if allocation["exit_codes"] else ["the phase did not run"]
    for phase, run_dir in phases:
        rccl_ok, rccl_msg = verify_rccl_replacement(
            run_dir, fingerprints[phase], args.nodes,
        )
        if rccl_ok:
            log.info("%s RCCL verification: %s", phase, rccl_msg)
        else:
            log.error("%s RCCL verification FAILED: %s", phase, rccl_msg)
            rccl_verification_failed = True
            gate_failures.append(f"RCCL verification failed: {rccl_msg}")
            exit_code = max(exit_code, 1)

    # Step 5c: A run that ignored the knobs measured the shipped config.
    knobs_ignored = False
    if any(k.startswith("PRIMUS_") for k in workload_config.get("env_vars", {})):
        for phase, run_dir in phases:
            ignored = ignored_mad_knobs(run_dir)
            if ignored:
                log.error("%s: MAD ignored the PRIMUS_* knobs (%s)",
                          phase, ", ".join(ignored))
                knobs_ignored = True
                exit_code = max(exit_code, 1)

    # Step 6: Parse each phase's results and save its artifacts
    metric_key = workload_config.get("metric_key", "")
    phase_results = {}
    verdict: dict = {}
    weight_sync: dict = {}
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    for phase, run_dir in phases:
        log.info("Collecting %s results from %s", phase, run_dir)
        if correctness:
            # One row, and it is a verdict rather than a number. Nothing here is
            # compared against anything: the driver already decided, by checking the
            # synced weights against completions the same model produced before the
            # sync, and this reads that decision out.
            verdict = collect_verdict(run_dir)
            weight_sync = collect_weight_sync(run_dir)
            phase_results[phase] = []
            log.info("%s verdict: %s (%s)%s", phase, verdict["status"].upper(),
                     verdict["source"],
                     f" -- {verdict['message']}" if verdict["message"] else "")
        else:
            phase_results[phase] = collect_phase_results(
                run_dir, metric_key,
                extra_aliases=workload_config.get("metric_aliases"),
                extra_tflops_aliases=workload_config.get("tflops_aliases"),
                # A sweep reports many points; only the configured ones are scored.
                only=(workload_config["precisions"]
                      if workload_config["type"] == "inference" else None),
            )

        run_artifacts = leg_artifacts_dir(results_dir, run_id, args.workload, phase)
        try:
            run_artifacts.mkdir(parents=True, exist_ok=True)
            for f in ["perf.csv", "perf_entry_super.csv", "perf_entry_super.json"]:
                src = run_dir / f
                if src.exists():
                    shutil.copy2(str(src), str(run_artifacts / f))
        except OSError as exc:
            log.warning("Could not save %s artifacts to %s: %s",
                        phase, run_artifacts, exc)

    all_rows = [r for rows in phase_results.values() for r in rows]

    if (exit_code != 0 and not rccl_verification_failed and not knobs_ignored
            and metrics_prove_completion(family, phase_results)):
        log.info(
            "Overriding madengine exit code %d → 0: all %d run(s) across "
            "both phases passed with metrics",
            exit_code, len(all_rows),
        )
        exit_code = 0

    # Step 7: Score the candidate. A correctness workload has nothing to pair: its
    # gate is the verdict, which is already final, and --report-only does not apply
    # (there is no threshold to be lenient about -- the weights either arrived
    # bit-exact or they did not).
    if correctness:
        comparisons = []
        regression_failed = False
        if verdict.get("status") != "pass":
            exit_code = max(exit_code, 1)
        elif any(allocation["exit_codes"].values()):
            gate_failures.append(
                f"phase exit code {max(allocation['exit_codes'].values())}")
        # What the check actually establishes, not more: the generator returned the
        # reference tokens on every prompt. It accepts a match whose logprob gap is
        # nonzero, so "bit-exact" would overclaim -- that wording belongs to a checksum
        # of the transferred weights, which this lane does not do.
        regression_msg = "Weight sync {}{}".format(
            "greedy tokens restored on every prompt"
            if verdict.get("status") == "pass" else "FAILED",
            f": {verdict['message']}" if verdict.get("message") else "",
        )
    else:
        comparisons = pair_by_precision(
            phase_results.get(BASELINE, []), phase_results.get(CANDIDATE, []),
            expected=workload_config.get("precisions", []),
        )
        regression_msgs, regression_failed = score_comparisons(
            comparisons, workload_config["type"], report_only=args.report_only,
        )
        if regression_failed:
            exit_code = max(exit_code, 1)
        regression_msg = "\n".join(regression_msgs)

    # Step 8: Append to datastore — one record per phase per precision, with
    # absolute values kept for trend analysis and the ratio on the candidate.
    extra = {
        # Both phases' base, pinned by digest when it was resolved.
        "base_image": base_ref or workload_config["base_image"],
        # The run's own gate verdict, final by now: it covers the phase exit
        # codes, RCCL verification and the regression check.
        "verdict": "pass" if exit_code == 0 else "fail",
        "report_only": args.report_only,
        "run_label": os.environ.get("RUN_LABEL", ""),
        "cluster": args.cluster,
        "overlay_image": images[CANDIDATE],
        "nodelist": allocation["nodelist"],
        "slurm_job_id": allocation["job_id"],
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
        # run_id names this test run; these name the RCCL builds it tested.
        "artifact_run_id": builds[CANDIDATE],
        "artifact_event": sources[CANDIDATE]["event"],
        "artifact_sha": sources[CANDIDATE]["sha"],
        "rccl_md5": rccl_fingerprint["md5"],
        "rccl_version": rccl_fingerprint["version"],
        "baseline_artifact_run_id": os.environ.get("BASELINE_ARTIFACT_RUN_ID", ""),
        "baseline_rccl_source": published_baseline,
        "baseline_artifact_sha": sources[BASELINE]["sha"],
        "baseline_rccl_md5": fingerprints.get(BASELINE, {}).get("md5", ""),
        "baseline_rccl_version": fingerprints.get(BASELINE, {}).get("version", ""),
    }
    if correctness:
        # The datastore keeps the same shape for both kinds, so a correctness run is
        # one row carrying its verdict in place of a measurement. `metric` says which
        # it is, so a reader never mistakes the 1/0 for a throughput number.
        extra["metric"] = VERDICT_METRIC
        extra["verdict_message"] = verdict.get("message", "")
        extra["verdict_source"] = verdict.get("source", "")
        # What the driver alone said. The row itself carries the gate's result, which
        # also fails on the allocation or on an RCCL that was not the one under test.
        extra["driver_verdict"] = verdict.get("status", "fail")
    if correctness:
        # performance 1/0 beside metric="verdict": the datastore's readers plot a
        # number, and a pass/fail that is absent reads as a gap rather than a pass.
        append_result(
            results_dir,
            args.workload,
            scale,
            1.0 if exit_code == 0 else 0.0,
            "pass" if exit_code == 0 else "fail",
            rccl_commit,
            extra={**extra, "phase": CANDIDATE, "image": images[CANDIDATE]},
        )
    elif all_rows:
        for c in comparisons:
            for phase in (BASELINE, CANDIDATE):
                row = c[phase]
                if row is None:
                    continue
                phase_extra = {**extra, "phase": phase, "image": images[phase]}
                if phase == CANDIDATE and c["ratio"] is not None:
                    phase_extra["ratio"] = c["ratio"]
                append_result(
                    results_dir,
                    args.workload,
                    scale,
                    row.get("metric_value"),
                    row["status"],
                    rccl_commit,
                    extra=phase_extra,
                    precision=c["precision"],
                    tflops=row.get("tflops_avg"),
                    # Per GPU for training only; inference scores the whole
                    # deployment, and metric_value already carries that.
                    tokens_per_sec=(row.get("metric_value")
                                    if workload_config["type"] == "training" else None),
                )
    else:
        append_result(
            results_dir,
            args.workload,
            scale,
            None,
            "fail",
            rccl_commit,
            extra=extra,
        )

    # Step 9: Generate and distribute report
    status = "pass" if exit_code == 0 else "fail"
    report = generate_summary_report(
        args.workload, scale, exit_code,
        regression_msg, rccl_commit, args.cluster,
        comparisons=comparisons,
        nodelist=allocation["nodelist"],
        job_id=allocation["job_id"],
        phase_rccl={
            phase: ", ".join(runtime_rccl_versions(run_dir))
            for phase, run_dir in phases
        },
        unit=workload_config.get("metric_unit", "tok/s/GPU"),
        builds=builds,
        report_only=args.report_only,
        correctness=(correctness_report_lines(verdict, weight_sync, gate_failures)
                     if correctness else None),
    )
    log.info("\n%s", report)
    write_github_summary(report)
    set_github_output("madengine_status", status)
    candidate_values = [
        c[CANDIDATE]["metric_value"]
        for c in comparisons
        if c[CANDIDATE] and c[CANDIDATE].get("metric_value") is not None
    ]
    if candidate_values:
        set_github_output("madengine_metric", f"{candidate_values[-1]:.1f}")
    ratios = [c["ratio"] for c in comparisons if c["ratio"] is not None]
    if ratios:
        set_github_output("madengine_ratio", f"{min(ratios):.4f}")

    summary_path = work_dir / "madengine_summary.txt"
    summary_path.write_text(report)

    send_report(args, report, exit_code)

    sys.exit(exit_code)


if __name__ == "__main__":
    setup_report.run(main)
