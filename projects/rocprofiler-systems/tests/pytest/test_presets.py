# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
Preset, domain flag, and export-config CLI tests for the rocprof-sys-sample and rocprof-sys-run launchers.

These tests are parametrized over both exes, so each preset/domain/export-config
case is exercised against both front-ends.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import RocprofsysTest, assert_resolved_settings, host_counters_expected

pytestmark = [pytest.mark.presets]

# Minimal but schema-valid preset used to exercise loading a preset from an
# explicit JSON file path.
CUSTOM_PRESET = {
    "metadata": {
        "name": "cli-test-custom",
        "description": "Custom sampling preset for CLI tests",
        "category": "general",
    },
    "sampling": {"enabled": True, "frequency_hz": {"value": 100}},
    "profiling": {"enabled": True},
}

PRESETS = [
    "balanced",
    "profile-only",
    "detailed",
    "trace-hpc",
    "sys-trace",
    "runtime-trace",
    "trace-gpu",
    "trace-openmp",
    "profile-mpi",
    "trace-hw-counters",
]

# workload-trace requires rocPD and a valid GPU — tested separately
ROCPD_PRESETS = ["workload-trace"]

# Verbosity convention for these tests:
#   -v 2  surfaces the resolved ROCPROFSYS_* env vars in output (needed when a
#         test asserts on a specific env var like ROCPROFSYS_USE_AMD_SMI).
#   -v 1  is enough for the pre-execution banner, deprecation warnings, and
#         composition notes (which print regardless of env echoing).

# Both launchers share the same preset/domain/flag surface; the embedded mark
# selects the matching runner category so a single test body covers run + sample.
TARGETS = [
    pytest.param("rocprof-sys-run", marks=pytest.mark.sys_run, id="run"),
    pytest.param("rocprof-sys-sample", marks=pytest.mark.sampling, id="sample"),
]


def _assert_baseline_output(
    test: RocprofsysTest,
    *,
    target: str,
    run_args: list[str],
    pass_regex: list[str],
) -> None:
    """Launch ``target`` in baseline mode and assert its output matches ``pass_regex``.

    Every test in this module shares one contract, run a launcher, require the
    command to be found, and match expected lines, so it lives in one place.
    """
    result = test.run_test(
        "baseline",
        target=target,
        run_args=run_args,
        fail_on_not_found=True,
    )
    test.assert_regex(result, pass_regex=pass_regex)


def _assert_preset_rejected(
    test: RocprofsysTest,
    *,
    target: str,
    preset_arg: str,
    pass_regex: list[str],
) -> None:
    """Assert ``--preset=<preset_arg>`` fails (non-zero exit) before the app runs.

    A preset that cannot be loaded must not fall back to defaults: the profile would
    silently differ from what was asked for. The sentinel app proves nothing launched.
    """
    result = test.run_test(
        "baseline",
        target=target,
        run_args=[
            f"--preset={preset_arg}",
            "-v",
            "2",
            "--",
            "/usr/bin/echo",
            "ROCPROFSYS_APP_DID_RUN",
        ],
        fail_on_not_found=True,
        fail_on_pass=True,
    )
    test.assert_regex(
        result,
        pass_regex=pass_regex,
        fail_regex=[r"ROCPROFSYS_APP_DID_RUN"],
    )


# ============================================================================
# Preset Tests (rocprof-sys-run + rocprof-sys-sample)
# ============================================================================
@pytest.mark.timeout(60)
@pytest.mark.class_name("presets")
@pytest.mark.parametrize("target", TARGETS)
class TestPresets(RocprofsysTest):
    @pytest.mark.parametrize("preset", PRESETS)
    def test(self, target, preset):
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--preset={preset}", "-v", "2", "--", "ls"],
            pass_regex=[rf"Preset:\s+{preset}"],
        )

    @pytest.mark.timeout(60)
    @pytest.mark.gpu
    @pytest.mark.rocpd
    @pytest.mark.parametrize("preset", ROCPD_PRESETS)
    def test_rocpd(self, target, preset):
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--preset={preset}", "-v", "2", "--", "ls"],
            pass_regex=[rf"Preset:\s+{preset}"],
        )

    def test_banner_reflects_sections(self, target):
        """The pre-execution banner reports tracing/profiling state from the preset.

        profile-only disables tracing but keeps (flat) profiling.
        """
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=profile-only", "-v", "1", "--", "ls"],
            pass_regex=[
                r"Tracing:\s+OFF",
                r"Profiling:\s+ON",
            ],
        )

    def test_trace_hpc_uses_flat_profile(self, target):
        """trace-hpc profiles flat by default (no call-stack hierarchy)."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=trace-hpc", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_FLAT_PROFILE=true"],
        )


# ============================================================================
# Legacy preset flag translation --preset=<name>
# ============================================================================


@pytest.mark.timeout(30)
@pytest.mark.class_name("legacy-presets")
@pytest.mark.parametrize("target", TARGETS)
class TestLegacyPresetFlags(RocprofsysTest):
    """Old-style flags like --balanced still work, but are now just shortcuts.

    Running --balanced is the same as running --preset=balanced. The tool
    accepts the old flag, prints a deprecation warning telling you to switch
    to --preset=<name>, and then applies that preset anyway.
    """

    @pytest.mark.parametrize("preset", PRESETS)
    def test_flag_translates_to_preset(self, target, preset):
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--{preset}", "-v", "1", "--", "ls"],
            pass_regex=[
                rf"'--{preset}' is deprecated",
                rf"Use '--preset={preset}'",
                rf"Preset:\s+{preset}",
            ],
        )


# ============================================================================
# Domain Flag Tests (rocprof-sys-run + rocprof-sys-sample)
# ============================================================================


@pytest.mark.timeout(60)
@pytest.mark.class_name("domain-flags")
@pytest.mark.parametrize("target", TARGETS)
class TestDomainFlags(RocprofsysTest):
    def test_gpu(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--gpu", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_USE_AMD_SMI=true"],
        )

    def test_gpu_metrics(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--gpu=temp,power", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_AMD_SMI_METRICS=temp,power"],
        )

    def test_rocm(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--rocm=hip,kernel", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch"],
        )

    def test_cpu(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--cpu=50", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_SAMPLING_FREQ=50"],
        )

    def test_parallel(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--parallel=mpi,openmp", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_USE_MPIP=true"],
        )

    def test_preset_plus_gpu(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=[
                "--preset=balanced",
                "--gpu=temp,power",
                "-v",
                "2",
                "--",
                "ls",
            ],
            pass_regex=["ROCPROFSYS_AMD_SMI_METRICS=temp,power"],
        )


# ============================================================================
# Options given together with --preset override the preset's values,
# wherever --preset appears on the command line. trace-hpc sets every setting
# below to a different value.
# ============================================================================

PRESET_OVERRIDES = [
    pytest.param(
        ["-C", "PAPI_TOT_CYC"], "ROCPROFSYS_PAPI_EVENTS=PAPI_TOT_CYC", id="cpu-events"
    ),
    pytest.param(["--cpu=200"], "ROCPROFSYS_USE_SAMPLING=true", id="cpu"),
    pytest.param(["-E", "kokkosp"], "ROCPROFSYS_USE_KOKKOSP=false", id="exclude"),
    pytest.param(
        ["--flat-profile=false"], "ROCPROFSYS_FLAT_PROFILE=false", id="flat-profile"
    ),
]


@pytest.mark.timeout(60)
@pytest.mark.class_name("preset-cli-precedence")
@pytest.mark.parametrize("target", TARGETS)
class TestCliOptionsOverridePreset(RocprofsysTest):
    @pytest.mark.parametrize(("option_args", "expected"), PRESET_OVERRIDES)
    def test_option_after_preset(self, target, option_args, expected):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=trace-hpc", *option_args, "-v", "2", "--", "ls"],
            pass_regex=[expected],
        )

    def test_option_before_preset(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["-C", "PAPI_TOT_CYC", "--preset=trace-hpc", "-v", "2", "--", "ls"],
            pass_regex=["ROCPROFSYS_PAPI_EVENTS=PAPI_TOT_CYC"],
        )

    def test_wait_overrides_preset_delay(self, target, tmp_path):
        """--wait only fills in a delay nothing else set, but a preset is not an option."""
        preset = {**CUSTOM_PRESET, "sampling": {"delay_sec": {"value": 1}}}
        preset_file = tmp_path / "delay.json"
        preset_file.write_text(json.dumps(preset))
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--preset={preset_file}", "--wait", "5", "--export-config"],
            pass_regex=[r'"delay_sec": \{\s+"value": 5'],
        )

    def test_export_config_keeps_overriding_option(self, target):
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=trace-hpc", "-C", "PAPI_TOT_CYC", "--export-config"],
            pass_regex=[r'"value": "PAPI_TOT_CYC"'],
        )

    def test_export_config_includes_setting_already_in_environment(self, target):
        result = self.run_test(
            "baseline",
            target=target,
            env={"ROCPROFSYS_TRACE": "true"},
            run_args=["--preset=trace-hpc", "--export-config"],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=[r'"tracing": \{\s+"enabled": true'])


# ============================================================================
# Domain flag artifacts on a real GPU workload (transpose). TestDomainFlags
# above only proves flag -> env mapping on `ls`; these check the Perfetto and
# RocPD content the GPU/ROCm flags are supposed to produce, including what a
# narrower flag must leave out.
# ============================================================================


def _echoed_settings(pass_regex: list[str]) -> dict[str, object]:
    """Settings the launcher echoed as ROCPROFSYS_KEY=value.

    Banner regexes such as the preset name are not settings.
    """
    expected: dict[str, object] = {}
    for entry in pass_regex:
        if not entry.startswith("ROCPROFSYS_") or "=" not in entry:
            continue
        key, value = entry.split("=", 1)
        if value == "true":
            expected[key] = True
        elif value == "false":
            expected[key] = False
        else:
            expected[key] = value
    return expected


_RULE_FILES = {
    "baseline": "default-rules.json",
}

# trace-hpc disables sampling in the preset JSON; re-enable it for GPU metrics.
_PRESET_SAMPLING_ENV = {
    "ROCPROFSYS_USE_SAMPLING": "ON",
    "ROCPROFSYS_USE_PROCESS_SAMPLING": "ON",
}

# The "Preset:" banner is only printed from -v 1.
_VERBOSE_1 = ["-v", "1"]

_ALL_ROCM = (
    "ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,marker_api,"
    "kernel_dispatch,memory_copy,scratch_memory"
)

# Perfetto GPU counter tracks that must / must not be present: (present, absent).
_ALL_GPU_COUNTERS = (["GFX Busy", "Temperature", "Power", "Memory Usage"], [])
_TEMP_POWER_COUNTERS = (
    ["Temperature", "Power"],
    ["GFX Busy", "Memory Usage", "GFX Clock"],
)
_BUSY_MEM_COUNTERS = (["GFX Busy", "Memory Usage"], ["Temperature", "Power"])
_BUSY_COUNTERS = (["GFX Busy"], ["Temperature", "Power", "Memory Usage"])
_TRACE_GPU_COUNTERS = (
    ["GFX Busy", "Temperature", "Power", "Memory Usage"],
    ["GFX Clock", "Memory Clock"],
)

# --gpus picks a subset of devices, which only shows with more than one GPU.
_MULTI_GPU = pytest.mark.multi_gpu(2)

# gpu_with_gpus_range needs a 3rd GPU on the host: with only 2 GPUs, "all GPUs"
# and "--gpus=0-1" sample the same 2 agents, so an ignored --gpus would still
# pass. A 3rd GPU makes the counts diverge (2 vs 3+) if the flag is ignored.
_MULTI_GPU_RANGE = pytest.mark.multi_gpu(3)

# flag_args, pass_regex, seed_env, perfetto_categories, rules, gpu_counters
DOMAIN_ARTIFACT_CASES = [
    pytest.param(
        ["--gpu"],
        ["ROCPROFSYS_USE_AMD_SMI=true"],
        None,
        ["hip_runtime_api"],
        ["baseline", "gpu-default-metrics"],
        _ALL_GPU_COUNTERS,
        id="gpu_bare",
    ),
    pytest.param(
        ["--gpu=temp,power"],
        ["ROCPROFSYS_AMD_SMI_METRICS=temp,power"],
        None,
        ["hip_runtime_api"],
        ["baseline", "gpu-metrics-selected"],
        _TEMP_POWER_COUNTERS,
        id="gpu_temp_power",
    ),
    pytest.param(
        ["--gpu=busy,mem_usage"],
        ["ROCPROFSYS_AMD_SMI_METRICS=busy,mem_usage"],
        None,
        ["hip_runtime_api"],
        ["baseline", "gpu-metrics-busy-mem"],
        _BUSY_MEM_COUNTERS,
        id="gpu_busy_mem_usage",
    ),
    pytest.param(
        ["--gpu=busy"],
        ["ROCPROFSYS_AMD_SMI_METRICS=busy"],
        None,
        ["hip_runtime_api"],
        ["baseline", "gpu-metrics-busy-only"],
        _BUSY_COUNTERS,
        id="gpu_busy_only",
    ),
    pytest.param(
        ["--rocm"],
        [_ALL_ROCM],
        None,
        ["hip_runtime_api", "kernel_dispatch", "memory_copy"],
        ["baseline"],
        None,
        id="rocm_bare",
    ),
    pytest.param(
        ["--rocm=hip,kernel,memory"],
        ["ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch,memory_copy"],
        None,
        ["hip_runtime_api", "kernel_dispatch", "memory_copy"],
        ["baseline"],
        None,
        id="rocm_hip_kernel_memory",
    ),
    pytest.param(
        ["--rocm=hip,kernel"],
        ["ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api,kernel_dispatch"],
        None,
        ["hip_runtime_api", "kernel_dispatch"],
        ["baseline", "rocm-hip-kernel"],
        None,
        id="rocm_hip_kernel",
    ),
    pytest.param(
        ["--rocm=hip"],
        ["ROCPROFSYS_ROCM_DOMAINS=hip_runtime_api"],
        None,
        ["hip_runtime_api"],
        # No baseline: its kernels checks need kernel_dispatch, which --rocm=hip drops.
        ["rocm-hip-api"],
        None,
        id="rocm_hip_only",
    ),
    pytest.param(
        ["--gpu", "--gpus=0"],
        ["ROCPROFSYS_SAMPLING_GPUS=0", "ROCPROFSYS_USE_AMD_SMI=true"],
        None,
        ["hip_runtime_api"],
        ["baseline", "sampling-target-gpu0"],
        None,
        id="gpu_with_gpus_0",
        marks=_MULTI_GPU,
    ),
    pytest.param(
        ["--gpu", "--gpus=0-1"],
        ["ROCPROFSYS_SAMPLING_GPUS=0-1", "ROCPROFSYS_USE_AMD_SMI=true"],
        None,
        ["hip_runtime_api"],
        ["baseline", "sampling-target-gpu-range"],
        None,
        id="gpu_with_gpus_range",
        marks=_MULTI_GPU_RANGE,
    ),
    pytest.param(
        ["--gpu", "--rocm"],
        [
            "ROCPROFSYS_USE_AMD_SMI=true",
            _ALL_ROCM,
        ],
        None,
        ["hip_runtime_api", "kernel_dispatch", "memory_copy"],
        ["baseline", "gpu-default-metrics"],
        _ALL_GPU_COUNTERS,
        id="gpu_rocm",
    ),
    pytest.param(
        ["--preset=trace-hpc", "--gpu=temp,power", "--gpus=0", *_VERBOSE_1],
        [
            r"Preset:\s+trace-hpc",
            "ROCPROFSYS_SAMPLING_GPUS=0",
            "ROCPROFSYS_USE_AMD_SMI=true",
            "ROCPROFSYS_AMD_SMI_METRICS=temp,power",
        ],
        _PRESET_SAMPLING_ENV,
        ["hip_runtime_api", "kernel_dispatch"],
        # An explicit --gpu=<metrics> wins over the preset's busy/mem_usage/power/temp
        # list, so only temp and power are sampled (CLI options override --preset).
        ["baseline", "sampling-target-gpu0", "gpu-metrics-selected"],
        _TEMP_POWER_COUNTERS,
        id="preset_domain_and_target",
        marks=_MULTI_GPU,
    ),
    pytest.param(
        ["--preset=trace-gpu", *_VERBOSE_1],
        [r"Preset:\s+trace-gpu", "ROCPROFSYS_USE_AMD_SMI=true"],
        None,
        ["hip_runtime_api"],
        # trace-gpu enables only busy/mem_usage/power/temp (see
        # source/bin/common/presets/trace-gpu.json), so the clocks must be absent.
        ["baseline", "gpu-metrics-trace-gpu-preset"],
        _TRACE_GPU_COUNTERS,
        id="trace_gpu_preset",
    ),
    pytest.param(
        ["--preset=trace-gpu", "--gpus=0", *_VERBOSE_1],
        [
            r"Preset:\s+trace-gpu",
            "ROCPROFSYS_SAMPLING_GPUS=0",
            "ROCPROFSYS_USE_AMD_SMI=true",
        ],
        None,
        ["hip_runtime_api"],
        ["baseline", "sampling-target-gpu0"],
        None,
        id="trace_gpu_preset_with_gpus",
        marks=_MULTI_GPU,
    ),
]


@pytest.mark.timeout(180)
@pytest.mark.gpu
@pytest.mark.hip
@pytest.mark.transpose
@pytest.mark.sampling
@pytest.mark.domain_flags
@pytest.mark.rocpd("domain_backend_flag_env")
@pytest.mark.class_name("domain-flags-artifacts")
class TestDomainFlagsArtifactsOnWorkload(RocprofsysTest):
    @pytest.mark.parametrize(
        "flag_args, pass_regex, seed_env, perfetto_categories, rules, gpu_counters",
        DOMAIN_ARTIFACT_CASES,
    )
    def test_on_transpose(
        self,
        domain_backend_flag_env,
        validation_rules_dir,
        flag_args,
        pass_regex,
        seed_env,
        perfetto_categories,
        rules,
        gpu_counters,
    ):
        env = {**domain_backend_flag_env, **(seed_env or {})}
        result = self.run_transpose_sample(env, flag_args)
        self.assert_regex(result, pass_regex=pass_regex)
        assert_resolved_settings(result, _echoed_settings(pass_regex))

        present, absent = gpu_counters or ([], [])
        self.assert_perfetto(
            result,
            subtest_name="Perfetto domain slices",
            categories=perfetto_categories,
            counter_names_present=present or None,
            fail_regex=[rf"GPU \[\d+\] {name}" for name in absent] or None,
        )
        self.assert_rocpd(
            result,
            subtest_name="RocPD validation",
            rules_files=[
                validation_rules_dir
                / _RULE_FILES.get(name, f"domain-flags/{name}-rules.json")
                for name in rules
            ],
        )


# ============================================================================
# preset + domain flag interactions
# ============================================================================


@pytest.mark.timeout(60)
@pytest.mark.class_name("composition-notes")
@pytest.mark.parametrize("target", TARGETS)
class TestDomainFlagOverrideNotes(RocprofsysTest):
    """Advisory notes emitted by validate_domain_flags() when presets and domain
    flags are combined. These are guidance hints printed to stderr, not errors —
    the workload still runs."""

    def test_cpu_with_no_sampling_preset(self, target):
        """--cpu with a preset that disables CPU sampling warns it will be overridden."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=trace-hpc", "--cpu=100", "-v", "1", "--", "ls"],
            pass_regex=[
                r"--cpu flag used with 'trace-hpc' preset which disables CPU sampling",
                r"will override the preset's sampling settings",
            ],
        )

    def test_multiple_domains_without_preset(self, target):
        """Three or more domain flags without a preset suggests using one."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--gpu", "--rocm", "--cpu", "-v", "1", "--", "ls"],
            pass_regex=[
                r"Multiple domain flags specified",
                r"--preset=detailed",
            ],
        )

    def test_rocm_without_gpu(self, target):
        """--rocm without --gpu suggests adding --gpu for GPU metrics."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--rocm=hip", "-v", "1", "--", "ls"],
            pass_regex=[
                r"--rocm enables ROCm API tracing",
                r"adding --gpu for GPU metrics",
            ],
        )

    def test_parallel_without_rocm(self, target):
        """--parallel without --rocm suggests adding --rocm for collective tracing."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--parallel=mpi", "-v", "1", "--", "ls"],
            pass_regex=[
                r"--parallel enables MPI/OpenMP profiling",
                r"adding --rocm for GPU collective tracing",
            ],
        )


# ============================================================================
# Preset-from-file Tests (rocprof-sys-run + rocprof-sys-sample)
# ============================================================================


@pytest.mark.timeout(60)
@pytest.mark.class_name("preset-file")
@pytest.mark.parametrize("target", TARGETS)
class TestPresetFile(RocprofsysTest):
    """--preset accepting an explicit JSON file path (valid / malformed / missing).

    Both launchers share the same preset-loading path, so each case is exercised
    against rocprof-sys-run and rocprof-sys-sample.
    """

    def test_custom_json(self, target, tmp_path):
        """A valid custom JSON preset loads and runs the workload."""
        preset_file = tmp_path / "custom.json"
        preset_file.write_text(json.dumps(CUSTOM_PRESET))
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--preset={preset_file}", "-v", "2", "--", "ls"],
            pass_regex=[
                r"Preset:\s+\S*custom\.json",
                r"Custom sampling preset for CLI tests",
            ],
        )

    def test_timer_selects_the_sampler_clock(self, target, tmp_path):
        """sampling.timer "realtime" samples by wall time and not by CPU time."""
        preset_file = tmp_path / "realtime.json"
        preset_file.write_text(
            json.dumps({"sampling": {"enabled": True, "timer": {"value": "realtime"}}})
        )
        result = self.run_test(
            "baseline",
            target=target,
            run_args=[f"--preset={preset_file}", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=[r"Sampler for thread 0 will be triggered .*of wall-time"],
            fail_regex=[r"Sampler for thread \d+ will be triggered .*of CPU-time"],
        )

    def test_without_metadata_name_uses_filepath(self, target, tmp_path):
        """A valid preset file lacking metadata.name loads; the name falls back to the path."""
        preset_file = tmp_path / "noname.json"
        preset_file.write_text(
            json.dumps(
                {
                    "sampling": {"enabled": True, "frequency_hz": {"value": 100}},
                    "profiling": {"enabled": True},
                }
            )
        )
        result = self.run_test(
            "baseline",
            target=target,
            run_args=[f"--preset={preset_file}", "-v", "2", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=[r"Preset:\s+\S*noname\.json"],
            fail_regex=[r"Could not load preset", r"Failed to parse preset"],
        )

    def test_malformed_json_rejected(self, target, tmp_path):
        """A malformed preset file is an error: exit non-zero, app does not run."""
        preset_file = tmp_path / "malformed.json"
        preset_file.write_text("{ this is not valid json ")
        _assert_preset_rejected(
            self,
            target=target,
            preset_arg=str(preset_file),
            pass_regex=[
                r"Failed to parse preset",
                r"Could not load preset",
            ],
        )

    def test_missing_json_rejected(self, target, tmp_path):
        """A non-existent preset file is an error: exit non-zero, app does not run."""
        preset_file = tmp_path / "does_not_exist.json"
        _assert_preset_rejected(
            self,
            target=target,
            preset_arg=str(preset_file),
            pass_regex=[
                r"Could not load preset",
                r"Check preset name or file path",
            ],
        )

    def test_unknown_name_rejected(self, target):
        """An unknown preset name is an error, like --explain: exit non-zero, no run."""
        _assert_preset_rejected(
            self,
            target=target,
            preset_arg="unknown-name",
            pass_regex=[
                r"Could not load preset 'unknown-name'",
                r"Use --list-presets to see available presets",
            ],
        )

    def test_absolute_path(self, target, tmp_path):
        """A valid preset given as an absolute file path loads and runs."""
        preset_file = tmp_path / "abs.json"
        preset_file.write_text(json.dumps(CUSTOM_PRESET))
        _assert_baseline_output(
            self,
            target=target,
            run_args=[f"--preset={preset_file.resolve()}", "-v", "2", "--", "ls"],
            pass_regex=[
                r"Preset:\s+/\S*abs\.json",
                r"Custom sampling preset for CLI tests",
            ],
        )

    def test_path_traversal_rejected(self, target):
        """A preset path containing '..' is rejected (path-traversal guard); no run."""
        _assert_preset_rejected(
            self,
            target=target,
            preset_arg="../etc/passwd.json",
            pass_regex=[
                r"contains '\.\.'\. Ignoring",
                r"Could not load preset",
            ],
        )


# ============================================================================
# Argument-parsing edge cases for --preset
# ============================================================================


@pytest.mark.timeout(30)
@pytest.mark.class_name("preset-arg-edge-case")
@pytest.mark.parametrize("target", TARGETS)
class TestPresetArgEdgeCases(RocprofsysTest):
    """How --preset handles empty, whitespace, and duplicate values."""

    def test_empty_is_noop(self, target):
        """An empty --preset= value is ignored: no preset loaded, no warning, app runs."""
        # Use a runtime-computed sentinel: the launcher's "Executing '...'" line
        # echoes the unexpanded command (literal "$((2+3))"), so only the
        # actually-executed shell can produce "NOOP_5_OK". This prevents the
        # assertion from matching the launcher's command echo instead of real output.
        result = self.run_test(
            "baseline",
            target=target,
            run_args=["--preset=", "--", "sh", "-c", "echo NOOP_$((2+3))_OK"],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=[r"NOOP_5_OK"],
            fail_regex=[r"Could not load preset", r"Failed to parse preset"],
        )

    def test_whitespace_rejected(self, target):
        """A whitespace-only value is treated as a bad name and rejected."""
        _assert_preset_rejected(
            self,
            target=target,
            preset_arg=" ",
            pass_regex=[
                r"Could not load preset",
                r"Check preset name or file path",
            ],
        )

    def test_duplicate_uses_first(self, target):
        """When --preset is given twice the first value wins (no hard error)."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=[
                "--preset=balanced",
                "--preset=detailed",
                "-v",
                "1",
                "--",
                "ls",
            ],
            pass_regex=[r"Preset:\s+balanced"],
        )


# ============================================================================
# Export Config Tests
# ============================================================================
@pytest.mark.timeout(30)
@pytest.mark.class_name("export-config")
@pytest.mark.parametrize("target", TARGETS)
class TestExportConfig(RocprofsysTest):
    """--export-config behavior, exercised against rocprof-sys-run and rocprof-sys-sample."""

    def test_stdout(self, target):
        """--export-config prints the resolved preset config as JSON to stdout."""
        _assert_baseline_output(
            self,
            target=target,
            run_args=["--preset=balanced", "--export-config"],
            pass_regex=['"name": "balanced"'],
        )

    def test_to_file(self, target, tmp_path):
        """--export-config=FILE writes parseable JSON to the given path."""
        out_file = tmp_path / "exported.json"
        result = self.run_test(
            "baseline",
            target=target,
            run_args=[f"--export-config={out_file}", "--preset=balanced", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=[r"Configuration exported to:"])

        assert out_file.is_file(), f"export-config did not create {out_file}"
        data = json.loads(out_file.read_text())
        assert data.get("metadata", {}).get("name") == "balanced"

    def test_does_not_run_app(self, target):
        """--export-config prints config and exits without launching the target."""
        result = self.run_test(
            "baseline",
            target=target,
            run_args=[
                "--preset=balanced",
                "--export-config",
                "--",
                "/usr/bin/echo",
                "ROCPROFSYS_APP_DID_RUN",
            ],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=['"name": "balanced"'],
            fail_regex=[r"ROCPROFSYS_APP_DID_RUN"],
        )


# ============================================================================
# Sampling target flags (--gpus / --cpus / --ai-nics) stand alone:
# they must not require --device / --host on the command line, so presets
# that already enable the matching backend (e.g. trace-hpc, trace-gpu set
# ROCPROFSYS_USE_AMD_SMI=true) can compose with them.
# ============================================================================


@pytest.mark.timeout(60)
@pytest.mark.class_name("sampling-target-flags")
@pytest.mark.parametrize("target", TARGETS)
class TestSamplingTargetFlags(RocprofsysTest):
    def test_gpus_without_device(self, target):
        result = self.run_test(
            "baseline",
            target=target,
            run_args=["--gpus=0", "-v", "2", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=["ROCPROFSYS_SAMPLING_GPUS=0"])

    def test_cpus_without_host(self, target):
        result = self.run_test(
            "baseline",
            target=target,
            run_args=["--cpus=0-3", "-v", "2", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=["ROCPROFSYS_SAMPLING_CPUS=0-3"])

    @pytest.mark.amdsmi_min_version("26.3")
    def test_ai_nics_without_device(self, target):
        result = self.run_test(
            "baseline",
            target=target,
            run_args=["--ai-nics=nic0", "-v", "2", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=["ROCPROFSYS_SAMPLING_AINICS=nic0"])

    @pytest.mark.parametrize("preset", ["trace-hpc", "trace-gpu"])
    def test_preset_plus_gpus(self, target, preset):
        result = self.run_test(
            "baseline",
            target=target,
            run_args=[f"--preset={preset}", "--gpus=0", "-v", "2", "--", "ls"],
            fail_on_not_found=True,
        )
        self.assert_regex(
            result,
            pass_regex=[
                "ROCPROFSYS_SAMPLING_GPUS=0",
                "ROCPROFSYS_USE_AMD_SMI=true",
            ],
        )


# --cpu / --cpus record host frequency counters. parallel-overhead can finish
# inside the default 0.5s sampling delay, so start sampling at 0.1s.
@pytest.mark.timeout(120)
@pytest.mark.sys_run
@pytest.mark.domain_flags
@pytest.mark.rocpd("domain_backend_flag_env")
@pytest.mark.class_name("cpu-target-flags")
class TestCpuTargetFlags(RocprofsysTest):
    @pytest.mark.parametrize(
        "cpus, rules",
        [
            pytest.param("0-3", "cpu-frequency-sampled", id="range"),
            pytest.param("none", "cpu-frequency-none", id="none"),
        ],
    )
    def test_cpus_selects_frequency_counters(
        self, domain_backend_flag_env, validation_rules_dir, cpu_workload, cpus, rules
    ):
        result = self.run_test(
            "baseline",
            target="rocprof-sys-run",
            env={**domain_backend_flag_env, "ROCPROFSYS_SAMPLING_DELAY": "0.1"},
            run_args=[
                "--cpu",
                f"--cpus={cpus}",
                "--",
                cpu_workload,
                "20",
                "2",
                "100000",
            ],
            fail_on_not_found=True,
        )
        self.assert_regex(result, pass_regex=["ROCPROFSYS_SAMPLING_FREQ=100"])
        assert_resolved_settings(
            result,
            {
                "ROCPROFSYS_SAMPLING_CPUS": cpus,
                "ROCPROFSYS_SAMPLING_FREQ": 100,
            },
        )
        if (
            cpus != "none"
            and "Agent not found" in result.test_output
            and "type: CPU" in result.test_output
        ):
            pytest.skip(
                "CPU agent unavailable; settings checked, frequency counters "
                "not sampled on this host"
            )
        if (
            cpus != "none"
            and not Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").exists()
        ):
            pytest.skip("host exposes no cpufreq sysfs; Frequency counter not sampled")
        if cpus == "none":
            self.assert_perfetto(
                result,
                subtest_name="CPU workload recorded",
                label_substrings=["fib"],
            )
        else:
            self.assert_perfetto(
                result,
                subtest_name="CPU frequency counters",
                label_substrings=["fib"],
                counter_names_present=host_counters_expected(["Frequency (S)"]),
            )
        self.assert_rocpd(
            result,
            subtest_name="RocPD validation",
            rules_files=[validation_rules_dir / "domain-flags" / f"{rules}-rules.json"],
        )
