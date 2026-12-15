# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
AI NIC tests.

Two independent checks live here:

* ``test_settings_present`` — a hardware-independent build-artifact check that
  verifies AI NIC support was compiled in. The AI NIC settings (e.g.
  ``ROCPROFSYS_USE_AINIC``) are only registered when the binaries are built with
  ``ROCPROFSYS_BUILD_AINIC=ON``, so their presence in ``rocprof-sys-avail
  --settings`` is a direct indicator of compile-time support. No NIC hardware is
  required.

* ``test_performance_tracks`` — verifies that rocprofiler-systems collects the
  default RDMA counters of every RDMA port and writes them to both the Perfetto
  (.pftrace) trace and the ROCpd (.db) database. The counter names come from the
  NIC's driver, so the checks are on the shape of the output, not on fixed names.
  AI NIC devices are discovered at runtime via ``amd-smi static | grep -i netdev``;
  this test is skipped automatically when no AI NIC devices are present on the
  system.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import RocprofsysTest
from rocprofsys import RocprofsysConfig

# AI NIC support is only compiled in when AMD SMI >= 26.3.
pytestmark = [
    pytest.mark.amdsmi_min_version("26.3"),
    pytest.mark.ainic,
]

# =============================================================================
# Constants
# =============================================================================

# Settings registered only when ROCPROFSYS_BUILD_AINIC=ON (see cmake/Packages.cmake
# and the guarded ROCPROFSYS_CONFIG_SETTING blocks in config.cpp).
AINIC_SETTINGS = [
    "ROCPROFSYS_USE_AINIC",
    "ROCPROFSYS_SAMPLING_AINICS",
    "ROCPROFSYS_AINIC_METRICS",
]

# Every AI NIC counter track is named "NIC [<n>] <netdev> <counter> (S)", where n is
# the NIC's index among the sampled NICs. Matched via LIKE '%<prefix>%'.
AINIC_PERFETTO_TRACK_PREFIX = "NIC ["

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def ainic_perf_env() -> dict[str, str]:
    """Environment variables for AI NIC performance tests."""
    env = {
        "ROCPROFSYS_USE_PID": "OFF",
        "ROCPROFSYS_LOG_LEVEL": "trace",
        "ROCPROFSYS_USE_PROCESS_SAMPLING": "ON",
        "ROCPROFSYS_SAMPLING_FREQ": "50",
        "ROCPROFSYS_SAMPLING_CPUS": "none",
        "ROCPROFSYS_USE_AMD_SMI": "ON",
        "ROCPROFSYS_USE_AINIC": "ON",
        "ROCPROFSYS_SAMPLING_AINICS": "all",
        "ROCPROFSYS_SAMPLING_DELAY": "0.05",
    }
    return env


@pytest.fixture
def ainic_download_url_1() -> str:
    """Download URL for the first file to download."""
    return "https://github.com/ROCm/rocprofiler-systems/releases/download/rocm-6.4.1/rocprofiler-systems-1.0.1-ubuntu-22.04-ROCm-60400-PAPI-OMPT-Python3.sh"


@pytest.fixture
def ainic_download_url_2() -> str:
    """Download URL for the second file to download."""
    return "https://github.com/ROCm/rocprofiler-systems/releases/download/rocm-6.4.3/rocprofiler-systems-1.0.2-rhel-9.4-PAPI-OMPT-Python3.sh"


@pytest.fixture
def ainic_rocpd_rules(validation_rules_dir) -> list[Path]:
    """Validation rules for AI NIC RDMA track presence in ROCpd database."""
    rules_dir = validation_rules_dir / "ainic"
    return [rules_dir / "ainic-rdma-rules.json"]


# =============================================================================
# Tests
# =============================================================================


class TestAINIC(RocprofsysTest):
    """Tests for AI NIC support and performance metric collection."""

    PERFETTO_PASS_REGEX = (r"perfetto-trace\.pftrace validated",)
    PERFETTO_FAIL_REGEX = (r"Failure validating.*perfetto-trace\.pftrace",)

    # This test does _not_ requires NIC hardware, so "mark.ainic_required" is not added.
    @pytest.mark.timeout(30)
    def test_settings_present(self, rocprof_config: RocprofsysConfig):
        """AI NIC settings must be listed by ``rocprof-sys-avail --settings``.

        These settings are only registered when the binaries are compiled with
        ROCPROFSYS_BUILD_AINIC=ON, so their presence proves AI NIC support was
        compiled in. No NIC hardware is required.
        """
        result = subprocess.run(
            [str(rocprof_config.rocprofsys_avail), "--settings"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, f"rocprof-sys-avail failed: {result.stderr}"

        settings = result.stdout
        missing = [s for s in AINIC_SETTINGS if s not in settings]
        assert not missing, (
            "AI NIC settings not reported by rocprof-sys-avail --settings — "
            "were the binaries built with ROCPROFSYS_BUILD_AINIC=OFF?\n"
            f"Missing: {missing}"
        )

    @pytest.mark.ainic_required
    @pytest.mark.network
    @pytest.mark.rocpd("ainic_perf_env")
    @pytest.mark.timeout(120)
    def test_performance_tracks(
        self,
        ainic_perf_env,
        ainic_download_url_1,
        ainic_download_url_2,
        ainic_rocpd_rules,
        test_output_dir,
        rocprof_config,
    ):
        target = shutil.which("wget")
        if not target:
            pytest.skip("wget not found")

        download_cmd = [
            "--no-check-certificate",
            ainic_download_url_1,
            ainic_download_url_2,
            "-O",
            str(test_output_dir / "rocprofiler-systems.test.bin"),
        ]
        result = self.run_test(
            "sampling",
            target,
            run_args=download_cmd,
            env=ainic_perf_env,
        )

        self.assert_regex(result)

        # The download is TCP traffic, which does not move the RDMA counters of every
        # driver (bnxt_re counts RoCE traffic only), so the tracks must exist and be
        # sampled but may stay zero. Each NIC's netdev must name its own tracks: the
        # Perfetto track key is 32 bits, and a key that drops the NIC index writes every
        # NIC onto the first NIC's tracks.
        self.assert_perfetto(
            result,
            counter_names_present=[
                AINIC_PERFETTO_TRACK_PREFIX,
                *rocprof_config.capabilities.ai_nic_devices,
            ],
            pass_regex=self.PERFETTO_PASS_REGEX,
            fail_regex=self.PERFETTO_FAIL_REGEX,
        )

        # Validate ROCpd .db: NIC agents, counter rows with the default counters, and
        # their samples
        self.assert_rocpd(
            result,
            subtest_name="ROCpd AI NIC counter validation",
            rules_files=ainic_rocpd_rules,
        )
