"""
GoogleTest runner -- executes the rdctst binary in embedded batch mode and the
GoogleTest binaries that run without a GPU.
"""

import subprocess
import os
import sys
import pytest

# The sanitizer and clang jobs run every binary slower than the plain one, and say by how much.
TIME_FACTOR = float(os.environ.get("RDC_TEST_TIME_FACTOR", "1"))

# GoogleTest binaries of the RDC test package that need no GPU and run as they are. rdctst_path
# skips their test unless the package is installed, and every build that installs rdctst installs
# them too: rdc_client_tests, for one, is built with the standalone client, as rdctst is.
GPU_LESS_BINARIES = [
    "rdc_partition_count_tests",
    "rdc_client_tests",
    "rdc_power_usage_tests",
    "rdc_link_status_tests",
    "rdc_metric_fetcher_tests",  # hangs, and so fails on the timeout, if its destructor can hang
    "rdc_config_tests",
    "rdc_policy_tests",
    "rdc_health_tests",
    "rdc_cache_bounds_tests",
    "rdc_updater_tests",
    "rdc_gpu_table_tests",
    "rdc_smi_diag_tests",
    "rdc_notification_tests",
    "rdc_watch_table_tests",
    "rdc_topology_tests",
]


class TestGoogleTestSuite:
    """Run the rdctst GoogleTest binary and report results."""

    def test_rdctst_embedded_batch(self, rdctst_path, has_gpu, request):
        if not has_gpu:
            pytest.skip("No AMD GPU -- cannot run rdctst")
        # rdctst's standalone tests connect to localhost:50051, where the session rdcd
        # listens. --start_rdcd= (no path) has rdctst test that rdcd instead of starting
        # its own, which would find the port taken.
        request.getfixturevalue("rdcd_server")

        env = os.environ.copy()
        env["RDC_DISABLE_ROCP"] = "yes"

        result = subprocess.run(
            [rdctst_path, "-b", "--start_rdcd="],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdctst batch mode failed (rc={result.returncode}):\n{result.stderr[-2000:]}"
        )

    @pytest.mark.parametrize("name", GPU_LESS_BINARIES)
    def test_gpu_less_binary(self, rocm_dir, rdctst_path, name):
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", name)
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"{name} failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_rocp_fields(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed. Needs no GPU: the
        # binary runs RdcRocpBase against fake counter samples. It is built with the profiler
        # module, so it is in every RDC test package that ships the module.
        module = os.path.join(rocm_dir, "lib", "rdc", "librdc_rocp.so")
        if not os.path.exists(module):
            pytest.skip("RDC was built without the profiler module")
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_rocp_field_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_rocp_field_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_rocr_diag(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, which also
        # installs rdc_rocr_diag_tests -- except where the build found no HSA headers, which
        # installs a marker in its place and is the one case that skips here. The limit is a
        # cap for a hang: one case's deadline is 60 s times RDC_TEST_TIME_FACTOR and a timed-out
        # case fails the rest at once.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_rocr_diag_tests")
        marker = binary + ".absent"
        if os.path.isfile(marker) and not os.path.isfile(binary):
            with open(marker, encoding="utf-8") as reason:
                pytest.skip(reason.read().strip())
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=150 * TIME_FACTOR)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_rocr_diag_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_rocp(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, which also
        # installs rdc_rocp_tests -- except where the build found no rocprofiler-sdk or HSA
        # headers, which installs a marker in its place and is the one case that skips here.
        # An installed ROCp module was built with them, so the marker is then a failure.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_rocp_tests")
        marker = binary + ".absent"
        if os.path.isfile(marker) and not os.path.isfile(binary):
            with open(marker, encoding="utf-8") as reason:
                why = reason.read().strip()
            module = os.path.join(rocm_dir, "lib", "rdc", "librdc_rocp.so")
            assert not os.path.isfile(module), f"{module} is installed, but {why}"
            pytest.skip(why)
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120 * TIME_FACTOR)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_rocp_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_rocp_helper(self, rocm_dir):
        # The ROCp module reads profiling fields through a helper that it starts from
        # libexec/rdc: without it, every profiling field reads N/A. Needs no GPU.
        module = os.path.join(rocm_dir, "lib", "rdc", "librdc_rocp.so")
        if not os.path.exists(module):
            pytest.skip("RDC was built without the profiler module")
        helper = os.path.join(rocm_dir, "libexec", "rdc", "rdc_rocp_helper")
        assert os.path.isfile(helper) and os.access(helper, os.X_OK), (
            f"{module} is installed, but {helper} is missing or not executable"
        )

        # Started without the module's socket, the helper says so and exits 2, once its
        # libraries have loaded.
        result = subprocess.run([helper], capture_output=True, text=True, timeout=60 * TIME_FACTOR)
        assert result.returncode == 2 and "starts this program" in result.stderr, (
            f"{helper} did not start (rc={result.returncode}):\n{result.stderr[-2000:]}"
        )

        # The module's init finds the helper where the installation put it.
        probe = (
            "import ctypes, sys\n"
            "try:\n"
            "    module = ctypes.CDLL(sys.argv[1])\n"
            "except OSError as error:\n"
            "    print('load error:', error)\n"
            "    sys.exit(0)\n"
            "status = module.rdc_module_init(ctypes.c_uint64(0))\n"
            "module.rdc_module_destroy()\n"
            "print('status', status)\n"
        )
        env = {k: v for k, v in os.environ.items() if k != "RDC_DISABLE_ROCP"}
        result = subprocess.run(
            [sys.executable, "-c", probe, module],
            capture_output=True,
            text=True,
            timeout=60 * TIME_FACTOR,
            env=env,
        )
        last = result.stdout.strip().splitlines()[-1:]
        assert result.returncode == 0 and last == ["status 0"], (
            f"rdc_module_init of {module} did not find its helper (rc={result.returncode}):\n"
            f"{result.stdout[-2000:]}{result.stderr[-2000:]}"
        )

    def test_rdctst_help(self, rdctst_path):
        result = subprocess.run(
            [rdctst_path, "--rdctst_help"], capture_output=True, text=True, timeout=30
        )
        combined = (result.stdout + result.stderr).lower()
        assert "batch_mode" in combined or "rdctst_help" in combined

    def test_rdc_rdci_helpers(self, rocm_dir, rdctst_path):
        # Needs no GPU and no RDC library: rdci's text and partition helpers on their own.
        # rdctst_path skips this test unless the RDC test package is installed.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_rdci_helper_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run(
            [binary], capture_output=True, text=True, errors="replace", timeout=120
        )

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_rdci_helper_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_diag_kernels(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, which also
        # installs rdc_diag_kernel_tests. Its gtest libraries are installed beside it, so the
        # binary starts only through its own RPATH: the case runs it with LD_LIBRARY_PATH
        # removed, where a copy without one cannot even load.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_diag_kernel_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120, env=env)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_diag_kernel_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )
        assert "[  PASSED  ] 0 tests" not in result.stdout, "rdc_diag_kernel_tests ran no tests"
