"""
GoogleTest runner -- executes the rdctst binary in embedded batch mode and the
GoogleTest binaries that run without a GPU.
"""

import subprocess
import os
import pytest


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

    def test_rdc_partition_count(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_partition_count_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_partition_count_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_partition_count_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_client_shutdown(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed. rdctst
        # is built only with the standalone client, so rdc_client_tests must be too.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_client_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_client_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_power_usage(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_power_usage_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_power_usage_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_power_usage_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_link_status(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_link_status_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_link_status_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_link_status_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_metric_fetcher(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_metric_fetcher_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_metric_fetcher_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        # If the destructor can hang again, this binary hangs and the timeout fails this test.
        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_metric_fetcher_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_config(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_config_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_config_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_config_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_health(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_health_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_health_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_health_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_cache_bounds(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed, and
        # every build that installs rdctst also installs rdc_cache_bounds_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_cache_bounds_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_cache_bounds_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_rocr_lifetime(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed. Needs no GPU: the
        # binary runs the ROCr diagnostic module against fake HSA calls. It is built with the
        # module, so it is in every RDC test package that ships the module.
        module = os.path.join(rocm_dir, "lib", "rdc", "librdc_rocr.so")
        if not os.path.exists(module):
            pytest.skip("RDC was built without the ROCr diagnostic module")
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_rocr_lifetime_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_rocr_lifetime_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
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

    def test_rdc_updater(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed,
        # which also installs rdc_updater_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_updater_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_updater_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_gpu_table(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed,
        # which also installs rdc_gpu_table_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_gpu_table_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_gpu_table_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_smi_diag(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed,
        # which also installs rdc_smi_diag_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_smi_diag_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_smi_diag_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdc_notification(self, rocm_dir, rdctst_path):
        # rdctst_path skips this test unless the RDC test package is installed,
        # which also installs rdc_notification_tests.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_notification_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_notification_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

    def test_rdctst_help(self, rdctst_path):
        result = subprocess.run(
            [rdctst_path, "--rdctst_help"], capture_output=True, text=True, timeout=30
        )
        combined = (result.stdout + result.stderr).lower()
        assert "batch_mode" in combined or "rdctst_help" in combined

    def test_rdc_topology(self, rocm_dir, rdctst_path):
        # Needs no GPU: the binary runs the topology code against fake AMD SMI calls.
        # rdctst_path skips this test unless the RDC test package is installed.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_topology_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=120)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_topology_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )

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
        # Needs no GPU: the binary checks the diagnostic kernels committed in the source tree it
        # was built from, and skips its tests when that tree is not reachable from the install.
        # rdctst_path skips this test unless the RDC test package is installed.
        binary = os.path.join(rocm_dir, "share", "rdc", "rdctst_tests", "rdc_diag_kernel_tests")
        assert os.path.isfile(binary), f"{binary} is missing from the RDC test package"

        result = subprocess.run([binary], capture_output=True, text=True, timeout=60)

        print(result.stdout)
        if result.stderr:
            print(result.stderr)

        assert result.returncode == 0, (
            f"rdc_diag_kernel_tests failed (rc={result.returncode}):\n{result.stdout[-2000:]}"
        )
        if "kernel source tree not available" in result.stdout:
            pytest.skip("the kernel source tree is not reachable from the installed test")
        assert "[  PASSED  ] 0 tests" not in result.stdout, "rdc_diag_kernel_tests ran no tests"
