"""rdci health on fake GPUs: a health check that cannot read its fields says
that it did not complete instead of passing, a full report still shows its
incidents, and clearing the health watches of a destroyed GPU group drops
their field group.

Runs like test_fake_gpu.py (same environment variables and helpers).
"""

import re
import time

# The helpers and the `tools` fixture come from test_fake_gpu.py, not conftest.py:
# tests/ci/conftest.py is not installed with the suite (share/rdc/rdctst_tests/fake_gpu).
from test_fake_gpu import (  # noqa: F401 (fixture)
    NUM_GPUS,
    Rdcd,
    _all_gpus_group,
    _created_id,
    tools,
)

HEALTH_FIELD_GROUP = "health-field-group"  # the field group of a health watch
HEALTH_MAX_ERROR_ITEMS = 64  # rdc.h
RDC_ST_MAX_LIMIT = 10  # rdc.h


def test_health_check_reports_a_check_that_cannot_run(tools, tmp_path):
    # After arm(), every read of the PCIe replay count fails.
    d = Rdcd(tools, tmp_path, RDC_FAKE_FAIL="amdsmi_get_pcie_info").start()
    try:
        gid = _all_gpus_group(d)
        d.ok("health", "-g", gid, "-s", "p")
        d.arm()
        out = d.ok("health", "-g", gid, "-c")
    finally:
        d.stop()
    assert "Overall Health: Warning" in out, out
    not_run = re.findall(r"The PCIe health check did not complete \(status \d+\)\.", out)
    assert len(not_run) == NUM_GPUS, out


def test_health_watch_logs_no_error_for_what_the_gpu_cannot_serve(tools, tmp_path):
    # What AMD Instinct MI300 series GPUs fail to read, with debugfs not mounted.
    fail = (
        "amdsmi_gpu_xgmi_error_status=AMDSMI_STATUS_INVAL,"
        "amdsmi_gpu_validate_ras_eeprom=AMDSMI_STATUS_NOT_SUPPORTED,"
        "amdsmi_get_gpu_bad_page_threshold=AMDSMI_STATUS_NOT_SUPPORTED"
    )
    d = Rdcd(tools, tmp_path, RDC_FAKE_FAIL=fail).start()
    try:
        gid = _all_gpus_group(d)
        d.arm()
        d.ok("health", "-g", gid, "-s", "a")
        time.sleep(2.5)  # the watch reads its fields every second
        out = d.ok("health", "-g", gid, "-c")
    finally:
        d.stop()
    # rdcd also logs an error at its first read when it has no profiler module.
    reads = ("Fetch status", "Fail to fetch", "Error get gpu")
    lines = d.out_log.read_text().splitlines()
    errors = [line for line in lines if " ERROR " in line and any(r in line for r in reads)]
    assert not errors, f"{len(errors)} errors, the first: {errors[0]}"
    assert "The XGMI health check did not complete" not in out, out
    assert out.count("The memory health check did not complete") == NUM_GPUS, out


def test_health_check_shows_the_incidents_of_a_full_report(tools, tmp_path):
    # The PCIe and XGMI checks of 33 GPUs cannot run: 66 incidents, more than a report holds.
    gpus = HEALTH_MAX_ERROR_ITEMS // 2 + 1
    fail = "amdsmi_get_pcie_info,amdsmi_gpu_xgmi_error_status"
    d = Rdcd(tools, tmp_path, gpus=gpus, RDC_FAKE_FAIL=fail).start()
    try:
        gid = _created_id(d.ok("group", "-c", "fake_full"))
        d.ok("group", "-g", gid, "-a", ",".join(str(g) for g in range(gpus)))
        d.ok("health", "-g", gid, "-s", "px")
        d.arm()
        r = d.rdci("health", "-g", gid, "-c")
    finally:
        d.stop()
    out = r.stdout + r.stderr
    assert r.returncode == RDC_ST_MAX_LIMIT, out
    assert "Overall Health: Warning" in out, out
    not_run = re.findall(r"The (?:PCIe|XGMI) health check did not complete \(status \d+\)\.", out)
    assert len(not_run) == HEALTH_MAX_ERROR_ITEMS, out
    assert "the checks after the last one, if any, did not run" in out, out


def test_health_clear_of_a_destroyed_group_drops_its_field_group(tools, tmp_path):
    d = Rdcd(tools, tmp_path).start()
    try:
        gid = _all_gpus_group(d)
        d.ok("health", "-g", gid, "-s", "p")
        assert HEALTH_FIELD_GROUP in d.ok("fieldgroup", "-l")
        d.ok("group", "-d", gid)
        # The clear drops the field group although the group is gone. It fails with 17
        # (RDC_ST_GROUP_NOT_FOUND) when ending the field watch needs the group.
        assert d.rdci("health", "-g", gid, "--clear").returncode in (0, 17)
        assert HEALTH_FIELD_GROUP not in d.ok("fieldgroup", "-l")
    finally:
        d.stop()
