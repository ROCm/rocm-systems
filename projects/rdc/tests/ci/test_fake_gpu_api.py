"""RDC API calls against the fake amd-smi: a group of all GPUs when a GPU cannot be
added, the partition count of the GPUs that rdc_device_get_all() lists, the
amd-smi version without a build string, and rdctst next to another process named
rdcd.

Runs like test_fake_gpu.py (same environment variables and helpers).
"""

import json
import os
import socket
import subprocess
import sys

import pytest

# The helpers and the `tools` fixture come from test_fake_gpu.py, not conftest.py:
# tests/ci/conftest.py is not installed with the suite (share/rdc/rdctst_tests/fake_gpu).
from test_fake_gpu import (  # noqa: F401 (tools is a fixture)
    FACTOR,
    NUM_GPUS,
    PREFIX,
    Rdcd,
    _first_file,
    _listening,
    _missing,
    tools,
)

# Creates a group of all GPUs (RDC_GROUP_DEFAULT) through embedded RDC once the
# fake's faults are armed (argv[2]), and prints the status and the group IDs
# before and after.
_ALL_GPU_GROUP = r"""
import ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
def group_ids():
    ids = (ctypes.c_uint32 * 64)()  # RDC_MAX_NUM_GROUPS
    count = ctypes.c_uint32(0)
    call("rdc_group_get_all_ids", handle, ids, ctypes.byref(count))
    return list(ids[: count.value])
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 0, ctypes.byref(handle))
before = group_ids()
open(sys.argv[2], "w").close()
status = lib.rdc_group_gpu_create(handle, 0, b"all_gpus", ctypes.byref(group))  # RDC_GROUP_DEFAULT
after = group_ids()
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps({"status": status, "before": before, "after": after}))
"""


@pytest.mark.parametrize("gpu", [1, NUM_GPUS - 1], ids=["a_middle_gpu", "the_last_gpu"])
def test_all_gpu_group_is_not_created_without_a_gpu(tools, tmp_path, gpu):
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    armed = tmp_path / "armed"
    calls = tmp_path / "fake_calls.log"
    profile = "amdsmi_get_gpu_accelerator_partition_profile"
    env = dict(
        os.environ,
        LD_PRELOAD=tools[2],
        RDC_FAKE_GPUS=str(NUM_GPUS),
        RDC_FAKE_ARM=str(armed),
        RDC_FAKE_LOG=str(calls),
        # Adding a GPU to a group reads its partition profile.
        RDC_FAKE_FAIL_ONCE=f"{profile}@{gpu}",
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", _ALL_GPU_GROUP, bootstrap, str(armed)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("group child hung (killed)")
    assert r.returncode == 0, f"group child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    failed = [line for line in calls.read_text().splitlines() if line.endswith(" !")]
    assert failed == [f"{profile} {gpu} !"], f"the fake failed {failed}"
    result = json.loads(r.stdout.strip().splitlines()[-1])
    assert result["status"] != 0, f"rdc_group_gpu_create() returned RDC_ST_OK without GPU {gpu}"
    assert result["after"] == result["before"], "the group was left behind"


RDC_ST_NOT_FOUND = 6
RDC_ST_BAD_PARAMETER = 5
RDC_ST_GROUP_NOT_FOUND = 17

# rdc_health_set() through embedded RDC on a group of GPU 0 with each components value of
# argv[2] (comma-separated), each followed by rdc_health_get(). Prints [set status, get
# status, components] for each, then the status of rdc_health_set() with 0 and with a
# component on a group that does not exist.
_HEALTH_SET = r"""
import ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
lib.rdc_health_set.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
lib.rdc_health_get.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 0, ctypes.byref(handle))
call("rdc_group_gpu_create", handle, 1, b"health", ctypes.byref(group))  # RDC_GROUP_EMPTY
call("rdc_group_gpu_add", handle, group, 0)
out = []
for components in (int(c, 0) for c in sys.argv[2].split(",")):
    status = lib.rdc_health_set(handle, group, components)
    got = ctypes.c_uint32(0xDEAD)
    out.append([status, lib.rdc_health_get(handle, group, ctypes.byref(got)), got.value])
missing = group.value + 1000
out.append([lib.rdc_health_set(handle, missing, 0), lib.rdc_health_set(handle, missing, 0x10)])
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps(out))
"""


def test_health_set_clears_with_no_component_and_refuses_unknown_bits(tools):
    """rdc_health_set() refused 0, which rdc.h says clears the setting. It kept a bit that
    names no component next to a known one, and, without a known one, cleared the setting
    and then failed. On a group that does not exist, 0 returned RDC_ST_NOT_FOUND instead
    of RDC_ST_GROUP_NOT_FOUND."""
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    env = dict(os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS=str(NUM_GPUS))
    thermal, power, unknown = 0x10, 0x20, 0x80
    values = [thermal, unknown, thermal | unknown, 0xFFFFFFFF, power, 0, 0]
    try:
        r = subprocess.run(
            [sys.executable, "-c", _HEALTH_SET, bootstrap, ",".join(map(hex, values))],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("health child hung (killed)")
    assert r.returncode == 0, f"health child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    got = json.loads(r.stdout.strip().splitlines()[-1])
    want = [
        [0, 0, thermal],
        [RDC_ST_BAD_PARAMETER, 0, thermal],
        [RDC_ST_BAD_PARAMETER, 0, thermal],
        [RDC_ST_BAD_PARAMETER, 0, thermal],
        [0, 0, power],
        [0, 0, 0],
        [RDC_ST_NOT_FOUND, 0, 0],  # as rdc_health_clear() of a group without a setting
        [RDC_ST_GROUP_NOT_FOUND, RDC_ST_GROUP_NOT_FOUND],  # a group that does not exist
    ]
    assert got == want, got


# dynolog's partition discovery through embedded RDC (RdcWrapper::listPartitionIds_() in
# dynolog/src/gpumon/amd/RdcWrapper.cpp): the partition instances gN.0 to gN.(count - 1) of
# each listed GPU N whose rdc_get_num_partition() count is above 1, each added to a group.
# Prints [status, count] for each listed GPU, the statuses of the adds, and [status, count]
# for the first partition instance of physical GPUs 0 to (listed GPUs - 1).
_DYNOLOG_PARTITIONS = r"""
import ctypes, json, sys
class EntityInfo(ctypes.Structure):
    _fields_ = [("device_index", ctypes.c_uint32), ("instance_index", ctypes.c_uint32),
                ("entity_role", ctypes.c_int), ("device_type", ctypes.c_int)]
RDC_DEVICE_ROLE_PARTITION_INSTANCE, RDC_DEVICE_TYPE_GPU, RDC_GROUP_EMPTY = 1, 0, 1
lib = ctypes.CDLL(sys.argv[1])
lib.rdc_get_entity_index_from_info.argtypes = [EntityInfo]
lib.rdc_get_entity_index_from_info.restype = ctypes.c_uint32
lib.rdc_get_num_partition.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                      ctypes.POINTER(ctypes.c_uint16)]
lib.rdc_group_gpu_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
def count(index):
    n = ctypes.c_uint16(0)
    st = lib.rdc_get_num_partition(handle, index, ctypes.byref(n))
    return [st, n.value]
def instance(device, partition):
    info = EntityInfo(device, partition, RDC_DEVICE_ROLE_PARTITION_INSTANCE, RDC_DEVICE_TYPE_GPU)
    return lib.rdc_get_entity_index_from_info(info)
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 0, ctypes.byref(handle))
gpus, n = (ctypes.c_uint32 * 128)(), ctypes.c_uint32(0)  # RDC_MAX_NUM_DEVICES
call("rdc_device_get_all", handle, gpus, ctypes.byref(n))
listed = list(gpus[: n.value])
counts = [count(g) for g in listed]
partitions = [instance(g, p) for g, (st, c) in zip(listed, counts) if st == 0 and c > 1
              for p in range(c)]
call("rdc_group_gpu_create", handle, RDC_GROUP_EMPTY, b"partitions", ctypes.byref(group))
adds = [lib.rdc_group_gpu_add(handle, group, e) for e in partitions]
physical = [count(instance(s, 0)) for s in range(len(listed))]
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps({"listed": listed, "counts": counts, "adds": adds, "physical": physical}))
"""


@pytest.mark.parametrize("parts", [1, 2, 8], ids=["spx", "dpx", "cpx"])
def test_listed_partition_counts_one(tools, tmp_path, parts):
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    gpus = 2
    env = dict(
        os.environ,
        LD_PRELOAD=tools[2],
        RDC_FAKE_GPUS=str(gpus),
        RDC_FAKE_PARTITIONS=str(parts),
        RDC_DISABLE_ROCP="yes",
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", _DYNOLOG_PARTITIONS, bootstrap],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("partition child hung (killed)")
    assert r.returncode == 0, f"partition child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    result = json.loads(r.stdout.strip().splitlines()[-1])
    listed = gpus * parts
    assert result["listed"] == list(range(listed)), result
    # Each listed GPU is one partition, so dynolog adds no partition instances.
    assert result["counts"] == [[0, 1]] * listed, result
    assert result["adds"] == [], result
    # Physical GPUs 0 and 1 keep their partition count; there is no physical GPU 2 or
    # later.
    missing = [RDC_ST_NOT_FOUND, 0]
    assert result["physical"] == [[0, parts]] * gpus + [missing] * (listed - gpus), result


def test_amdsmi_version_without_a_build_string(tools, tmp_path):
    # amdsmi_get_lib_version() reports 27.0.0 with a NULL build string, which
    # amd-smi never does.
    d = Rdcd(tools, tmp_path, RDC_FAKE_VERSION_BUILD_NULL=1).start()
    try:
        out = d.ok("discovery", "-v")
    finally:
        d.stop()
    assert "AMDSMI Library : 27.0.0" in out, out


# rdctst's standalone tests connect to localhost:50051 (tests/rdc_tests/functional).
RDCTST_PORT = 50051

# A process named rdcd that rdctst did not start.
_DECOY = r"""
import ctypes, time
ctypes.CDLL(None).prctl(15, b"rdcd", 0, 0, 0)  # PR_SET_NAME
print("ready", flush=True)
time.sleep(600)
"""


def _rdctst():
    rdctst = _first_file(
        os.path.join(PREFIX, "share", "rdc", "rdctst_tests", "rdctst"),
        os.path.join(PREFIX, "share", "rdc", "rdctst"),
    )
    if rdctst is None:
        _missing("rdctst")
    if _listening(RDCTST_PORT):
        pytest.skip(f"port {RDCTST_PORT}, which rdctst's own rdcd needs, is in use")
    return rdctst


def test_rdctst_leaves_another_rdcd_alone(tools):
    rdctst = _rdctst()
    rdcd, _, fake = tools
    # Started first, the decoy comes before rdctst's rdcd in /proc.
    decoy = subprocess.Popen([sys.executable, "-c", _DECOY], stdout=subprocess.PIPE, text=True)
    try:
        assert decoy.stdout.readline().strip() == "ready"
        with open(f"/proc/{decoy.pid}/comm") as comm:
            assert comm.read().strip() == "rdcd"
        env = dict(os.environ, LD_PRELOAD=fake, RDC_FAKE_GPUS=str(NUM_GPUS))
        try:
            r = subprocess.run(
                [rdctst, "-b", f"--start_rdcd={rdcd}"],
                env=env,
                capture_output=True,
                text=True,
                timeout=300 * FACTOR,
            )
        except subprocess.TimeoutExpired:
            pytest.fail("rdctst hung (killed)")
        assert r.returncode == 0, (
            f"rdctst exited {r.returncode}\n{r.stdout[-3000:]}{r.stderr[-2000:]}"
        )
        assert decoy.poll() is None, "rdctst stopped a process named rdcd that it did not start"
        assert not _listening(RDCTST_PORT), "rdctst left its rdcd running"
    finally:
        decoy.kill()
        decoy.wait()


def test_rdctst_does_not_start_rdcd_on_a_busy_port(tools):
    rdctst = _rdctst()
    rdcd, _, fake = tools
    env = dict(os.environ, LD_PRELOAD=fake, RDC_FAKE_GPUS=str(NUM_GPUS))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", RDCTST_PORT))
        other.listen()
        try:
            r = subprocess.run(
                [rdctst, "-b", f"--start_rdcd={rdcd}"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120 * FACTOR,
            )
        except subprocess.TimeoutExpired:
            pytest.fail("rdctst hung (killed)")
    assert r.returncode != 0, "rdctst passed without an rdcd of its own"
    assert f"localhost:{RDCTST_PORT} is in use" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("start", [True, False], ids=["start_rdcd", "running_rdcd"])
def test_rdctst_does_not_wait_on_a_port_that_does_not_answer(tools, start):
    # A listener that does not accept, with its accept queue full: the kernel drops further
    # connection requests, and a blocking connect() waits for minutes. rdctst checks the port
    # before it starts its rdcd, or, with --start_rdcd= (no path), before it tests the rdcd
    # there.
    rdctst = _rdctst()
    rdcd, _, fake = tools
    env = dict(os.environ, LD_PRELOAD=fake, RDC_FAKE_GPUS=str(NUM_GPUS))
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
        other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        other.bind(("127.0.0.1", RDCTST_PORT))
        other.listen(0)
        queued = []
        try:
            # Fill the queue: connections until one is not taken within a second.
            for _ in range(8):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                queued.append(s)
                s.settimeout(1)
                try:
                    s.connect(("127.0.0.1", RDCTST_PORT))
                except socket.timeout:
                    break
            else:
                pytest.skip("the listener's queue did not fill")
            try:
                r = subprocess.run(
                    [rdctst, "-b", f"--start_rdcd={rdcd if start else ''}"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30 * FACTOR,
                )
            except subprocess.TimeoutExpired:
                pytest.fail("rdctst waited on the port (killed)")
        finally:
            for s in queued:
                s.close()
    assert r.returncode != 0, "rdctst passed without an rdcd that answers"
    # Each branch prints its own message.
    expected = (
        f"localhost:{RDCTST_PORT} does not answer. Free the port"
        if start
        else f"rdcd on localhost:{RDCTST_PORT} does not answer. Exiting test."
    )
    assert expected in r.stdout, r.stdout[-3000:]
