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


# The statuses of the calls that take a GPU index, through embedded RDC, for each index of
# argv[2]: rdc_device_get_attributes(), rdc_device_topology_get(), rdc_get_num_partition(),
# rdc_instance_profile_get() and rdc_group_gpu_add() to an empty group.
_GPU_INDEX_CALLS = r"""
import ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 0, ctypes.byref(handle))
call("rdc_group_gpu_create", handle, 1, b"indexes", ctypes.byref(group))  # RDC_GROUP_EMPTY
out = ctypes.create_string_buffer(1 << 16)  # larger than each output structure
count = ctypes.c_uint16(0)
statuses = {}
for index in json.loads(sys.argv[2]):
    i = ctypes.c_uint32(index)
    statuses[index] = [
        lib.rdc_device_get_attributes(handle, i, out),
        lib.rdc_device_topology_get(handle, i, out),
        lib.rdc_get_num_partition(handle, i, ctypes.byref(count)),
        lib.rdc_instance_profile_get(handle, i, 0, out),  # RDC_ACCELERATOR_XCC
        lib.rdc_group_gpu_add(handle, group, i),
    ]
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps(statuses))
"""

RDC_ST_PERM_ERROR = 14


def _gpu_index_calls(tools, tmp_path, indexes, **fake):
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    env = dict(os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS="2", RDC_DISABLE_ROCP="yes", **fake)
    try:
        r = subprocess.run(
            [sys.executable, "-c", _GPU_INDEX_CALLS, bootstrap, json.dumps(indexes)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("GPU index child hung (killed)")
    assert r.returncode == 0, f"GPU index child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    return {int(k): v for k, v in json.loads(r.stdout.strip().splitlines()[-1]).items()}


def _has_cpu_support(fake_amdsmi):
    # A build with CPU support (-DBUILD_ESMI=ON) gives the fake amd-smi its CPU calls.
    with open(fake_amdsmi, "rb") as f:
        return b"amdsmi_get_cpu_socket_count" in f.read()


def test_an_index_that_names_no_gpu_is_not_found(tools, tmp_path):
    # Two GPUs, 0 and 1. The others name no GPU: GPU 2; device 1024 (bit 10) and
    # instance 1024 (bit 21), which RDC read as GPU 0; an unused bit (26); role 3; a CPU
    # and a CPU partition; type 7; instance 1 of a physical GPU; and CPU indexes that name
    # no CPU either: roles 2 and 3, and instance 1 of a physical CPU.
    cpu = 1 << 29
    cpus = [cpu, cpu | 1 << 27]
    no_cpu = [cpu | 2 << 27, cpu | 3 << 27, cpu | 1 << 11]
    no_gpu = [2, 1 << 10, 1 << 21, 1 << 26, 3 << 27, 7 << 29, 1 << 11] + cpus + no_cpu
    result = _gpu_index_calls(tools, tmp_path, [0, 1] + no_gpu)
    for gpu in (0, 1):
        assert result[gpu][:3] == [0, 0, 0] and result[gpu][4] == 0, result
    cpu_support = _has_cpu_support(tools[2])
    for index in no_gpu:
        expected = [RDC_ST_NOT_FOUND] * 5
        if index in cpus and cpu_support:
            expected[4] = 0  # a build with CPU support adds a CPU to a group, as before
        assert result[index] == expected, f"index {index:#x}: {result[index]}"


def test_a_partition_is_found_if_its_gpu_has_it(tools, tmp_path):
    # Two GPUs of 4 partitions each: partitions 0 to 3 of each GPU are found, 4 and 8 are not.
    def partition(gpu, instance):
        return (1 << 27) | (instance << 11) | gpu

    found = [partition(gpu, i) for gpu in (0, 1) for i in range(4)]
    not_found = [partition(gpu, i) for gpu in (0, 1) for i in (4, 8)]
    result = _gpu_index_calls(tools, tmp_path, found + not_found, RDC_FAKE_PARTITIONS="4")
    for index in found:
        # rdc_device_get_attributes() is left out: RDC reads no device name for a partition.
        assert result[index][1:] == [0, 0, 0, 0], f"index {index:#x}: {result[index]}"
    for index in not_found:
        assert result[index] == [RDC_ST_NOT_FOUND] * 5, f"index {index:#x}: {result[index]}"


def test_a_partition_of_a_gpu_listed_once_is_found(tools, tmp_path):
    # Two GPUs of 4 partitions each that AMD SMI lists once each, as in a container that may
    # open only one partition of each GPU. Each listed GPU counts its 4 partitions, and dynolog
    # adds partitions 0 to 3 of each.
    def partition(gpu, instance):
        return (1 << 27) | (instance << 11) | gpu

    fake = dict(RDC_FAKE_PARTITIONS="4", RDC_FAKE_LISTED="1")
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    env = dict(os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS="2", RDC_DISABLE_ROCP="yes", **fake)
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
    assert result["listed"] == [0, 1], result
    assert result["counts"] == [[0, 4]] * 2, result
    assert result["adds"] == [0] * 8, result
    assert result["physical"] == [[0, 4]] * 2, result

    # The partitions AMD SMI does not list have no processor to read: their attributes,
    # topology and profile are not found, as for a partition AMD SMI cannot identify.
    unlisted = [partition(gpu, i) for gpu in (0, 1) for i in (1, 3)]
    no_partition = [partition(0, 4), partition(1, 8), partition(2, 0)]
    result = _gpu_index_calls(tools, tmp_path, unlisted + no_partition, **fake)
    nf = RDC_ST_NOT_FOUND
    for index in unlisted:
        assert result[index] == [nf, nf, 0, nf, 0], f"index {index:#x}: {result[index]}"
    for index in no_partition:
        assert result[index] == [RDC_ST_NOT_FOUND] * 5, f"index {index:#x}: {result[index]}"


def test_a_partition_profile_that_needs_root_is_a_permission_error(tools, tmp_path):
    config = "amdsmi_get_gpu_accelerator_partition_profile_config"
    result = _gpu_index_calls(
        tools, tmp_path, [0], RDC_FAKE_FAIL=f"{config}@0=AMDSMI_STATUS_NO_PERM"
    )
    assert result[0][3] == RDC_ST_PERM_ERROR, result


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


# rdc_device_get_attributes() of each GPU, through embedded RDC (argv[2] "embedded") or rdcd
# (argv[2] its address). Prints [name, device ID, compute units, graphics version] for each.
_ATTRIBUTES = r"""
import ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
class Attr(ctypes.Structure):  # rdc_device_attributes_t in rdc/rdc.h
    _fields_ = [("device_name", ctypes.c_char * 256), ("device_id", ctypes.c_uint64),
                ("num_of_compute_units", ctypes.c_uint32),
                ("target_graphics_version", ctypes.c_uint64)]
lib.rdc_connect.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)] + [ctypes.c_char_p] * 3
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
handle = ctypes.c_void_p()
call("rdc_init", ctypes.c_uint64(0))
if sys.argv[2] == "embedded":
    call("rdc_start_embedded", 0, ctypes.byref(handle))
else:
    call("rdc_connect", sys.argv[2].encode(), ctypes.byref(handle), None, None, None)
ids, count = (ctypes.c_uint32 * 128)(), ctypes.c_uint32(0)  # RDC_MAX_NUM_DEVICES
call("rdc_device_get_all", handle, ids, ctypes.byref(count))
out = []
for i in range(count.value):
    attr = Attr()
    call("rdc_device_get_attributes", handle, ids[i], ctypes.byref(attr))
    out.append([attr.device_name.decode(), attr.device_id, attr.num_of_compute_units,
                attr.target_graphics_version])
call("rdc_stop_embedded" if sys.argv[2] == "embedded" else "rdc_disconnect", handle)
call("rdc_shutdown")
print(json.dumps(out))
"""


@pytest.mark.parametrize("mode", ["embedded", "standalone"])
def test_device_attributes_carry_the_asic_info(tools, tmp_path, mode):
    """rdc_device_get_attributes() filled the name only: the device ID, the number of compute
    units and the graphics version read as 0, and rdcd did not send them."""
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    rdcd = None
    # GPU 1's ASIC info holds what amd-smi reports for values it cannot read.
    unreadable = "amdsmi_get_gpu_asic_info@1"
    if mode == "embedded":
        env = dict(
            os.environ,
            LD_PRELOAD=tools[2],
            RDC_FAKE_GPUS=str(NUM_GPUS),
            RDC_FAKE_SENTINEL=unreadable,
        )
        target = "embedded"
    else:
        rdcd = Rdcd(tools, tmp_path, RDC_FAKE_SENTINEL=unreadable).start()
        rdcd.arm()  # an Rdcd applies the fake's faults once armed
        env = rdcd.rdci_env
        target = f"127.0.0.1:{rdcd.port}"
    try:
        r = subprocess.run(
            [sys.executable, "-c", _ATTRIBUTES, bootstrap, target],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("attributes child hung (killed)")
    finally:
        if rdcd is not None:
            rdcd.stop()
    assert r.returncode == 0, (
        f"attributes child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    )
    # The fake's amdsmi_get_gpu_asic_info() (tests/fake_amdsmi/fake_amdsmi.cc).
    want = [[f"Fake AMD Instinct GPU {g}", 0x74A1, 304, 90402] for g in range(NUM_GPUS)]
    want[1][1:] = [0, 0, 0]  # rdc.h: a value that AMD SMI does not report reads as 0
    assert json.loads(r.stdout.strip().splitlines()[-1]) == want
