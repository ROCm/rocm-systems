"""GPU and field group calls against the fake amd-smi through embedded RDC: a GPU group
type that rdc.h does not define, and the field group of job statistics (ID 0).

Runs like test_fake_gpu.py (same environment variables and helpers).
"""

import json
import os
import subprocess
import sys

import pytest

# The helpers and the `tools` fixture come from test_fake_gpu.py, not conftest.py:
# tests/ci/conftest.py is not installed with the suite (share/rdc/rdctst_tests/fake_gpu).
from test_fake_gpu import FACTOR, PREFIX, _first_file, _missing, tools  # noqa: F401

RDC_ST_BAD_PARAMETER = 5
RDC_ST_MAX_LIMIT = 10
RDC_MAX_NUM_FIELD_GROUPS = 64

# Creates GPU groups of the types in argv[2], then field groups until one fails, then adds
# a field to field group 0. Prints the statuses and the counts.
_GROUPS = r"""
import ctypes, json, sys
class FieldGroupInfo(ctypes.Structure):
    _fields_ = [("count", ctypes.c_uint32), ("group_name", ctypes.c_char * 256),
                ("field_ids", ctypes.c_uint32 * 128)]
lib = ctypes.CDLL(sys.argv[1])
lib.get_field_id_from_name.restype = ctypes.c_uint32
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
def group_ids():
    ids, count = (ctypes.c_uint32 * 64)(), ctypes.c_uint32(0)  # RDC_MAX_NUM_GROUPS
    call("rdc_group_get_all_ids", handle, ids, ctypes.byref(count))
    return list(ids[: count.value])
def job_fields():
    info = FieldGroupInfo()
    call("rdc_group_field_get_info", handle, 0, ctypes.byref(info))
    return list(info.field_ids[: info.count])
handle, group, field_group = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 0, ctypes.byref(handle))
before = group_ids()
types = [lib.rdc_group_gpu_create(handle, ctypes.c_int(t), b"typed", ctypes.byref(group))
         for t in json.loads(sys.argv[2])]
groups = len(group_ids()) - len(before)
temp = (ctypes.c_uint32 * 1)(lib.get_field_id_from_name(b"RDC_FI_GPU_TEMP"))
creates = []
while len(creates) < 65 and (not creates or creates[-1] == 0):  # the 65th must fail
    name = b"fields%d" % len(creates)
    creates.append(lib.rdc_group_field_create(handle, 1, temp, name, ctypes.byref(field_group)))
clock_max = lib.get_field_id_from_name(b"RDC_FI_GPU_CLOCK_MAX")
add = lib.rdc_group_field_add_field(handle, 0, clock_max)
jobs = job_fields()
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps({"types": types, "groups": groups, "creates": creates, "add": add,
                  "jobs": jobs, "clock_max": clock_max}))
"""


def _groups(tools, types):
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _missing("librdc_bootstrap.so")
    env = dict(os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS="2", RDC_DISABLE_ROCP="yes")
    try:
        r = subprocess.run(
            [sys.executable, "-c", _GROUPS, bootstrap, json.dumps(types)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("group child hung (killed)")
    assert r.returncode == 0, f"group child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_an_undefined_group_type_creates_no_group(tools):
    # rdc_group_type_t has RDC_GROUP_DEFAULT (0) and RDC_GROUP_EMPTY (1) only.
    result = _groups(tools, [2, 99, -1, 0x7FFFFFFF])
    assert result["types"] == [RDC_ST_BAD_PARAMETER] * 4, result
    assert result["groups"] == 0, result


def test_users_have_every_field_group_and_job_fields_stay(tools):
    result = _groups(tools, [])
    # The field group of job statistics takes none of the RDC_MAX_NUM_FIELD_GROUPS.
    assert result["creates"] == [0] * RDC_MAX_NUM_FIELD_GROUPS + [RDC_ST_MAX_LIMIT], result
    assert result["add"] == RDC_ST_BAD_PARAMETER, result
    assert result["clock_max"] not in result["jobs"], result
