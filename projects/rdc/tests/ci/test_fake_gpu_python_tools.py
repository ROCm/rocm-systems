"""The REST API and collectd plugin of python_binding against the fake amd-smi, through
embedded RDC: the REST API's DELETE of a query, and the plugin's cache options.

Runs like test_fake_gpu.py (same environment variables and helpers). Flask and collectd
need not be installed: the child processes stand in for those modules.
"""

import json
import os
import subprocess
import sys

import pytest

# The helpers and the `tools` fixture come from test_fake_gpu.py, not conftest.py:
# tests/ci/conftest.py is not installed with the suite (share/rdc/rdctst_tests/fake_gpu).
from test_fake_gpu import FACTOR, PREFIX, _missing, tools  # noqa: F401

# Imports rdc_rest_api.py from the binding in argv[1] with a stand-in for Flask, creates
# a query of GPU 0's temperature and deletes it. Prints the GPU and field group IDs
# before, during and after the query, RdcReader's own groups, the query's ID, the
# groups whose watch DELETE stopped and DELETE's reply.
_REST_API = r"""
import ctypes, json, sys, types
sys.path.insert(0, sys.argv[1])
flask = types.ModuleType("flask")
class Flask:
    def __init__(self, name):
        pass
    def route(self, rule, methods=None):
        return lambda handler: handler
flask.Flask, flask.jsonify = Flask, lambda body: body
flask.request = types.SimpleNamespace(json=None, args={})
sys.modules["flask"] = flask
import rdc_rest_api as api
from rdc_bootstrap import rdc, rdc_group_type_t, rdc_status_t
unwatch, unwatched = rdc.rdc_field_unwatch, []
def recorded_unwatch(handle, gpu_group, field_group):
    unwatched.append([getattr(gpu_group, "value", gpu_group), getattr(field_group, "value", field_group)])
    return unwatch(handle, gpu_group, field_group)
rdc.rdc_field_unwatch = recorded_unwatch
def ids(get_all_ids):
    found, count = (ctypes.c_uint32 * 64)(), ctypes.c_uint32(0)
    assert get_all_ids(api.rdc_reader.rdc_handle, found, ctypes.byref(count)) == rdc_status_t.RDC_ST_OK
    return sorted(found[: count.value])
def groups():
    return {"gpu": ids(rdc.rdc_group_get_all_ids), "field": ids(rdc.rdc_group_field_get_all_ids)}
# A GPU group of its own, so that the query's GPU group and field group IDs differ.
other = ctypes.c_uint32()
assert rdc.rdc_group_gpu_create(api.rdc_reader.rdc_handle, rdc_group_type_t.RDC_GROUP_EMPTY,
                                b"other", ctypes.byref(other)) == rdc_status_t.RDC_ST_OK
before = groups()
flask.request.json = {"gpu_index": [0], "metrics": ["RDC_FI_GPU_TEMP"]}
created = api.create_query_criteria()
during = groups()
deleted = api.delete_query_criteria(created["query_id"])
after = groups()
reader = {"gpu": api.rdc_reader.gpu_group_id.value, "field": api.rdc_reader.field_group_id.value}
rdc.rdc_stop_embedded(api.rdc_reader.rdc_handle)
rdc.rdc_shutdown()
print(json.dumps({"before": before, "during": during, "after": after, "reader": reader,
                  "query": created["query_id"], "unwatched": unwatched, "deleted": deleted}))
"""

# Imports rdc_collectd.py from the binding in argv[1] with a stand-in for collectd, and
# configures it as collectd would, with numbers as floats. Prints the update interval,
# maximum age and maximum samples of each field watch that the plugin starts.
_COLLECTD = r"""
import json, sys, types
sys.path.insert(0, sys.argv[1])
collectd = types.ModuleType("collectd")
collectd.register_config = lambda config: setattr(collectd, "config", config)
collectd.register_read = lambda read: None
sys.modules["collectd"] = collectd
import rdc_bootstrap
from rdc_bootstrap import rdc
watch, watches = rdc.rdc_field_watch, []
def recorded_watch(*args):
    watches.append(args[3:])
    return watch(*args)
rdc.rdc_field_watch = recorded_watch
import rdc_collectd
def node(key, *values):
    return types.SimpleNamespace(key=key, values=values)
collectd.config(types.SimpleNamespace(children=[
    node("embedded", True), node("field_ids", "RDC_FI_GPU_TEMP"), node("update_freq", 2.0),
    node("max_keep_age", 120.0), node("max_keep_samples", 5.0)]))
rdc.rdc_stop_embedded(rdc_collectd.g_reader.rdc_handle)
rdc.rdc_shutdown()
print(json.dumps(watches))
"""


def _child(tools, script):
    binding = os.path.join(PREFIX, "libexec", "rdc", "python_binding")
    if not os.path.isfile(os.path.join(binding, "rdc_bootstrap.py")):
        _missing("python_binding/rdc_bootstrap.py")
    env = dict(os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS="2", RDC_DISABLE_ROCP="yes")
    try:
        r = subprocess.run(
            [sys.executable, "-c", script, binding],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("python tool child hung (killed)")
    assert r.returncode == 0, f"child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_rest_api_delete_releases_the_groups_of_its_query(tools):
    # DELETE took RdcReader's field group ID for both groups of the query. RdcReader's
    # GPU group and field group have the same ID here, so DELETE stopped RdcReader's
    # watch and destroyed its groups, and the query's groups stayed watched.
    result = _child(tools, _REST_API)
    assert result["deleted"] == {"message": "Deleted successfully"}, result
    query = []
    for kind in ("gpu", "field"):
        assert len(result["during"][kind]) == len(result["before"][kind]) + 1, result
        assert result["reader"][kind] in result["before"][kind], result
        query += sorted(set(result["during"][kind]) - set(result["before"][kind]))
    assert result["unwatched"] == [query], result
    assert result["after"] == result["before"], result


def test_collectd_plugin_keeps_the_samples_its_configuration_asks_for(tools):
    # The plugin read max_keep_age and max_keep_samples and then watched with its
    # defaults, 3600 seconds and 1000 samples.
    assert _child(tools, _COLLECTD) == [[2000000, 120, 5]]
