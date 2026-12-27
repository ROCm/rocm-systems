"""Job statistics against the fake amd-smi: every GPU of the job, by its ID.

Runs like test_fake_gpu.py (same environment variables and helpers).
"""

import json
import os
import re
import subprocess
import sys
import time

import pytest

# The helpers and the `tools` fixture come from test_fake_gpu.py, not conftest.py:
# tests/ci/conftest.py is not installed with the suite (share/rdc/rdctst_tests/fake_gpu).
from test_fake_gpu import (  # noqa: F401 (tools is a fixture)
    FACTOR,
    NUM_GPUS,
    PREFIX,
    Rdcd,
    _created_id,
    _first_file,
    golden,
    tools,
)
from test_fake_gpu import _missing as _not_installed

RDC_ST_NOT_FOUND = 6  # rdc_status_t in include/rdc/rdc.h; rdci exits with it
RDC_ST_MAX_LIMIT = 10
RDC_FI_GPU_MEMORY_USAGE = 501
RDC_FI_GPU_MEMORY_TOTAL = 502
PARTITION_G0_1 = (1 << 27) | (1 << 11)  # partition 1 of GPU 0, see RdcEntityCodec.h
GPU_ID_INVALID = 0xFFFFFFFF  # include/rdc/rdc.h's (-1) in a uint32_t gpu_id

# rdc_job_get_stats() through the installed Python binding, in a child process with
# rdci's environment: prints num_gpus and the summary's gpu_id, which rdci does not show.
_JOB_INFO = """
import ctypes, sys
sys.path.insert(0, sys.argv[1])
from rdc_bootstrap import rdc, rdc_handle_t, rdc_job_info_t, rdc_status_t
ok = rdc_status_t.RDC_ST_OK
handle = rdc_handle_t()
assert rdc.rdc_init(0) == ok
assert rdc.rdc_connect(sys.argv[2].encode(), ctypes.byref(handle), None, None, None) == ok
buffer = ctypes.create_string_buffer(1 << 16)
info = ctypes.cast(buffer, ctypes.POINTER(rdc_job_info_t))
job = ctypes.create_string_buffer(sys.argv[3].encode(), 64)
assert rdc.rdc_job_get_stats(handle, job, info) == ok
print(info.contents.num_gpus, info.contents.summary.gpu_id)
assert rdc.rdc_disconnect(handle) == ok
"""

# As _JOB_INFO, but prints the summary's PCIe recovery, NAK sent and NAK received counts,
# which rdci does not show. It reads them right after pcie_total, where rdc.h has them, so
# rdc_bootstrap.py's structure need not list them.
_PCIE_COUNTS = _JOB_INFO.replace(
    "print(info.contents.num_gpus, info.contents.summary.gpu_id)",
    """from rdc_bootstrap import rdc_gpu_usage_info_t, rdc_stats_summary_t
at = (rdc_job_info_t.summary.offset + rdc_gpu_usage_info_t.pcie_total.offset
      + ctypes.sizeof(rdc_stats_summary_t))
print(*(ctypes.c_uint32.from_buffer(buffer, at + 4 * i).value for i in range(3)))""",
)


def _memory_utilization(gpu):
    # RDC divides the memory used by 1% of the total memory, in integers.
    total = golden.expected(RDC_FI_GPU_MEMORY_TOTAL, gpu)
    return golden.expected(RDC_FI_GPU_MEMORY_USAGE, gpu) // (total // 100)


# rdci row -> reading of fake GPU g. Readings are constant: max == min == average.
STATS = {
    "Power Usage (Watts)": lambda g: golden.reading("SOCKET_POWER_W", g),
    "GPU Clock (MHz)": lambda g: golden.reading("GFX_CLK_MHZ", g),
    "Memory Clock (MHz)": lambda g: golden.reading("MEM_CLK_MHZ", g),
    "GPU Utilization (%)": lambda g: golden.reading("GFX_ACTIVITY_PCT", g),
    "Memory Utilization (%)": _memory_utilization,
    "GPU Temperature (Celsius)": lambda g: golden.reading("TEMP_EDGE_C", g),
    "PCIe Total Bandwidth (megabytes)": lambda g: golden.reading("PCIE_BANDWIDTH_MBPS", g),
}


def _sections(out):
    """Split `rdci stats -j -v` output into {"Summary": text, "GPU <id>": text}."""
    sections, name = {}, None
    for line in out.splitlines():
        m = re.match(r"\|\s+(Summary|GPU \S+)\s*$", line)
        if m:
            name = m.group(1)
            sections[name] = ""
        elif name:
            sections[name] += line + "\n"
    return sections


def _stat(text, label):
    """(max, min, average, SD) of a row, or None for a row without samples (N/A)."""
    row = (
        rf"\|[ \t]*{re.escape(label)}[ \t]*\|[ \t]*(N/A|Max: (\S+) Min: (\S+) Avg: (\S+) SD: (\S+))"
    )
    m = re.search(row, text)
    assert m, f"no '{label}' row in:\n{text}"
    return None if m.group(1) == "N/A" else tuple(float(v) for v in m.groups()[1:])


def _memory_used(text):
    m = re.search(r"Max GPU Memory Used \(bytes\)\s*\|\s*(\d+)", text)
    assert m, f"no memory used row in:\n{text}"
    return int(m.group(1))


def _missing(out, rows):
    sections = _sections(out)
    return [
        (name, label)
        for name, label in rows
        if name not in sections or _stat(sections[name], label) is None
    ]


def _run_job(d, entities, rows, job="job_all_gpus"):
    """Run a job on `entities` until each (section, row) in `rows` has samples.

    Returns rdci's verbose output while the job runs and after it stops, and
    the parsed JSON output.
    """
    gid = _created_id(d.ok("group", "-c", job))
    d.ok("group", "-g", gid, "-a", ",".join(str(e) for e in entities))
    d.ok("stats", "-s", job, "-g", gid)
    deadline = time.monotonic() + 10 * FACTOR
    running = d.ok("stats", "-j", job, "-v")
    while _missing(running, rows) and time.monotonic() < deadline:
        time.sleep(0.2)
        running = d.ok("stats", "-j", job, "-v")
    missing = _missing(running, rows)
    assert not missing, f"no samples after {10 * FACTOR} s for {missing}:\n{running}"
    d.ok("stats", "-x", job)
    stopped = d.ok("stats", "-j", job, "-v")
    data = json.loads(d.ok("stats", "-j", job, "-v", "--json"))
    d.ok("stats", "-r", job)
    return running, stopped, data


def _job_info(d, job, script=_JOB_INFO):
    """(num_gpus, summary gpu_id) of rdc_job_get_stats() for `job`, or what `script` prints."""
    binding = os.path.join(PREFIX, "libexec", "rdc", "python_binding")
    if not os.path.isfile(os.path.join(binding, "rdc_bootstrap.py")):
        _not_installed("python_binding/rdc_bootstrap.py")
    r = subprocess.run(
        [sys.executable, "-c", script, binding, f"127.0.0.1:{d.port}", job],
        env=d.rdci_env,
        capture_output=True,
        text=True,
        timeout=30 * FACTOR,
    )
    assert r.returncode == 0, f"rdc_job_get_stats -> {r.returncode}\n{r.stdout}{r.stderr}"
    return tuple(int(v) for v in r.stdout.split())


def _rows(gpus):
    return [(f"GPU {g}", label) for g in gpus for label in STATS]


def _gpu_keys(data):
    return {key for key in data if key.startswith("gpu_")}


def _check(out, gpus):
    """Each GPU's section shows its own readings; the summary covers all of them."""
    sections = _sections(out)
    assert sorted(sections) == sorted(["Summary"] + [f"GPU {g}" for g in gpus]), out
    for label, reading in STATS.items():
        values = [reading(g) for g in gpus]
        for g, value in zip(gpus, values):
            assert _stat(sections[f"GPU {g}"], label) == (value, value, value, 0), (g, label, out)
        # The summary average is the integer mean of the GPU averages.
        summary = (max(values), min(values), sum(values) // len(values), 0)
        assert _stat(sections["Summary"], label) == summary, (label, out)
    used = [golden.expected(RDC_FI_GPU_MEMORY_USAGE, g) for g in gpus]
    for g, value in zip(gpus, used):
        assert _memory_used(sections[f"GPU {g}"]) == value, (g, out)
    assert _memory_used(sections["Summary"]) == max(used), out


@pytest.fixture
def make_rdcd(tools, tmp_path):  # noqa: F811 (the fixture)
    started = []

    def make(**fake_env):
        d = Rdcd(tools, tmp_path, **fake_env).start()
        started.append(d)
        return d

    yield make
    for d in started:
        code = d.stop()
        assert code == 0, f"rdcd exited with {code} after SIGTERM\n{d.output()}"


def test_job_stats_cover_every_gpu_of_the_group(make_rdcd):
    d = make_rdcd()
    running, stopped, data = _run_job(d, [1, 3], _rows([1, 3]))
    _check(running, [1, 3])
    _check(stopped, [1, 3])
    assert _gpu_keys(data) == {"gpu_1", "gpu_3"}
    for g in (1, 3):
        power = STATS["Power Usage (Watts)"](g)
        assert data[f"gpu_{g}"]["power_usage_max"] == power, data


def test_job_stats_summary_is_not_a_gpu(make_rdcd):
    # With GPU 0 in the job, a summary gpu_id of 0 would name it.
    d = make_rdcd()
    gid = _created_id(d.ok("group", "-c", "job_summary"))
    d.ok("group", "-g", gid, "-a", "0,1")
    d.ok("stats", "-s", "job_summary", "-g", gid)
    assert _job_info(d, "job_summary") == (2, GPU_ID_INVALID)
    d.ok("stats", "-r", "job_summary")


def test_job_stats_count_the_pcie_errors_of_the_job(make_rdcd):
    # The fake GPUs count PCIe NAKs and link recoveries all the time: every 10 ms, GPUs 0
    # and 1 together count 3 NAKs sent, twice as many received and three times as many
    # recoveries. A job reports how many they counted while it ran, which RDC can only
    # tell from their counts at its start.
    d = make_rdcd(gpus=2)
    gid = _created_id(d.ok("group", "-c", "job_pcie"))
    d.ok("group", "-g", gid, "-a", "0,1")
    time.sleep(1)  # the GPUs' counts at the start then exceed what the job counts
    began = time.monotonic()
    d.ok("stats", "-s", "job_pcie", "-g", gid)
    time.sleep(0.1)
    running = _job_info(d, "job_pcie", _PCIE_COUNTS)
    assert len(running) == 3 and min(running) > 0, running
    d.ok("stats", "-x", "job_pcie")
    seconds = time.monotonic() - began
    stopped = _job_info(d, "job_pcie", _PCIE_COUNTS)
    for count, at_first, times in zip(stopped, running, (3, 1, 2)):
        assert at_first <= count <= times * (300 * seconds + 3), (running, stopped, seconds)
    time.sleep(0.1)
    assert _job_info(d, "job_pcie", _PCIE_COUNTS) == stopped  # a stopped job counts no more
    d.ok("stats", "-r", "job_pcie")


# rdc_job_start_stats() and rdc_job_get_stats() through embedded RDC in manual mode, which
# reads nothing in the background, for a job of GPU 0. Prints how many times each call read
# the metrics of each GPU, from the fake's call log (argv[2]).
_METRICS_READS = r"""
import collections, ctypes, json, sys
lib = ctypes.CDLL(sys.argv[1])
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
def reads():
    with open(sys.argv[2]) as f:
        return collections.Counter(
            line.split()[1] for line in f if line.startswith("amdsmi_get_gpu_metrics_info "))
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
job = ctypes.create_string_buffer(b"job_reads", 64)
info = ctypes.create_string_buffer(1 << 16)  # larger than rdc_job_info_t
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", 1, ctypes.byref(handle))  # RDC_OPERATION_MODE_MANUAL
call("rdc_group_gpu_create", handle, 1, b"job_reads", ctypes.byref(group))  # RDC_GROUP_EMPTY
call("rdc_group_gpu_add", handle, group, 0)
out = {}
for name, args in (("rdc_job_start_stats", (handle, group, job, ctypes.c_uint64(1000000))),
                   ("rdc_job_get_stats", (handle, job, info))):
    before = reads()
    call(name, *args)
    out[name] = dict(reads() - before)
call("rdc_job_stop_stats", handle, job)
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
print(json.dumps(out))
"""


def test_job_stats_read_the_metrics_of_each_gpu_once(tools, tmp_path):  # noqa: F811 (fixture)
    # A job's start and its statistics take the counts of every GPU. A GPU's three PCIe
    # counts come from its gpu_metrics, which one bulk fetch reads for all three.
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _not_installed("librdc_bootstrap.so")
    calls = tmp_path / "fake_calls.log"
    env = dict(
        os.environ, LD_PRELOAD=tools[2], RDC_FAKE_GPUS=str(NUM_GPUS), RDC_FAKE_LOG=str(calls)
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", _METRICS_READS, bootstrap, str(calls)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("job child hung (killed)")
    assert r.returncode == 0, f"job child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    reads = json.loads(r.stdout.strip().splitlines()[-1])
    once = {str(g): 1 for g in range(NUM_GPUS)}
    assert reads == {"rdc_job_start_stats": once, "rdc_job_get_stats": once}, reads


# A job of GPU 0 through embedded RDC in the mode argv[4] names (0 automatic, 1 manual). The
# fake sends GPU 0's process start and end (pid 1000) once argv[3] exists, which the child
# creates after the job starts. Then, by argv[5]: "update" calls rdc_field_update_all(h, 1) and
# reads the job before it stops; "async" calls rdc_field_update_all(h, 0) and reads the job until
# it lists a process with a stop time (at most argv[6] seconds); "stop" stops the job right away;
# "held" stops it once a read holds the events (the RDC_FAKE_EVENT_HOLD file exists, at most
# argv[6] seconds), and
# prints how long the stop took instead if that was 0.5 s or more. It prints each process of the
# job: [pid, start time set, stop time set].
_PROCESS_EVENTS = r"""
import ctypes, json, os, sys, time
sys.path.insert(0, sys.argv[1])
from rdc_bootstrap import rdc_job_info_t
lib = ctypes.CDLL(sys.argv[2])
mode, step, wait_s = int(sys.argv[4]), sys.argv[5], float(sys.argv[6])
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
handle, group = ctypes.c_void_p(), ctypes.c_uint32()
job = ctypes.create_string_buffer(b"job_processes", 64)
info = rdc_job_info_t()
def processes():
    call("rdc_job_get_stats", handle, job, ctypes.byref(info))
    return [[p.pid, p.start_time != 0, p.stop_time != 0]
            for p in info.processes[: info.num_processes]]
call("rdc_init", ctypes.c_uint64(0))
call("rdc_start_embedded", mode, ctypes.byref(handle))
call("rdc_group_gpu_create", handle, 1, b"job_processes", ctypes.byref(group))  # RDC_GROUP_EMPTY
call("rdc_group_gpu_add", handle, group, 0)
call("rdc_job_start_stats", handle, group, job, ctypes.c_uint64(1000000))
open(sys.argv[3], "w").close()
if step == "update":
    call("rdc_field_update_all", handle, 1)
    print(json.dumps(processes()))
elif step == "async":
    call("rdc_field_update_all", handle, 0)
    deadline = time.monotonic() + wait_s
    while processes() != [[1000, True, True]] and time.monotonic() < deadline:
        time.sleep(0.05)
    print(json.dumps(processes()))
elif step == "held":
    deadline = time.monotonic() + wait_s
    while not os.path.exists(os.environ["RDC_FAKE_EVENT_HOLD"]) and time.monotonic() < deadline:
        time.sleep(0.01)
start = time.monotonic()
call("rdc_job_stop_stats", handle, job)
took = time.monotonic() - start
if step == "stop":
    print(json.dumps(processes()))
elif step == "held":
    print(json.dumps(processes() if took < 0.5 else {"stop took s": round(took, 3)}))
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
"""


def _embedded_child(fake_tools, tmp_path, script, args, **fake_env):
    """Runs script in a child with the fake amd-smi and RDC_FAKE_ARM=<tmp_path>/arm; argv[1] is
    the Python binding's directory, argv[2] librdc_bootstrap.so, argv[3] the arm file, then args.
    Returns the JSON of the child's last line of output."""
    bootstrap = _first_file(os.path.join(PREFIX, "lib", "librdc_bootstrap.so"))
    if bootstrap is None:
        _not_installed("librdc_bootstrap.so")
    binding = os.path.join(PREFIX, "libexec", "rdc", "python_binding")
    if not os.path.isfile(os.path.join(binding, "rdc_bootstrap.py")):
        _not_installed("python_binding/rdc_bootstrap.py")
    arm = tmp_path / "arm"
    env = dict(
        os.environ,
        LD_PRELOAD=fake_tools[2],
        RDC_FAKE_GPUS=str(NUM_GPUS),
        RDC_FAKE_EVENT_MASKS="1",
        RDC_FAKE_ARM=str(arm),
        **fake_env,
    )
    try:
        r = subprocess.run(
            [sys.executable, "-c", script, binding, bootstrap, str(arm), *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60 * FACTOR,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("embedded child hung (killed)")
    assert r.returncode == 0, f"embedded child exited {r.returncode}\n{r.stdout}{r.stderr[-3000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "mode, step",
    [(1, "update"), (1, "async"), (1, "stop"), (0, "stop"), (0, "held")],
    ids=["manual-update", "manual-async-update", "manual-stop", "auto-stop", "auto-held-read"],
)
def test_job_stats_list_a_process_that_ends_before_the_job_stops(tools, tmp_path, mode, step):  # noqa: F811 (fixture)
    # Process starts and ends come as events, which RDC does not read with the fields. Each
    # update applies those that arrived, in the background too, and so does a job's stop, so
    # a process that ended just before has its stop time. In automatic mode the notification
    # thread also reads them, but rests a second between reads. As amd-smi, the fake keeps the
    # events that a read took until that read's wait ends (RDC_FAKE_EVENT_HOLD), here up to
    # 2 seconds: "auto-held-read" fails if the notification thread's reads wait, since a stop
    # meanwhile then waits for the read that holds the events. The unit test
    # WatchTable.AReadComesAfterTheEventsThatAnotherReadTook shows that such a stop gets them.
    held = {}
    if step == "held":
        held = dict(RDC_FAKE_EVENT_HOLD=str(tmp_path / "held"), RDC_FAKE_EVENT_WAIT_MS="2000")
    processes = _embedded_child(
        tools,
        tmp_path,
        _PROCESS_EVENTS,
        [str(mode), step, str(10 * FACTOR)],
        RDC_FAKE_EVENTS="12@0,13@0",  # AMDSMI_EVT_NOTIF_PROCESS_START, _END of GPU 0
        **held,
    )
    assert processes == [[1000, True, True]]


# A watch of GPU 0's VM fault events (RDC_EVNT_NOTIF_VMFAULT) through embedded RDC in manual
# mode. The fake sends a VM fault of GPU 0 once argv[3] exists, which the child creates after
# the watch starts; it calls rdc_field_update_all(h, 1) and prints the status of the field's
# latest value and its text.
_EVENT_WATCH = r"""
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
from rdc_bootstrap import rdc_field_value
lib = ctypes.CDLL(sys.argv[2])
U32, U64 = ctypes.c_uint32, ctypes.c_uint64
lib.rdc_field_watch.argtypes = [ctypes.c_void_p, U32, U32, U64, ctypes.c_double, U32]
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
handle, group, fields = ctypes.c_void_p(), U32(), U32()
call("rdc_init", U64(0))
call("rdc_start_embedded", 1, ctypes.byref(handle))  # RDC_OPERATION_MODE_MANUAL
call("rdc_group_gpu_create", handle, 1, b"vm_faults", ctypes.byref(group))  # RDC_GROUP_EMPTY
call("rdc_group_gpu_add", handle, group, 0)
call("rdc_group_field_create", handle, 1, (U32 * 1)(2000), b"vm_faults", ctypes.byref(fields))
call("rdc_field_watch", handle, group, fields, U64(1000000), 60.0, 10)
open(sys.argv[3], "w").close()
call("rdc_field_update_all", handle, 1)
value = rdc_field_value()
st = lib.rdc_field_get_latest_value(handle, 0, 2000, ctypes.byref(value))
print(json.dumps([st, value.value.str.decode() if st == 0 else None]))
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
"""


def test_manual_mode_update_delivers_event_fields_to_a_watch(tools, tmp_path):  # noqa: F811 (fixture)
    # Event fields are not read with the other fields: their samples come with the events,
    # which an update in manual mode applies.
    latest = _embedded_child(
        tools,
        tmp_path,
        _EVENT_WATCH,
        [],
        RDC_FAKE_EVENTS="1@0",  # AMDSMI_EVT_NOTIF_VMFAULT of GPU 0
    )
    assert latest == [0, "fake event 1"]


@pytest.mark.parametrize(
    "faults, reads", [(3, 2), (1100, 16)], ids=["a-few-events", "more-than-16-times-64-events"]
)
def test_an_update_reads_waiting_events_until_none_wait_at_most_16_times(  # noqa: F811 (fixture)
    tools, tmp_path, faults, reads
):
    # An update reads the events until a read finds none waiting: one read takes a few events
    # and the next finds none. GPUs that send events without pause cannot hold an update: it
    # reads at most 16 times 64 events, and leaves the rest for the next update.
    calls = tmp_path / "calls"
    latest = _embedded_child(
        tools,
        tmp_path,
        _EVENT_WATCH,
        [],
        RDC_FAKE_EVENTS=",".join(["1@0"] * faults),  # VM faults of GPU 0
        RDC_FAKE_LOG=str(calls),
    )
    assert latest == [0, "fake event 1"]
    made = [
        c
        for c in calls.read_text().splitlines()
        if c.startswith("amdsmi_get_gpu_event_notification ")
    ]
    assert len(made) == reads


# 256 jobs of GPU 0 through embedded RDC in manual mode, job0 to job255, on one group: once a
# client unwatches a group's job fields, another job can start on the group. Once argv[3] exists,
# the fake sends GPU 0's process start and end (pid 1000) and fails event mask writes. One more
# job, of GPU 1, stops job0 to make room, then fails on GPU 1's event mask, so job0 stays,
# stopped. It prints the status of that start and job0's processes: [pid, start time set, stop
# time set].
_JOB_STOPPED_FOR_ROOM = r"""
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
from rdc_bootstrap import rdc_job_info_t
lib = ctypes.CDLL(sys.argv[2])
U32, U64 = ctypes.c_uint32, ctypes.c_uint64
def call(name, *args):
    st = getattr(lib, name)(*args)
    if st != 0:
        sys.exit(f"{name} returned {st}")
def job(name):
    return ctypes.create_string_buffer(name.encode(), 64)
handle = ctypes.c_void_p()
def group(name, gpu):
    gid = U32()
    call("rdc_group_gpu_create", handle, 1, name, ctypes.byref(gid))  # RDC_GROUP_EMPTY
    call("rdc_group_gpu_add", handle, gid, gpu)
    return gid
call("rdc_init", U64(0))
call("rdc_start_embedded", 1, ctypes.byref(handle))  # RDC_OPERATION_MODE_MANUAL
jobs = group(b"jobs", 0)
for i in range(256):
    call("rdc_job_start_stats", handle, jobs, job(f"job{i}"), U64(1000000))
    if i < 255:
        call("rdc_field_unwatch", handle, jobs, 0)  # JOB_FIELD_ID
open(sys.argv[3], "w").close()
started = lib.rdc_job_start_stats(handle, group(b"new", 1), job("new"), U64(1000000))
info = rdc_job_info_t()
call("rdc_job_get_stats", handle, job("job0"), ctypes.byref(info))
print(json.dumps([started, [[p.pid, p.start_time != 0, p.stop_time != 0]
                            for p in info.processes[: info.num_processes]]]))
call("rdc_stop_embedded", handle)
call("rdc_shutdown")
"""


def test_a_job_stopped_to_make_room_lists_a_process_that_ended_before(tools, tmp_path):  # noqa: F811 (fixture)
    # A start at the 256-job limit stops a job whose group runs a later job. As a stop, it first
    # applies the events that arrived, so that job has the end of a process that ended before.
    started, processes = _embedded_child(
        tools,
        tmp_path,
        _JOB_STOPPED_FOR_ROOM,
        [],
        RDC_FAKE_EVENTS="12@0,13@0",  # AMDSMI_EVT_NOTIF_PROCESS_START, _END of GPU 0
        RDC_FAKE_FAIL="amdsmi_set_gpu_event_notification_mask",
    )
    assert started != 0, "the start did not fail on GPU 1's event mask"
    assert processes == [[1000, True, True]]


def test_job_stats_for_sixteen_gpus_past_the_per_job_array(make_rdcd):
    # gpus[] holds RDC_MAX_NUM_GPUS_PER_JOB (16) entries, and GPU IDs are not slot numbers.
    # These GPUs have 472 to 592 GiB of memory: 1% of that does not fit in 32 bits.
    gpus = list(range(51, 67))
    d = make_rdcd(gpus=67)
    running, stopped, data = _run_job(d, gpus, _rows(gpus))
    _check(running, gpus)
    _check(stopped, gpus)
    assert _gpu_keys(data) == {f"gpu_{g}" for g in gpus}
    assert data["gpu_66"]["power_usage_max"] == STATS["Power Usage (Watts)"](66), data
    # At least one summary mean is not a whole number, so _check tells integer means apart.
    assert any(sum(map(reading, gpus)) % len(gpus) for reading in STATS.values())


def test_job_stats_for_partitions(make_rdcd):
    # With 2 partitions per GPU, RDC GPU 2 is fake GPU 1; partition g0.1 is on fake GPU 0.
    d = make_rdcd(gpus=2, RDC_FAKE_PARTITIONS=2)
    clock = golden.reading("GFX_CLK_MHZ", 0)
    # RDC samples only the clocks of a partition; it has no total memory reading.
    partition_rows = [("GPU g0.1", "GPU Clock (MHz)")]
    running, stopped, data = _run_job(d, [PARTITION_G0_1], partition_rows, job="partition_job")
    for out in (running, stopped):
        sections = _sections(out)
        assert sorted(sections) == ["GPU g0.1", "Summary"], out
        for text in sections.values():
            assert _stat(text, "GPU Clock (MHz)") == (clock, clock, clock, 0), out
            assert _stat(text, "Memory Utilization (%)") is None, out
    assert _gpu_keys(data) == {"gpu_g0.1"}
    memory_keys = ("max", "min", "avg", "stanard_deviation")  # published key spellings
    for key in (f"memory_utilization_{k}" for k in memory_keys):
        assert data["gpu_g0.1"][key] is None and data["job_summary"][key] is None, data

    rows = partition_rows + [("GPU 2", label) for label in STATS]
    running, stopped, data = _run_job(d, [2, PARTITION_G0_1], rows, job="mixed_job")
    for out in (running, stopped):
        sections = _sections(out)
        assert sorted(sections) == ["GPU 2", "GPU g0.1", "Summary"], out
        for label, reading in STATS.items():
            value = reading(1)
            assert _stat(sections["GPU 2"], label) == (value, value, value, 0), (label, out)
        assert _stat(sections["GPU g0.1"], "GPU Clock (MHz)") == (clock, clock, clock, 0), out
        # Each summary average is over the GPUs with samples.
        clocks = [golden.reading("GFX_CLK_MHZ", 1), clock]
        summary = (max(clocks), min(clocks), sum(clocks) // len(clocks), 0)
        assert _stat(sections["Summary"], "GPU Clock (MHz)") == summary, out
        for label in ("Power Usage (Watts)", "Memory Utilization (%)"):
            value = STATS[label](1)
            assert _stat(sections["Summary"], label) == (value, value, value, 0), (label, out)
    assert _gpu_keys(data) == {"gpu_2", "gpu_g0.1"}


def test_job_start_rejects_more_gpus_than_a_job_holds(make_rdcd):
    d = make_rdcd(gpus=17)
    gid = _created_id(d.ok("group", "-c", "too_many"))
    d.ok("group", "-g", gid, "-a", ",".join(str(g) for g in range(17)))
    r = d.rdci("stats", "-s", "job_too_many", "-g", gid)
    assert r.returncode == RDC_ST_MAX_LIMIT, (
        f"want {RDC_ST_MAX_LIMIT}, got {r.returncode}\n{r.stdout}{r.stderr}"
    )
    r = d.rdci("stats", "-j", "job_too_many")
    assert r.returncode == RDC_ST_NOT_FOUND, (
        f"want {RDC_ST_NOT_FOUND}, got {r.returncode}\n{r.stdout}{r.stderr}"
    )
