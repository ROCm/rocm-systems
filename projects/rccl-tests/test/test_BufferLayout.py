#################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

import csv
import json
import os
import re
import subprocess

import pytest

path = os.path.dirname(os.path.abspath(__file__))
executable = path + "/../build/all_reduce_perf"

ngpus = 0
if os.environ.get('ROCR_VISIBLE_DEVICES') is not None:
    ngpus = len(os.environ['ROCR_VISIBLE_DEVICES'].split(","))
elif os.environ.get('HIP_VISIBLE_DEVICES') is not None:
    ngpus = len(os.environ['HIP_VISIBLE_DEVICES'].split(","))
else:
    ngpus = int(subprocess.check_output("rocminfo | grep \"Device Type:.\\s*.GPU\" | wc -l", shell=True))
layout_gpus = str(min(ngpus, 2))

# -R 2 on a layout needs cuMem, which RCCL enables by itself only on gfx1250.
layout_env = dict(os.environ, NCCL_CUMEM_ENABLE="1")
no_host_vmm = "elastic host segments need a HIP with host VMM"


def run(args, env=layout_env, exe=executable):
    proc = subprocess.run([exe] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, env=env)
    return proc.returncode, proc.stdout


def layout_lines(out):
    return [l for l in out.splitlines() if l.startswith("# buffer_layout ")]


# What HIP and RCCL report for the mapped ranges, one "# buffer_layout_backing" line per GPU.
def backing_lines(out):
    found = []
    for l in out.splitlines():
        if l.startswith("# buffer_layout_backing "):
            m = re.search(
                r"ranges (\d+) gpu_segments (\d+) host_segments (\d+) last_segment (\w+) registered_ranges (\d+) "
                r"host_numa_node (-?\d+) pci_bus_id (\S+)$", l)
            assert m, l
            found.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5)),
                          int(m.group(6)), m.group(7)))
    return found


# The GPU's host NUMA node from sysfs; a GPU without one (-1) gets node 0, as RCCL and the layout request it.
def gpu_numa_node(bus_id):
    with open("/sys/bus/pci/devices/%s/numa_node" % bus_id.lower()) as f:
        return max(int(f.read()), 0)


def find_key(node, key):
    if isinstance(node, dict):
        if key in node:
            return node[key]
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            found = find_key(child, key)
            if found is not None:
                return found
    return None


@pytest.mark.parametrize("layout, register", [
    ("multiseg", "0"), ("multiseg", "1"), ("multiseg", "2"), ("elastic", "0"), ("elastic", "2")])
def test_BufferLayoutRuns(layout, register, tmp_path):
    out_csv = str(tmp_path / "layout.csv")
    args = ["-g", layout_gpus, "-b", "8", "-e", "4M", "-f", "4", "-R", register,
            "--buffer_layout", layout, "--nsegments", "4", "-Z", "csv", "-X", out_csv]
    if layout == "elastic":
        args += ["--host_segments", "1"]
    rc, out = run(args)
    if no_host_vmm in out:
        pytest.skip("HIP without host VMM")
    print(out)
    assert rc == 0
    lines = layout_lines(out)
    # One line per sweep size: 8, 32, ... 4M, plus the power-of-two warm-up sizes.
    assert len(lines) >= 12
    host = "1" if layout == "elastic" else "0"
    for l in lines:
        assert re.search(r"gpu_segments %d host_segments %s " % (4 - int(host), host), l), l
    # 2 MiB is the largest data-checked size; 4 MiB is a warm-up only. The result rows carry the segment size of
    # the mapped range, the per-size lines the planned one.
    msg = 2 << 20
    planned = [int(m.group(1)) for m in
               (re.search(r"segment_bytes (\d+) .*message_bytes (\d+)", l) for l in lines)
               if m and m.group(2) == str(msg)][0]
    with open(out_csv) as f:
        mapped = {int(row["segmentBytes"]) for row in csv.DictReader(f) if int(row["size"]) == msg}
    assert mapped == {planned}
    assert msg > 3 * planned, "2 MiB does not reach the last segment"
    # Every range has 4 segments, the last one host memory for elastic. With -R 1 or -R 2 every range is registered.
    backing = backing_lines(out)
    assert len(backing) == int(layout_gpus)
    for ranges, gpu, hst, last, registered, numa_node, bus_id in backing:
        assert ranges > 0
        assert gpu == (4 - int(host)) * ranges
        assert hst == int(host) * ranges
        assert last == ("host" if layout == "elastic" else "device")
        assert registered == (0 if register == "0" else ranges)
        # Host segments report the GPU's HostNuma node; -2 means another location type, -1 no host segment.
        assert numa_node == (gpu_numa_node(bus_id) if layout == "elastic" else -1), bus_id
    assert "# Out of bounds values : 0 OK" in out


# Every GPU, so GPUs on more than one NUMA node each request host segments on their own node.
def test_BufferLayoutElasticNumaNodePerGpu():
    rc, out = run(["-g", str(ngpus), "-b", "8", "-e", "64K", "-f", "8", "-R", "0",
                   "--buffer_layout", "elastic", "--nsegments", "4", "--host_segments", "1"])
    if no_host_vmm in out:
        pytest.skip("HIP without host VMM")
    print(out)
    assert rc == 0
    backing = backing_lines(out)
    assert len(backing) == ngpus
    for _, _, _, _, _, numa_node, bus_id in backing:
        assert numa_node == gpu_numa_node(bus_id), bus_id
    assert "# Out of bounds values : 0 OK" in out


# Reduce-scatter's send is larger than its recv, so the in-place pass must run on the send range.
@pytest.mark.parametrize("register", ["0", "2"])
def test_BufferLayoutReduceScatterInPlace(register):
    if ngpus < 2:
        pytest.skip("needs 2 GPUs")
    rc, out = run(["-g", "2", "-b", "8", "-e", "1M", "-f", "4", "-c", "1", "-R", register,
                   "--buffer_layout", "multiseg", "--nsegments", "4"],
                  exe=path + "/../build/reduce_scatter_perf")
    print(out)
    assert rc == 0
    assert "# Out of bounds values : 0 OK" in out


def test_BufferLayoutParallelInitJson(tmp_path):
    out_json = str(tmp_path / "layout.json")
    rc, out = run(["-g", layout_gpus, "-p", "1", "-b", "8", "-e", "1M", "-f", "8", "-R", "2",
                   "--buffer_layout", "multiseg", "--nsegments", "4", "-J", out_json])
    print(out)
    assert rc == 0
    with open(out_json) as f:
        doc = json.load(f)
    assert find_key(doc, "buffer_layout") == "multiseg"
    assert find_key(doc, "gpu_segments") == 4
    # With -p 1 each thread allocates and registers its own ranges.
    backing = backing_lines(out)
    assert len(backing) == int(layout_gpus)
    for ranges, _, _, _, registered, _, _ in backing:
        assert ranges > 0 and registered == ranges
    # The per-size lines precede the result table.
    header = out.index("#       size")
    assert all(out.index(l) < header for l in layout_lines(out))


# -u 1 offsets every buffer by one element, so each size is looked up from the previous size's offset pointer.
def test_BufferLayoutUnaligned():
    rc, out = run(["-g", layout_gpus, "-b", "8", "-e", "1M", "-f", "4", "-u", "1", "-R", "2",
                   "--buffer_layout", "multiseg", "--nsegments", "4"])
    print(out)
    assert rc == 0
    assert "# Out of bounds values : 0 OK" in out


# Without -f the sweep is additive. Its last size, 3 MiB, is not one of the power-of-two warm-up sizes, so only
# the additive walk allocates it.
def test_BufferLayoutAdditiveSweep():
    rc, out = run(["-g", layout_gpus, "-b", "1M", "-e", "3M", "-i", "1M",
                   "--buffer_layout", "multiseg", "--nsegments", "4"])
    print(out)
    assert rc == 0
    assert [l for l in layout_lines(out) if l.endswith("message_bytes %d" % (3 << 20))]
    assert "# Out of bounds values : 0 OK" in out


# all_gather's recv range is nranks times its send range. The per-size lines and the JSON summary must describe
# that larger range, which is the one the result rows report.
def test_BufferLayoutAllGatherReportsLargerRange(tmp_path):
    if ngpus < 2:
        pytest.skip("needs 2 GPUs")
    exe = path + "/../build/all_gather_perf"
    out_csv = str(tmp_path / "layout.csv")
    rc, out = run(["-g", "2", "-b", "8", "-e", "4M", "-f", "4", "--buffer_layout", "multiseg", "--nsegments", "4",
                   "-Z", "csv", "-X", out_csv], exe=exe)
    print(out)
    assert rc == 0
    msg = 2 << 20
    found = [(int(m.group(1)), int(m.group(2))) for m in
             (re.search(r"mapped_bytes (\d+) .*segment_bytes (\d+) .*message_bytes %d$" % msg, l)
              for l in layout_lines(out)) if m]
    assert len(found) == 1
    mapped, segment = found[0]
    # The send range of this size holds 1 MiB, so a line that described it would map less than the message.
    assert mapped >= msg and mapped == 4 * segment
    with open(out_csv) as f:
        rows = {(int(row["mappedBytes"]), int(row["segmentBytes"]))
                for row in csv.DictReader(f) if int(row["size"]) == msg}
    assert rows == {(mapped, segment)}
    out_json = str(tmp_path / "layout.json")
    rc, out = run(["-g", "2", "-b", "2M", "-e", "2M", "--buffer_layout", "multiseg", "--nsegments", "4",
                   "-J", out_json], exe=exe)
    print(out)
    assert rc == 0
    with open(out_json) as f:
        doc = json.load(f)
    assert find_key(doc, "mapped_bytes") == mapped
    assert find_key(doc, "segment_bytes") == segment
    # This run has one size, so its one line must name the 2 MiB recv range, not the 1 MiB send range.
    lines = layout_lines(out)
    assert len(lines) == 1
    assert re.search(r"mapped_bytes %d .*segment_bytes %d .*message_bytes %d$" % (mapped, segment, msg), lines[0])


# The override stands in for the node's memory, so the sweep's host segments exceed it without large buffers; a
# harness that skips the check runs the sweep and exits 0. The name avoids "host" (see below).
def test_BufferLayoutElasticMemoryBudget():
    args = ["-g", "1", "-b", "8", "-e", "4M", "-f", "4", "--buffer_layout", "elastic", "--nsegments", "2"]
    rc, out = run(args, env=dict(layout_env, RCCL_TESTS_LAYOUT_HOST_MEM_BYTES=str(1 << 20)))
    print(out)
    if no_host_vmm in out:
        pytest.skip("HIP without host VMM")
    assert rc != 0
    need = re.search(r"needs (\d+) bytes of pinned host memory per GPU", out)
    assert need, out
    # The same sweep fits in the node's real memory.
    rc, out = run(args)
    print(out)
    assert rc == 0
    if ngpus < 2:
        return
    # Memory for one and a half GPUs' segments: one GPU fits, two do not, so the per-node GPU count is applied.
    env = dict(layout_env, RCCL_TESTS_LAYOUT_HOST_MEM_BYTES=str(int(need.group(1)) * 3 // 2))
    rc, out = run(args, env=env)
    print(out)
    assert rc == 0
    rc, out = run(["-g", "2"] + args[2:], env=env)
    print(out)
    assert rc != 0
    assert "(2 GPUs on this node)" in out


# Ids avoid "host" and "fine": Jenkins deselects them with -k "not host and not fine".
@pytest.mark.parametrize("args, message", [
    (["--nsegments", "4"], "--nsegments and --host_segments require --buffer_layout"),
    (["--host_segments", "1"], "--nsegments and --host_segments require --buffer_layout"),
    (["--buffer_layout", "bogus"], "invalid --buffer_layout"),
    (["--buffer_layout", "multiseg", "--nsegments", "1"], "--nsegments must be at least 2"),
    (["--buffer_layout", "multiseg", "--host_segments", "1"], "--host_segments is only valid with"),
    (["--buffer_layout", "elastic", "--nsegments", "2", "--host_segments", "2"], "elastic --host_segments must be"),
    (["--buffer_layout", "elastic", "-R", "1"], "elastic layout does not support -R 1"),
    (["--buffer_layout", "multiseg", "-Y", "fine"], "requires the default coarse memory type"),
    (["--buffer_layout", "multiseg", "-E", "1"], "does not support -E"),
], ids=["nsegments_no_layout", "hsegments_no_layout", "bogus_layout", "one_segment", "hsegments_multiseg",
        "elastic_hsegments_count", "elastic_R1", "memtype_not_coarse", "E_flag"])
def test_BufferLayoutRejects(args, message):
    rc, out = run(["-g", "1", "-b", "8", "-e", "1K"] + args)
    print(out)
    assert rc != 0
    assert message in out


def test_BufferLayoutSweepBudget():
    # The default 1 MiB step allocates about a thousand ranges for this sweep.
    rc, out = run(["-g", "1", "-b", "1M", "-e", "1G", "--buffer_layout", "multiseg"])
    print(out)
    assert rc != 0
    assert "use a larger -f or a smaller -e" in out
