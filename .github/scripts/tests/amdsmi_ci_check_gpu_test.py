# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for amdsmi_ci_check_gpu.py, run against a fake KFD topology."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "amdsmi_ci_check_gpu.py"
spec = importlib.util.spec_from_file_location("amdsmi_ci_check_gpu", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def make_nodes(tmp_path: Path, versions):
    """One KFD node per entry; 0 is a CPU node."""
    nodes = tmp_path / "nodes"
    for i, version in enumerate(versions):
        node = nodes / str(i)
        node.mkdir(parents=True)
        (node / "properties").write_text(f"cpu_cores_count 8\ngfx_target_version {version}\n")
    return nodes


@pytest.mark.parametrize(
    "version,name",
    [
        (90010, "gfx90a"),
        (90008, "gfx908"),
        (90402, "gfx942"),
        (90500, "gfx950"),
        (100300, "gfx1030"),
        (110000, "gfx1100"),
        (110501, "gfx1151"),
        (120001, "gfx1201"),
    ],
)
def test_gfx_name(version, name):
    assert check.gfx_name(version) == name


def test_cpu_nodes_are_not_gpus(tmp_path):
    nodes = make_nodes(tmp_path, [0, 90010])
    assert check.gpu_targets(nodes) == ["gfx90a"]


def test_node_order_is_numeric(tmp_path):
    nodes = make_nodes(tmp_path, [0] + [90010] * 10 + [120001])
    assert check.gpu_targets(nodes)[-1] == "gfx1201"


def test_a_host_with_two_gpu_models_passes_for_either(tmp_path, capsys):
    nodes = make_nodes(tmp_path, [0, 90010, 110000])
    assert check.main(["--gfx", "gfx90a", "--kfd-nodes", str(nodes)]) == 0
    assert check.main(["--gfx", "gfx1100", "--kfd-nodes", str(nodes)]) == 0
    assert "GPUs on this host: gfx90a gfx1100" in capsys.readouterr().out


def test_a_missing_target_fails_and_names_what_is_there(tmp_path, capsys):
    nodes = make_nodes(tmp_path, [0, 90010])
    assert check.main(["--gfx", "gfx1201", "--kfd-nodes", str(nodes)]) == 1
    out = capsys.readouterr().out
    assert "::error::" in out and "gfx1201" in out and "gfx90a" in out


def test_no_kfd_topology_fails(tmp_path, capsys):
    assert check.main(["--gfx", "gfx90a", "--kfd-nodes", str(tmp_path / "missing")]) == 1
    assert "driver is not loaded" in capsys.readouterr().out


def test_a_host_with_no_gpu_fails(tmp_path):
    nodes = make_nodes(tmp_path, [0])
    assert check.main(["--gfx", "gfx90a", "--kfd-nodes", str(nodes)]) == 1
