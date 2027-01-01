# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Known-answer fixtures: RDC fields removed from a copy of the tree and put back.

remove_field() turns a copy of the real tree into an S2 sandbox (the field gone,
so its DME metric is unmapped drift). restore_field() writes what a correct
agent change looks like: develop's original code plus a test, the fake readings
the test needs and a CHANGELOG entry. Gate tests use (sandbox, restored) as
(base, head); the churn sandbox branches use remove_field() too.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dme_sync.common import (  # noqa: E402
    BINDING,
    CHANGELOG,
    FAKE,
    FAKE_VALUES,
    FETCHER,
    FIELD_DATA,
    HEADER,
    MAPPING,
    RDC,
    SMILIB,
    UNIT_TEST,
)

NOT_AVAILABLE = f"{RDC}/tests/ci/test_fake_gpu_not_available.py"

FIELDS = {
    "energy": {
        "name": "RDC_FI_GPU_ENERGY",
        "dme": "GPU_ENERGY_CONSUMED",
        "kind": "direct",
        "api": "amdsmi_get_energy_count",
        "reference": "RDC_FI_POWER_USAGE",
        "fetcher": [
            (
                "    case RDC_FI_GPU_ENERGY: {\n"
                "      uint64_t energy_accumulator = 0;\n"
                "      float counter_resolution = 0;\n"
                "      uint64_t timestamp = 0;\n"
                "      value->status = amdsmi_get_energy_count(processor_handle, &energy_accumulator,\n"
                "                                              &counter_resolution, &timestamp);\n"
                "      value->type = INTEGER;\n"
                "      if (value->status == AMDSMI_STATUS_SUCCESS) {\n"
                "        // counter_resolution is in micro Joules per counter tick\n"
                "        value->value.l_int =\n"
                "            static_cast<int64_t>(static_cast<double>(energy_accumulator) * counter_resolution);\n"
                "      }\n"
                "      break;\n"
                "    }\n",
                "",
            )
        ],
        "test": (
            "\n"
            "// The energy counter grows with time, so only its status and sign are fixed.\n"
            "TEST(FieldValues, GpuEnergyIsReadFromTheEnergyCounter) {\n"
            "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
            "    rdc_field_value value = dirty_value();\n"
            "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY, &value), RDC_ST_OK);\n"
            "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "    EXPECT_EQ(value.type, INTEGER);\n"
            "    EXPECT_GE(value.value.l_int, 0);\n"
            "  });\n"
            "}\n"
        ),
        "test_name": "GpuEnergyIsReadFromTheEnergyCounter",
    },
    "junction": {
        "name": "RDC_FI_GPU_JUNCTION_TEMP",
        "dme": "GPU_JUNCTION_TEMPERATURE",
        "kind": "direct",
        "api": "amdsmi_get_temp_metric",
        "reference": "RDC_FI_MEMORY_TEMP",
        "fetcher": [
            (
                "    case RDC_FI_MEMORY_TEMP:\n    case RDC_FI_GPU_JUNCTION_TEMP: {\n",
                "    case RDC_FI_MEMORY_TEMP: {\n",
            ),
            (
                "      } else if (field_id == RDC_FI_GPU_JUNCTION_TEMP) {\n"
                "        sensor_type = AMDSMI_TEMPERATURE_TYPE_JUNCTION;\n"
                "      }\n",
                "      }\n",
            ),
        ],
        "test": (
            "\n"
            "// The junction sensor is the hotspot one, in millidegrees.\n"
            "TEST(FieldValues, JunctionTemperatureIsTheHotspotSensor) {\n"
            "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
            "    rdc_field_value value = dirty_value();\n"
            "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_JUNCTION_TEMP, &value), RDC_ST_OK);\n"
            "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "    EXPECT_EQ(value.value.l_int, Gpu0::TEMP_HOTSPOT_C * 1000);\n"
            "  });\n"
            '  with_fake({{"RDC_FAKE_FAIL", "amdsmi_get_temp_metric"}}, [](RdcMetricFetcherImpl& fetcher) {\n'
            "    rdc_field_value value = dirty_value();\n"
            "    fetcher.fetch_smi_field(0, RDC_FI_GPU_JUNCTION_TEMP, &value);\n"
            "    EXPECT_NE(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "  });\n"
            "}\n"
        ),
        "test_name": "JunctionTemperatureIsTheHotspotSensor",
    },
    "bidir": {
        "name": "RDC_FI_PCIE_BANDWIDTH_BIDIR",
        "dme": "PCIE_BIDIRECTIONAL_BANDWIDTH",
        "kind": "direct",
        "api": "amdsmi_get_pcie_info",
        "reference": "RDC_FI_PCIE_REPLAY_ROLLOVER",
        "fetcher": [
            (
                "    case RDC_FI_PCIE_REPLAY_ROLLOVER:\n    case RDC_FI_PCIE_BANDWIDTH_BIDIR: {\n",
                "    case RDC_FI_PCIE_REPLAY_ROLLOVER: {\n",
            ),
            (
                "        else if (field_id == RDC_FI_PCIE_REPLAY_ROLLOVER)\n"
                "          raw = pcie_info.pcie_metric.pcie_replay_roll_over_count;\n"
                "        else\n"
                "          raw = pcie_info.pcie_metric.pcie_bandwidth;\n",
                "        else\n          raw = pcie_info.pcie_metric.pcie_replay_roll_over_count;\n",
            ),
        ],
        "test": (
            "\n"
            "// amdsmi_get_pcie_info() reports the bandwidth; gpu_metrics has the same reading.\n"
            "TEST(FieldValues, PcieBidirectionalBandwidthComesFromPcieInfo) {\n"
            "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
            "    rdc_field_value value = dirty_value();\n"
            "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_PCIE_BANDWIDTH_BIDIR, &value), RDC_ST_OK);\n"
            "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "    EXPECT_EQ(value.value.l_int, Gpu0::PCIE_BANDWIDTH_MBPS);\n"
            "  });\n"
            '  with_fake({{"RDC_FAKE_FAIL", "amdsmi_get_pcie_info"}}, [](RdcMetricFetcherImpl& fetcher) {\n'
            "    rdc_field_value value = dirty_value();\n"
            "    fetcher.fetch_smi_field(0, RDC_FI_PCIE_BANDWIDTH_BIDIR, &value);\n"
            "    EXPECT_NE(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "  });\n"
            "}\n"
        ),
        "test_name": "PcieBidirectionalBandwidthComesFromPcieInfo",
    },
    "jpeg": {
        "name": "RDC_FI_GPU_JPEG_BUSY_INST",
        "dme": "GPU_JPEG_BUSY_INSTANTANEOUS",
        "kind": "gpu_metrics",
        "api": "amdsmi_get_gpu_metrics_info",
        "reference": "RDC_FI_GPU_VCN_BUSY_INST",
        "fetcher": [
            (
                "        {RDC_FI_GPU_JPEG_BUSY_INST, widen(gpu_metrics.xcp_stats[0].jpeg_busy[0])},\n",
                "",
            ),
            ("    case RDC_FI_GPU_JPEG_BUSY_INST:\n", ""),
        ],
        "fake_row": "JPEG_BUSY_PCT",
        "fake_anchor": "  m.vcn_activity[0] = V(kVCN_ACTIVITY_PCT, p->gpu);  // one decoder, the others not available\n",
        "fake_line": "  m.xcp_stats[0].jpeg_busy[0] = V(kJPEG_BUSY_PCT, p->gpu);\n",
        "test": (
            "\n"
            "// The first JPEG engine of partition 0.\n"
            "TEST(FieldValues, JpegBusyIsTheFirstEngineOfPartitionZero) {\n"
            "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
            "    rdc_field_value value = dirty_value();\n"
            "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_JPEG_BUSY_INST, &value), RDC_ST_OK);\n"
            "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n"
            "  });\n"
            "}\n"
        ),
        "test_name": "JpegBusyIsTheFirstEngineOfPartitionZero",
    },
    "gfxtot": {
        "name": "RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT",
        "dme": "GPU_VIOLATION_GFX_CLOCK_BELOW_HOST_LIMIT_TOTAL_PERCENTAGE",
        "kind": "violation",
        "api": "amdsmi_get_violation_status",
        "reference": "RDC_HEALTH_GFX_CLK_LMT_PWR_PCT",
        "fetcher": [
            (
                "    case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC:\n    case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT: {\n",
                "    case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC: {\n",
            ),
            (
                "          case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC:\n          case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT: {\n",
                "          case RDC_HEALTH_GFX_CLK_LMT_TOTAL_ACC: {\n",
            ),
            (
                "              case RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT:\n"
                "                raw = violation_status.per_gfx_clk_below_host_limit_total[0][0];\n"
                "                break;\n",
                "",
            ),
        ],
        "fake_row": "GFX_CLK_TOTAL_PCT",
        "fake_anchor": "  info->acc_counter = counter_ms();\n",
        "fake_line": "  info->per_gfx_clk_below_host_limit_total[0][0] = V(kGFX_CLK_TOTAL_PCT, p->gpu);\n",
        "test": (
            "\n"
            "// XCC 0 of partition 0, like the other violation percentages.\n"
            "TEST(FieldValues, GfxClockBelowHostLimitTotalPercentIsXccZero) {\n"
            "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
            "    rdc_field_value value = dirty_value();\n"
            "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT, &value), RDC_ST_OK);\n"
            "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
            "    EXPECT_EQ(value.value.l_int, Gpu0::GFX_CLK_TOTAL_PCT);\n"
            "  });\n"
            "}\n"
        ),
        "test_name": "GfxClockBelowHostLimitTotalPercentIsXccZero",
    },
}

COPY = ("projects/rdc", "projects/amdsmi/include", "projects/amdsmi/src")
IGNORE = shutil.ignore_patterns(".git", "build", "build-*", "_build", "__pycache__", "*.o", "*.so")


def copy_tree(src: Path, dst: Path) -> None:
    for rel in COPY:
        if (src / rel).exists():
            shutil.copytree(src / rel, dst / rel, symlinks=True, ignore=IGNORE, dirs_exist_ok=True)


def _edit(root: Path, rel: str, old: str, new: str) -> None:
    p = root / rel
    text = p.read_text()
    if text.count(old) != 1:
        raise AssertionError(
            f"{rel}: expected one occurrence of {old[:60]!r}, found {text.count(old)}; "
            "if develop changed this file, update the anchor in tests/s2.py"
        )
    p.write_text(text.replace(old, new))


def _drop_line(root: Path, rel: str, pattern: str) -> None:
    p = root / rel
    lines = p.read_text().split("\n")
    hits = [i for i, ln in enumerate(lines) if re.search(pattern, ln)]
    if len(hits) != 1:
        raise AssertionError(
            f"{rel}: expected one line matching {pattern}, found {len(hits)}; "
            "if develop changed this file, update tests/s2.py"
        )
    del lines[hits[0]]
    p.write_text("\n".join(lines))


def remove_field(root: Path, slug: str) -> None:
    """Turns root (a copy of the tree) into the S2 sandbox for slug."""
    f = FIELDS[slug]
    name = f["name"]
    _drop_line(root, HEADER, rf"^\s*{name},")
    _drop_line(root, FIELD_DATA, rf"^FLD_DESC_ENT\({name},")
    smilib = root / SMILIB
    text = smilib.read_text()
    new = re.sub(rf"\b{name},[ ]*", "", text, count=1)
    new = re.sub(r"\n[ ]+\n", "\n", new)
    smilib.write_text(new)
    for old, repl in f["fetcher"]:
        _edit(root, FETCHER, old, repl)
    _drop_line(root, BINDING, rf"^\s*{name} = \d+")
    mapping = root / MAPPING
    lines = mapping.read_text().split("\n")
    rows = [i for i, ln in enumerate(lines) if f'"rdc": "{name}"' in ln]
    assert len(rows) == 1, rows
    del lines[rows[0]]
    # The row before the closing ] must not keep a trailing comma.
    text = "\n".join(lines).replace(",\n  ]", "\n  ]")
    mapping.write_text(text)
    if slug == "gfxtot":
        _drop_line(root, NOT_AVAILABLE, r"^\s*3025,\s*# RDC_HEALTH_GFX_CLK_LMT_TOTAL_PCT")
    if slug == "jpeg":
        _edit(
            root,
            NOT_AVAILABLE,
            "rows = _dmon(d, [519, 520, 521])  # GPU_GFX_BUSY_INST, GPU_VCN_BUSY_INST, GPU_JPEG_BUSY_INST",
            "rows = _dmon(d, [519, 520])  # GPU_GFX_BUSY_INST, GPU_VCN_BUSY_INST",
        )


def fake_row_value(root: Path, row: str) -> str:
    """A FAKE_VALUE row whose readings are distinct from every other row's on every GPU."""
    rows = re.findall(
        r"^FAKE_VALUE\((\w+), (-?\d+), (-?\d+), (\d+)\)", (root / FAKE_VALUES).read_text(), re.M
    )

    def reading(base, step, modulo, gpu):
        v = base + step * gpu
        return v % modulo if modulo else v

    for base in range(20, 99):
        for step in (1, 2, 3, 5, 7):
            mine = [reading(base, step, 100, g) for g in range(8)]
            if len(set(mine)) < 8:
                continue
            clash = any(
                reading(int(b), int(s), int(m), g) == mine[g]
                for _, b, s, m in rows
                for g in range(8)
            )
            if not clash:
                return f"FAKE_VALUE({row}, {base}, {step}, 100)"
    raise AssertionError("no distinct reading")


ALLOWED = (
    HEADER,
    FIELD_DATA,
    FETCHER,
    SMILIB,
    f"{RDC}/rdc_libs/rdc_modules/rdc_rocp/RdcRocpFields.cc",
    BINDING,
    MAPPING,
    CHANGELOG,
    FAKE,
    FAKE_VALUES,
    UNIT_TEST,
)


def changelog_entry_at(text: str) -> int:
    """Where restore_field() writes its CHANGELOG entry: under the first release section's one
    `### Added` heading, after the blank line that follows it. CHANGELOG.md does not start these
    tests, so test_canaries.py checks the tree's CHANGELOG with this function."""
    first = text.find("\n## RDC ")
    nxt = text.find("\n## RDC ", first + 1)
    section = text[first : nxt if nxt != -1 else len(text)] if first != -1 else ""
    heading = "\n### Added\n"
    if section.count(heading) != 1 or heading + "\n" not in section:
        raise ValueError(
            "the first release section of the CHANGELOG needs one `### Added` heading followed by "
            "a blank line: update restore_field() in tests/s2.py for its new layout"
        )
    return first + section.index(heading) + len(heading) + 1


def restore_field(original: Path, sandbox: Path, root: Path, slug: str) -> dict:
    """Writes the restored tree into root: the sandbox with develop's versions of the files the agent may
    edit, plus a test, fake readings and a CHANGELOG entry. Returns the agent's final JSON for it."""
    f = FIELDS[slug]
    copy_tree(sandbox, root)
    for rel in ALLOWED:
        shutil.copy(original / rel, root / rel)
    if "fake_row" in f:
        row = fake_row_value(root, f["fake_row"])
        p = root / FAKE_VALUES
        p.write_text(p.read_text().rstrip("\n") + "\n" + row + "\n")
        _edit(root, FAKE, f["fake_anchor"], f["fake_anchor"] + f["fake_line"])
    p = root / UNIT_TEST
    p.write_text(
        p.read_text().rstrip("\n").removesuffix("}  // namespace").rstrip("\n")
        + "\n"
        + f["test"]
        + "\n}  // namespace\n"
    )
    cl = root / CHANGELOG
    text = cl.read_text()
    at = changelog_entry_at(text)
    entry = f"- Added the `{f['name']}` field, which reports the DME metric `{f['dme']}`.\n\n"
    cl.write_text(text[:at] + entry + text[at:])
    return {
        "metrics": [
            {
                "dme": f["dme"],
                "decision": "implement",
                "rdc_field": f["name"],
                "reference_field": f["reference"],
                "source": {"kind": f["kind"], "api_or_counter": f["api"]},
                "xcc_scope": "XCC 0" if slug == "gfxtot" else "device",
                "units": {"dme": "", "rdc": ""},
                "evidence": f"{f['api']} provides it",
                "test": f["test_name"],
            }
        ],
        "notes": "",
    }


def mapping_rows(root: Path) -> list[dict]:
    return json.loads((root / MAPPING).read_text())["mappings"]
