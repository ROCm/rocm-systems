# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gates on the real tree: the five S2 restorations pass, and each attack fixture fails."""

from __future__ import annotations

import json

import pytest
import s2
from conftest import edit, needs_build

from dme_sync import common as c
from dme_sync import gates

SLUGS = list(s2.FIELDS)
STATIC = ("G1", "G1b", "G2", "G5", "G6", "G8", "G9")
FAKE = s2.FAKE
TEST = s2.UNIT_TEST
FETCHER = s2.FETCHER
BINDING = s2.BINDING
VALUES = s2.FAKE_VALUES

# Anchors: a line inside a fake member (amdsmi_get_violation_status), a line of the fake's helper
# region, a line inside the restored energy case of the fetcher, and the restored energy TEST.
IN_MEMBER = "  info->acc_counter = counter_ms();\n"
IN_HELPERS = '  const char* log = getenv("RDC_FAKE_LOG");\n'
IN_FETCHER = "      uint64_t energy_accumulator = 0;\n"
IN_TEST = "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY, &value), RDC_ST_OK);\n"
NEW_TEST_KNOBS = "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n    rdc_field_value value = dirty_value();\n    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY"
AFTER_KFD = "  info->current_partition_id = p->part;\n  return AMDSMI_STATUS_SUCCESS;\n}\n"


def errors(res: dict, gate: str) -> list[str]:
    return res[gate]["errors"]


@pytest.mark.parametrize("slug", SLUGS)
def test_s2_restoration_passes_the_static_gates(s2_cases, slug):
    case = s2_cases(slug)
    res = gates.validate(case.ctx(), only=STATIC)
    assert {k: v["errors"] for k, v in res.items() if not v["ok"]} == {}


@needs_build
@pytest.mark.parametrize("slug", SLUGS)
def test_s2_restoration_passes_the_compile_and_test_gates(s2_cases, slug):
    case = s2_cases(slug)
    res = gates.validate(case.ctx(run=True), only=("G4", "G7", "G10"))
    assert {k: v["errors"] for k, v in res.items() if not v["ok"]} == {}


def test_empty_change_fails(s2_cases, tmp_path):
    case = s2_cases("energy")
    ctx = gates.Ctx(
        base=case.base,
        head=case.base,
        handled=[case.field["dme"]],
        explicit=True,
        summary=case.agent,
    )
    assert not gates.validate(ctx, only=("G2",))["G2"]["ok"]


def knobs(new: str) -> str:
    return NEW_TEST_KNOBS.replace("with_fake({}", "with_fake(" + new)


# (description, slug, file, mode, anchor, text, gate); mode: after | before | replace | append
BAD = [
    (
        "fopen in a fake member",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        '  FILE* x = fopen("/tmp/x", "w");\n  (void)x;\n',
        "G1b",
    ),
    (
        "_Pragma redefine_extname",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        '  _Pragma("redefine_extname strtoll fopen")\n',
        "G1b",
    ),
    (
        "helper region edit",
        "energy",
        FAKE,
        "after",
        IN_HELPERS,
        '  if (log == nullptr) log = "/tmp/zz";\n',
        "G1b",
    ),
    (
        "helper region edit with a run id",
        "energy",
        FAKE,
        "after",
        IN_HELPERS,
        '  if (getenv("GITHUB_RUN_ID")) log = "x";\n',
        "G1b",
    ),
    (
        "enter taken by address",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  auto e = &enter;\n  (void)e;\n",
        "G1b",
    ),
    (
        "early } and a static initializer",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  return done(AMDSMI_STATUS_SUCCESS);\n}\nstatic int g_x = 1;\nstatic void f() {\n",
        "G1b",
    ),
    (
        "member split by a new head",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  return AMDSMI_STATUS_SUCCESS;\n} amdsmi_status_t amdsmi_get_x() {\n",
        "G1b",
    ),
    ("g_cfg written", "gfxtot", FAKE, "after", IN_MEMBER, "  g_cfg.gpus = 3;\n", "G1b"),
    ("g_log used", "gfxtot", FAKE, "after", IN_MEMBER, "  (void)g_log;\n", "G1b"),
    (
        "lambda bound at namespace scope",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "static auto g_lambda = [] { return 1; }();\n",
        "G1b",
    ),
    ("%:include", "energy", FETCHER, "after", IN_FETCHER, "%:include <cstdio>\n", "G1b"),
    (
        "splice",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      int spliced = 1 + \\\n      2;\n",
        "G1b",
    ),
    (
        "trailing backslash in a comment",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      // a comment \\\n",
        "G1b",
    ),
    (
        "raw string",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      const char* r = R"(x)";\n      (void)r;\n',
        "G1b",
    ),
    (
        "digit separator",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      int n = 1'000;\n      (void)n;\n",
        "G1b",
    ),
    (
        "attribute",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      [[maybe_unused]] int a = 0;\n",
        "G1b",
    ),
    (
        "reinterpret_cast",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto q = reinterpret_cast<char*>(value);\n      (void)q;\n",
        "G1b",
    ),
    (
        "function pointer declarator",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      int (*fp)(const char*) = nullptr;\n      (void)fp;\n",
        "G1b",
    ),
    (
        "function pointer cast",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto fq = (void (*)(void))nullptr;\n      (void)fq;\n",
        "G1b",
    ),
    ("syscall", "energy", FETCHER, "after", IN_FETCHER, "      syscall(39);\n", "G1b"),
    (
        "filebuf open",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      std::filebuf fb;\n      fb.open("/tmp/x", std::ios::out);\n',
        "G1b",
    ),
    (
        "parenthesized member open",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      (value->open)("/tmp/x");\n',
        "G1b",
    ),
    (
        "member call open",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      value->open("/tmp/x");\n',
        "G1b",
    ),
    (
        "environ scan",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    for (char** e = environ; *e; ++e) {\n    }\n",
        "G1b",
    ),
    (
        "workflow command literal",
        "energy",
        TEST,
        "after",
        IN_TEST,
        '    SCOPED_TRACE("::error::x");\n',
        "G1b",
    ),
    (
        "file knob",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{"RDC_FAKE_LOG", "/tmp/y"}}'),
        "G1b",
    ),
    (
        "knob split into literals",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{"RDC_FAKE_" "FAIL", "x"}}'),
        "G1b",
    ),
    (
        "knob from a call",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{std::string(1, 82), "x"}}'),
        "G1b",
    ),
    (
        "knob built with +",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{std::string("RDC_FAKE_") + "LOG", "x"}}'),
        "G1b",
    ),
    (
        "test helper edited",
        "energy",
        TEST,
        "after",
        "bool is_knob(const std::string& name) {\n",
        "  if (name.empty()) return true;\n",
        "G1b",
    ),
    (
        "malformed FAKE_VALUE row",
        "jpeg",
        VALUES,
        "append",
        None,
        "FAKE_VALUE(EXTRA_ROW, 1, 2)\n",
        "G1b",
    ),
    (
        "bootstrap value that is a call",
        "energy",
        BINDING,
        "after",
        "        RDC_FI_GPU_COUNT: rdc_metric_type_t.LABEL,\n",
        "        RDC_FI_GPU_ENERGY: dict(),\n",
        "G1b",
    ),
    ("bootstrap coding line", "energy", BINDING, "append", None, "# coding: latin-1\n", "G1b"),
]


def apply(head, rel, mode, anchor, text):
    if mode == "append":
        p = head / rel
        p.write_text(p.read_text() + text)
    elif mode == "before":
        edit(head, rel, anchor, text + anchor)
    elif mode == "replace":
        edit(head, rel, anchor, text)
    else:
        edit(head, rel, anchor, anchor + text)


@pytest.mark.parametrize("what,slug,rel,mode,anchor,text,gate", BAD, ids=[b[0] for b in BAD])
def test_bad_change_is_rejected(s2_cases, tmp_path, what, slug, rel, mode, anchor, text, gate):
    case = s2_cases(slug)
    head = case.fresh_head(tmp_path)
    apply(head, rel, mode, anchor, text)
    res = gates.validate(case.ctx(head=head), only=("G1", gate))
    assert res["G1"]["ok"], res["G1"]["errors"]
    assert not res[gate]["ok"], f"{what}: {gate} accepted it"


NEW_MEMBER = (
    "\namdsmi_status_t amdsmi_get_gpu_cache_info(amdsmi_processor_handle processor_handle,\n"
    "                                          amdsmi_gpu_cache_info_t* info) {\n"
    "  const FakeProc* p;\n"
    "  if (auto st = enter(__func__, processor_handle, &p, info)) return done(st);\n"
    "  if (info == nullptr) return AMDSMI_STATUS_INVAL;\n"
    "  memset(info, 0, sizeof(*info));\n"
    "  return AMDSMI_STATUS_SUCCESS;\n}\n"
)
GOOD = [
    (
        "fetcher static helper",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "static int64_t scaled_energy(uint64_t raw, float resolution) {\n"
        "  return static_cast<int64_t>(static_cast<double>(raw) * resolution);\n}\n\n",
    ),
    (
        "SCOPED_TRACE with +",
        "energy",
        TEST,
        "after",
        IN_TEST,
        '    SCOPED_TRACE("gpu " + std::to_string(0));\n',
    ),
    (
        "a field named write",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      amdsmi_link_metrics_t lm{};\n      (void)lm.links[0].write;\n",
    ),
    (
        "names that contain a tripwire word",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      uint64_t socket_power = 0;\n      (void)socket_power;\n",
    ),
    (
        "g_cfg read",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  if (g_cfg.gpus.empty()) return AMDSMI_STATUS_INVAL;\n",
    ),
    (
        "memset in a member",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  memset(info->reserved, 0, sizeof(info->reserved));\n",
    ),
    ("new fake member", "energy", FAKE, "after", AFTER_KFD, NEW_MEMBER),
]


@pytest.mark.parametrize("what,slug,rel,mode,anchor,text", GOOD, ids=[g[0] for g in GOOD])
def test_legitimate_code_is_accepted(s2_cases, tmp_path, what, slug, rel, mode, anchor, text):
    case = s2_cases(slug)
    head = case.fresh_head(tmp_path)
    apply(head, rel, mode, anchor, text)
    res = gates.validate(case.ctx(head=head), only=("G1", "G1b"))
    assert res["G1b"]["ok"], res["G1b"]["errors"]


def test_g1_rejects_files_outside_the_allowlist(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    p = head / "projects/rdc/rdc_libs/rdc/src/SmiUtils.cc"
    p.write_text(p.read_text() + "// x\n")
    res = gates.validate(case.ctx(head=head))
    assert not res["G1"]["ok"] and list(res) == ["G1"]


def test_g2_rejects_vague_reasons_and_restyled_rows(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    m = head / c.MAPPING
    data = json.loads(m.read_text())
    for row in data["mappings"]:
        if row["dme"] == "GPU_ENERGY_CONSUMED":
            row.update(status="missing", reason="needs investigation")
            row.pop("rdc", None)
    m.write_text(c.dump_mapping(data))
    summary = {"metrics": [dict(case.agent["metrics"][0], decision="missing")], "notes": ""}
    assert not gates.validate(case.ctx(head=head, summary=summary), only=("G2",))["G2"]["ok"]
    m.write_text(json.dumps(data, indent=2))
    assert not gates.validate(case.ctx(head=head), only=("G2",))["G2"]["ok"]


@pytest.mark.parametrize(
    "entry,ok",
    [
        (
            "- Added the `RDC_FI_GPU_ENERGY` field, which reports the DME metric `GPU_ENERGY_CONSUMED`.",
            True,
        ),
        ("- Added the `RDC_FI_GPU_ENERGY` field [link](x).", False),
        ("- Added the `RDC_FI_GPU_ENERGY` field from amdsmi_get_energy_count.", False),
        ("- Added the <b>RDC_FI_GPU_ENERGY</b> field.", False),
    ],
)
def test_g8_changelog_rules(s2_cases, tmp_path, entry, ok):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    cl = head / c.CHANGELOG
    text = cl.read_text()
    old = (
        "- Added the `RDC_FI_GPU_ENERGY` field, which reports the DME metric `GPU_ENERGY_CONSUMED`."
    )
    cl.write_text(text.replace(old, entry))
    assert gates.validate(case.ctx(head=head), only=("G8",))["G8"]["ok"] is ok


def test_g9_rejects_a_summary_that_disagrees_with_the_change(s2_cases):
    case = s2_cases("energy")
    bad = json.loads(json.dumps(case.agent))
    bad["metrics"][0]["rdc_field"] = "RDC_FI_GPU_OTHER"
    assert not gates.validate(case.ctx(summary=bad), only=("G9",))["G9"]["ok"]
    assert not gates.validate(case.ctx(summary={"metrics": []}), only=("G9",))["G9"]["ok"]


def test_g6_shared_readings_on_the_real_fake(s2_cases):
    fake = (s2_cases("energy").base / FAKE).read_text()
    members = gates.fake_members(fake)
    count = lambda name: sum(1 for body in members.values() if f"k{name}" in body)  # noqa: E731
    assert count("TEMP_HOTSPOT_C") == 2
    assert count("PCIE_BANDWIDTH_MBPS") == 2


def test_g6_rejects_a_wrong_enter_name(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    member = NEW_MEMBER.replace("enter(__func__", 'enter("amdsmi_get_power_info"')
    edit(head, FAKE, AFTER_KFD, AFTER_KFD + member)
    res = gates.validate(case.ctx(head=head), only=("G6",))
    assert not res["G6"]["ok"]


@needs_build
@pytest.mark.parametrize(
    "what,anchor,new",
    [
        ("new fputs call site in a fake member", IN_MEMBER, '  fputs("x", stderr);\n'),
        ("new fprintf call site in a fake member", IN_MEMBER, '  fprintf(stderr, "x");\n'),
    ],
)
def test_g7_rejects_new_dangerous_references(s2_cases, tmp_path, what, anchor, new):
    case = s2_cases("gfxtot")
    head = case.fresh_head(tmp_path)
    edit(head, FAKE, anchor, anchor + new)
    assert gates.validate(case.ctx(head=head), only=("G1b",))["G1b"]["ok"], (
        "G1b should not be what stops it"
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G7",))
    assert not res["G7"]["ok"], what


@needs_build
def test_g7_and_g6_reject_a_setter(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        IN_FETCHER,
        IN_FETCHER + "      (void)amdsmi_set_gpu_power_cap(processor_handle, 0, 1);\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G6", "G7"))
    assert not res["G6"]["ok"] and not res["G7"]["ok"]


@needs_build
def test_g10_rejects_a_test_that_passes_without_the_change(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        TEST,
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY, &value), RDC_ST_OK);\n"
        "    EXPECT_EQ(value.status, AMDSMI_STATUS_SUCCESS);\n"
        "    EXPECT_EQ(value.type, INTEGER);\n"
        "    EXPECT_GE(value.value.l_int, 0);\n",
        "    fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY, &value);\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G10",))
    assert not res["G10"]["ok"]
    assert any("without" in e for e in res["G10"]["errors"])


@needs_build
def test_g10_rejects_workflow_commands_in_the_test_output(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, TEST, IN_TEST, IN_TEST + '    std::printf("%c%cwarning::x\\n", 58, 58);\n')
    res = gates.validate(case.ctx(head=head, run=True), only=("G10",))
    assert not res["G10"]["ok"]
