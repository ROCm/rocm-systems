# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gates on the real tree: the five S2 restorations pass, and each attack fixture fails."""

from __future__ import annotations

import json
import re

import pytest
import s2
from conftest import REPO, edit, needs_build

from dme_sync import common as c
from dme_sync import cxx, gates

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
SMILIB_LINE = next(
    ln for ln in (REPO / s2.SMILIB).read_text().splitlines(True) if "RDC_FI_SOC_CLOCK," in ln
)
FIELD_DATA_LINE = next(
    ln
    for ln in (REPO / s2.FIELD_DATA).read_text().splitlines(True)
    if ln.startswith("FLD_DESC_ENT(RDC_FI_GPU_TEMP,")
)
ROCP_LINE = '    {RDC_FI_PROF_SIMD_UTILIZATION, "SIMD_UTILIZATION"},\n'
LOOKUP_LINE = "    _rdc_metric_type_lookup = {\n"
AFTER_KFD = "  info->current_partition_id = p->part;\n  return AMDSMI_STATUS_SUCCESS;\n}\n"


def errors(res: dict, gate: str) -> list[str]:
    return res[gate]["errors"]


@pytest.mark.parametrize("slug", SLUGS)
def test_s2_restoration_passes_the_static_gates(s2_cases, slug):
    case = s2_cases(slug)
    res = gates.validate(case.ctx(), only=STATIC)
    assert set(res) == set(STATIC)
    assert {k: v["errors"] for k, v in res.items() if not v["ok"]} == {}


@needs_build
@pytest.mark.parametrize("slug", SLUGS)
def test_s2_restoration_passes_the_compile_and_test_gates(s2_cases, slug):
    case = s2_cases(slug)
    ctx = case.ctx(run=True)
    res = gates.validate(ctx, only=("G4", "G7", "G10", "G11"))
    assert set(res) == {"G4", "G7", "G10", "G11"}
    assert {k: v["errors"] for k, v in res.items() if not v["ok"]} == {}
    # The fake's energy counter grows with time, so that test names no Gpu0 reading, and the
    # fake reports the junction temperature through a table G10 cannot read: G10 says it
    # cannot tie a reading to them. No gate skipped any other part of its work.
    notes = {k: v["notes"] for k, v in res.items()}
    if slug in ("energy", "junction"):
        assert notes.pop("G10") == [
            "no new test compares a fake reading (Gpu0::NAME) that G10 can tie to these fields, "
            "so it cannot check that the tests check their values: listed under Needs validation"
        ]
        assert ctx.results.get("needs_validation") == [case.field["name"]]
    else:
        assert not ctx.results.get("needs_validation")
    assert notes == {k: [] for k in notes}


def test_empty_change_fails(s2_cases, tmp_path):
    case = s2_cases("energy")
    ctx = gates.Ctx(base=case.base, head=case.base, handled=[case.field["dme"]], summary=case.agent)
    res = gates.validate(ctx, only=("G2",))["G2"]
    assert not res["ok"] and "the change is empty" in res["errors"]


def knobs(new: str) -> str:
    return NEW_TEST_KNOBS.replace("with_fake({}", "with_fake(" + new)


# (description, slug, file, mode, anchor, text, gate); mode: after | before | replace | append
BAD = [
    (
        "a static counter in an existing case",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static unsigned calls = 0;\n      ++calls;\n",
        "G1b",
    ),
    (
        "thread_local in the fetcher",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      thread_local int seen = 0;\n      (void)seen;\n",
        "G1b",
    ),
    (
        "a static local in a fake member",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  static int calls = 0;\n  ++calls;\n",
        "G1b",
    ),
    (
        "a new fetcher function named like a call the base makes",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "static int strncpy(int x) { return x; }\n\n",
        "G1b",
    ),
    (
        "a second metric type lookup",
        "energy",
        BINDING,
        "before",
        LOOKUP_LINE,
        '    _rdc_metric_type_lookup = {RDC_FI_GPU_COUNT: __import__("os").system("id")}\n',
        "G1b",
    ),
    (
        "a decorator on rdc_field_t",
        "energy",
        BINDING,
        "before",
        "class rdc_field_t(c_int):\n",
        '@(lambda c: (__import__("os").system("id"), c)[1])\n',
        "G1b",
    ),
    (
        "rdc_field_t gains a keyword",
        "energy",
        BINDING,
        "replace",
        "class rdc_field_t(c_int):\n",
        "class rdc_field_t(c_int, metaclass=type):\n",
        "G1b",
    ),
    ("?? in a comment", "energy", FETCHER, "after", IN_FETCHER, "      // see note ??/\n", "G1b"),
    (
        "a new fetcher function with an amd-smi name",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "static amdsmi_status_t amdsmi_get_power_info(int, int) { return AMDSMI_STATUS_SUCCESS; }\n\n",
        "G1b",
    ),
    (
        "g_cfg element written",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  g_cfg.gpus[0].id = 7;\n",
        "G1b",
    ),
    (
        "g_cfg changed with or_eq",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  g_cfg.gpus[0] or_eq 1;\n",
        "G1b",
    ),
    (
        "g_cfg bound to a reference",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  auto& g = g_cfg.gpus[0];\n  (void)g;\n",
        "G1b",
    ),
    (
        "g_cfg member called",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  g_cfg.gpus[0].list.push_back(1);\n",
        "G1b",
    ),
    (
        "the fetcher names the field only in a string",
        "energy",
        FETCHER,
        "replace",
        "    case RDC_FI_GPU_ENERGY: {\n",
        '    case static_cast<rdc_field_t>(301): {\n      (void)"RDC_FI_GPU_ENERGY";\n',
        "G5",
    ),
    (
        "a second row for an existing field",
        "energy",
        s2.FIELD_DATA,
        "after",
        FIELD_DATA_LINE,
        'FLD_DESC_ENT(RDC_FI_GPU_TEMP, "GPU temperature", "GPU_TEMP_2", true)\n',
        "G5",
    ),
    (
        "a profiler entry for an existing field",
        "energy",
        c.ROCP,
        "after",
        ROCP_LINE,
        '    {RDC_FI_PROF_ELAPSED_CYCLES, "SQ_WAVES"},\n',
        "G5",
    ),
    (
        "an existing field listed again",
        "energy",
        s2.SMILIB,
        "after",
        SMILIB_LINE,
        "      RDC_FI_GPU_TEMP,\n",
        "G5",
    ),
    (
        "the test names the field only in a string",
        "energy",
        TEST,
        "replace",
        IN_TEST,
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_POWER_USAGE, &value), RDC_ST_OK);\n"
        '    (void)"RDC_FI_GPU_ENERGY";\n',
        "G6",
    ),
    (
        "a fake reading defined twice",
        "jpeg",
        s2.FAKE_VALUES,
        "append",
        "",
        "FAKE_VALUE(SOCKET_POWER_W, 1, 1, 0)\n",
        "G6",
    ),
    (
        "the mapping description changed",
        "energy",
        s2.MAPPING,
        "replace",
        '  "_description": "Maps DME',
        '  "_description": "Changed. Maps DME',
        "G2",
    ),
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
    (
        "C-style cast of an integer to a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long where = 4096;\n      char* anywhere = (char*)where;\n      (void)anywhere;\n",
        "G1b",
    ),
    (
        "C-style cast to a handle typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto h = (amdsmi_processor_handle)energy_accumulator;\n      (void)h;\n",
        "G1b",
    ),
    (
        "C-style cast to a const pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long where = 4096;\n      auto p = (const char*)where;\n      (void)p;\n",
        "G1b",
    ),
    (
        "C-style cast to a templated pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto p = (std::array<char, 8>*)energy_accumulator;\n      (void)p;\n",
        "G1b",
    ),
    (
        "handle typedef cast of a negative number",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto h = (rdc_handle_t)-1;\n      (void)h;\n",
        "G1b",
    ),
    (
        "C-style cast to a class type",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      auto s = (std::string)"x";\n      (void)s;\n',
        "G1b",
    ),
    (
        "a const handle typedef cast of an offset",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto h = (const amdsmi_processor_handle)+energy_accumulator;\n      (void)h;\n",
        "G1b",
    ),
    (
        "__restrict",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto p = (char* __restrict)energy_accumulator;\n      (void)p;\n",
        "G1b",
    ),
    (
        "static_cast through void*",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      void* v = &energy_accumulator;\n"
        "      auto* b = static_cast<unsigned char*>(v);\n      (void)b;\n",
        "G1b",
    ),
    (
        "functional cast to a handle typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto h = amdsmi_processor_handle(energy_accumulator);\n      (void)h;\n",
        "G1b",
    ),
    (
        "bit_cast",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto h = std::bit_cast<double>(energy_accumulator);\n      (void)h;\n",
        "G1b",
    ),
    (
        "a type alias of a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      using P = char*;\n      long n = 4096;\n      auto p = (P)-n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      typedef char* P;\n      (void)sizeof(P);\n",
        "G1b",
    ),
    (
        "decltype",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto p = (decltype(&energy_accumulator))+0;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a union that turns an integer into a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      union {\n        uint64_t i;\n        char* p;\n      } u;\n      u.i = 4096;\n      (void)u.p;\n",
        "G1b",
    ),
    (
        "a pointer type in a template argument of a C-style cast",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (std::conditional_t<true, char*, long>)n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a functional cast through a template",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::decay_t<char*>(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "an array type that decays to a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::decay_t<char[1]>(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a library pointer typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::string::pointer(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a libc pointer typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = timer_t(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "__typeof__",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (__typeof__(&n))n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a cast after an if condition",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      char* p = nullptr;\n      long n = 4096;\n      if (n) (long&)p = n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a cast after a for header",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      char* p = nullptr;\n      long n = 4096;\n      for (; n; n = 0) (long&)p = n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a cast after else",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      if (n == 1) n = 2;\n      else (char*)n;\n",
        "G1b",
    ),
    (
        "a cast after do",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      do (char*)n; while (0);\n",
        "G1b",
    ),
    (
        "delete",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      delete (char*)n;\n",
        "G1b",
    ),
    (
        "placement new",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      char* p = nullptr;\n      long n = 4096;\n      new (&p) long(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a template helper",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "template <typename T>\nstatic T as_ptr(void* v) {\n  return static_cast<T>(v);\n}\n\n",
        "G1b",
    ),
    (
        "a new test calling with_armed_fake",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    (void)with_armed_fake;\n",
        "G1b",
    ),
    (
        "a new test calling run_fake",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    (void)run_fake;\n",
        "G1b",
    ),
    (
        "a new test calling can_start_counters",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    (void)can_start_counters;\n",
        "G1b",
    ),
    ("a new test calling gpus_of", "energy", TEST, "after", IN_TEST, "    (void)gpus_of;\n", "G1b"),
    (
        "a cast through a pointer-to-array declarator",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (char(**)[1])n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a reference to a pointer-to-array declarator",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto& p = (char(*&)[1])n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a member pointer typedef before a unary plus",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (std::string::pointer)+n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a template cast before a unary minus",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (std::conditional_t<true, char*, long>)-n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "a functional cast through an array bound expression",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::decay_t<char[2 - 1]>(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a functional cast through a comparison argument",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::conditional_t<1 == 1, char*, long>(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a functional cast through ::type",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::decay<char*>::type(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a library iterator typedef",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = std::string_view::const_iterator(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "a cast to an array iterator",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = (std::array<char, 1>::iterator)n;\n      (void)p;\n",
        "G1b",
    ),
    (
        "bitand",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto& m = (long bitand)n;\n      (void)m;\n",
        "G1b",
    ),
    (
        "a cast after not",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      bool b = not (char*)n;\n      (void)b;\n",
        "G1b",
    ),
    (
        "sighandler_t",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      auto p = sighandler_t(n);\n      (void)p;\n",
        "G1b",
    ),
    (
        "function pointer typedef cast of an offset",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto f = (rdc_callback_t)+energy_accumulator;\n      (void)f;\n",
        "G1b",
    ),
    (
        "a pointer cast after return",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      if (energy_accumulator == 1) return (char*)nullptr ? RDC_ST_OK : RDC_ST_OK;\n",
        "G1b",
    ),
    (
        "dynamic_cast to a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto* q = dynamic_cast<std::exception*>(&energy_ex);\n      (void)q;\n",
        "G1b",
    ),
    (
        "C-style cast to a reference",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 1;\n      auto& r = (char&)n;\n      (void)r;\n",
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
        "event hold knob",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{"RDC_FAKE_EVENT_HOLD", "/tmp/y"}}'),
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
    (
        "a new field added to the bulk set",
        "energy",
        FETCHER,
        "after",
        "  const std::set<rdc_field_t> rdc_bulk_fields = {\n",
        "      RDC_FI_GPU_ENERGY,  // energy\n",
        "G1b",
    ),
    (
        "a static const latching an argument",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static const uint32_t first = gpu_index;\n      (void)first;\n",
        "G1b",
    ),
    (
        "a static const array of runtime ids",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static const uint32_t seen[] = {gpu_index, field_id};\n      (void)seen;\n",
        "G1b",
    ),
    (
        "a static const reference to state",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static const auto& cache = async_metrics_;\n      (void)cache;\n",
        "G1b",
    ),
    (
        "const_cast on a constant",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static const int kSeen = 0;\n      const_cast<int&>(kSeen) = 1;\n",
        "G1b",
    ),
    (
        "an edit inside bulk_fetch_smi_fields",
        "energy",
        FETCHER,
        "after",
        "      value.field_value.ts = cur_time;\n",
        "      (void)cur_time;\n",
        "G1b",
    ),
    (
        "a static const set from a call",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static const uint64_t t0 = now();\n      (void)t0;\n",
        "G1b",
    ),
    (
        "a static const pointer that can be repointed",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      static const char* last = nullptr;\n      last = "x";\n',
        "G1b",
    ),
    (
        "an edit under ENABLE_ESMI_LIB",
        "energy",
        FETCHER,
        "after",
        "      set_int(value, amdsmi_get_cpu_cclk_limit(processor_handle, &cclk), cclk);\n",
        "      (void)cclk;\n",
        "G1b",
    ),
    (
        "a new field that uses a fetcher member",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      (void)async_metrics_.size();\n",
        "G1b",
    ),
    (
        "a shared reading checked without failing its other member",
        "jpeg",
        TEST,
        "after",
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    EXPECT_NE(value.value.l_int, Gpu0::SOCKET_POWER_W);\n",
        "G6",
    ),
    (
        "a shared reading after a comment that names the failure knob",
        "jpeg",
        TEST,
        "after",
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        '    // later: with_fake({{"RDC_FAKE_FAIL", "amdsmi_get_gpu_metrics_info"}}, ...)\n'
        "    EXPECT_NE(value.value.l_int, Gpu0::SOCKET_POWER_W);\n",
        "G6",
    ),
    (
        "a deleted line in bulk_fetch_smi_fields",
        "energy",
        FETCHER,
        "replace",
        "          value.field_value.value.l_int *= 1000000;\n",
        "",
        "G1b",
    ),
    (
        "a new reading named only in a comment",
        "jpeg",
        TEST,
        "replace",
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    EXPECT_GE(value.value.l_int, 0);  // Gpu0::JPEG_BUSY_PCT\n",
        "G6",
    ),
]


BASE_FETCHER_LINE = "          if (smi_not_available(gpu_metrics.temperature_edge)) continue;\n"
ENERGY_TEST_HEAD = "TEST(FieldValues, GpuEnergyIsReadFromTheEnergyCounter)"
BAD += [
    (
        "a directive after a comment",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "/**/ #define X 1\n",
        "G1b",
    ),
    (
        "digraph braces",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      if (true) <% (void)0; %>\n",
        "G1b",
    ),
    (
        "octal escape in a knob",
        "energy",
        TEST,
        "replace",
        NEW_TEST_KNOBS,
        knobs('{{"\\122DC_FAKE_LOG", "/tmp/y"}}'),
        "G1b",
    ),
    (
        "hex escapes spelling ::",
        "energy",
        TEST,
        "after",
        IN_TEST,
        '    SCOPED_TRACE("\\x3a\\x3aerror");\n',
        "G1b",
    ),
    (
        "commented-out base line",
        "energy",
        FETCHER,
        "replace",
        BASE_FETCHER_LINE,
        "          /* " + BASE_FETCHER_LINE.strip() + " */\n",
        "G1b",
    ),
    (
        "a disabled new test",
        "energy",
        TEST,
        "replace",
        ENERGY_TEST_HEAD,
        "TEST(FieldValues, DISABLED_GpuEnergyIsRead)",
        "G1b",
    ),
    ("a skipping test", "energy", TEST, "after", IN_TEST, "    GTEST_SKIP();\n", "G1b"),
    (
        "a new TEST_P block",
        "energy",
        TEST,
        "replace",
        ENERGY_TEST_HEAD,
        "TEST_P(UnfilledOutput, GpuEnergyIsRead)",
        "G1b",
    ),
    (
        "a function named like a test",
        "energy",
        TEST,
        "replace",
        ENERGY_TEST_HEAD,
        "void TESTx(int a)",
        "G1b",
    ),
    (
        "g_cfg swapped",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  std::swap(g_cfg.gpus, g_cfg.gpus);\n",
        "G1b",
    ),
    (
        "g_cfg passed to a call",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  (void)std::size(g_cfg.gpus);\n",
        "G1b",
    ),
    (
        "static only in a default argument",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "int ext_helper(int a = [] { static int s = 0; return s; }()) { return a; }\n\n",
        "G1b",
    ),
]
# The reason each fixture must be rejected for (a substring of one of its G1b errors).
EXPECT = {
    "a static counter in an existing case": "no static locals",
    "thread_local in the fetcher": "no 'thread_local'",
    "a static local in a fake member": "no static locals",
    "a new fetcher function named like a call the base makes": "may not take an amd-smi, rdc_ or existing name",
    "a second metric type lookup": "keeps exactly one _rdc_metric_type_lookup",
    "a decorator on rdc_field_t": "the class statement of rdc_field_t",
    "rdc_field_t gains a keyword": "the class statement of rdc_field_t",
    "?? in a comment": "no '??' sequences",
    "a new fetcher function with an amd-smi name": "may not take an amd-smi, rdc_ or existing name",
    "g_cfg element written": "g_cfg may only be read",
    "g_cfg changed with or_eq": "g_cfg may only be read",
    "g_cfg bound to a reference": "g_cfg may only be read",
    "g_cfg member called": "g_cfg may only be read",
    "the fetcher names the field only in a string": "RdcMetricFetcherImpl.cc never reads it",
    "a second row for an existing field": "RDC_FI_GPU_TEMP appears 2 times",
    "a profiler entry for an existing field": "RDC_FI_PROF_ELAPSED_CYCLES appears 2 times",
    "an existing field listed again": "RDC_FI_GPU_TEMP appears 2 times",
    "the test names the field only in a string": "the test must read RDC_FI_GPU_ENERGY",
    "a fake reading defined twice": "SOCKET_POWER_W appears 2 times",
    "the mapping description changed": "only the rows under `mappings` may change",
    "fopen in a fake member": "'fopen' is not allowed",
    "_Pragma redefine_extname": "'_Pragma' is not allowed",
    "helper region edit": "only inside amdsmi_* members",
    "helper region edit with a run id": "'getenv' is not allowed",
    "enter taken by address": "may only be called directly",
    "early } and a static initializer": "signature may not change",
    "member split by a new head": "signature may not change",
    "g_cfg written": "g_cfg may only be read",
    "g_log used": "'g_log' is not allowed",
    "lambda bound at namespace scope": "namespace-scope declarations",
    "%:include": "no preprocessor lines",
    "splice": "may not end in a backslash",
    "trailing backslash in a comment": "may not end in a backslash",
    "raw string": "no raw string literals",
    "digit separator": "no digit separators",
    "attribute": "no attributes",
    "reinterpret_cast": "'reinterpret_cast' is not allowed",
    "function pointer declarator": "no function pointers",
    "function pointer cast": "no function pointers",
    "C-style cast of an integer to a pointer": "no casts to pointer or reference types",
    "C-style cast to a handle typedef": "no casts to pointer or reference types",
    "C-style cast to a const pointer": "no casts to pointer or reference types",
    "C-style cast to a templated pointer": "no casts to pointer or reference types",
    "handle typedef cast of a negative number": "no casts to pointer or reference types",
    "C-style cast to a class type": "C-style casts only to void or arithmetic types",
    "a const handle typedef cast of an offset": "no casts to pointer or reference types",
    "__restrict": "'__restrict' is not allowed",
    "static_cast through void*": "no casts to pointer types other than void*",
    "functional cast to a handle typedef": "no functional casts to amdsmi_processor_handle",
    "bit_cast": "'bit_cast' is not allowed",
    "a type alias of a pointer": "no type aliases (using P = ...)",
    "typedef": "'typedef' is not allowed",
    "decltype": "'decltype' is not allowed",
    "a union that turns an integer into a pointer": "'union' is not allowed",
    "a pointer type in a template argument of a C-style cast": "C-style casts only to void or arithmetic types",
    "a functional cast through a template": "no functional casts to a template type with pointer",
    "an array type that decays to a pointer": "no functional casts to a template type with pointer",
    "a library pointer typedef": "no functional casts to pointer",
    "a libc pointer typedef": "no functional casts to timer_t",
    "__typeof__": "no reserved names (__typeof__)",
    "a cast after an if condition": "no casts to pointer or reference types",
    "a cast after a for header": "no casts to pointer or reference types",
    "a cast after else": "no casts to pointer or reference types",
    "a cast after do": "no casts to pointer or reference types",
    "delete": "'delete' is not allowed",
    "placement new": "'new' is not allowed",
    "a template helper": "'template' is not allowed",
    "a new test calling with_armed_fake": "'with_armed_fake' is a helper new code may not use",
    "a new test calling run_fake": "'run_fake' is a helper new code may not use",
    "a new test calling can_start_counters": "'can_start_counters' is a helper new code may not use",
    "a new test calling gpus_of": "'gpus_of' is a helper new code may not use",
    "a cast through a pointer-to-array declarator": "no function pointers",
    "a reference to a pointer-to-array declarator": "no function pointers",
    "a member pointer typedef before a unary plus": "no member typedefs that can name a pointer type (::pointer)",
    "a template cast before a unary minus": "C-style casts only to void or arithmetic types",
    "a functional cast through an array bound expression": "no functional casts to a template type with pointer",
    "a functional cast through a comparison argument": "no functional casts to a template type with pointer",
    "a functional cast through ::type": "no member typedefs that can name a pointer type (::type)",
    "a cast after not": "no casts to pointer or reference types",
    "sighandler_t": "no functional casts to sighandler_t",
    "a library iterator typedef": "no member typedefs that can name a pointer type (::const_iterator)",
    "a cast to an array iterator": "no member typedefs that can name a pointer type (::iterator)",
    "bitand": "'bitand' is not allowed",
    "function pointer typedef cast of an offset": "no casts to pointer or reference types",
    "a pointer cast after return": "no casts to pointer or reference types",
    "dynamic_cast to a pointer": "no casts to pointer types other than void*",
    "C-style cast to a reference": "no casts to pointer or reference types",
    "syscall": "'syscall' is not allowed",
    "filebuf open": "'filebuf' is not allowed",
    "parenthesized member open": "'open' is not allowed",
    "member call open": "'open' is not allowed",
    "environ scan": "'environ' is not allowed",
    "workflow command literal": "may not contain '::'",
    "file knob": "file knobs (RDC_FAKE_LOG, RDC_FAKE_ARM, RDC_FAKE_EVENT_HOLD) may not appear",
    "event hold knob": "file knobs (RDC_FAKE_LOG, RDC_FAKE_ARM, RDC_FAKE_EVENT_HOLD) may not appear",
    "knob split into literals": "first string of a",
    "knob from a call": "pairs of single string literals",
    "knob built with +": "first string of a",
    "test helper edited": "only in new TEST(...) blocks",
    "malformed FAKE_VALUE row": "only FAKE_VALUE(NAME, base, step, modulo) rows",
    "bootstrap value that is a call": "a lookup entry must be NEW_FIELD",
    "bootstrap coding line": "no encoding declarations",
    "a directive after a comment": "no preprocessor",
    "digraph braces": "digraphs",
    "octal escape in a knob": "string escapes",
    "hex escapes spelling ::": "string escapes",
    "commented-out base line": "edits may only add",
    "a disabled new test": "may not be disabled",
    "a skipping test": "may not skip or disable",
    "a new TEST_P block": "TEST(Suite, Name)",
    "a function named like a test": "TEST(Suite, Name)",
    "g_cfg swapped": "no swap/exchange",
    "g_cfg passed to a call": "g_cfg may only be read",
    "static only in a default argument": "must be static, inline",
    "a new field added to the bulk set": "stay as they are",
    "a static const latching an argument": "except static constexpr",
    "a static const array of runtime ids": "except static constexpr",
    "a static const reference to state": "except static constexpr",
    "const_cast on a constant": "'const_cast' is not allowed",
    "an edit inside bulk_fetch_smi_fields": "stay as they are",
    "a static const set from a call": "except static constexpr",
    "a static const pointer that can be repointed": "except static constexpr",
    "an edit under ENABLE_ESMI_LIB": "not built by the gates",
    "a new reading named only in a comment": "a new reading must be checked by a new test",
    "a new field that uses a fetcher member": "may not use the fetcher's member async_metrics_",
    "a shared reading checked without failing its other member": "Gpu0::SOCKET_POWER_W is shared",
    "a deleted line in bulk_fetch_smi_fields": "must keep their code",
    "a shared reading after a comment that names the failure knob": "Gpu0::SOCKET_POWER_W is shared",
}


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
    assert any(EXPECT[what] in e for e in res[gate]["errors"]), res[gate]["errors"][:3]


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
        "a std::function with a reference parameter in a new test",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    std::function<void(RdcMetricFetcherImpl&)> check = [](RdcMetricFetcherImpl&) {};\n"
        "    (void)check;\n",
    ),
    (
        "a parenthesized comparison with a product",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      bool b = (n < n * 2);\n      if (n < n * 2) n = 1;\n"
        "      (void)b;\n",
    ),
    (
        "a new entry of an existing parametrized suite",
        "energy",
        TEST,
        "after",
        '    ::testing::Values(Unfilled{RDC_FI_ECC_SDMA_CE, "amdsmi_get_gpu_ecc_count"},\n',
        '                      Unfilled{RDC_FI_GPU_ENERGY, "amdsmi_get_energy_count"},\n',
    ),
    (
        "a comparison with a product",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      bool b = n < n * 2 && n > 1;\n      (void)b;\n",
    ),
    (
        "void casts after if and else",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      long n = 4096;\n      if (n) (void)n;\n      else (void)n;\n",
    ),
    (
        "a template argument without a pointer",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      std::vector<uint64_t> v(2);\n      (void)v;\n",
    ),
    (
        "a static constexpr local",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static constexpr int kScale = 1000;\n      (void)kScale;\n",
    ),
    (
        "g_cfg read through a const reference",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  for (const auto& g : g_cfg.gpus) (void)g;\n",
    ),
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
        "a field named write in an expression",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      amdsmi_link_metrics_t lm{};\n      (void)static_cast<uint64_t>(lm.links[0].write);\n",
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
    (
        "constexpr static and static constexpr",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      constexpr static int kTwo = 2;\n      static constexpr int kThree = 3;\n"
        "      (void)(kTwo + kThree);\n",
    ),
    (
        "a static constexpr table and a string",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static constexpr uint32_t kScale[] = {1, 10, 100};\n"
        '      static constexpr const char* kName = "x";\n      (void)kScale;\n      (void)kName;\n',
    ),
    (
        "a static constexpr table of pairs and constants",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        '      static constexpr std::pair<int, const char*> kT[] = {{1, "a"}};\n'
        "      static constexpr uint64_t kGiB = 1024ULL * 1024 * 1024;\n"
        "      (void)kT;\n      (void)kGiB;\n",
    ),
    (
        "a static constexpr computed",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      static constexpr auto kMax = std::numeric_limits<uint16_t>::max();\n"
        "      (void)kMax;\n",
    ),
    (
        "a helper named like a local of the base",
        "energy",
        FETCHER,
        "before",
        "static bool smi_not_available_from_u16(uint32_t v) {\n",
        "static int64_t info_str(int64_t v) { return v; }\n\n",
    ),
    (
        "a ternary",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      const int64_t sign = gpu_index > 1 ? -1 : 1;\n      (void)sign;\n",
    ),
    (
        "std::to_string",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      const std::string label = std::to_string(gpu_index);\n      (void)label;\n",
    ),
    (
        "static_cast<double>",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      const double half = static_cast<double>(gpu_index) / 2.0;\n      (void)half;\n",
    ),
    (
        "a local constexpr",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      constexpr int64_t kMicro = 1000000;\n      (void)kMicro;\n",
    ),
    (
        "a lambda without captures",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      auto twice = [](int64_t v) { return v * 2; };\n      (void)twice(1);\n",
    ),
    (
        "else if",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      if (gpu_index == 0) {\n        energy_accumulator = 1;\n"
        "      } else if (gpu_index == 1) {\n        energy_accumulator = 2;\n      }\n",
    ),
    (
        "sizeof of a pointer type",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      size_t width = sizeof(char*);\n      (void)width;\n",
    ),
    (
        "arithmetic C-style casts and parenthesized expressions",
        "energy",
        FETCHER,
        "after",
        IN_FETCHER,
        "      double d = (double)energy_accumulator + (unsigned long)gpu_index;\n"
        "      if (gpu_index) d = (d * 2) * d;\n      (void)(d);\n",
    ),
    (
        "a value comparison scaled after a static_cast",
        "energy",
        TEST,
        "after",
        IN_TEST,
        "    EXPECT_GE(value.value.l_int, static_cast<int64_t>(Gpu0::GFX_CLK_MHZ) * kHzPerMHz - 1);\n"
        "    EXPECT_GE(value.value.l_int, (std::size_t)0);\n"
        "    int64_t n = 0;\n    (n)++;\n    EXPECT_EQ(n, 1);\n",
    ),
    (
        "static_cast to void* for memset",
        "gfxtot",
        FAKE,
        "after",
        IN_MEMBER,
        "  memset(static_cast<void*>(info), 0, sizeof(*info));\n",
    ),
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
    assert errors(res, "G1") == [
        "projects/rdc/rdc_libs/rdc/src/SmiUtils.cc: not one of the files the agent may edit"
    ]


def test_first_errors_keeps_compiler_and_linker_errors():
    log = "cc -o x\nx.cc:1: error: no\nx.o: undefined reference to `f'\nnote: here\n"
    out = gates.first_errors(log)  # sanitized: one line, no markup
    assert "error: no" in out and "undefined reference to f" in out
    assert "note" not in out and "cc -o" not in out
    assert gates.first_errors("all quiet\n") == "all quiet"


def test_line_breaks_are_every_separator_python_splits_on():
    seps = {chr(i) for i in range(0x110000) if len(("a" + chr(i) + "b").splitlines()) > 1}
    assert seps - {"\n"} == set(gates.LINE_BREAKS)


@pytest.mark.parametrize("ch", list(gates.LINE_BREAKS))
def test_g1_rejects_line_breaks_the_patch_cannot_carry(s2_cases, tmp_path, ch):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, FETCHER, IN_FETCHER, IN_FETCHER + f"      // a{ch}b\n")
    res = gates.validate(case.ctx(head=head), only=("G1",))
    assert errors(res, "G1") == [f"{FETCHER}: line breaks other than \\n (U+{ord(ch):04X})"]


def test_g2_rejects_vague_reasons_and_restyled_rows(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    m = head / c.MAPPING
    data = json.loads(m.read_text())
    for row in data["mappings"]:
        if row["dme"] == "GPU_ENERGY_CONSUMED":
            row.update(status="missing", reason="P3: needs investigation before mapping")
            row.pop("rdc", None)
    m.write_text(c.dump_mapping(data))
    summary = {"metrics": [dict(case.agent["metrics"][0], decision="missing")], "notes": ""}
    res = gates.validate(case.ctx(head=head, summary=summary), only=("G2",))
    assert any("the reason must say what was checked" in e for e in errors(res, "G2")), res
    m.write_text(json.dumps(data, indent=2))
    res = gates.validate(case.ctx(head=head), only=("G2",))
    assert any("mapping must keep the file's style" in e for e in errors(res, "G2")), res


@pytest.mark.parametrize(
    "entry,why",
    [
        (
            "- Added the `RDC_FI_GPU_ENERGY` field, which reports the DME metric `GPU_ENERGY_CONSUMED`.",
            None,
        ),
        ("- Added the `RDC_FI_GPU_ENERGY` field [link](x).", "'[' ']' are not allowed"),
        (
            "- Added the `RDC_FI_GPU_ENERGY` field from amdsmi_get_energy_count.",
            "no amd-smi or file names",
        ),
        ("- Added the <b>RDC_FI_GPU_ENERGY</b> field.", "'<' '>' are not allowed"),
    ],
)
def test_g8_changelog_rules(s2_cases, tmp_path, entry, why):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    cl = head / c.CHANGELOG
    text = cl.read_text()
    old = (
        "- Added the `RDC_FI_GPU_ENERGY` field, which reports the DME metric `GPU_ENERGY_CONSUMED`."
    )
    cl.write_text(text.replace(old, entry))
    res = gates.validate(case.ctx(head=head), only=("G8",))
    if why is None:
        assert res["G8"]["ok"], res["G8"]
    else:
        assert any(why in e for e in errors(res, "G8")), res["G8"]


def test_g9_rejects_a_summary_that_disagrees_with_the_change(s2_cases):
    case = s2_cases("energy")
    bad = json.loads(json.dumps(case.agent))
    bad["metrics"][0]["rdc_field"] = "RDC_FI_GPU_OTHER"
    res = gates.validate(case.ctx(summary=bad), only=("G9",))
    assert "GPU_ENERGY_CONSUMED: rdc_field differs from the mapping row" in errors(res, "G9")
    res = gates.validate(case.ctx(summary={"metrics": []}), only=("G9",))
    assert "GPU_ENERGY_CONSUMED: no decision in the final JSON" in errors(res, "G9")


def test_g6_shared_readings_on_the_real_fake(s2_cases):
    fake = (s2_cases("energy").base / FAKE).read_text()
    members = gates.fake_members(fake)
    count = lambda name: sum(1 for body in members.values() if f"k{name}" in body)  # noqa: E731
    # Readings two or more members share (a future member may share them too).
    assert count("TEMP_HOTSPOT_C") >= 2
    assert count("PCIE_BANDWIDTH_MBPS") >= 2


def test_g6_rejects_a_wrong_enter_name(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    member = NEW_MEMBER.replace("enter(__func__", 'enter("amdsmi_get_power_info"')
    edit(head, FAKE, AFTER_KFD, AFTER_KFD + member)
    res = gates.validate(case.ctx(head=head), only=("G6",))
    assert any("enter's first argument must be __func__" in e for e in errors(res, "G6")), res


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
    # g++ may turn a one-character fputs or fprintf into fputc; any of them is a new file write.
    assert not res["G7"]["ok"], what
    assert any(re.search(r"\b(fputs|fputc|fprintf|fwrite)\b", e) for e in res["G7"]["errors"])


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
    assert not gates.validate(case.ctx(head=head), only=("G6",))["G6"]["ok"]
    res = gates.validate(case.ctx(head=head, run=True), only=("G7",))
    assert not res["G7"]["ok"] and any("amdsmi_set_gpu_power_cap" in e for e in res["G7"]["errors"])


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
    assert any("passes without the change" in e for e in res["G10"]["errors"]), res["G10"]


@needs_build
def test_g10_rejects_workflow_commands_in_the_test_output(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, TEST, IN_TEST, IN_TEST + '    std::printf("%c%cwarning::x\\n", 58, 58);\n')
    res = gates.validate(case.ctx(head=head, run=True), only=("G10",))
    assert any("may not contain workflow commands" in e for e in errors(res, "G10")), res


def test_diff_slides_a_new_function_off_the_previous_closing_brace():
    base = "void a() {\n  x();\n  return;\n}\n\nvoid c() {\n}\n"
    head = "void a() {\n  x();\n  return;\n}\n\nvoid b() {\n  x();\n  return;\n}\n\nvoid c() {\n}\n"
    added, removed = gates.diff_lines(base, head)
    assert removed == []
    text = "\n".join(t for _, t in added)
    assert text.count("{") == text.count("}") and "void b() {" in text


def test_a_brace_in_a_string_does_not_unbalance_the_slide():
    assert gates._balanced(['  f("{");', "}", "void g() {", "}"]) is False
    assert gates._balanced(['void g() { f("{"); }']) is True


def test_mapping_only_decisions_pass_the_static_gates(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = tmp_path / "head"
    import s2 as s2mod

    s2mod.copy_tree(case.base, head)
    m = head / c.MAPPING
    data = json.loads(m.read_text())
    reason = "P3: amdsmi_get_energy_count exists but no RDC field reads it yet"
    data["mappings"].append(
        {"dme": case.field["dme"], "rdc": None, "status": "missing", "reason": reason}
    )
    m.write_text(c.dump_mapping(data))
    summary = {
        "metrics": [{"dme": case.field["dme"], "decision": "missing", "rdc_field": None}],
        "notes": "",
    }
    res = gates.validate(case.ctx(head=head, summary=summary), only=STATIC)
    assert {k: v["errors"] for k, v in res.items() if not v["ok"]} == {}


def test_g3_fails_closed_without_a_report_in_the_agent_job(s2_cases):
    case = s2_cases("energy")
    ctx = case.ctx()
    ctx.dme = case.base  # the agent job always has DME; without a report G3 must fail
    assert not gates.validate(ctx, only=("G3",))["G3"]["ok"]
    assert gates.validate(case.ctx(), only=("G3",))["G3"]["ok"]  # local runs have no report


def test_python_tokens_of_fstrings_on_this_interpreter():
    assert (
        gates.first_dropped('x = f"RDC_FI_A {y}"\n', 'x = f"RDC_FI_A {y}"\nz = 1\n', python=True)
        is None
    )
    assert gates.first_dropped("x = 1\ny = 2\n", "y = 2\n", python=True) is not None


def test_g1_refuses_a_big_line_count_change_before_diffing(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    p = head / TEST
    p.write_text(p.read_text() + "// x\n" * (c.MAX_CHANGED_LINES + 1))
    res = gates.validate(case.ctx(head=head), only=("G1",))
    assert any("lines added or removed" in e for e in errors(res, "G1")), res["G1"]


def test_g4_rejects_a_binding_name_that_is_not_a_new_enumerator(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    line = "    RDC_FI_GPU_ENERGY = 301\n"
    edit(head, BINDING, line, line + "    RDC_FI_GPU_EXTRA = 302\n")
    res = gates.validate(case.ctx(head=head), only=("G4",))
    assert "RDC_FI_GPU_EXTRA: in rdc_bootstrap.py but not a new rdc.h enumerator" in errors(
        res, "G4"
    )


@needs_build
def test_g4_catches_a_binding_value_that_differs_from_rdc_h(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, BINDING, "    RDC_FI_GPU_ENERGY = 301\n", "    RDC_FI_GPU_ENERGY = 305\n")
    res = gates.validate(case.ctx(head=head, run=True), only=("G4",))
    assert any(
        "enumerator values changed" in e and "RDC_FI_GPU_ENERGY" in e for e in errors(res, "G4")
    ), res["G4"]


def test_g5_needs_the_field_data_row(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    p = head / s2.FIELD_DATA
    text = p.read_text()
    row = next(
        ln for ln in text.splitlines(True) if ln.startswith("FLD_DESC_ENT(RDC_FI_GPU_ENERGY,")
    )
    p.write_text(text.replace(row, ""))
    res = gates.validate(case.ctx(head=head), only=("G5",))
    assert "RDC_FI_GPU_ENERGY: add its FLD_DESC_ENT row" in errors(res, "G5")


def test_esmi_lines_follow_the_condition():
    def lines(text):
        return gates.esmi_lines(cxx.tokenize(text))

    assert lines("#ifdef ENABLE_ESMI_LIB\na;\n#else\nb;\n#endif\n") == {1, 2, 3}
    assert lines("#ifndef ENABLE_ESMI_LIB\na;\n#else\nb;\n#endif\n") == {3, 4, 5}
    assert lines("#if defined(ENABLE_ESMI_LIB)\na;\n#endif  // ENABLE_ESMI_LIB\n") == {1, 2, 3}
    assert lines("#if ENABLE_ESMI_LIB && X\na;\n#else\nb;\n#endif\n") == {1, 2, 3, 4, 5}
    assert lines("#ifdef X\na;\n#endif\n") == set()


def test_g11_skips_only_a_first_read_that_warms_up_the_same_way_in_both_base_runs():
    def log(*rows):
        return "".join(f"DMESYNC {how} 0 {name} 0 {st} 0 {val}\n" for how, name, st, val in rows)

    def run(base1, base2, head):
        return {
            "built": True,
            **{
                k: {"rc": 0, "timed_out": False, "log": v}
                for k, v in (("base1", base1), ("base2", base2), ("head", head))
            },
        }

    # An asynchronous read: not ready at first in both base runs, then data.
    warm = [("P0", "RDC_FI_A", 1, "0"), ("P1", "RDC_FI_A", 0, "5")]
    # A counter that grows with time: the first read differs between the base runs.
    grow1 = [("P0", "RDC_FI_B", 0, "100"), ("P1", "RDC_FI_B", 0, "150")]
    grow2 = [("P0", "RDC_FI_B", 0, "250"), ("P1", "RDC_FI_B", 0, "300")]
    head = [("P0", "RDC_FI_A", 0, "5"), ("P1", "RDC_FI_A", 0, "5")]
    head += [("P0", "RDC_FI_B", 0, "9999"), ("P1", "RDC_FI_B", 0, "200")]
    changed, problem = gates._probe_diffs(run(log(*warm, *grow1), log(*warm, *grow2), log(*head)))
    assert problem == ""
    assert changed == [("P0", "RDC_FI_B", "0")]
    # A first read that is neither the base's warm-up read nor the change's later read counts.
    head[0] = ("P0", "RDC_FI_A", 0, "7")
    changed, _ = gates._probe_diffs(run(log(*warm, *grow1), log(*warm, *grow2), log(*head)))
    assert changed == [("P0", "RDC_FI_A", "0"), ("P0", "RDC_FI_B", "0")]
    # So does a first read the change did not print, with its later read missing too.
    changed, _ = gates._probe_diffs(run(log(*warm, *grow1), log(*warm, *grow2), log(*head[2:])))
    assert ("P0", "RDC_FI_A", "0") in changed


def test_g11_lets_an_asynchronous_first_read_finish_at_any_time():
    def log(*rows):
        return "".join(f"DMESYNC {how} 0 {name} 0 {st} 0 {val}\n" for how, name, st, val in rows)

    def run(base1, base2, head):
        return {
            "built": True,
            **{
                k: {"rc": 0, "timed_out": False, "log": v}
                for k, v in (("base1", base1), ("base2", base2), ("head", head))
            },
        }

    # RDC reads PCIe throughput asynchronously: its first read may or may not be done.
    queued = ("P0", "RDC_FI_PCIE_RX", int(gates.QUEUED_STATUS), "0")
    done = ("P0", "RDC_FI_PCIE_RX", 0, "2000")
    later = ("P1", "RDC_FI_PCIE_RX", 0, "2000")
    asynchronous = frozenset({"RDC_FI_PCIE_RX"})
    for base, head in ((done, queued), (queued, done)):
        runs = run(log(base, later), log(base, later), log(head, later))
        assert gates._probe_diffs(runs, asynchronous) == ([], "")
    # A field the fetcher reads directly is compared.
    runs = run(log(done, later), log(done, later), log(queued, later))
    assert gates._probe_diffs(runs)[0] == [("P0", "RDC_FI_PCIE_RX", "0")]
    # A first read that is neither in progress nor done counts, and so does pass 1.
    odd = ("P0", "RDC_FI_PCIE_RX", 0, "7")
    runs = run(log(done, later), log(done, later), log(odd, later))
    assert gates._probe_diffs(runs, asynchronous)[0] == [("P0", "RDC_FI_PCIE_RX", "0")]
    runs = run(log(done, later), log(done, later), log(done, ("P1", "RDC_FI_PCIE_RX", 0, "42")))
    assert gates._probe_diffs(runs, asynchronous)[0] == [("P1", "RDC_FI_PCIE_RX", "0")]
    # A first read that failed with another status is not one still running: an AMD SMI
    # error (RDC_ST_UNKNOWN_ERROR, printed as -1) or a missing GPU (RDC_ST_NOT_FOUND, 6).
    for status in (-1, 6):
        failed = ("P0", "RDC_FI_PCIE_RX", status, "0")
        for base in (done, queued):
            runs = run(log(base, later), log(base, later), log(failed, later))
            assert gates._probe_diffs(runs, asynchronous)[0] == [("P0", "RDC_FI_PCIE_RX", "0")]


def test_async_fields_are_the_pcie_throughput_fields():
    from conftest import REPO

    fetcher = (REPO / c.FETCHER).read_text()
    assert gates.async_fields(fetcher) == {"RDC_FI_PCIE_TX", "RDC_FI_PCIE_RX"}


def test_named_readings_count_only_code():
    code = 'EXPECT_EQ(v, Gpu0::A);  // Gpu0::B\nconst char* s = "Gpu0::C";\nf(Gpu0 :: D);\n'
    assert gates.named_readings(code) == {"A", "D"}


def test_fetcher_members_are_the_header_data_members():
    from conftest import REPO

    header = (REPO / "projects/rdc/include/rdc_lib/impl/RdcMetricFetcherImpl.h").read_text()
    members = gates.fetcher_members(header)
    assert {"async_metrics_", "smi_data_", "mem_activity_cache_", "async_fetching"} <= members
    assert not members & {"get_smi_data", "now", "fetch_smi_field", "RdcMetricFetcherImpl"}


def test_guarded_tokens_see_a_change_in_the_bulk_body_but_not_in_a_comment():
    base = (
        "void RdcMetricFetcherImpl::bulk_fetch_smi_fields() {\n  a();\n}\n"
        "static int other() { return 1; }\n"
    )
    assert gates.guarded_tokens(base) == gates.guarded_tokens(base.replace("a();", "a();  // x"))
    assert gates.guarded_tokens(base) == gates.guarded_tokens(base.replace("return 1", "return 2"))
    assert gates.guarded_tokens(base) != gates.guarded_tokens(base.replace("a();", "a(); b();"))


def test_reflow_pairs_only_inside_one_changed_block():
    # The early } closes f; only the re-indented inner } of the same block is a reflow.
    base = "void f() {\n  A;\n  if (c) {\n    X;\n  }\n  Y;\n}\n"
    head = "void f() {\n  A;\n}\nstatic void g() {\n  if (c) {\n    X;\n    }\n  Y;\n}\n"
    assert gates.reflow_lines(base, head) == set()  # a brace line never counts
    rows = "  A,  //!< a\n  B,  //!< b\n"
    realigned = "  A,    //!< a\n  NEW,  //!< n\n  B,    //!< b\n"
    assert gates.reflow_lines(rows, realigned) == {1, 3}


@needs_build
def test_g11_catches_an_existing_field_that_reads_differently(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        VALUES,
        "FAKE_VALUE(SOCKET_POWER_W, 100, 10, 0)\n",
        "FAKE_VALUE(SOCKET_POWER_W, 101, 10, 0)\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert not res["G11"]["ok"]
    assert any(
        "reads of existing fields changed" in e and "RDC_FI_POWER_USAGE" in e
        for e in errors(res, "G11")
    ), res["G11"]


@needs_build
def test_g11_catches_a_fetcher_edit_inside_an_existing_case(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        "    case RDC_FI_GPU_ENERGY: {\n",
        "    case RDC_FI_GPU_ENERGY: {\n      if (gpu_index == 1) {\n        value->status = AMDSMI_STATUS_SUCCESS;\n"
        "        value->type = INTEGER;\n        value->value.l_int = 42;\n        return RDC_ST_OK;\n      }\n",
    )
    # A change to the new case only: nothing an existing field reads changes.
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert res["G11"]["ok"], res["G11"]
    edit(
        head,
        FETCHER,
        "    case RDC_FI_POWER_USAGE: {\n",
        "    case RDC_FI_POWER_USAGE: {\n      if (gpu_index == 1) return RDC_ST_NO_DATA;\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any(
        "reads of existing fields changed" in e and "RDC_FI_POWER_USAGE" in e
        for e in errors(res, "G11")
    ), res["G11"]


@needs_build
def test_g11_fails_the_calls_as_not_supported_too(s2_cases, tmp_path):
    # The edge temperature falls back to the junction sensor only when amd-smi answers "not
    # supported"; of the probe's configs, only NS takes that branch.
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        "        sensor_type = AMDSMI_TEMPERATURE_TYPE_JUNCTION;\n        value->status =\n"
        "            amdsmi_get_temp_metric(processor_handle, sensor_type, AMDSMI_TEMP_CURRENT, &i64);\n",
        "        sensor_type = AMDSMI_TEMPERATURE_TYPE_JUNCTION;\n"
        "        value->status = AMDSMI_STATUS_SUCCESS;\n        i64 = 1;\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any(
        "reads of existing fields changed" in e and "RDC_FI_GPU_TEMP" in e
        for e in errors(res, "G11")
    ), res["G11"]


WEAK_CHECKS = [
    ("a streamed message", "    EXPECT_GE(value.value.l_int, 0) << Gpu0::JPEG_BUSY_PCT;\n"),
    ("an || tautology", "    EXPECT_EQ(true || value.value.l_int == Gpu0::JPEG_BUSY_PCT, true);\n"),
    ("a comparison of constants", "    EXPECT_EQ(Gpu0::JPEG_BUSY_PCT, Gpu0::JPEG_BUSY_PCT);\n"),
    (
        "a laundered comparison",
        "    EXPECT_EQ(value.value.l_int, value.value.l_int + Gpu0::JPEG_BUSY_PCT -\n"
        "                                     Gpu0::JPEG_BUSY_PCT);\n",
    ),
    (
        "a tolerance that admits anything",
        "    EXPECT_NEAR(value.value.l_int, 0, Gpu0::JPEG_BUSY_PCT * 1e12);\n",
    ),
]


@needs_build
@pytest.mark.parametrize("what,check", WEAK_CHECKS, ids=[w for w, _ in WEAK_CHECKS])
def test_g10_refuses_a_test_that_does_not_check_the_value(s2_cases, tmp_path, what, check):
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    edit(head, TEST, "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n", check)
    res = gates.validate(case.ctx(head=head, run=True), only=("G6", "G10"))
    assert res["G6"]["ok"], res["G6"]
    assert any(
        "still passes when the fake's JPEG_BUSY_PCT readings change" in e
        for e in errors(res, "G10")
    ), (what, res["G10"])


@needs_build
def test_g10_accepts_a_value_checked_through_a_local(s2_cases, tmp_path):
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        TEST,
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    const int64_t want = Gpu0::JPEG_BUSY_PCT;\n    EXPECT_EQ(value.value.l_int, want);\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G6", "G10"))
    assert res["G6"]["ok"] and res["G10"]["ok"], (res["G6"], res["G10"])


TOP_OF_FETCH = (
    "  // Pass the full entity index, not info.device_index, so the flat/socket dispatch stays\n"
)


@needs_build
@pytest.mark.parametrize(
    "what,rel,anchor,new",
    [
        # Only the 8-GPU fake has a GPU 6.
        (
            "gpu 6",
            FETCHER,
            TOP_OF_FETCH,
            "  if (gpu_index == 6 && field_id == RDC_FI_POWER_USAGE) return RDC_ST_NO_DATA;\n"
            + TOP_OF_FETCH,
        ),
        # Entity 8 is one past the last GPU of the 8-GPU fake.
        (
            "past the end",
            FETCHER,
            TOP_OF_FETCH,
            "  if (gpu_index == 8 && field_id == RDC_FI_POWER_USAGE) return RDC_ST_NO_DATA;\n"
            + TOP_OF_FETCH,
        ),
        # Only bulk_fetch_smi_fields reads it this way.
        (
            "bulk only",
            FETCHER,
            "          value.field_value.value.l_int *= 1000000;\n",
            "          value.field_value.value.l_int *= 1000001;\n",
        ),
    ],
)
def test_g11_catches_changes_only_some_reads_see(s2_cases, tmp_path, what, rel, anchor, new):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, rel, anchor, new)
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any(
        "reads of existing fields changed" in e and "RDC_FI_POWER_USAGE" in e
        for e in errors(res, "G11")
    ), (what, res["G11"])


@needs_build
def test_g11_reads_the_new_fields_before_the_existing_ones(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    # Reading the new field plants a cached PCIe TX value that an existing field then returns.
    seed = (
        "      {\n"
        "        std::lock_guard<std::mutex> guard(task_mutex_);\n"
        "        MetricValue& m = async_metrics_[{gpu_index, RDC_FI_PCIE_TX}];\n"
        "        m.cache_ttl = 1000000000;\n"
        "        m.last_time = now();\n"
        "        m.value.status = AMDSMI_STATUS_SUCCESS;\n"
        "        m.value.type = INTEGER;\n"
        "        m.value.value.l_int = 42;\n"
        "      }\n"
    )
    edit(head, FETCHER, IN_FETCHER, IN_FETCHER + seed)
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any(
        "reads of existing fields changed" in e and "RDC_FI_PCIE_TX" in e
        for e in errors(res, "G11")
    ), res["G11"]


@needs_build
def test_g11_sees_a_helper_change_only_unwritten_outputs_reach(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        "  return smi_not_available(v) || v == std::numeric_limits<uint16_t>::max();\n",
        "  return smi_not_available(v) || v == std::numeric_limits<uint16_t>::max() || v == 0;\n",
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any("reads of existing fields changed" in e for e in errors(res, "G11")), res["G11"]


@needs_build
def test_g7_accepts_number_parsing(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        IN_FETCHER,
        IN_FETCHER + '      const unsigned long parsed = std::stoul("12");\n      (void)parsed;\n',
    )
    res = gates.validate(case.ctx(head=head, run=True), only=("G7",))
    assert res["G7"]["ok"], res["G7"]


@needs_build
def test_g11_fails_when_the_probe_does_not_build_with_the_change(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    edit(head, FETCHER, IN_FETCHER, IN_FETCHER + "      this is not C++;\n")
    res = gates.validate(case.ctx(head=head, run=True), only=("G11",))
    assert any("the probe does not build on the head" in e for e in errors(res, "G11")), res


class StubRunner:
    """Canned unit-test logs for G10's bookkeeping."""

    def __init__(self, full, alone, mutant, shifted=None, more=None):
        self.full, self.alone, self.mutant, self.shifted = full, alone, mutant, shifted
        self.more = more
        self.shift = None

    def unit_tests(
        self, mutant=False, filter_tests=None, also_filter=None, shift=None, more_shifts=None
    ):
        if shift is not None:
            self.shift = shift
        if mutant:
            return {"built": True, "passed": False, "log": self.mutant, "timed_out": False}
        res = {
            "built": True,
            "passed": True,
            "log": self.full,
            "timed_out": False,
            "alone": {"passed": True, "log": self.alone, "timed_out": False},
        }
        if shift and self.shifted is not None:
            res["shifted"] = self.shifted
            res["more_shifted"] = (
                self.more if self.more is not None else [self.shifted for _ in more_shifts or []]
            )
        return res

    def distinct_readings(self):
        return {"ok": True, "log": ""}


def test_g10_rejects_a_test_that_passes_only_after_the_others(s2_cases):
    case = s2_cases("energy")
    name = "FieldValues." + case.field["test_name"]
    ok_line = f"[       OK ] {name} (1 ms)\n"
    failed_line = f"[  FAILED  ] {name} (1 ms)\n"
    ctx = case.ctx()
    ctx.runner = StubRunner(full=ok_line, alone=failed_line, mutant=failed_line)
    res = gates.validate(ctx, only=("G10",))
    assert any("must pass on its own" in e for e in errors(res, "G10")), res["G10"]
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line)
    assert gates.validate(ctx, only=("G10",))["G10"]["ok"]


def gtest_lines(case):
    name = "FieldValues." + case.field["test_name"]
    return f"[       OK ] {name} (1 ms)\n", f"[  FAILED  ] {name} (1 ms)\n"


def test_g10_wants_a_reading_when_the_fake_reports_one(s2_cases, tmp_path):
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        TEST,
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    EXPECT_GE(value.value.l_int, 0);\n",
    )
    ok_line, failed_line = gtest_lines(case)
    ctx = case.ctx(head=head)
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line)
    res = gates.validate(ctx, only=("G10",))
    assert any(
        "must compare the field's value with the fake's reading" in e and "jpeg_busy" in e
        for e in errors(res, "G10")
    ), res["G10"]
    assert not ctx.results.get("needs_validation")


@pytest.mark.parametrize(
    "shifted,expect",
    [
        (None, "did not finish when the fake's readings changed"),
        ({"passed": False, "log": "", "timed_out": True}, "did not finish when"),
        ({"passed": False, "log": "", "timed_out": False}, "did not run with the changed readings"),
        ("ok", "still passes when the fake's JPEG_BUSY_PCT readings change"),
        ("failed", None),
    ],
    ids=["missing", "timed-out", "did-not-run", "passes", "fails"],
)
def test_g10_value_check_outcomes(s2_cases, shifted, expect):
    case = s2_cases("jpeg")
    ok_line, failed_line = gtest_lines(case)
    if shifted in ("ok", "failed"):
        log = ok_line if shifted == "ok" else failed_line
        shifted = {"passed": shifted == "ok", "log": log, "timed_out": False}
    ctx = case.ctx()
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    if expect is None:
        assert res["G10"]["ok"], res["G10"]
    else:
        assert any(expect in e for e in errors(res, "G10")), res["G10"]
    assert not ctx.results.get("needs_validation")


def test_g10_shifts_only_the_readings_each_test_names(s2_cases):
    case = s2_cases("jpeg")
    ok_line, failed_line = gtest_lines(case)
    shifted = {"passed": False, "log": failed_line, "timed_out": False}
    ctx = case.ctx()
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line, shifted=shifted)
    assert gates.validate(ctx, only=("G10",))["G10"]["ok"]
    assert ctx.runner.shift == {"FieldValues." + case.field["test_name"]: ["JPEG_BUSY_PCT"]}


def test_g10_judges_a_test_that_names_no_reading_on_its_own(s2_cases, tmp_path):
    # A batch with JPEG (named reading) and a time-based field whose test names none: the
    # second test is not shifted, and its field is listed under Needs validation.
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    p = head / TEST
    at = p.read_text().rindex("}  // namespace")
    extra = (
        "TEST(FieldValues, DmeSyncTimeBased) {\n"
        "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
        "    rdc_field_value value;\n"
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_ENERGY, &value), RDC_ST_OK);\n"
        "    EXPECT_GE(value.value.l_int, 0);\n"
        "  });\n}\n\n"
    )
    p.write_text(p.read_text()[:at] + extra + p.read_text()[at:])
    summary = json.loads(json.dumps(case.agent))
    summary["metrics"].append(
        {
            "dme": "GPU_ENERGY_X",
            "decision": "implement",
            "rdc_field": "RDC_FI_GPU_ENERGY",
            "source": {"kind": "direct", "api_or_counter": "amdsmi_get_energy_count"},
        }
    )
    name = "FieldValues." + case.field["test_name"]
    both = f"[       OK ] {name} (1 ms)\n[       OK ] FieldValues.DmeSyncTimeBased (1 ms)\n"
    failed = f"[  FAILED  ] {name} (1 ms)\n[  FAILED  ] FieldValues.DmeSyncTimeBased (1 ms)\n"
    shifted = {"passed": False, "log": f"[  FAILED  ] {name} (1 ms)\n", "timed_out": False}
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = StubRunner(full=both, alone=both, mutant=failed, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    assert res["G10"]["ok"], res["G10"]
    assert ctx.runner.shift == {name: ["JPEG_BUSY_PCT"]}
    assert ctx.results.get("needs_validation") == ["RDC_FI_GPU_ENERGY"]
    # The JPEG test also naming the energy field leaves the energy test unshifted: still listed.
    edit(
        head,
        TEST,
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n    (void)RDC_FI_GPU_ENERGY;\n",
    )
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = StubRunner(full=both, alone=both, mutant=failed, shifted=shifted)
    assert gates.validate(ctx, only=("G10",))["G10"]["ok"]
    assert ctx.results.get("needs_validation") == ["RDC_FI_GPU_ENERGY"]


def test_g10_counts_a_field_checked_only_by_a_test_of_its_own_reading(s2_cases, tmp_path):
    # GPU_UTIL reports the fake's GFX_ACTIVITY_PCT. A GPU_UTIL test that names only JPEG's
    # reading does not check GPU_UTIL's value: G10 asks for its own reading.
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    p = head / TEST
    at = p.read_text().rindex("}  // namespace")
    extra = (
        "TEST(FieldValues, DmeSyncUtil) {\n"
        "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
        "    rdc_field_value value;\n"
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);\n"
        "    EXPECT_NE(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n"
        "  });\n}\n\n"
    )
    p.write_text(p.read_text()[:at] + extra + p.read_text()[at:])
    summary = json.loads(json.dumps(case.agent))
    summary["metrics"].append(
        {
            "dme": "GPU_UTIL_X",
            "decision": "implement",
            "rdc_field": "RDC_FI_GPU_UTIL",
            "source": {"kind": "direct", "api_or_counter": "amdsmi_get_gpu_metrics_info"},
        }
    )
    name = "FieldValues." + case.field["test_name"]
    both = f"[       OK ] {name} (1 ms)\n[       OK ] FieldValues.DmeSyncUtil (1 ms)\n"
    failed = f"[  FAILED  ] {name} (1 ms)\n[  FAILED  ] FieldValues.DmeSyncUtil (1 ms)\n"
    shifted = {"passed": False, "log": failed, "timed_out": False}
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = StubRunner(full=both, alone=both, mutant=failed, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    assert any("average_gfx_activity" in e for e in errors(res, "G10")), res["G10"]
    # Comparing its own reading checks it.
    edit(
        head,
        TEST,
        "EXPECT_NE(value.value.l_int, Gpu0::JPEG_BUSY_PCT);",
        "EXPECT_EQ(value.value.l_int, Gpu0::GFX_ACTIVITY_PCT);",
    )
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = StubRunner(full=both, alone=both, mutant=failed, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    assert res["G10"]["ok"], res["G10"]
    assert ctx.runner.shift == {
        name: ["JPEG_BUSY_PCT"],
        "FieldValues.DmeSyncUtil": ["GFX_ACTIVITY_PCT"],
    }
    assert not ctx.results.get("needs_validation")


def test_g10_does_not_count_a_field_named_only_in_a_string(s2_cases, tmp_path):
    # The GPU_UTIL test names no reading. The JPEG test naming GPU_UTIL in a message only does
    # not make it a GPU_UTIL test: G10 still asks for a comparison with the fake's reading.
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    p = head / TEST
    at = p.read_text().rindex("}  // namespace")
    extra = (
        "TEST(FieldValues, DmeSyncUtil) {\n"
        "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
        "    rdc_field_value value;\n"
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);\n"
        "    EXPECT_GE(value.value.l_int, 0);\n"
        "  });\n}\n\n"
    )
    p.write_text(p.read_text()[:at] + extra + p.read_text()[at:])
    edit(
        head,
        TEST,
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        '    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT) << "not RDC_FI_GPU_UTIL";\n',
    )
    summary = json.loads(json.dumps(case.agent))
    summary["metrics"].append(
        {
            "dme": "GPU_UTIL_X",
            "decision": "implement",
            "rdc_field": "RDC_FI_GPU_UTIL",
            "source": {"kind": "direct", "api_or_counter": "amdsmi_get_gpu_metrics_info"},
        }
    )
    name = "FieldValues." + case.field["test_name"]
    both = f"[       OK ] {name} (1 ms)\n[       OK ] FieldValues.DmeSyncUtil (1 ms)\n"
    failed = f"[  FAILED  ] {name} (1 ms)\n[  FAILED  ] FieldValues.DmeSyncUtil (1 ms)\n"
    shifted = {"passed": False, "log": f"[  FAILED  ] {name} (1 ms)\n", "timed_out": False}
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = StubRunner(full=both, alone=both, mutant=failed, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    assert any("average_gfx_activity" in e for e in errors(res, "G10")), res["G10"]


def test_g10_changes_only_the_readings_of_the_field_a_test_counts_for(s2_cases, tmp_path):
    # One test reads JPEG and GPU_UTIL: it compares JPEG's value, checks only GPU_UTIL's status
    # and names GPU_UTIL's reading in a statement that checks nothing. Changing both readings
    # at once fails it through JPEG; changing GPU_UTIL's alone shows it does not check that value.
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    p = head / TEST
    at = p.read_text().rindex("}  // namespace")
    extra = (
        "TEST(FieldValues, DmeSyncBoth) {\n"
        "  with_fake({}, [](RdcMetricFetcherImpl& fetcher) {\n"
        "    rdc_field_value value;\n"
        f"    ASSERT_EQ(fetcher.fetch_smi_field(0, {case.field['name']}, &value), RDC_ST_OK);\n"
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n"
        "    ASSERT_EQ(fetcher.fetch_smi_field(0, RDC_FI_GPU_UTIL, &value), RDC_ST_OK);\n"
        "    (void)Gpu0::GFX_ACTIVITY_PCT;\n"
        "  });\n}\n\n"
    )
    p.write_text(p.read_text()[:at] + extra + p.read_text()[at:])
    summary = json.loads(json.dumps(case.agent))
    summary["metrics"].append(
        {
            "dme": "GPU_UTIL_X",
            "decision": "implement",
            "rdc_field": "RDC_FI_GPU_UTIL",
            "source": {"kind": "direct", "api_or_counter": "amdsmi_get_gpu_metrics_info"},
        }
    )
    name = "FieldValues." + case.field["test_name"]
    both = f"[       OK ] {name} (1 ms)\n[       OK ] FieldValues.DmeSyncBoth (1 ms)\n"
    failed = f"[  FAILED  ] {name} (1 ms)\n[  FAILED  ] FieldValues.DmeSyncBoth (1 ms)\n"

    class Runner(StubRunner):
        # A test fails exactly when JPEG's reading changes.
        def unit_tests(
            self, mutant=False, filter_tests=None, also_filter=None, shift=None, more_shifts=None
        ):
            res = super().unit_tests(mutant, filter_tests, also_filter, shift, more_shifts)

            def outcome(step):
                log = "".join(
                    f"[  FAILED  ] {t} (1 ms)\n"
                    if "JPEG_BUSY_PCT" in r
                    else f"[       OK ] {t} (1 ms)\n"
                    for t, r in step.items()
                )
                return {"passed": False, "log": log, "timed_out": False}

            if shift:
                self.shifts += [shift, *(more_shifts or [])]
                res["shifted"] = outcome(shift)
                res["more_shifted"] = [outcome(m) for m in more_shifts or []]
            return res

    failed_run = {"passed": False, "log": failed, "timed_out": False}
    ctx = case.ctx(head=head, summary=summary)
    ctx.runner = Runner(full=both, alone=both, mutant=failed)
    ctx.runner.shifts = []
    res = gates.validate(ctx, only=("G10",))
    assert ctx.runner.shifts == [
        {name: ["JPEG_BUSY_PCT"], "FieldValues.DmeSyncBoth": ["JPEG_BUSY_PCT"]},
        {"FieldValues.DmeSyncBoth": ["GFX_ACTIVITY_PCT"]},
    ]
    # A further run that times out (or that the runner skipped after one) is not a pass.
    timed_out = {"passed": False, "log": "", "timed_out": True}
    for more in ([timed_out], []):
        late = case.ctx(head=head, summary=summary)
        late.runner = StubRunner(
            full=both, alone=both, mutant=failed, shifted=failed_run, more=more
        )
        assert errors(gates.validate(late, only=("G10",)), "G10") == [
            "the new tests did not finish when the fake's readings changed"
        ]
    assert errors(res, "G10") == [
        "FieldValues.DmeSyncBoth still passes when the fake's GFX_ACTIVITY_PCT readings change, "
        "so it does not check the value (compare the value with what the reading predicts; the "
        "fake member must report it through V(k<NAME>, ...))"
    ]


def test_g10_lists_a_field_whose_readings_it_cannot_find(s2_cases):
    # JPEG's own code calls no amd-smi function: G10 goes by the declared API. With one the
    # fake does not have, G10 finds no reading of the field, so the test naming JPEG's reading
    # does not count for it, and the field is listed for a person.
    case = s2_cases("jpeg")
    ok_line, failed_line = gtest_lines(case)
    summary = json.loads(json.dumps(case.agent))
    for d in summary["metrics"]:
        if d.get("rdc_field") == case.field["name"]:
            d["source"] = dict(d.get("source") or {}, api_or_counter="amdsmi_get_nothing")
    shifted = {"passed": False, "log": failed_line, "timed_out": False}
    ctx = case.ctx(summary=summary)
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line, shifted=shifted)
    res = gates.validate(ctx, only=("G10",))
    assert res["G10"]["ok"], res["G10"]
    assert ctx.results.get("needs_validation") == [case.field["name"]]


def test_g10_lists_a_field_when_the_target_fake_cannot_shift(s2_cases):
    case = s2_cases("jpeg")
    ok_line, failed_line = gtest_lines(case)
    ctx = case.ctx()
    base_fake = ctx.text("base", gates.c.FAKE)
    assert "DMESYNC_FAKE_SHIFT" in base_fake
    ctx._cache[("base", gates.c.FAKE)] = base_fake.replace("DMESYNC_FAKE_SHIFT", "NO_SHIFT")
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line)
    res = gates.validate(ctx, only=("G10",))
    assert res["G10"]["ok"], res["G10"]
    assert any("cannot change its readings" in n for n in res["G10"]["notes"]), res["G10"]
    assert ctx.results.get("needs_validation") == [case.field["name"]]


def test_g1b_refuses_a_fetcher_change_that_only_removes_guarded_code(s2_cases, tmp_path):
    case = s2_cases("energy")
    head = case.fresh_head(tmp_path)
    ctx = case.ctx(head=head)
    (head / FETCHER).write_text((ctx.base / FETCHER).read_text())
    edit(head, FETCHER, "          value.field_value.value.l_int *= 1000000;\n", "")
    res = gates.validate(ctx, only=("G1b",))
    assert any("must keep their code" in e for e in errors(res, "G1b")), res["G1b"]


def test_g1b_refuses_a_fetcher_change_when_the_header_is_missing(s2_cases):
    case = s2_cases("energy")
    ctx = case.ctx()
    ctx._cache[("base", gates.c.FETCHER_HEADER)] = None
    res = gates.validate(ctx, only=("G1", "G1b"))
    assert any("cannot read" in e for e in errors(res, "G1b")), res["G1b"]


def test_field_reads_finds_table_rows_and_shared_case_blocks():
    src = (
        "const Row kRows[] = {{RDC_FI_T, widen(gpu_metrics.xcp_stats[0].jpeg_busy[0])},\n"
        "                     {RDC_FI_U, gpu_metrics.other}};\n"
        "switch (f) {\n"
        "  case RDC_FI_A:\n  case RDC_FI_B: {\n    amdsmi_get_x(h, &info);\n"
        "    value->value.l_int = info.used;\n    break;\n  }\n"
        "  case RDC_FI_C:\n    amdsmi_get_y(h, &v);  // amdsmi_get_z(h)\n    break;\n"
        "  default:\n    amdsmi_get_w(h);\n}\n"
    )
    assert gates.field_reads(src, "RDC_FI_T") == (set(), {"xcp_stats", "jpeg_busy"})
    assert gates.field_reads(src, "RDC_FI_A") == ({"amdsmi_get_x"}, {"used"})
    assert gates.field_reads(src, "RDC_FI_C") == ({"amdsmi_get_y"}, set())
    assert gates.field_reads(src, "RDC_FI_D") == (set(), set())


def test_field_reads_leaves_out_code_that_serves_other_fields():
    src = (
        "switch (field_id) {\n"
        "  case RDC_FI_E: {\n    amdsmi_get_e(h, &info);\n    if (ok) {\n      log();\n    }\n"
        "    value->value.l_int = info.energy;\n    break;\n  }\n"
        "  case RDC_FI_P:\n  case RDC_FI_Q: {\n    amdsmi_get_p(h, &info);\n"
        "    if (field_id == RDC_FI_P) raw = info.speed;\n    else raw = info.bandwidth;\n"
        "    break;\n  }\n"
        "  case RDC_HEALTH_X:\n  case RDC_HEALTH_Y: {\n    amdsmi_get_v(h, &vs);\n"
        "    switch (field_id) {\n      case RDC_HEALTH_X:\n        raw = vs.acc_x;\n        break;\n"
        "      case RDC_HEALTH_Y:\n        raw = vs.per_y[0][0];\n        break;\n    }\n"
        "    break;\n  }\n"
        "}\n"
    )
    # A nested block does not end the branch early.
    assert gates.field_reads(src, "RDC_FI_E") == ({"amdsmi_get_e"}, {"energy"})
    # A block that tells fields apart is nobody's: Q's reading is not P's.
    assert gates.field_reads(src, "RDC_FI_Q") == (set(), set())
    # An inner switch: only the field's own branch counts.
    assert gates.field_reads(src, "RDC_HEALTH_Y") == (set(), {"per_y"})
    fetcher = (REPO / c.FETCHER).read_text()
    assert gates.field_reads(fetcher, "RDC_HEALTH_POWER_THROTTLE_TIME") == (set(), {"acc_ppt_pwr"})
    assert gates.field_reads(fetcher, "RDC_FI_PCIE_BANDWIDTH_BIDIR") == (set(), set())
    assert gates.field_reads(fetcher, "RDC_FI_GPU_JPEG_BUSY_INST") == (
        set(),
        {"xcp_stats", "jpeg_busy"},
    )


def test_fake_v_members_lists_what_comes_from_fake_values():
    member = (
        "  const uint64_t acc = counter_ms();\n"
        "  m.xcp_stats[0].jpeg_busy[0] = V(kJPEG_BUSY_PCT, p->gpu);\n"
        "  m.pcie_bandwidth_acc = acc * (p->gpu + 1);\n"
        "  info->used = V(kVRAM_USED, p->gpu);  // m.other = V(kX, 0);\n"
        "  if (m.flags == V(kY, 0)) return;\n"
    )
    assert gates.fake_v_members(member) == {"jpeg_busy", "used"}


@pytest.mark.parametrize(
    "slug,line,expect",
    [
        # The innermost `case` of the violation block reads it alone.
        ("gfxtot", "Gpu0::GFX_CLK_TOTAL_PCT", "per_gfx_clk_below_host_limit_total"),
        # The PCIe block tells its fields apart with if (field_id == ...): not charged.
        ("bidir", "Gpu0::PCIE_BANDWIDTH_MBPS", None),
    ],
    ids=["inner-switch", "shared-block"],
)
def test_g10_no_reading_rule_follows_the_fields_own_code(s2_cases, tmp_path, slug, line, expect):
    case = s2_cases(slug)
    head = case.fresh_head(tmp_path)
    edit(
        head,
        TEST,
        f"    EXPECT_EQ(value.value.l_int, {line});\n",
        "    EXPECT_GE(value.value.l_int, 0);\n",
    )
    ok_line, failed_line = gtest_lines(case)
    ctx = case.ctx(head=head)
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line)
    res = gates.validate(ctx, only=("G10",))
    if expect:
        assert any(expect in e for e in errors(res, "G10")), res["G10"]
    else:
        assert res["G10"]["ok"], res["G10"]
        assert ctx.results.get("needs_validation") == [case.field["name"]]


def test_g10_lists_a_time_based_reading_that_names_no_constant(s2_cases, tmp_path):
    # PR #17168's shape: amdsmi_get_gpu_metrics_info's fake reports other fields through V(),
    # but sets pcie_bandwidth_acc from the time counter, so no Gpu0 constant exists for it.
    case = s2_cases("jpeg")
    head = case.fresh_head(tmp_path)
    edit(
        head,
        FETCHER,
        "widen(gpu_metrics.xcp_stats[0].jpeg_busy[0])",
        "widen(gpu_metrics.pcie_bandwidth_acc)",
    )
    edit(
        head,
        TEST,
        "    EXPECT_EQ(value.value.l_int, Gpu0::JPEG_BUSY_PCT);\n",
        "    EXPECT_GE(value.value.l_int, 0);\n",
    )
    ok_line, failed_line = gtest_lines(case)
    ctx = case.ctx(head=head)
    ctx.runner = StubRunner(full=ok_line, alone=ok_line, mutant=failed_line)
    res = gates.validate(ctx, only=("G10",))
    assert res["G10"]["ok"], res["G10"]
    assert ctx.results.get("needs_validation") == [case.field["name"]]


def test_read_changed_compares_counters_by_range():
    stable = ("0", "0", "0", "42")
    assert not gates.read_changed(stable, stable, stable)
    assert gates.read_changed(stable, stable, ("0", "0", "0", "43"))
    # A counter: base runs at 0 and 1500 ms read 100 and 1600; head at 700 ms must lie between.
    b1, b2 = ("0", "0", "0", "100"), ("0", "0", "0", "1600")
    assert not gates.read_changed(b1, b2, ("0", "0", "0", "800"))
    assert gates.read_changed(b1, b2, ("0", "0", "0", "800000"))  # a unit scale
    # A read whose status depends on timing may show either base run's status.
    late = ("0", "2", "0", "-")
    assert not gates.read_changed(b1, late, ("0", "2", "0", "-"))
    assert gates.read_changed(b1, late, ("0", "5", "0", "-"))
    assert gates.read_changed(stable, stable, None)


def test_validate_does_not_run_code_that_g7_rejected(s2_cases, monkeypatch):
    def fail(ctx):
        return gates.Result(errors=["new code may not call fopen"])

    def boom(ctx):
        raise AssertionError("must not run")

    monkeypatch.setattr(gates, "g7_symbols", fail)
    monkeypatch.setattr(gates, "g10_tests", boom)
    monkeypatch.setattr(gates, "g11_existing", boom)
    res = gates.validate(s2_cases("energy").ctx(), only=("G7", "G10", "G11"))
    assert not res["G7"]["ok"]
    assert res["G10"]["notes"] == res["G11"]["notes"] == ["not run: G4 or G7 failed"]


def test_binding_lookup_keys_are_assigned_before_the_lookup():
    base = "class rdc_field_t(c_int):\n    A = 1\n    _rdc_metric_type_lookup = {A: rdc_metric_type_t.GAUGE}\n"
    head = (
        "class rdc_field_t(c_int):\n    A = 1\n"
        "    _rdc_metric_type_lookup = {A: rdc_metric_type_t.GAUGE, B: rdc_metric_type_t.GAUGE}\n    B = 2\n"
    )
    errs = gates.binding_rule(base, head, [])
    assert "B: assign it before _rdc_metric_type_lookup" in errs
