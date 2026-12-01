#!/usr/bin/env python3
#
# Unit tests for validate.py, the kernel-replay JSON validator.
#
# These feed synthetic rocprofv3 JSON to the validator's test functions and check which
# ones pass, skip or fail. They need no GPU, so they guard the rule for skipping a common
# sanity counter on every CI target: a counter is skipped only when a replayed agent does
# not report it, or when it is explicitly zero in every pass of every dispatch and is known
# not to increment on every replayed agent. That covers any counter on gfx1200 and gfx1201,
# and SQ_INSTS_VALU alone on gfx1250. The same all-zero shape on gfx942, gfx11, any other
# counter on gfx1250, or a mix with those agents must still fail.
#
# SQ_CYCLES is the second common counter on a gfx1250-only machine (ROCM-32192, the same
# counter bug as ROCM-34186; the SQ_INSTS_VALU skip is temporary). It is elapsed cycles, so
# on gfx1250 only it gets a deliberately loose 30% cross-pass tolerance chosen without any
# gfx1250 measurement. These tests pin that scope: no other counter and no other agent mix
# gets the looser value. None of this has run on gfx1250 hardware.

import importlib.util
import itertools
import os
import sys

import pytest

COMMON = ["SQ_WAVES", "SQ_INSTS_VALU"]
COMMON_GFX1250 = COMMON + ["SQ_CYCLES"]
CYCLES = "SQ_CYCLES"
TARGET = "SQ_INSTS_VALU"
UNIQUE = [
    "GRBM_COUNT",
    "GRBM_GUI_ACTIVE",
    "SQ_INSTS_SALU",
    "SQ_INSTS_SMEM",
    "SQ_INSTS_LDS",
]
KERNELS = [
    ("vecAdd", 1024 * 1024, 1024, 16384.0),
    ("saxpy", 512 * 512, 512, 4096.0),
    ("vecScale", 256 * 256, 256, 1024.0),
]

# Values a common counter can take in one batch (one pass of one dispatch).
ABSENT = None
ZERO = 0.0
NONZERO = 500.0

AGENT_SETS = [
    ("gfx1201",),
    ("gfx1201", "gfx1201"),
    ("gfx1250",),
    ("gfx1250", "gfx1250"),
    ("gfx942",),
    ("gfx1200",),
    ("gfx1200", "gfx1201"),
    ("gfx1200", "gfx1250"),
    ("gfx1201", "gfx1250"),
    ("gfx1201", "gfx942"),
    ("gfx1250", "gfx942"),
    ("gfx1250", None),
    (None,),
]

_MODULE = None


def validate():
    global _MODULE
    if _MODULE is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "validate.py")
        spec = importlib.util.spec_from_file_location("kernel_replay_validate", path)
        _MODULE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_MODULE)
    return _MODULE


def make_json(archs, values, waves=None, unreported=(), passes=None, cycles=None):
    """Build rocprofv3 kernel-replay JSON.

    archs: one name per GPU agent; None leaves that agent out of the agents section.
    values: values[dispatch][pass] for TARGET (ABSENT omits it from that batch).
    waves: optional values[dispatch][pass] for SQ_WAVES; defaults to a per-kernel constant.
    cycles: optional values[dispatch][pass] for SQ_CYCLES; the counter is left out of every
        batch when None, as in a run that does not list it.
    unreported: counter names left out of every agent's counters section.
    Dispatch d runs kernel d % 3 on agent d % len(archs).
    """
    passes = passes if passes is not None else len(values[0])
    agents, counters, cid = [], [], {}
    for index, arch in enumerate(archs):
        handle = 100 + index
        if arch is not None:
            agents.append({"id": {"handle": handle}, "name": arch, "type": 2})
        for name in COMMON_GFX1250 + UNIQUE:
            cid[(handle, name)] = 1000 * (index + 1) + len(cid)
            if name not in unreported:
                counters.append(
                    {
                        "id": {"handle": cid[(handle, name)]},
                        "name": name,
                        "agent_id": {"handle": handle},
                    }
                )
    symbols = [
        {"kernel_id": k + 1, "formatted_kernel_name": f"{name}(float*)"}
        for k, (name, _, _, _) in enumerate(KERNELS)
    ]
    records = []
    for dispatch, row in enumerate(values):
        handle = 100 + dispatch % len(archs)
        kernel = dispatch % len(KERNELS)
        _, grid, workgroup, wave_count = KERNELS[kernel]
        for pass_index in range(passes):
            batch = {}
            wave = wave_count if waves is None else waves[dispatch][pass_index]
            if wave is not ABSENT:
                batch["SQ_WAVES"] = wave
            if row[pass_index] is not ABSENT:
                batch[TARGET] = row[pass_index]
            if cycles is not None and cycles[dispatch][pass_index] is not ABSENT:
                batch[CYCLES] = cycles[dispatch][pass_index]
            batch[UNIQUE[pass_index % len(UNIQUE)]] = 7.0 + pass_index
            records.append(
                {
                    "replay_pass": pass_index,
                    "dispatch_data": {
                        "dispatch_info": {
                            "dispatch_id": dispatch + 1,
                            "kernel_id": kernel + 1,
                            "agent_id": {"handle": handle},
                            "grid_size": {"x": grid},
                            "workgroup_size": {"x": workgroup},
                        }
                    },
                    "records": [
                        {"counter_id": {"handle": cid[(handle, name)]}, "value": value}
                        for name, value in batch.items()
                    ],
                }
            )
    tool = {
        "agents": agents,
        "counters": counters,
        "kernel_symbols": symbols,
        "callback_records": {"counter_collection": records},
    }
    return {"rocprofiler-sdk-tool": [tool]}


def outcome(func, *args):
    try:
        func(*args)
    except pytest.skip.Exception:
        return "skip"
    except AssertionError:
        return "fail"
    return "pass"


def constant(data, counter=TARGET):
    return outcome(validate().test_common_counters_constant_across_passes, data, counter)


def grid(fill, dispatches=3, passes=5):
    return [[fill] * passes for _ in range(dispatches)]


def zero_expected(archs, counter=TARGET):
    """Whether the counter is known not to increment on every agent in archs."""

    def exempt(arch):
        if arch in ("gfx1200", "gfx1201"):
            return True
        return arch == "gfx1250" and counter == "SQ_INSTS_VALU"

    return bool(archs) and all(exempt(arch) for arch in archs)


def expected_target_outcome(archs, values, unreported=()):
    """The rule under test, stated independently of validate.py."""
    batches = [v for row in values for v in row]
    if TARGET in unreported:
        return "skip"
    if zero_expected(archs) and all(v is not ABSENT and v == 0 for v in batches):
        return "skip"
    if all(v is not ABSENT and v > 0 for v in batches):
        return "pass"
    return "fail"


def test_exhaustive_two_by_two_batches():
    # Every assignment of {absent, zero, nonzero} to 2 dispatches x 2 passes, on every
    # agent set: the validator must agree with the stated rule in all 81 x 13 cases.
    states = (ABSENT, ZERO, NONZERO)
    mismatches = []
    for archs in AGENT_SETS:
        for cells in itertools.product(states, repeat=4):
            values = [list(cells[:2]), list(cells[2:])]
            got = constant(make_json(archs, values))
            want = expected_target_outcome(archs, values)
            if got != want:
                mismatches.append((archs, values, got, want))
    assert not mismatches, f"{len(mismatches)} mismatches, first: {mismatches[:3]}"


def test_zero_everywhere_skips_only_where_expected():
    for archs in AGENT_SETS:
        want = "skip" if zero_expected(archs) else "fail"
        got = constant(make_json(archs, grid(ZERO)))
        assert got == want, f"{archs}: all-zero {TARGET} gave {got}, want {want}"


def test_gfx1250_all_zero_valu_skips():
    # ROCM-32192: SQ_INSTS_VALU reads zero on gfx1250 without kernel replay too, so it is
    # skipped there. The wave check and the kernel comparison still run on SQ_WAVES.
    data = make_json(("gfx1250",), grid(ZERO))
    v = validate()
    assert constant(data) == "skip"
    assert constant(data, "SQ_WAVES") == "pass"
    assert outcome(v.test_some_common_counter_usable, data, COMMON) == "pass"
    assert outcome(v.test_counters_differ_between_kernels, data, COMMON) == "pass"


def test_gfx1250_exempts_only_valu():
    # Unlike gfx1200 and gfx1201, gfx1250 exempts one counter. An all-zero SQ_WAVES there
    # is a failure, with SQ_INSTS_VALU zero or not.
    for values in (grid(ZERO), grid(NONZERO)):
        data = make_json(("gfx1250",), values, waves=grid(ZERO))
        assert constant(data, "SQ_WAVES") == "fail"


def test_partial_zero_fails_on_gfx1250():
    one_pass = grid(NONZERO)
    one_pass[1][3] = ZERO
    one_dispatch = grid(NONZERO)
    one_dispatch[2] = [ZERO] * 5
    missing_batch = grid(ZERO)
    missing_batch[0][2] = ABSENT
    for values in (one_pass, one_dispatch, missing_batch):
        assert constant(make_json(("gfx1250",), values)) == "fail"


def test_zero_in_one_pass_fails_on_gfx1201():
    values = grid(NONZERO)
    values[1][3] = ZERO
    assert constant(make_json(("gfx1201",), values)) == "fail"


def test_zero_for_one_dispatch_fails_on_gfx1201():
    values = grid(NONZERO)
    values[2] = [ZERO] * 5
    assert constant(make_json(("gfx1201",), values)) == "fail"


def test_zero_with_missing_batch_fails_on_gfx1201():
    # A missing batch is not a zero reading; it must reach the per-pass presence check.
    values = grid(ZERO)
    values[0][2] = ABSENT
    assert constant(make_json(("gfx1201",), values)) == "fail"


def test_absent_everywhere_fails_when_reported():
    for archs in AGENT_SETS:
        assert constant(make_json(archs, grid(ABSENT))) == "fail", archs


def test_unreported_candidate_is_skipped_everywhere():
    for archs in AGENT_SETS:
        data = make_json(archs, grid(ABSENT), unreported=(TARGET,))
        assert constant(data) == "skip", archs
        assert outcome(validate().test_expected_counters_present, data, COMMON) == "pass"
        assert outcome(validate().test_some_common_counter_usable, data, COMMON) == "pass"


def test_unreported_non_common_counter_still_required():
    data = make_json(("gfx1201",), grid(NONZERO), unreported=("GRBM_COUNT",))
    assert outcome(validate().test_expected_counters_present, data, COMMON) == "fail"


def test_reported_common_counter_still_required():
    data = make_json(("gfx1201",), grid(ABSENT))
    assert outcome(validate().test_expected_counters_present, data, COMMON) == "fail"


def test_wave_check_still_runs_when_target_skipped():
    waves = [[16384.0] * 5, [4096.0] * 5, [1024.0] * 5]
    waves[0][3] = 16352.0
    data = make_json(("gfx1201",), grid(ZERO), waves=waves)
    assert constant(data) == "skip"
    assert constant(data, "SQ_WAVES") == "fail"


def test_no_usable_common_counter_fails():
    data = make_json(("gfx1201",), grid(ZERO), waves=grid(ZERO))
    assert constant(data) == "skip"
    assert constant(data, "SQ_WAVES") == "skip"
    assert outcome(validate().test_some_common_counter_usable, data, COMMON) == "fail"
    assert (
        outcome(validate().test_counters_differ_between_kernels, data, COMMON) == "skip"
    )


def test_kernels_compared_over_usable_counters():
    data = make_json(("gfx1201",), grid(ZERO))
    assert (
        outcome(validate().test_counters_differ_between_kernels, data, COMMON) == "pass"
    )


def cycles_grid(low, high, dispatches=3, passes=5):
    """SQ_CYCLES values where the last pass of every dispatch reads high, the rest low."""
    return [[low] * (passes - 1) + [high] for _ in range(dispatches)]


def cycles_data(archs, cycles, values=None, **kwargs):
    values = grid(NONZERO) if values is None else values
    return make_json(archs, values, cycles=cycles, **kwargs)


def test_baseline_passes_every_validator_check():
    v = validate()
    for archs in (("gfx942",), ("gfx1201",), ("gfx1250",)):
        data = make_json(archs, grid(NONZERO))
        checks = [
            (v.test_dispatch_id_constant_across_replay_passes, data, 5),
            (v.test_dispatch_ids_increment_sequentially, data),
            (v.test_dispatch_id_nonzero_every_pass, data),
            (v.test_some_common_counter_usable, data, COMMON),
            (v.test_each_pass_collects_distinct_batch, data, 5, COMMON),
            (v.test_counters_differ_between_kernels, data, COMMON),
            (v.test_replayed_kernels_present, data),
            (v.test_expected_counters_present, data, COMMON),
            (v.test_launch_dimensions, data),
        ]
        for check in checks:
            assert outcome(*check) == "pass", f"{archs}: {check[0].__name__}"
        for counter in COMMON:
            assert constant(data, counter) == "pass", f"{archs}: {counter}"


def test_baseline_with_sq_cycles_passes_every_validator_check():
    # The gfx1250 run lists SQ_CYCLES as a third common counter; a stable reading must
    # leave every check passing there, and on the other targets it must not matter.
    v = validate()
    for archs in (("gfx942",), ("gfx1201",), ("gfx1250",)):
        data = cycles_data(archs, grid(1000.0))
        checks = [
            (v.test_some_common_counter_usable, data, COMMON_GFX1250),
            (v.test_each_pass_collects_distinct_batch, data, 5, COMMON_GFX1250),
            (v.test_counters_differ_between_kernels, data, COMMON_GFX1250),
            (v.test_expected_counters_present, data, COMMON_GFX1250),
        ]
        for check in checks:
            assert outcome(*check) == "pass", f"{archs}: {check[0].__name__}"
        for counter in COMMON_GFX1250:
            assert constant(data, counter) == "pass", f"{archs}: {counter}"


def test_sq_cycles_tolerance_is_30_percent_on_gfx1250():
    # Temporary, deliberately loose and not measured on gfx1250: a 1000 vs 1400 spread is
    # within 30% of the larger value (400 <= 420), 1000 vs 1500 is not (500 > 450).
    data = cycles_data(("gfx1250",), cycles_grid(1000.0, 1400.0))
    assert constant(data, CYCLES) == "pass"
    data = cycles_data(("gfx1250",), cycles_grid(1000.0, 1500.0))
    assert constant(data, CYCLES) == "fail"
    data = cycles_data(("gfx1250",), cycles_grid(1500.0, 1000.0))
    assert constant(data, CYCLES) == "fail"


def test_sq_cycles_loose_tolerance_needs_every_agent_gfx1250():
    # The same 40% spread passes only when every replayed agent is gfx1250. gfx942 and
    # gfx11 keep the 10% default, as does a mix with them or an agent the agents section
    # does not name. A 10% spread passes everywhere.
    for archs in AGENT_SETS + [("gfx1100",), ("gfx1250", "gfx1100")]:
        loose = all(arch == "gfx1250" for arch in archs)
        data = cycles_data(archs, cycles_grid(1000.0, 1400.0))
        want = "pass" if loose else "fail"
        assert constant(data, CYCLES) == want, f"{archs}: 40% spread, want {want}"
        data = cycles_data(archs, cycles_grid(1000.0, 1100.0))
        assert constant(data, CYCLES) == "pass", f"{archs}: 10% spread"


def test_pass_tolerance_scope():
    v = validate()
    loose = v._pass_tolerance(CYCLES, ("gfx1250",))
    assert (loose.relative, loose.absolute) == (0.30, 0.0)
    assert v._pass_tolerance(CYCLES, ("gfx1250", "gfx1250")) == loose
    default = v._pass_tolerance(CYCLES)
    assert (default.relative, default.absolute) == (v.COUNTER_TOLERANCE, 0.0)
    for archs in (
        (),
        (None,),
        ("gfx942",),
        ("gfx1100",),
        ("gfx1200",),
        ("gfx1201",),
        ("gfx1251",),
        ("gfx1250", "gfx942"),
        ("gfx1250", None),
    ):
        assert v._pass_tolerance(CYCLES, archs) == default, archs
    for counter in ("SQ_WAVES", "SQ_INSTS_VALU", "SQ_INSTS_SALU", "GRBM_COUNT"):
        assert v._pass_tolerance(counter, ("gfx1250",)) == v._pass_tolerance(counter)


def test_sq_cycles_loose_tolerance_leaves_other_counters_strict_on_gfx1250():
    # SQ_WAVES keeps its 8-wave absolute band and SQ_INSTS_VALU stays exact.
    archs = ("gfx1250",)
    waves = [[16384.0] * 5, [4096.0] * 5, [1024.0] * 5]
    waves[1][4] = 4096.0 + 8
    assert constant(make_json(archs, grid(NONZERO), waves=waves), "SQ_WAVES") == "pass"
    waves[1][4] = 4096.0 + 9
    assert constant(make_json(archs, grid(NONZERO), waves=waves), "SQ_WAVES") == "fail"
    waves[1][4] = 4096.0 * 1.2
    assert constant(make_json(archs, grid(NONZERO), waves=waves), "SQ_WAVES") == "fail"
    values = grid(NONZERO)
    values[0][4] = NONZERO + 1
    assert constant(cycles_data(archs, grid(1000.0), values)) == "fail"
    values[0][4] = NONZERO * 1.2
    assert constant(cycles_data(archs, grid(1000.0), values)) == "fail"


def test_gfx1250_sq_cycles_keeps_the_check_alive_while_valu_is_skipped():
    # ROCM-32192: SQ_INSTS_VALU reads zero on gfx1250 and is skipped (temporary, until
    # ROCM-34186 is fixed everywhere), so SQ_WAVES and SQ_CYCLES are what is compared.
    v = validate()
    data = cycles_data(("gfx1250",), grid(1000.0), values=grid(ZERO))
    assert constant(data) == "skip"
    assert constant(data, "SQ_WAVES") == "pass"
    assert constant(data, CYCLES) == "pass"
    assert outcome(v.test_some_common_counter_usable, data, COMMON_GFX1250) == "pass"
    assert (
        outcome(v.test_each_pass_collects_distinct_batch, data, 5, COMMON_GFX1250)
        == "pass"
    )
    assert outcome(v.test_counters_differ_between_kernels, data, COMMON_GFX1250) == "pass"
    # A spread beyond 30% in SQ_CYCLES still fails with the VALU skip in place.
    data = cycles_data(("gfx1250",), cycles_grid(1000.0, 1500.0), values=grid(ZERO))
    assert constant(data) == "skip"
    assert constant(data, CYCLES) == "fail"


def test_sq_cycles_is_not_exempt_from_a_zero_or_bad_reading():
    # Only SQ_INSTS_VALU is exempt on gfx1250. An all-zero, partly zero, missing,
    # negative or NaN SQ_CYCLES fails there and on gfx942, and the loose tolerance does
    # not hide any of them.
    partial = grid(1000.0)
    partial[1][3] = ZERO
    missing = grid(1000.0)
    missing[0][2] = ABSENT
    negative = grid(1000.0)
    negative[2][1] = -1000.0
    nan = grid(1000.0)
    nan[0][3] = float("nan")
    for archs in (("gfx1250",), ("gfx942",)):
        for name, cycles in (
            ("all zero", grid(ZERO)),
            ("partial zero", partial),
            ("missing batch", missing),
            ("negative", negative),
            ("nan", nan),
        ):
            data = cycles_data(archs, cycles)
            assert constant(data, CYCLES) == "fail", f"{archs}: {name}"


def test_unreported_sq_cycles_is_skipped():
    # A gfx1250 agent that does not report SQ_CYCLES cannot collect it: skipped, with the
    # presence check for the other counters unchanged.
    data = cycles_data(("gfx1250",), cycles_grid(1000.0, 1500.0), unreported=(CYCLES,))
    assert constant(data, CYCLES) == "skip"
    assert (
        outcome(validate().test_some_common_counter_usable, data, COMMON_GFX1250)
        == "pass"
    )


def test_zero_everywhere_fails_on_gfx11_and_other_gfx12_names():
    # Only gfx1200, gfx1201 and gfx1250 may skip an all-zero SQ_INSTS_VALU. gfx11 (where
    # the old AUTO perf-level skip applied) and any other gfx12 name must still fail, alone
    # or mixed.
    for archs in (
        ("gfx1100",),
        ("gfx1102",),
        ("gfx1151",),
        ("gfx1202",),
        ("gfx1251",),
        ("gfx1201", "gfx1100"),
        ("gfx1200", "gfx1151"),
        ("gfx1250", "gfx1100"),
    ):
        assert constant(make_json(archs, grid(ZERO))) == "fail", archs


def test_instruction_counter_is_exact_across_passes():
    # SQ_INSTS_VALU replays bit-for-bit. One pass off by a single instruction, or one pass
    # missing 1 of 32 instance records (~3% low), is a failure on every agent.
    for archs in (("gfx942",), ("gfx1201",), ("gfx1250",)):
        for bad in (NONZERO + 1, NONZERO * 31 / 32):
            values = grid(NONZERO)
            values[1][2] = bad
            assert constant(make_json(archs, values)) == "fail", (archs, bad)


def test_wave_spread_boundary_is_eight_waves():
    # SQ_WAVES jitters by a few waves on gfx94x replay: a spread of exactly 8 waves passes,
    # 9 fails. This pins the tolerance from both sides.
    for spread, want in ((8.0, "pass"), (9.0, "fail")):
        waves = [[16384.0] * 5, [4096.0] * 5, [1024.0] * 5]
        waves[2][4] = 1024.0 + spread
        data = make_json(("gfx942",), grid(NONZERO), waves=waves)
        assert constant(data, "SQ_WAVES") == want, spread


def test_identical_kernel_signatures_fail():
    # Metric 4 must be able to fail: kernels with the same usable counters are not
    # distinguishable. On gfx1201 the skipped SQ_INSTS_VALU is left out of the signature,
    # so identical SQ_WAVES alone must fail there too.
    waves = [[4096.0] * 5 for _ in range(3)]
    v = validate()
    for archs, values in ((("gfx942",), grid(NONZERO)), (("gfx1201",), grid(ZERO))):
        data = make_json(archs, values, waves=waves)
        assert (
            outcome(v.test_counters_differ_between_kernels, data, COMMON) == "fail"
        ), archs


def test_negative_reading_is_not_an_unimplemented_zero():
    # Only explicit zeros mark a counter as unimplemented on gfx1200/gfx1201/gfx1250. A
    # negative reading (for example a wrapped accumulator) is a failure, not a skip.
    values = grid(ZERO)
    values[1][1] = -1.0
    for arch in ("gfx1201", "gfx1250"):
        assert constant(make_json((arch,), values)) == "fail", arch
    for arch in ("gfx1200", "gfx1250"):
        assert constant(make_json((arch,), grid(-1.0))) == "fail", arch


def test_duplicate_pass_record_fails_dispatch_id_check():
    # _records_by_dispatch keeps the last record of a (dispatch, pass), so a duplicated pass
    # carrying a nonzero SQ_INSTS_VALU in front of a zero one is invisible to the zero check.
    # The dispatch-id check is what rejects the duplicate.
    data = make_json(("gfx1201",), grid(ZERO))
    records = data["rocprofiler-sdk-tool"][0]["callback_records"]["counter_collection"]
    first = records[0]
    records.insert(
        0, dict(first, records=[dict(s, value=NONZERO) for s in first["records"]])
    )
    v = validate()
    assert outcome(v.test_dispatch_id_constant_across_replay_passes, data, 5) == "fail"


def test_n_pass_key_is_accepted():
    # The per-pass index may be named "n" instead of "replay_pass".
    data = make_json(("gfx942",), grid(NONZERO))
    for rec in data["rocprofiler-sdk-tool"][0]["callback_records"]["counter_collection"]:
        rec["n"] = rec.pop("replay_pass")
    assert constant(data) == "pass"


def test_nan_in_a_later_pass_fails():
    # rocprofv3 JSON can carry NaN (cereal writes NaN tokens and json.load accepts them).
    # min() and max() skip a NaN that is not the first value, so every value must be checked.
    for archs in (("gfx942",), ("gfx1201",)):
        values = grid(NONZERO)
        values[0][3] = float("nan")
        assert constant(make_json(archs, values)) == "fail", archs
        waves = [[16384.0] * 5, [4096.0] * 5, [1024.0] * 5]
        waves[1][2] = float("nan")
        data = make_json(archs, grid(NONZERO), waves=waves)
        assert constant(data, "SQ_WAVES") == "fail", archs


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failures = []
    for name, func in tests:
        try:
            func()
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures.append((name, exc))
            print(f"FAIL {name}: {exc}")
        else:
            print(f"ok   {name}")

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
