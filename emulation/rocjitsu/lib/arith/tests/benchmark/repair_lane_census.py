#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Count how many FP32 FMA lanes the AVX-512 value kernel sends to scalar repair.

The predicate reproduced here is fma_exact_x86_64_v4 in
lib/arith/src/fp/x86_64/fma_exact_x86_64_v4.cpp and its helpers in
fma_exact_x86_64_v4.h. The kernel has two input paths:

  unmodified  no source modifiers, OMOD or CLAMP, guest nearest-even: the raw
              inputs feed the FMA and any nonzero subnormal input is marked bad,
              whether or not guest input flushing is enabled.
  modified    any modifier or directed rounding (modelled here with CLAMP, which
              leaves the operands unchanged): prepare_fma_input marks Inf/NaN
              inputs bad and, with input flushing, flushes subnormals to signed
              zero before the FMA instead of marking them.

fma_result then marks a fused FP32 result that is Inf/NaN or no larger than the
minimum normal, unless it is an exact zero (exact_fma_zeros). Finally
fma_nan_operands resolves lanes with a NaN operand in vector code unless the
product is zero times infinity; only the remaining lanes reach repair_fma.

The fused result is classified from the exact rational a*b+c, so FP64 double
rounding cannot move a lane across the overflow or minimum-normal boundary.

WHAT THIS MEASURES, AND WHAT IT DOES NOT
----------------------------------------
The input is a DIRECTED capture corpus, not a workload sample. Its generator
(~/scratch/trap-status/s1-valu/gen.py) builds a special-value cross product and
a PRNG with an explicit "near the denormal boundary" case. Measured operand
mix of the corpus: 75.7% normal, 9.2% subnormal, 5.2% Inf, 5.1% NaN, 4.9% zero.

No real-workload FP operand corpus exists on this machine, so a true frequency
cannot be computed. This number is therefore used only as a ONE-SIDED UPPER
BOUND: a corpus deliberately enriched in subnormal/Inf/NaN operands cannot
understate how often real code hits them.

Only the FMA capture feeds the repair counts: the ADD and MUL captures share
the three-operand layout but their kernels have different repair predicates.
The hardware status histogram still covers all three operations.
"""

import json
import os
import struct
import sys
from fractions import Fraction

CORPUS = "/home/yjha/scratch/trap-status/s1-valu/hw1201"
MANIFEST = "/home/yjha/scratch/trap-status/s1-valu/manifest.json"

MIN_NORMAL = Fraction(1, 2**126)
# Nearest-even FP32 rounding of a magnitude at or above this gives infinity.
OVERFLOW = Fraction(2**128 - 2**103)
# Nearest-even FP32 rounding of a magnitude at or below this gives at most MIN_NORMAL.
TINY = MIN_NORMAL + Fraction(1, 2**150)


def load_words(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    return struct.unpack("<%dQ" % (len(raw) // 8), raw)


def classify_f32(bits):
    """Return (is_nonfinite, is_subnormal_nonzero) for an FP32 encoding."""
    magnitude = bits & 0x7FFFFFFF
    return magnitude >= 0x7F800000, 0 < magnitude < 0x00800000


def is_nan(bits):
    return (bits & 0x7FFFFFFF) > 0x7F800000


def is_inf(bits):
    return (bits & 0x7FFFFFFF) == 0x7F800000


def exact_value(bits):
    """Exact rational value of a finite FP32 encoding."""
    magnitude = bits & 0x7FFFFFFF
    exponent = magnitude >> 23
    significand = magnitude & 0x7FFFFF
    if exponent:
        significand |= 0x800000
    else:
        exponent = 1
    value = Fraction(significand) * Fraction(2) ** (exponent - 150)
    return -value if bits & 0x80000000 else value


def fma_repair_lane(a, b, c, flush_inputs, modified):
    """Return True when the value kernel sends this lane to repair_fma."""
    inputs = [a, b, c]
    bad = False
    for i, bits in enumerate(inputs):
        nonfinite, subnormal = classify_f32(bits)
        if modified:
            bad |= nonfinite
            if subnormal and flush_inputs:
                inputs[i] = bits & 0x80000000
            elif subnormal:
                bad = True
        else:
            bad |= subnormal
    a, b, c = inputs

    if any(is_nan(x) for x in inputs):
        result_nonfinite = True
    elif is_inf(a) or is_inf(b) or is_inf(c):
        result_nonfinite = True
    else:
        exact = exact_value(a) * exact_value(b) + exact_value(c)
        magnitude = abs(exact)
        result_nonfinite = magnitude >= OVERFLOW
        # A zero result is exempt only when the exact sum is zero.
        bad |= exact != 0 and magnitude <= TINY
    bad |= result_nonfinite
    if not bad:
        return False

    # fma_nan_operands resolves NaN operands in vector code, except zero times infinity.
    def zero(bits):
        magnitude = bits & 0x7FFFFFFF
        return magnitude == 0 or (flush_inputs and magnitude < 0x00800000)

    invalid_product = (zero(a) and is_inf(b)) or (zero(b) and is_inf(a))
    return not (any(is_nan(x) for x in inputs) and not invalid_product)


def census(name, flush_inputs, modified):
    path = os.path.join(CORPUS, name + ".in")
    if not os.path.exists(path):
        return None
    words = load_words(path)
    lanes = len(words) // 3
    a, b, c = words[0:lanes], words[lanes : 2 * lanes], words[2 * lanes : 3 * lanes]
    bad = 0
    nonfinite_in = 0
    subnormal_in = 0
    for i in range(lanes):
        if fma_repair_lane(a[i], b[i], c[i], flush_inputs, modified):
            bad += 1
        for bits in (a[i], b[i], c[i]):
            nf, sn = classify_f32(bits)
            nonfinite_in += nf
            subnormal_in += sn
    return {
        "lanes": lanes,
        "bad": bad,
        "bad_share": bad / lanes,
        "nonfinite_operand_share": nonfinite_in / (3 * lanes),
        "subnormal_operand_share": subnormal_in / (3 * lanes),
    }


def status_histogram(name, manifest):
    """Tabulate the hardware EXCP_FLAG_USER column of a capture, if present."""
    entry = next((e for e in manifest if e["name"] == name), None)
    path = os.path.join(CORPUS, name + ".out")
    if entry is None or not os.path.exists(path):
        return None
    words = load_words(path)
    modes = len(entry["modes"])
    outs = len(entry["outs"])
    lanes = len(words) // (modes * outs)
    # Outputs are interleaved per lane: [lane0_value, lane0_status, lane1_value, ...].
    # Verified by decoding both layouts: the interleaved one yields only small
    # cause words, the blocked one leaks FP32 value words into the status column.
    counts = {}
    for mode in range(modes):
        base = mode * lanes * outs
        for lane in range(lanes):
            value = words[base + outs * lane + 1]
            counts[value] = counts.get(value, 0) + 1
    total = sum(counts.values())
    return total, sorted(counts.items(), key=lambda kv: -kv[1])


def main():
    with open(MANIFEST) as handle:
        manifest = json.load(handle)
    names = ["v_fma_f32__e64", "v_mul_f32__e32", "v_add_f32__e32"]
    print("Repair-lane census over the DIRECTED gfx1201 capture corpus")
    print("(upper bound only; see module docstring)\n")
    for name in names:
        if name == "v_fma_f32__e64":
            for modified in (False, True):
                for flush in (False, True):
                    result = census(name, flush, modified)
                    if result is None:
                        continue
                    print(
                        "%-18s %-10s flush_inputs=%-5s lanes=%5d  repair=%5d  share=%6.2f%%"
                        % (
                            name,
                            "modified" if modified else "unmodified",
                            flush,
                            result["lanes"],
                            result["bad"],
                            100 * result["bad_share"],
                        )
                    )
            result = census(name, False, False)
            if result:
                print(
                    "%-18s   operand mix: nonfinite %.2f%%  subnormal %.2f%%"
                    % (
                        name,
                        100 * result["nonfinite_operand_share"],
                        100 * result["subnormal_operand_share"],
                    )
                )
        histogram = status_histogram(name, manifest)
        if histogram:
            total, counts = histogram
            shown = ", ".join(
                "0x%02x:%.1f%%" % (v, 100 * n / total) for v, n in counts[:8]
            )
            print("%-18s   hw status over %d lane-modes: %s" % (name, total, shown))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
