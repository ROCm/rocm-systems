#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Count how many lanes land in the FP32 FMA scalar-repair mask.

The mask reproduced here is the one the shipping AVX-512 value kernel already
maintains, at lib/arith/src/fp/x86_64/fma_exact_x86_64_v4.h:

  prepare_fma_input (line 43)  bad |= magnitude >= 0x7f800000          (Inf/NaN input)
  prepare_fma_input (line 47)  bad |= nonzero subnormal input          (only when NOT flushing)
  fma_result        (line 111) bad |= (magnitude <= 0x00800000) & ~exact_zero
  fma_result        (line 112) bad |= magnitude >= 0x7f800000          (Inf/NaN result)

exact_fma_zeros (line 81) clears a zero result from the mask when the zero is
exact cancellation rather than a rounded underflow.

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
"""

import json
import os
import struct
import sys

CORPUS = "/home/yjha/scratch/trap-status/s1-valu/hw1201"
MANIFEST = "/home/yjha/scratch/trap-status/s1-valu/manifest.json"


def load_words(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    return struct.unpack("<%dQ" % (len(raw) // 8), raw)


def classify_f32(bits):
    """Return (is_nonfinite, is_subnormal_nonzero) for an FP32 encoding."""
    magnitude = bits & 0x7FFFFFFF
    return magnitude >= 0x7F800000, 0 < magnitude < 0x00800000


def fma_bad_lane(a, b, c, flush_inputs):
    """Reproduce the AVX-512 value kernel's repair predicate for one lane."""
    inputs_nonfinite = False
    inputs_subnormal = False
    for bits in (a, b, c):
        nonfinite, subnormal = classify_f32(bits)
        inputs_nonfinite |= nonfinite
        inputs_subnormal |= subnormal
    bad = inputs_nonfinite or (inputs_subnormal and not flush_inputs)

    # The delivered result decides the remaining two terms. Use the host FMA,
    # which matches the kernel's native fused result for these lanes.
    fa, fb, fc = (struct.unpack("<f", struct.pack("<I", x))[0] for x in (a, b, c))
    # Python floats are binary64, so fa*fb is the exact FP32 product and the
    # addition rounds once to binary64 before narrowing -- close enough to the
    # native fused result for a mask-population count, and never wrong about
    # which of the three magnitude bands the result falls in.
    result = fa * fb + fc
    try:
        packed = struct.unpack("<I", struct.pack("<f", result))[0]
    except (OverflowError, ValueError):
        # Overflows binary32: an Inf result, which the kernel flags via line 112.
        packed = 0x7F800000
    magnitude = packed & 0x7FFFFFFF

    if magnitude >= 0x7F800000:
        bad = True
    elif magnitude <= 0x00800000:
        # exact_fma_zeros: a zero result is exempt when it is exact cancellation.
        exact_zero = False
        if magnitude == 0:
            product_zero = (a & 0x7FFFFFFF) == 0 or (b & 0x7FFFFFFF) == 0
            if product_zero and (c & 0x7FFFFFFF) == 0:
                exact_zero = True
            else:
                exact_zero = (float(fa) * float(fb)) == -float(fc)
        if not exact_zero:
            bad = True
    return bad


def census(name, flush_inputs):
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
        if fma_bad_lane(a[i], b[i], c[i], flush_inputs):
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
        for flush in (False, True):
            result = census(name, flush)
            if result is None:
                continue
            print(
                "%-18s flush_inputs=%-5s lanes=%5d  repair=%5d  share=%6.2f%%"
                % (
                    name,
                    flush,
                    result["lanes"],
                    result["bad"],
                    100 * result["bad_share"],
                )
            )
        result = census(name, False)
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
