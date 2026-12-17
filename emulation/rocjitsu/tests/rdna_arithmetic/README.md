# RDNA arithmetic replay

Each row gives the size of a hardware capture. The counts are distinct
mnemonics and whole-wave register snapshots per bit-exact mode.

| Device | Target | PCI ID (revision) | Mnemonics | Wave32 | Wave64 |
|---|---|---|---:|---:|---:|
| Radeon RX 5700 XT | gfx1010 | 1002:731f (c1) | 607 | 111,608 | 111,608 |
| Radeon RX 6800 XT | gfx1030 | 1002:73bf (c1) | 614 | 112,608 | 112,608 |
| Radeon PRO W7900 | gfx1100 | 1002:7448 (00) | 655 | 129,908 | 128,668 |
| Radeon 8060S | gfx1151 | 1002:1586 (d1) | 713 | 155,764 | 154,524 |
| Radeon AI PRO R9700 | gfx1201 | 1002:7551 (c0) | 735 | 160,052 | 158,812 |
| Radeon RX 9070 XT (two cards) | gfx1201 | 1002:7550 (c0) | 735 | 160,052 | 158,812 |

The original W7900 and R9700 captures used TheRock `10.1.0a20260822`.
The GFX10 and 8060S captures and the W7900 and RX 9070 XT rechecks used
the `10.4.0a20261216` assembler. Both RX 9070 XTs reproduced the complete
R9700 capture and supplied the same additional `DS_BPERMUTE_FI_B32` digests.
A separate R9700 run reproduced those digests at both wave widths. The
R9700 row includes the additional 20 snapshots per wave width.
Other chips that share these execution policies were not measured.

## Replay

With a configured rocjitsu test build in `$build`, run

```sh
cmake --build "$build" --target rocjitsu_tests
"$build/tests/rocjitsu_tests" --gtest_filter='Hardware/RdnaArithmetic.*'
```

The C++ tests use the production decoder, compute unit and BVH memory
pipeline. They need no GPU or build-time fixture generation. The replay checks that both a permissive `bit_exact` request and a strict
`bit_exact_nan` request preserve incoming exception flags. A strict
`bit_exact_nan_fp_status` request must reproduce the captured flags, including sticky bits.

## Scope

The coverage tables for [RDNA 1 and 2](../../lib/arith/COVERAGE.md#rdna1-and-rdna2-instruction-coverage)
and [RDNA 3 and 4](../../lib/arith/COVERAGE.md#rdna-3-and-rdna-4-instruction-coverage)
count register operations, DS shuffles, image LOD and the two
four-result ray intersections in AMD's [ISA XML](../../../../shared/machine-readable-isa/isa/).
The fixture excludes memory transfers, atomics, texture sampling and
gathering, hardware and descriptor queries, cache and wave control,
branches, messages, traps, exports and no-ops. It also excludes the RDNA 4
BVH_DUAL and BVH8 traversal instructions.

[Additional physical comparisons](../../lib/arith/COVERAGE.md#physical-memory-and-graphics-comparisons-on-rdna-3-through-4)
exercise arithmetic in memory, image and traversal operations separately.
Those results are outside the register digests in this fixture.

Each mnemonic has one instruction per applicable XML encoding row in
capture order. On GFX10 the following XML alternatives do not describe
separate valid forms.

- Thirty VOP3 interpolation rows specify literals where the operands encode
  attribute fields, an interpolation selector or a VGPR.
- A LOD query needs at most three address registers, so it uses at most one
  non-sequential address (NSA) extension word. The two longer rows are omitted.
- Each RDNA2 ray instruction needs 8–12 address registers. One NSA extension
  word cannot name them. The fixture uses two words for A16 and three for
  full-precision directions, in addition to the contiguous form.

VOPD has a move in the other slot and only a Wave32 digest. Failures report
the target and mnemonic. Decode or execution failures also report the
zero-based form index. The inventory is fixed at capture time.

The [inputs](samples.h) vary rounding, flushing, FP16_OVFL, EXEC, seeded
status and, on GFX10 and GFX11, IEEE_MODE and DX10_CLAMP. The encodings leave
instruction CLAMP and OMOD clear. They set ABS/NEG on DPP moves and
conditional selects and use default FP arithmetic signs and half selectors.
GFX10 interpolation uses CU mode, reserves the full LDS and initializes
the coefficients from v30 with M0 set to zero. GFX11 WMMA repeats the
inputs every 16 lanes. GFX12 SWMMAC has ordered sparse index pairs.
Separate tests exercise additional modifiers and operands.

Mnemonic coverage does not establish agreement for all input bits, modifiers
or execution contexts.

## Layout

For each width, the register digest mixes each encoding followed by its
samples. It covers s[16:23], raw EXEC and VCC, the tested MODE fields, SCC,
M0 and v[0:11] for vector operations. The resource address is relocated to
the VM base. The second digest covers the seven exception flags in TRAPSTS
(GFX10 and GFX11) or EXCP_FLAG_USER (GFX12). Both use the
[word-wise hash](../../lib/arith/tests/common/capture_hash.h).

- [gfx10_cases.h](gfx10_cases.h) shares 599 identical entries across the
  two GFX10 devices. FP32 interpolation and instructions unique to one
  generation have separate entries.
- [gfx1151_cases.h](gfx1151_cases.h) holds the original words and digests.
  Omitting the 58 scalar FP additions gives the complete W7900 inventory.
  Its words and both digests agree with the W7900 capture.
- [gfx1201_cases.h](gfx1201_cases.h) removes 75 names and supplies the R9700
  digests for 256 unchanged word lists, six replacement lists and 96 new
  mnemonics. The other 376 entries match the 8060S words and digests.
  MODE bits 8 and 9 are absent on GFX12. The replay clears them on input,
  checks the resulting MODE, then restores the two stimulus bits in the
  copy used for hashing. This allows identical results to share a digest.
