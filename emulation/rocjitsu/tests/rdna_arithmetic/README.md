# RDNA arithmetic replay

Each row gives the size of a hardware capture. The counts are distinct
mnemonics and whole-wave register snapshots per bit-exact mode.

| Device | Target | PCI ID (revision) | Mnemonics | Wave32 | Wave64 |
|---|---|---|---:|---:|---:|
| Radeon PRO W7900 | gfx1100 | 1002:7448 (00) | 655 | 129,908 | 128,668 |
| Radeon 8060S | gfx1151 | 1002:1586 (d1) | 713 | 155,764 | 154,524 |
| Radeon AI PRO R9700 | gfx1201 | 1002:7551 (c0) | 734 | 160,032 | 158,792 |

The W7900 and R9700 captures used TheRock `10.1.0a20260822`. The earlier
8060S capture used TheRock `10.4.0a20261216`. Other chips that share these
rocjitsu execution policies were not measured.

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

The [coverage tables](../../lib/arith/COVERAGE.md#rdna-3-and-rdna-4-instruction-coverage)
count register operations, three DS shuffles, image LOD and the two
four-result ray intersections in AMD's [ISA XML](../../../../shared/machine-readable-isa/isa/).
The fixture excludes memory transfers, atomics, texture sampling and
gathering, hardware and descriptor queries, cache and wave control,
branches, messages, traps, exports and no-ops. It also excludes the RDNA 4
BVH_DUAL and BVH8 traversal instructions.

Each mnemonic has one instruction per XML encoding row in capture order.
VOPD has a move in the other slot and only a Wave32 digest. Failures report
the target and mnemonic. Decode or execution failures also report the
zero-based form index. The inventory is fixed at capture time.

The [inputs](samples.h) vary rounding, flushing, FP16_OVFL, EXEC, seeded
status and, on GFX11, IEEE_MODE and DX10_CLAMP. The encodings leave
instruction CLAMP and OMOD clear. They set ABS/NEG on DPP moves and
conditional selects and use default FP arithmetic signs and half selectors.
GFX11 WMMA repeats the inputs every 16 lanes. GFX12 SWMMAC has ordered
sparse index pairs. Separate tests exercise additional modifiers and operands.

## Layout

For each width, the register digest mixes each encoding followed by its
samples. It covers s[16:23], raw EXEC and VCC, the tested MODE fields, SCC,
M0 and v[0:11] for vector operations. The resource address is relocated to
the VM base. The second digest covers the seven exception flags in TRAPSTS
(GFX11) or EXCP_FLAG_USER (GFX12). Both use the
[word-wise hash](../../lib/arith/tests/common/capture_hash.h).

- [gfx1151_cases.h](gfx1151_cases.h) holds the original words and digests.
  Omitting the 58 scalar FP additions gives the complete W7900 inventory.
  Its words and both digests agree with the W7900 capture.
- [gfx1201_cases.h](gfx1201_cases.h) removes 75 names and supplies the R9700
  digests for 256 unchanged word lists, six replacement lists and 96 new
  mnemonics. The other 376 entries match the 8060S words and digests.
  MODE bits 8 and 9 are absent on GFX12. The replay clears them on input,
  checks the resulting MODE, then restores the two stimulus bits in the
  copy used for hashing. This allows identical results to share a digest.
