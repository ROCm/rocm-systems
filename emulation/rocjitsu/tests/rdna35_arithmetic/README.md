# RDNA 3.5 arithmetic replay

[gfx1151_cases.h](gfx1151_cases.h) records instruction words and register
and TRAPSTS digests from a Radeon 8060S (`gfx1151`, PCI `1002:1586`,
revision `d1`) with TheRock `10.4.0a20261216`. Both rocjitsu RDNA 3.5
targets use the same execution policy. Only `gfx1151` was measured.

## Replay

With a configured rocjitsu test build in `$build`, run

```sh
cmake --build "$build" --target rocjitsu_tests
"$build/tests/rocjitsu_tests" --gtest_filter='Rdna35Arithmetic.*'
```

The C++ tests exercise the production decoder, compute unit and BVH memory
pipeline with no GPU or build-time fixture generation. Each bit-exact mode
replays 155,764 Wave32 and 154,524 Wave64 register snapshots. The numeric
modes must preserve the incoming TRAPSTS. The reporting mode must reproduce
the captured flags, including sticky bits.

## Fixture

The [coverage table](../../lib/arith/COVERAGE.md#rdna-35-instruction-coverage)
counts 713 of the 1,208 mnemonics in AMD's
[RDNA 3.5 ISA XML](../../../../shared/machine-readable-isa/isa/amdgpu_isa_rdna3_5.xml)
at capture time. It includes scalar and vector register operations, three
DS shuffles, image LOD and ray intersections. It excludes memory transfers,
atomics, texture sampling and gathering, hardware and descriptor queries,
cache and wave control, branches, messages, traps, exports and no-ops.

Each mnemonic lists one instruction per XML encoding in capture order.
Common forms share operand words. VOPD has a move in the other slot and
only a Wave32 digest. Failures report the mnemonic and zero-based form index.
The fixture is fixed. Changes to the XML do not add new test cases.

The [inputs](samples.h) vary rounding, flushing, IEEE, DX10_CLAMP,
FP16_OVFL, EXEC and seeded status. The encodings leave instruction CLAMP
and OMOD clear. They set ABS/NEG on DPP moves and conditional selects and
use default signs and half selectors for FP arithmetic. Separate
[WMMA tests](../gfx1150_wmma_test.cpp) cover high-half output and integer
saturation.

For each width, the register digest mixes each encoding followed by the
results of its samples. It covers s[16:23], raw EXEC and VCC, the tested
MODE fields, SCC, M0 and v[0:11] for vector operations. The descriptor
address is relocated to the VM base. The second digest covers the seven
low TRAPSTS bits. Both use the [word-wise hash](../../lib/arith/tests/common/capture_hash.h).
