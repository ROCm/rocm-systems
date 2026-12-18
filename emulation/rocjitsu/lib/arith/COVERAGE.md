# Coverage per architecture

## RDNA 3 and RDNA 4 instruction coverage

The [hardware replay](../../tests/rdna_arithmetic/README.md) compares
rocjitsu with a Radeon PRO W7900 (`gfx1100`), a Radeon AI PRO R9700 and
two Radeon RX 9070 XTs (`gfx1201`). Both RX 9070 XTs reproduced the
earlier R9700 digests. All three gfx1201 cards also agreed on
`DS_BPERMUTE_FI_B32`. All three bit-exact modes match the captured register results.
Strict mode with FP status also matches the seven sticky exception flags.
The unit of coverage is a distinct ISA mnemonic.

| Instruction family | gfx1100 | gfx1201 |
|---|---:|---:|
| Scalar floating point, including GFX12 V_S operations | 0 | 72 |
| Other scalar register operations | 145 | 136 |
| Vector register operations, including interpolation | 481 | 481 |
| Dual issue (VOPD) | 17 | 17 |
| Matrix (WMMA and SWMMAC) | 6 | 22 |
| DS swizzle and permutes | 3 | 4 |
| Image LOD and four-result ray intersections | 3 | 3 |
| **Mnemonics tested** | **655** | **735** |
| Wave32 encoding forms | 4,276 | 4,498 |
| Wave64 encoding forms | 4,214 | 4,436 |

The [RDNA 3 XML](../../../../shared/machine-readable-isa/isa/amdgpu_isa_rdna3.xml)
lists 1,148 mnemonics and the
[RDNA 4 XML](../../../../shared/machine-readable-isa/isa/amdgpu_isa_rdna4.xml)
lists 1,264. The replay covers each XML encoding row in the families above.
Inputs, operand modifiers and VOPD pairings are sampled. Memory transfers,
texture sampling, control flow and the RDNA 4 `IMAGE_BVH_DUAL_INTERSECT_RAY`
and `IMAGE_BVH8_INTERSECT_RAY` traversal instructions are outside its scope.

### Operand and graphics rules

- On gfx1100, gfx1151 and gfx1201, VOP3 `V_CVT_PK_NORM_I16_F16` and `V_CVT_PK_NORM_U16_F16`
  with OP_SEL[3] copy the first converted source to both halves of the
  destination. Source half selection, sign modifiers and DPP routing still apply.
- On gfx1201, `V_CVT_PK_F32_FP8` and `V_CVT_PK_F32_BF8` use the FP32 bits
  of floating-point inline constants. VOP1 selects the high half of a VGPR
  with selector bit 7. VOP3 uses OP_SEL[0] and all eight register index bits.
- Bit-exact `IMAGE_GET_LOD` uses the same level-zero footprint and mip
  selection as [gfx1151](#rdna-35-operand-and-graphics-rules). GFX12 also
  accepts the 6E4_FLOAT texture format.
- `IMAGE_BVH_INTERSECT_RAY` and `IMAGE_BVH64_INTERSECT_RAY` share the gfx1151
  finite distance rounding and flushing rules. GFX12 supports triangle-first sorting,
  procedural primitives in triangle slots and
  [high-precision 64-byte boxes](https://github.com/GPUOpen-Drivers/gpurt/blob/7b226d48b46b7e92fec3b9ecc5712e5bf2bf3dd9/src/shadersClean/common/gfx12/HighPrecisionBoxNode.hlsl).
  The GFX12 pointer-flag mode encodes primitive type and opacity in the
  signs of the two barycentric coordinates.

### Physical memory and graphics comparisons on RDNA 3 through 4

Separate device probes extended the register comparisons to the GFX11.0
W7900, the GFX11.5 Radeon 8060S and two GFX12 RX 9070 XTs. Each column
counts distinct XML mnemonics, assigning an instruction to just one row.

| Tested family | gfx1100 | gfx1151 | gfx1201 |
|---|---:|---:|---:|
| Register replay, including LOD and four-result ray intersections | 655 | 713 | 735 |
| Scalar MODE and exception controls | 5 | 5 | 5 |
| LDS arithmetic and exchanges | 80 | 80 | 83 |
| BUFFER, FLAT, GLOBAL and IMAGE atomics | 105 | 105 | 118 |
| Formatted buffer and image transfers | 44 | 44 | 44 |
| Sampling, gathers, resource information and multisample loads | 58 | 58 | 58 |
| Traversal stack and paired ray instructions | 1 | 1 | 5 |
| **Total** | **948** | **1,006** | **1,048** |

The atomic tests used independent locations in LDS or device memory.
They compared both the returned registers and the stored bytes. On
GFX11, global floating-point MIN and MAX flush denormals and prioritize
a signaling NaN. On GFX11 and GFX12, LDS append and consume address the
counter relative to the workgroup base and ignore M0. GFX12 ordered add
was tested with matching and mismatched IDs on a compute queue.

The [image tests](../../tests/image_access_test.cpp) cover the following
target differences.

- On GFX11.0, MSAA channel selection within a 64-bit payload follows
  DMASK. DST_SEL can select the half of a 128-bit texel or a constant.
  GFX11.5 and GFX12 use DST_SEL for every channel.
- Anisotropic sampling, reduction, depth comparison and linear filtering
  depend on the texel type and mip and slice weights. GFX12 can preserve
  negative zero when only one floating-point texel contributes.
- GFX11.0 accepts an unordered entry when the extent and exit are both
  infinite. Sorting by length or midpoint can depend on the final
  slab's raw inverse direction even when the hit test flushes it.
  GFX11.5 and GFX12 order an unordered key with positive infinity.
- GFX12 `IMAGE_BVH8_INTERSECT_RAY` splits paired boxes or triangles.
  `IMAGE_BVH_DUAL_INTERSECT_RAY` takes two offsets. The unit checks each
  slot against the resource limit. An enabled instance in the first slot
  consumes both groups, even when the instance is outside the resource.
  Wide sorting merges both sets of children, including empty box slots.
- Paired rays take their own reciprocal. A direction of zero gives
  infinity. A nonzero subnormal gives the largest finite value of the
  same sign. Instance transforms use two sums of truncated products per
  component. Even a mask miss updates the origin and direction. Instance
  lanes write only VDATA words 2, 3, 6 and 7 alongside the ray groups.

Separate BC1 probes on the W7900 and R9700 compared explicit-mip loads
and point samples. For a four-level 12×12 image, texel (5,5) at mip 1
selected the last of four blocks. For 9×9, only one block was visible
at mip 1, but mip 0 still began at byte 1,024. A 33×33 image in
256-byte tiles had the same mip 0 offset. The [layout tests](../../tests/image_addressing_test.cpp)
check the addressable blocks separately from the padded allocation.
On the R9700, resident BC1 loads returned the same texels with TFE
enabled and preserved the incoming status word. A packed RGB9E5 load
returned the raw DWORD.

[Arithmetic regression tests](tests/graphics/bvh_test.cpp) preserve
device results for exceptional sort keys, shared child pointers and
transformed rays. The device probes also exercised the GFX11 traversal
stack and all three GFX12 push/pop forms, including the retained
second child and the contents of consumed LDS slots.

On GFX11, multisampled Z-order layouts share the 32-bit element
limit with GFX10. Color layouts support wider texels. The
[address tests](../../tests/image_addressing_test.cpp) check both
64 KiB and 256 KiB tiles for the 8060S and W7900.

The measurements sample combinations of resource layouts, sampler
controls, node contents and wave state. They exclude GDS, graphics
pipeline state and memory ordering between concurrent writers. The
checked-in replay covers the first row. The remaining rows have targeted
regression tests.

## RDNA1 and RDNA2 instruction coverage

The [GFX10 replay](../../tests/rdna_arithmetic/README.md) checks all **607**
applicable RDNA1 mnemonics on gfx1010 and all **614** RDNA2 mnemonics on
gfx1030. There are 1,149 and 1,153 mnemonics respectively in
the full XML inventories. Form counts below apply to **each** wave width.

| Family | RDNA1 mnemonics | RDNA1 forms | RDNA2 mnemonics | RDNA2 forms |
|---|---:|---:|---:|---:|
| Scalar register operations | 146 | 411 | 146 | 411 |
| Vector register operations, including interpolation | 457 | 2,945 | 462 | 2,989 |
| DS swizzle and permutes | 3 | 3 | 3 | 3 |
| Image LOD and ray intersections | 1 | 2 | 3 | 8 |
| **Total** | **607** | **3,361** | **614** | **3,411** |

Both numeric policies preserve incoming TRAPSTS. The reporting policy
reproduces the captured sticky flags. In all three policies, SDWA
`V_SIN_F32` with output scaling preserves a signaling NaN when
MODE.IEEE is clear and CLAMP is off. FP32 interpolation rounds the
product separately on gfx1010 and fuses the multiply and add on gfx1030.
LOD queries use level-zero extents, including across cube seams. The point
filter on RDNA1 can round before clamping to fractional mip limits.
RDNA2 ray intersections use word-wise NSA addresses and pack the three
direction components before the three inverse components with A16.
The [graphics tests](tests/graphics) cover invalid rays, NaN denominators
and unordered entry distances. RDNA2 compares the rounded slab distances
even when the input box planes are reversed.

Separate probes covered **192** RDNA1 and **194** RDNA2 memory atomic
mnemonics. They checked both the returned registers and memory, including
FLAT addressed to LDS, the paired DS exchanges, all four combinations of
input and output denormal control, and the 32-bit and 64-bit image forms.
MIN/MAX select among flushed inputs, prefer a signaling NaN and break
NaN ties in favor of the incoming data. Compare-swap flushes only for the
comparison. [DS, BUFFER and GLOBAL](../../tests/atomic_semantics_and_decode_test.cpp)
use the width-specific control. [Image atomics](../../tests/image_access_test.cpp)
use the FP32 control at both widths. [LDS counters](../../tests/lds_counter_test.cpp)
use the instruction offset relative to the workgroup and ignore M0.
The probes used LDS and private device allocations. GDS and ordered counts
are outside these measurements. Atomics are outside the replay table.

In a [mixed-segment wave](../../tests/rdna1_memory_test.cpp), the RX 5700 XT
ignores the generic FLAT immediate on global loads, stores and returning
atomics. LDS and scratch lanes keep the offset, as do explicit GLOBAL
instructions. The RX 6800 XT applies the offset to all three segments.

Formatted transfers also lie outside the replay table. Separate probes
checked all **34** [formatted buffer](../../tests/buffer_format_test.cpp)
load/store mnemonics with all 77 RDNA1 and 63 RDNA2 buffer formats.
They also checked **12** [formatted image](../../tests/image_access_test.cpp)
load/store mnemonics and **14** raw PCK load/store mnemonics, including
mip and horizontal transfers. Ordinary image transfers covered all 15
nonzero masks and all 1,296 defined channel selector patterns for
selected formats.

- D16 loads saturate integers. UNORM16/24 and SNORM16 round directly to
  half precision, including values where FP32 conversion would round twice.
  Unsigned scaled 16-bit inputs saturate to the largest finite half.
- Integer stores saturate. Scaled stores use normalized conversion.
  FLOAT16 and unsigned FLOAT10/11 stores truncate finite inputs.
  A NaN keeps its representable payload bits and remains a NaN.
- Untyped loads repeat narrow storage channels. Typed loads zero-fill
  missing channels. Sparse image stores scatter the packed D16 inputs
  according to DMASK. Formats 137 and 141–144 ignore single-texel
  converted stores.
- For one raw texel, PCK loads compact the selected storage words.
  Stores zero-fill words omitted by DMASK. Horizontal PCK2/PCK4
  transfers instead pack the texels into one VDATA word and require
  DMASK X. A two-byte PCK2 store saturates to 16 bits on RDNA1 and
  truncates on RDNA2.
- Converted BY2/BY4 groups use memory channel order and require a full
  mask. The fourth sRGB slot remains linear.
- Both horizontal forms check the entire group at the requested X.
  Loads then align X down to the group size. Stores start at X and
  stop at the end of the storage DWORD. Groups exceeding four storage
  bytes are rejected before issue. Wider BY stores stalled hardware
  probes and wider groups remain unqualified.

These image-transfer probes used uncompressed, linear images.

RDNA2 also implements **IMAGE_MSAA_LOAD**. Read-only probes compared
720 multisample forms and 96 ordinary image loads on tiled 2D and array
surfaces. DMASK selects from an aligned group of four fragments. Two
fragments repeat, and oversized indices select the last group. The
descriptor's channel selectors have no effect. UNORM depth and UINT
stencil select different components of the paired formats. The fourth
sRGB fragment still receives the color conversion. The selectors and
fragment addresses are covered by the [image tests](../../tests/image_access_test.cpp).
GFX10 multisampled Z-order layouts accept up to 32 bits per texel.
The [address tests](../../tests/image_addressing_test.cpp) cover this
limit and the wider color formats.
The RX 6800 XT uses GB_ADDR_CONFIG `0x444`. The RDNA1
XML also lists IMAGE_MSAA_LOAD, but gfx1010 does not support it.

Separate read-only texture probes covered all **56** SAMPLE and **27**
GATHER mnemonics, plus **GET_RESINFO**, on the same two GPUs.
The [sampler tests](../../tests/image_access_test.cpp) and
[resource tests](../../tests/image_resource_test.cpp) retain selected results.

- Sampling covered 1D, 2D, 3D, array and cube views, A16 coordinates,
  D16 outputs, explicit and implicit gradients, permuted NSA registers,
  LOD controls, border and addressing modes, EXEC masks and LWE/TFE status.
  The probes exercised uncompressed formats and BC1–BC5 with linear layouts.
- GFX10 compares fractional LOD with the warning threshold and reports
  the selected mip. The shader minimum can exceed the sampler maximum.
  Coarse derivatives use the first active lane of each quad. Implicit
  derivatives read helper lanes and unfold adjacent cube faces. Gradients
  use level-zero extents before the base level is subtracted. PERF_MIP
  can move the entire weight and the reported mip to the coarser level.
- The floating-point filter aligns texels within each XY footprint,
  keeping 43 bits for FP32 or 21 for FP16 and sRGB. Slice and mip
  accumulation retains the exponent after cancellation. At a seamless
  cube corner the three incident faces have separate quantized weights.
- Fixed-point filtering rounds each contribution and the sum separately.
  Integer blends use point filtering. Depth comparisons quantize the
  reference before testing D16 and D24, and flush FP32 subnormals.
- A four- or eight-texel horizontal gather centers the mip row inside
  its footprint if the row is shorter than half the footprint and
  both ends fall outside the row. Odd padding goes on the right.
  Border and edge addressing apply to the resulting texel positions.
- Anisotropic filtering of 2D and array views uses up to 16 footprints
  per mip. GFX10 accumulates the coarser mip first, then advances along
  each mip's major axis. The combined XY, mip and anisotropic weights
  need up to 35 fractional bits. With mip filtering disabled, spacing
  uses a whole-level span. A single mip still needs implicit derivatives
  unless ANISO_OVERRIDE disables the extra taps.
- With only one of MIN and MAG anisotropic, a quad with identical
  derivatives shares the first active lane's choice of anisotropy.
  Differing explicit gradients can give different choices per lane.
- MIN and MAX reductions use the texel's numeric type, ignore zero-weight
  taps and prefer a number to a NaN. FORCE_DEGAMMA treats byte colors
  as sRGB except for R8 assigned to alpha. SKIP_DEGAMMA and FORCE_DEGAMMA
  together preserve the resource format.
- All 1,024 tested GET_RESINFO forms covered eight dimensions, sixteen
  destination masks and all combinations of A16, TFE and R128. On RDNA1,
  the array-size subtraction precedes endpoint masking.

Including the five scalar MODE/TRAPSTS controls, these disjoint probes
and the register replay cover **934** RDNA1 and **944** RDNA2 mnemonics.
These counts describe instruction coverage. Descriptor combinations,
tiled and sparse layouts, compressed formats and memory ordering have
only partial or no coverage.

The gfx1010 vector ALU produced different results across identical
multi-wave launches when an explicit source used the scalar NULL selector
(125). Both strict policies conservatively reject these RDNA1 operations
before writeback. Loose and best-effort retain the ISA value of zero.
Inline zero (128), scalar NULL and v125 remain supported. The RX 6800 XT
consistently reads zero from vector NULL sources. The replay
uses repeatable inputs. Its finite captures do not cover every encoding
or operand combination.

## RDNA 3.5 instruction coverage

The [gfx1151 capture](../../tests/rdna_arithmetic/gfx1151_cases.h) covers
**713 register mnemonics** in all three bit-exact modes.
The unit of coverage is a distinct ISA mnemonic. The fixture includes one form per
XML `InstructionEncoding` row at capture time for each supported wave width.
This counts individual VOPD slots, literal source positions and DPP forms,
including instructions that share a library entry point.

| Instruction family | Mnemonics | Wave32 forms | Wave64 forms |
|---|---:|---:|---:|
| Scalar floating point | 58 | 202 | 202 |
| Other scalar register operations | 145 | 411 | 411 |
| Vector register operations, including interpolation | 481 | 3,788 | 3,788 |
| Dual issue (VOPD) | 17 | 62 | — |
| Matrix (WMMA) | 6 | 6 | 6 |
| DS swizzle and permutes | 3 | 3 | 3 |
| Image LOD and ray intersections | 3 | 6 | 6 |
| **Total** | **713** | **4,478** | **4,416** |

The RDNA 3.5 XML lists 1,208 mnemonics. Of its 60 additions to RDNA 3,
58 are scalar floating-point operations and two are address-translation
probes. The [replay notes](../../tests/rdna_arithmetic/README.md) describe
the scope and the classes of instructions excluded from the fixture.
The VM handles 35 scalar moves and EXEC updates directly. The other
678 instructions call rj-arith, including the numeric parts of the three
image operations.

The oracle was a Radeon 8060S (`gfx1151`). rocjitsu uses the same
`Rdna3_5` handlers for `gfx1150`, which was not measured separately.
Best-effort (mode 1) and strict numeric (mode 2) must produce the captured
register results and leave TRAPSTS unchanged. Strict execution with FP
status (mode 3) must also reproduce the seven captured sticky bits,
including their preservation on instructions that raise no causes.
The counts measure instruction and encoding coverage. Inputs, MODE settings
and instruction pairings are sampled. The fixture leaves instruction CLAMP and OMOD
clear and uses default FP arithmetic sign and half selectors. It exercises
ABS/NEG on DPP moves and conditional selects. Nondefault FP arithmetic
modifiers follow the shared RDNA3 model unless a separate gfx1151 test
covers them.

### RDNA 3.5 operand and graphics rules

- A narrow read of the shared or private aperture base or limit takes the
  low bits of the address. A 64-bit read takes the full address.
- Vector moves on B16 and B32, relative moves and conditional selects honor the
  encoded source sign modifiers. VOP3 with DPP16 takes its sign controls
  from VOP3. The short form takes them from DPP16.
- The direct `_gfx1150` MULLIT and dual DX9 multiply entries implement
  the same bit-exact rules as the shared entries used by the VM. MULLIT
  preserves TRAPSTS. DX9 multiply can report INVALID even when a zero
  operand forces a zero result.
- `IMAGE_GET_LOD` uses derivatives from a quad, including inactive helper
  lanes. The normalized footprint uses the level-zero extent. Corner
  sampling spans the intervals between texels. The selected mip respects
  residency and sampler limits. The raw result uses signed 8.8 fixed-point
  units and remains available with an empty resident mip range. LOD queries
  return FP32 on all 105 bound texture formats without decoding texels.
- Both ray intersection instructions use round-toward-zero arithmetic with
  FP32 subnormals flushed. Triangle edge coverage uses the sign before
  multiplication by the dominant direction. Box16 and Box32 grow the ray
  interval in units of the rounded distance, accounting for spacing changes
  at powers of two. These instructions and the LOD query leave TRAPSTS
  unchanged.

rocjitsu also exposes box sort selectors 1 and 2. The public RDNA 3.5 ISA
reserves these descriptor bits. Additional gfx1151 probes show that the
interval difference and midpoint sum use the same rounding and flushing as
the intersection. A NaN key ties with positive infinity.

## FP arithmetic and DOT counts

These counts group the APIs called by generated handlers by library operation, combining
Wave32/Wave64 and encoding variants. Bit-exact means `bit_exact_strict` succeeds with default
controls. FP status counts only APIs with a `trapsts` or `excp_flag_user` output;
`bit_exact_strict_with_fp_status` succeeding on an API without that output is not FP-status coverage.

| Architecture/family | Bit-exact operations | FP-status operations |
|---|---:|---:|
| RDNA3 FP | 62/62 | 59/59 |
| RDNA4 FP | 78/78 | 75/75 |
| RDNA3 DOT | 8/8 | 4/4 |
| RDNA4 DOT | 12/12 | 4/4 |

The FP-status numerators shared by RDNA3 and RDNA4 are `ADD_F64`, `MUL_F64`,
`FMA_F64`, `TRUNC/CEIL/RNDNE/FLOOR_F64`, `FRACT_F64`, `FREXP_MANT_F64`,
`FREXP_EXP_I32_F64/I32_F32/I16_F16`, `LDEXP_F16/F32/F64`, `DIV_FIXUP_F16/F32/F64`,
`DIV_FMAS_F32/F64`, `RCP/RSQ/SQRT_F64`, FP32 `ADD`, `SUB`, `SUBREV`, `MUL`, `MUL_DX9_ZERO` and
`FMA`, FP16 `ADD`, `SUB`, `SUBREV`, `MUL` and `FMA`, `PK_ADD_F16`, `PK_MUL_F16`, `PK_FMA_F16`
and `PK_FMAC_F16`, plus the three mixed FMA results `FMA_MIX_F32` and `FMA_MIXLO/HI_F16`, which
accept mode 3 and preserve status (41). RDNA3 adds the FP16/FP32 `MIN`, `MAX`, `MIN3`, `MAX3`,
`MED3`, `MINMAX` and `MAXMIN`, `MIN/MAX_F64` and `PK_MIN/MAX_F16` (18). RDNA4 adds the selection
operations: FP16/FP32 `MIN_NUM`, `MAX_NUM`, `MIN3_NUM`, `MAX3_NUM`, `MED3_NUM`, `MINMAX_NUM`,
`MAXMIN_NUM`, `MINIMUM`, `MAXIMUM`, `MINIMUM3`, `MAXIMUM3`, `MINIMUMMAXIMUM` and
`MAXIMUMMINIMUM`, `MIN_NUM/MAX_NUM/MINIMUM/MAXIMUM_F64`, and
`PK_MIN_NUM/MAX_NUM/MINIMUM/MAXIMUM_F16` (34).
`DIV_SCALE_F32/F64` and `FMA_DX9_ZERO_F32` have no FP-status output and are excluded from these
denominators. FP16/FP32 `FRACT`, `TRUNC`, `CEIL`, `RNDNE`, `FLOOR` and `FREXP_MANT` are math
mnemonics, counted below. Conversions and `PACK_B32_F16` are outside these counts; see
[RDNA conversion and pack status](#rdna-conversion-and-pack-status). RDNA1 and RDNA2 have no rows
here, but the same ordinary FP32 and FP16 arithmetic, `FRACT`, packed FP16 and DX9-zero
(`MUL_LEGACY_F32`) instructions accept `bit_exact_strict_with_fp_status` with default controls.

These entry points report in `bit_exact_strict_with_fp_status`, which requires status
storage when any lane is active. Selecting `bit_exact_strict` therefore drops their flags.
On RDNA3 a set DX10_CLAMP (no `RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF`) suppresses the causes; each API
comment in `rj_arith_fp.h` lists its OMOD and CLAMP rules. The gfx1010/gfx1030 `_gfx10` LDEXP,
DIV_FIXUP and DIV_FMAS entries use the RDNA3 entries in every bit-exact mode.

All 28 math operations on each architecture support FP status. They include F16/F32 RCP, RSQ,
SQRT, EXP, LOG, SIN, COS, TRUNC, CEIL, RNDNE, FLOOR, FRACT and FREXP_MANT, plus RCP_IFLAG and
TRIG_PREOP_F64.

FP64 ADD/MUL/FMA, TRUNC/CEIL/RNDNE/FLOOR, FRACT, FREXP_MANT and FREXP_EXP, the FP16/FP32
FRACT forms, the FP16/FP32/FP64 and normalized/packed/byte conversions, PACK_B32_F16 and
VINTERP accept `bit_exact_strict` on RDNA3, RDNA 3.5 and RDNA4. Gfx1100, gfx1151 and gfx1201 match the
single numeric model. The CDNA3 (`_gfx942`) and CDNA4
(`_gfx950`) FP64 ADD/MUL/FMA/FMAC and TRUNC/CEIL/RNDNE/FLOOR/FRACT/FREXP_MANT (plus CDNA4
`FREXP_EXP_I32_F64`), conversion
(excluding SDWA F16 prescaling), PACK_B32_F16 and unmodified CVT_PKACCUM_U8_F32 entry points
likewise accept mode 2 against MI300X and MI350X captures.
RDNA1/2 gfx10 conversion and PACK APIs accept mode 2 using the retained capture-derived
model, including the covered FP16 and packed-RTZ SDWA conversions. The required
PR #17411 prerequisite isolates CDNA1/2 behind gfx9 policy APIs, preserving
their previous arithmetic and strict refusals. Since PR #17413 landed, RDNA3.5
uses the unsuffixed conversion APIs rather than gfx10. The two routes differ in
destination handling: the unsuffixed `rj_internal_arith_v_cvt_f16_f32_w32` preserves the
upper destination half (mode 2 takes `0xdeadbeef` to `0xdead3c00` for `1.0f`),
while the `_gfx10` entry zero-extends it (`0x00003c00`). Callers must use the
entry that matches their target. Native gfx1151 results confirm the upper-half write policy. The RDNA1–4 conversion and
PACK_B32_F16 `bit_exact_strict_with_fp_status` contract is described in
[RDNA conversion and pack status](#rdna-conversion-and-pack-status).

RDNA3.5 (gfx1150/gfx1151) arithmetic, rounding, transcendentals, division helpers,
packed FP16 binary operations, DX9 multiply/FMA, MULLIT, and VOPD dual FP32 slots
use the pre-GFX12 arithmetic models in both strict modes.
RDNA3 and RDNA3.5 share the explicit VOPD models for
ADD/SUB/SUBREV/MUL/FMAC/FMAAK/FMAMK and MIN/MAX. Gfx1201 implements the corresponding MIN_NUM/MAX_NUM slots.
Each slot sees the pair's incoming Wave32 EXEC, including lane 31, and their
causes accumulate into the architecture's seeded status word. VOPD DX9 MUL and
DOT2ACC have separate contracts. The gfx1151 tests cover each legal slot.

FP16 ADD/SUB/SUBREV/MUL, MULLIT and the RDNA4 V_S_EXP_F16/V_S_LOG_F16 carry their hardware
rules (first-source NaN priority, FP16 rounding before OMOD, the RDNA3 signaling-NaN and OMOD
gates, MULLIT's operand substitution before an exact multiply) on the exact path, so they
accept mode 2 on RDNA3, RDNA3.5, and RDNA4. Loose keeps its approximations and may differ from
hardware on NaN selection and OMOD overflow. The gfx1250 (`_gfx1250`) FP16 arithmetic entries and
the gfx1250 MULLIT entry stay loose-only until their captures are reviewed. RDNA1 and RDNA2 FP16
arithmetic uses the qualified pre-gfx12 model described below; the `_gfx10` entries forward to it.

Ordinary RDNA FRACT F16/F32 reports INVALID for signaling NaN or infinity,
INPUT_DENORM for a preserved subnormal, and INEXACT when the low bits of a
negative fraction are discarded. A flushed positive subnormal result also
raises UNDERFLOW. CLAMP mutes all causes. Encoded OMOD and DX10_CLAMP mute
pre-gfx12 causes; gfx1201 OMOD suppresses only result UNDERFLOW and INEXACT.

The ordinary RDNA FP16 ADD/SUB/SUBREV/MUL/FMA/FMAC/FMAAK/FMAMK and
PK_ADD/PK_MUL/PK_FMA/PK_FMAC
entries use the `_gfx11` pre-gfx12 model or the `_gfx1201` model. The
gfx1010, gfx1036, gfx1100 and gfx1201 tests cover guest rounding, denormals,
FP16_OVFL, source and destination half selection, packed source negation,
CLAMP and ordinary OMOD. On gfx1201 the initial rounding and the OMOD scaling
can each raise OVERFLOW, including when directed rounding leaves a finite
result. The gfx1151 replay varies the guest MODE fields.
RDNA 3.5 inherits the half selection, negation, CLAMP and OMOD rules for
these instructions from RDNA3. Both packed results contribute causes.
Flushing a nonzero tiny result raises UNDERFLOW and INEXACT even if gradual
output would have been exact. Separate routed and CDNA entry points retain
their encoding-specific contracts.

### Status-preserving RDNA instructions

Seeded hardware captures show that both FP32-output DOT2 formats, true16-output
FP16/BF16 DOT2, and gfx11 DOT2ACC preserve the seven ALU exception bits. The
RDNA4 FP8/BF8 DOT4 formats also preserve them. Integer forms and DOT4 have no
status operand and remain outside the DOT table's denominator. RDNA2 (`_gfx1030`)
FP32-output DOT2 and DOT2C also accept mode 3 and leave TRAPSTS unchanged.

The decoded raw-bit CLASS and CMPX_CLASS operations use the same six-argument
ABI across RDNA1–4. The existing `_gfx12` classifier returns the selected mask
with no status write; `gfx942` and `gfx950` CLASS/CMPX_CLASS callers also route
to `_gfx12` (with VM mode-3 guards for unmeasured `cdna4` SDWA/CLAMP and `cdna3`
`V_CMPX_CLASS` SDWA encodings), while `gfx908`/`gfx90a` and `gfx1250` keep the
unsuffixed classifier. Other qualified
silent operations include the RDNA1 separately rounded FP32 MAD/MAC forms,
RDNA1/2 MOV and FP16 interpolation, RDNA1/2 MULLIT without DPP, and the
RDNA3/4 mixed FMA, MULLIT, TRIG_PREOP, floating-point interpolation, integer-to-FP64, floor/nearest
FP32-to-I32, and non-SDWA packed-RTZ FP16 conversions. The RDNA4 scalar
packed-RTZ conversion preserves status as well.

Gfx1010, gfx1036, gfx1100, gfx1151 and gfx1201 captures exercised initially clear and
partially seeded status with an ADD positive control. Separate gfx1010/gfx1030
LDS interpolation captures cover both wave sizes, three seeds, and source
and destination modifiers. The gfx1030 FP32 P1/P2 stages raise exceptions and
report them as described under interpolation. Gfx11/gfx12 dense floating-point WMMA and gfx12
sparse floating-point WMMA preserve status in both wave sizes on the measured
formats. Silent status alone does not qualify a loose-only numeric entry.

## CDNA and gfx1250

gfx1250 FP64 FRACT, FP16/FP32/FP64 LDEXP and the VOPD `ADD_F64` slot keep the
RDNA4 numeric model without its FP status: explicit `bit_exact_strict_with_fp_status`
returns `UNSUPPORTED_FP_STATUS`, other modes leave status unchanged, and
`bit_exact_strict` stays available where it was before.

Gfx1250 FP32 ADD/SUB/SUBREV, MUL and FMA/FMAC/FMAAK/FMAMK, FP16 FMA, and packed FP16 FMA/FMAC
support Loose and Best Effort without FP status; `bit_exact_strict` is rejected
pending CDNA5 qualification. Their VOPD ADD-family and FMA slots keep the gfx12 model in strict mode.

The status-preserving RDNA entries above are not shared with CDNA. gfx1250
mixed FMA uses `_gfx1250` entries with the RDNA4 values: explicit mode 3 returns
`UNSUPPORTED_FP_STATUS` without a status write. The CDNA1/2 and gfx1250 CLASS, CDNA and gfx1250 MULLIT,
TRIG_PREOP (except gfx942/gfx950), packed-RTZ (except non-DPP gfx942/gfx950),
integer-to-FP64 (except gfx942/gfx950), floor/nearest conversion (except non-DPP gfx942/gfx950)
and FP16 DOT2 (except gfx950) entries still reject mode 3. `gfx942`/`gfx950` CLASS/CMPX_CLASS
(via the `_gfx12` entries on measured encodings), `v_cvt_f64_{i32,u32}_*_{gfx942,gfx950}`,
`v_trig_preop_f64_*_{gfx942,gfx950}` (1184-bit table on MI300X and MI350X, while
older CDNA/Radeon permissive modes retain the 1201-bit `_gfx908` table), non-DPP
`v_cvt_pk_rtz_f16_f32_*_{gfx942,gfx950}` (with
`OMOD` clear or `mul:2` on `gfx942`), non-DPP `v_cvt_{floor,nearest}_i32_f32_*_{gfx942,gfx950}`
(plain VOP1 and VOP3 in the VM; active DPP and SDWA reject mode 3), and
`v_dot2_f32_f16_*_gfx950`/`v_dot2c_f32_f16_*_gfx950` accept mode 3 and
leave `TRAPSTS` unchanged.

gfx1250 SFU entries do not inherit the RDNA4 status reporting above. This covers
F16/F32 RCP, RSQ, SQRT, EXP, LOG, SIN and COS, plus RCP_IFLAG, the BF16 forms,
FP64 RCP/RSQ/SQRT, the scalar-destination `V_S_*` forms and TRIG_PREOP. Both
strict modes are rejected; FP64 returns `UNSUPPORTED_FP_STATUS` for mode 3 and
the others return `UNSUPPORTED_SEMANTICS`.

gfx1250 packed stochastic BF16 narrowing (`v_cvt_sr_pk_bf16_f32_gfx1250`) is calibrated
against MI455X captures and accepts `bit_exact_strict`, rejecting
`bit_exact_strict_with_fp_status`; it follows `v_cvt_sr_bf16_f32` except that
`FP16_OVFL` leaves infinities unsaturated. MI455X `v_cvt_f32_bf16` and `v_cvt_pk_bf16_f32`
match the `_gfx950` entry points, which the `cdna5` bindings call. The unsuffixed
`v_cvt_f32_bf16`, `v_cvt_pk_bf16_f32` and `v_cvt_sr_pk_bf16_f32` entry points keep the
inherited NaN and denormal rules for Loose and `bit_exact_best_effort` and reject both
strict modes with `UNSUPPORTED_SEMANTICS`.

gfx950 unscaled OCP FP8/BF8 widening (`v_cvt_{f32,pk_f32}_{fp8,bf8}_gfx950`),
narrowing (`v_cvt_{pk,sr}_{fp8,bf8}_f32_gfx950`), and BF16/FP16 conversion
(`v_cvt_f32_bf16_gfx950`, `v_cvt_{pk,sr}_f16_f32_gfx950`, `v_cvt_pk_bf16_f32_gfx950`,
and `v_cvt_sr_bf16_f32`, unsuffixed because gfx950 is its only target) entry points
are calibrated against MI350X hardware captures and accept `bit_exact_strict`; gfx950
VALU FP16/FP32/FP64/packed arithmetic, rounding, exponent/mantissa, half MAD/MAC
(including literal `FMAAK`/`FMAMK`/`MADAK`/`MADMK` and `FREXP_EXP_I32_F64`),
and `TRIG_PREOP_F64` (`_gfx950`, plus the VOP3/register FP32/FP16 FMA/binary/
exponent bindings on `cdna4`) are likewise calibrated against MI350X captures in
`bit_exact_strict` (unbounded-exponent FP16 tininess, IEEE-gated sNaN
preservation, negative quiet NaN on invalid FP16 operations, two-step flushed
half MAD/MAC, `[31:16]` preservation on `V_FMA_F16`/`V_MAD_F16` vs zero-extension
on `V_FMA_LEGACY_F16`/`V_MAD_LEGACY_F16`/`V_MAC_F16`/`V_MADMK_F16`/`V_MADAK_F16`,
and the 1184-bit `TRIG_PREOP`
table; `v_trig_preop_f64_gfx950` accepts `bit_exact_strict_with_fp_status` in both the C API and decoded VM
leaving `TRAPSTS` unchanged, and `v_mad{,_legacy}_f16_gfx950` accept `bit_exact_strict_with_fp_status` in
both the direct C API and decoded non-DPP `V_MAD_F16`/`V_MAD_LEGACY_F16`/`V_MAC_F16`/`V_MADMK_F16`/
`V_MADAK_F16` VM execution leaving `TRAPSTS` unchanged, with the remaining VALU FP
operations and uncaptured DPP/SDWA still rejected in `bit_exact_strict_with_fp_status` / strict modes); gfx950 signed-byte dense MFMA and
sparse SMFMAC entry points saturate signed accumulation per hardware pass under
`RJ_INTERNAL_ARITH_FP16_OVFL` (as the unsuffixed gfx942 forms do: 16 dense or 16 stored sparse
products per pass, measured on MI300A) and ignore `CBSZ`/`ABID`/`BLGP` on single-batch dense
forms while unsuffixed shared forms preserve gfx942 behavior.

gfx942 FP16 SFU (`v_{rcp,rsq,sqrt,exp,log,sin,cos}_f16_gfx942`), FP32 SFU
(`v_{rcp,rcp_iflag,rsq,sqrt,exp,log,sin,cos}_f32_gfx942`), and FP64 TRANS
(`v_{rcp,rsq,sqrt}_f64_gfx942`) are calibrated against MI300X hardware captures
and accept `bit_exact_strict` across register, `DPP16`, and non-prescaled `SDWA`
encodings (including active VOP3 `mul:2`/`mul:4`/`div:2` across all eight FP32
SFUs and `v_rcp_f16_gfx942`, active VOP3 `mul:2`/`div:2` on the remaining six
FP16 SFUs, active `SDWA` `mul:2` across all seven FP16 and seven non-`iflag`
FP32 SFUs with `IEEE=0` `sNaN` preservation on `v_sin_f32_gfx942` `SDWA`, and
`bit_exact_strict_with_fp_status` on `v_{rcp,rsq,sqrt}_f64_gfx942` with
`DX10_CLAMP`/`CLAMP`/`OMOD` `TRAPSTS` suppression and active
`mul:2`/`mul:4`/`div:2` under RNE or input-flushed RTZ; uncaptured active `SDWA`
`mul:4`/`div:2`, `v_rcp_iflag_f32_gfx942` `SDWA` `OMOD`, non-`rcp` FP16 VOP3
`mul:4`, and other active FP64 roundings reject strict modes, and FP16/FP32 SFU
entry points return `UNSUPPORTED_FP_STATUS` in
`bit_exact_strict_with_fp_status`).

gfx950 FP16 SFU (`v_{rcp,rsq,sqrt,exp,log,sin,cos}_f16_gfx950`), FP32 SFU
(`v_{rcp,rcp_iflag,rsq,sqrt,exp,log,sin,cos}_f32_gfx950`), FP64 TRANS
(`v_{rcp,rsq,sqrt}_f64_gfx950`), and IEEE division helpers
(`v_div_scale_{f32,f64}_gfx950`, `v_div_fmas_{f32,f64}_gfx950`, and
`v_div_fixup_{f16,legacy_f16,f32,f64}_gfx950`) are calibrated against MI350X
hardware captures and accept `bit_exact_strict` across register, non-`row_newbcast`
`DPP16`, and non-prescaled `SDWA` encodings (with `v_{rcp,rsq,sqrt}_f64_gfx950`
also accepting `bit_exact_strict_with_fp_status` with `DX10_CLAMP`/`CLAMP`/`OMOD`
`TRAPSTS` suppression and active `mul:2`/`div:2` under RNE or input-flushed RTZ while
rejecting `mul:4` and other active FP64 roundings, plus active `mul:2` on FP16/FP32 SFU
VOP3 and `SDWA` while FP16 `mul:4`/`div:2` and `v_rcp_iflag_f32_gfx950` `SDWA` `OMOD`
remain rejected, active VOP3 `mul:2`/`div:2` on FP32 SFUs and
`v_rcp_iflag_f32_gfx950`, active register `OMOD` on
`v_{rcp,exp}_f32_gfx950` and active `SDWA` `OMOD` with preserved FP32
subnormals on `v_{rcp,rsq}_f32_gfx950`, plus active `OMOD_2` (`mul:2`) under RNE or
input-flushed RTZ on unclamped `VCC=0` `v_div_fmas_{f32,f64}_gfx950` and unclamped
non-DPP `v_div_fixup_{f16,f32,f64}_gfx950` without `FP16_OVFL` on `F16`, flushing
subnormal quotients to `+0.0` before doubling); `DIV_SCALE` including `OMOD`/`CLAMP`
(no architectural FP-status output), `v_div_fmas_{f32,f64}_gfx950`, and
`v_div_fixup_{f16,legacy_f16,f32,f64}_gfx950` also accept
`bit_exact_strict_with_fp_status` across all four guest rounding modes and all four
input/output `FP_DENORM` combinations (`DX10_CLAMP`-gated `TRAPSTS`, captured across
30 MI350X `MODE` presets including `0x100`/`0x1f0`/`0x300..0x3f0` `DX10_CLAMP == 1`
suppression, exact subnormal `DIV_FMAS` output-flush `0x30`, and `TRAPSTS`
suppression under `CLAMP` or qualified `OMOD_2` on `VCC=0` `DIV_FMAS` and non-legacy
non-DPP `DIV_FIXUP`), while
unmeasured `bit_exact_strict_with_fp_status` controls return
`UNSUPPORTED_FP_STATUS`, while uncaptured effective `OMOD` paths and `row_newbcast`
`DPP16` (except in the direct `v_div_fixup_{f16,legacy_f16}_*_gfx950` C APIs, which
do not gate `row_newbcast` in mode 2 when `OMOD` is inactive and reject all F16 DPP
in mode 3; VOP3 `V_DIV_FIXUP_*` cannot encode DPP in the VM) remain rejected in
strict exact modes. CDNA3 and CDNA4
`V_{EXP,LOG}_LEGACY_F32` (`_gfx942`/`_gfx950`, while CDNA1/2 `_gfx908` retains
the loose-only base-2 approximation) implement the MI300X/MI350X-captured
retired signed-zero and `IEEE`/`DX10_CLAMP` `NaN` contract across modes 0–3 on
register, VOP3, and SDWA forms; DPP16 is qualified through `bit_exact_strict`
(excluding uncaptured `gfx950` `row_newbcast` `0x150..0x15f`) and rejected in
`bit_exact_strict_with_fp_status`.
RDNA1 and RDNA2 DIV_SCALE_F32/F64 use the pre-GFX12 RDNA value and condition
model for both wave widths. The condition output clears inactive bits. These
operations preserve guest FP causes. FMAS, FIXUP and LDEXP qualify separately.

### Matrix instructions

CDNA matrix support covers twenty dense and twelve sparse gfx942 MFMA/SMFMAC forms (FP16/BF16,
dense XF32, and FNUZ FP8/BF8), fourteen dense and eight sparse gfx950 half-input forms plus eight
dense and twelve sparse OCP FP8/BF8 forms, and five gfx1250 half-input WMMA forms plus sixteen
FP8/BF8 K64/K128 forms. gfx942 FP8/BF8 uses FNUZ; gfx950 and gfx1250 use OCP. All have scalar,
AVX2 and AVX-512-v4 approximate implementations. Loose retain those paths. The twenty dense gfx942
MFMA forms (with default CBSZ/ABID/BLGP controls) and the twelve sparse gfx942 `V_SMFMAC_F32_*`
forms (across all CBSZ/ABID metadata selectors) support the integer empirical model contributed in
#14809 for both `FP16_OVFL` clear and set (flushing NaN to +0.0 and clamping +-Inf to +-MAX_FLOAT
after each internal K-step). Exact modes use that model; `bit_exact_best_effort` falls back
outside its qualified controls. All-negative-zero sums (+0), negative subnormal underflow to +0,
subnormal C preservation, XF32 NaNs with payload only in bits 12:0 (truncating to infinity), BF16
2^128 product overflow, and subnormal BF16 product outputs and ties are all MI300X
hardware-captured. This qualification does not extend to gfx950 dense/sparse half and fixed-FP8
forms or gfx1250, whose strict modes remain unsupported. On gfx950, the four mixed-format MXFP
matrix instructions (`V_MFMA_F32_{16X16X128,32X32X64}_F8F6F4` and
`V_MFMA_SCALE_F32_{16X16X128,32X32X64}_F8F6F4`) support MI350X-calibrated `bit_exact_strict` and
`bit_exact_strict_with_fp_status` across all 25 `(FP8, BF8, FP6, BF6, FP4)` format pairs, scale
byte selectors and `FP16_OVFL` states when `NEG_C`/`ABS_C` C modifiers are clear (13-bit chunk
alignment, 16-product passes when an 8-bit input is present and 32-product passes for subbyte
pairs, `ce < te - 25` far-C drop, canonical `0xffc00000` NaN under `FP16_OVFL=0`, and per-pass
NaN-to-+0.0 flush / +-Inf clamp to +-MAX_FLOAT when `FP16_OVFL=1`), while Loose retains its fast
SIMD/scalar paths. Comparison and register-routing instructions also use rj-arith. Other families
are migrating independently; an entry point's header documents its supported semantics and
controls.

### Scaled low-precision conversions

All 49 CDNA4 (`_gfx950`) `V_CVT_SCALEF32_*` instructions (short and wide `PK32`
widening from FP8/BF8/FP6/BF6/FP4 to F32/F16/BF16, plus short and wide
`PK`/`2XPK16`/`PK32`/`SR` narrowing to FP8/BF8/FP6/BF6/FP4) are calibrated
against MI350X hardware captures across scalar, AVX2 and AVX-512-v4, accept
`bit_exact_strict`, and honor guest denormal flushing
(`FP_FLUSH_OUTPUT_DENORMALS` on widening and `FP_FLUSH_INPUT_DENORMALS` on
narrowing; Wave 5 opposite-denorm captures show `V_CVT_SCALEF32_SR_PK_FP4_BF16`
follows `MODE.FP_DENORM_MODE_F16_F64`). Across Wave 4A (`8` `MODE` presets,
with `PK_BF16_FP8` also replayed as a `0x55`-seeded control across all `30`
Wave 5 presets × `512` lanes), the 14 BF16 forms
(`PK_BF16_{FP8,BF8,FP4}`, `PK32_BF16_{FP6,BF6}`, `PK_{FP8,BF8,FP4}_BF16`,
`SR_{FP8,BF8}_BF16`, `PK32_{FP6,BF6}_BF16`, `SR_PK32_{FP6,BF6}_BF16`) leave
`TRAPSTS` unchanged and accept `bit_exact_strict_with_fp_status`, and all 23
status-raising short forms (`{,PK_}{F32,F16}_{FP8,BF8}`, `PK_{F32,F16}_FP4`,
`{PK,SR}_{FP8,BF8}_{F32,F16}`, `{PK,SR_PK}_FP4_{F32,F16}`, and
`SR_PK_FP4_BF16`) report exact sticky `TRAPSTS` causes in
`bit_exact_strict_with_fp_status` (`OVERFLOW | INEXACT` and
`UNDERFLOW | INEXACT` on F32/F16 widening across all `DX10_CLAMP` settings,
with no causes on `exponent(scale) == 255`, FP8/BF8 `NaN`, BF8 `±Inf`, or
subnormal-rounding `INEXACT` alone;
`INVALID` and `INPUT_DENORM` on narrowing, including scale exponent `255`
lanes, gated on `DX10_CLAMP == 0` for FP8/BF8 narrowing and unconditional
across `DX10_CLAMP` for FP4 narrowing). The 12 status-raising wide `PK32`
F32/F16 widening and `2XPK16`/`PK32`/`SR_PK32` FP6/BF6 F32/F16 narrowing forms
remain status-less and return `RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS`
in `bit_exact_strict_with_fp_status`. The gfx1250 (`_gfx1250`) E8M0 scaled
`PK8`/`PK16` entry points remain loose-only.

### Floating-point selection

CDNA3/4 legacy MIN/MAX and MIN3/MAX3/MED3 support FP16/FP32, with binary FP64 MIN/MAX as well:
the inherited `_gfx942` entries use second-NaN priority and equate signed zeros in MED3's
largest-source match, while CDNA4 (`_gfx950`) uses first-NaN priority on F16/packed-F16 MIN/MAX
and F16/F32 MIN3/MAX3/MED3 and orders `-0.0 < +0.0` in MED3, calibrated against MI350X captures.
gfx942 and gfx950 FP32/FP64 MIN/MAX use the unsuffixed entries, which also select the first of
two NaNs; with `IEEE=1` both models return the first signaling NaN, quieted. Both `gfx942` (MI300X)
and `gfx950` (MI350X) call the `_gfx950` entries for unpacked F16 MIN/MAX, packed F16 MIN/MAX, and
F16/F32 MIN3/MAX3/MED3 (first-NaN priority at `IEEE=0`, `-0.0 < +0.0` in MED3, and preserved
`D[31:16]` on F16 MIN3/MAX3/MED3). gfx950 also
has propagating FP32 MINIMUM3/MAXIMUM3 and MI350X-calibrated packed FP16 MINIMUM3/MAXIMUM3
(`_gfx950`, preserving quieted first-NaN payloads and selected denormals). gfx1250 supports
numeric and propagating binary/ternary selection, including packed FP16 forms. Loose retains its
respective numerical and output-control policies, with scalar, AVX2 and AVX-512 paths.

On gfx942 and gfx950, the non-DPP/non-SDWA binary selection forms (unpacked `_gfx950` F16 MIN/MAX
and unsuffixed FP32/FP64 MIN/MAX), non-DPP `_gfx950` ternary selection entries (F16/F32
MIN3/MAX3/MED3, plus gfx950 F32 MINIMUM3/MAXIMUM3 across all `OMOD` encodings), and packed FP16
selection entries (`PK_MIN_F16`/`PK_MAX_F16`, plus gfx950 `PK_MINIMUM3_F16`/`PK_MAXIMUM3_F16`)
accept `bit_exact_strict_with_fp_status` across their silicon-captured modifier domains (MI300X
Wave 6 and MI350X Wave 5 30-mode `TRAPSTS` captures, including `MODE = 0x1f0` with `DX10_CLAMP = 1`
and `IEEE = 0`). In that mode, `TRAPSTS` causes (`INVALID` and staged `INPUT_DENORM`, with `MED3`
requiring all three sources to be finite for `INPUT_DENORM` and F32 MINIMUM3/MAXIMUM3 not gating
first-pair `INPUT_DENORM` on `C`) are accumulated only when `DX10_CLAMP == 0`, instruction `CLAMP`
is clear, and encoded `OMOD == 0` (except F32 MINIMUM3/MAXIMUM3, which ignore `OMOD` in every MODE
for both value and `TRAPSTS` while still honoring `CLAMP`). In the library, the shared unpacked `_gfx950` F16 MIN/MAX entry requires status storage for
nonempty `EXEC`, rejects DPP, SDWA, and `div:2` with `RJ_INTERNAL_ARITH_ERROR_UNSUPPORTED_FP_STATUS`,
and accepts `mul:2`, `mul:4`, and `CLAMP` with causes suppressed; `_gfx950` ternary entries reject
DPP and MIN3/MAX3/MED3 `OMOD_4` with `UNSUPPORTED_FP_STATUS`; the unsuffixed F32/F64 MIN/MAX
entries accept `OMOD` and `CLAMP` with causes suppressed and reject DPP/SDWA where unsupported; and
the inherited `_gfx942` (CDNA1/2) and `_gfx1250` suffixed selection entry points reject mode 3 with
`UNSUPPORTED_FP_STATUS`. Decoded VM callers enforce target-specific capture boundaries before
calling those shared entry points, reporting `UnsupportedOperandValue` in mode 3 without modifying
destinations or `TRAPSTS`: `cdna3` rejects DPP/SDWA and MIN3/MAX3/MED3 or F64 MIN/MAX `div:2`, and
`cdna4` rejects DPP/SDWA, F16/F64 MIN/MAX `OMOD` or `CLAMP`, and F32 MIN/MAX `mul:4` or `div:2`. Selected NaN inputs
are rejected
for gfx1250 packed FP16 MINIMUM3/MAXIMUM3 and gfx1250 packed FP16 MINIMUM/MAXIMUM, pending target
qualification. Rejection leaves the destination unchanged.

## CDNA integer operations

CDNA vector 32-bit integer arithmetic, carry/borrow, 64-bit shifts and widening
MAD/QSAD use the same library kernels on gfx942, gfx950 and gfx1250. Their
architecture-specific spellings are resolved in the simulator binding. These
integer operations support all semantics and reuse the existing scalar and SIMD
backends. Dedicated AVX-512 coverage varies by operation.
Halfword and packed-integer operations also reuse the library, preserving CDNA
low-half destination zero-extension. DOT2/4/8 use [integer_dot.cpp](src/dot/integer_dot.cpp); CDNA-specific
PRNG, BITOP3, rotate, funnel-shift and bit-count forms also route through
the library.

The VM owns operand views, VCC/EXEC writes and trap delivery.

Gfx1150 floating predicates retain their `_gfx1150` wrappers. DPP masks constrain operand reads and
scoreboard dependencies. Mode 2 forwards to the shared RDNA3 scalar/AVX2/AVX-512 comparator. Mode 3
uses the pre-GFX12 profile: with DX10_CLAMP clear it raises INVALID for signaling NaNs (any NaN under
CLAMP) and INPUT_DENORM on lanes active on entry; DX10_CLAMP set suppresses both. Mode 2 never
reports, so callers needing INVALID from an active sNaN must select mode 3. The gfx1151 replay covers
all 96 floating CMP and CMPX predicates in both wave widths with instruction CLAMP clear.

Gfx942 and gfx950 support all 16 FP16/FP32/FP64 CMP and CMPX predicates with strict FP status via
the `_gfx950` comparison entry points, and `V_CMP_CLASS_F{16,32,64}`/`V_CMPX_CLASS_F{16,32,64}`
plus `v_cvt_f64_{i32,u32}_w{32,64}_{gfx942,gfx950}` preserve sticky `TRAPSTS` unchanged in
`bit_exact_strict_with_fp_status` (MI300X Wave 6 and MI350X Wave 5 30-mode captures, including
`cdna3` VOPC `V_CMP_CLASS_F{16,32}` SDWA; unmeasured `cdna4` `CLASS` SDWA/`CLAMP` and `cdna3`
`V_CMPX_CLASS` SDWA forms remain gated in mode 3, while `cdna3` VOPC DPP16 floating comparisons do
not decode).
Guest `MODE.DX10_CLAMP == 1` suppresses `TRAPSTS` causes (directly captured on both MI300X and
MI350X across `MODE = 0x1f0` with `IEEE = 0` as well as `MODE = 0x300, 0x3f0` with `IEEE = 1`);
`MODE.DX10_CLAMP == 0` (`RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF`) accumulates `INVALID` (signaling NaNs, or any
NaN with `CLAMP`) and `INPUT_DENORM` (unflushed finite subnormal pairs, suppressed when paired with
`±Inf` or `NaN`).

## RDNA integer-to-float conversions and mixed FMA controls

On gfx1010, gfx1036 and gfx1100, I/U32 to FP32 can raise INEXACT. I/U16
to FP16 can raise INEXACT and OVERFLOW. Both widths suppress all causes when
DX10_CLAMP is set, CLAMP is encoded, or the encoded OMOD is nonzero. The numeric
path still uses the effective OMOD. The decoded bridge selects the destination
rounding field. The new RDNA1–3.5 reporting exports accumulate these causes in
`bit_exact_strict_with_fp_status`.

The gfx1010/gfx1036 mixed FMA bridge selects input denormal mode separately for
each FP16 or FP32 operand. A half destination selects the FP16 output denormal
and rounding fields. A word destination selects the FP32 fields.

## RDNA conversion and pack status

These rules cover the unsuffixed RDNA3 exports, which RDNA3.5 also calls, the `_gfx12` RDNA4
exports and the `_gfx10` RDNA1/2 exports. Explicit `bit_exact_strict_with_fp_status` needs
status storage when EXEC is nonempty. Before gfx12, causes require
DX10_CLAMP_OFF; conversions also suppress them for an encoded OMOD.

- F16/F32 and F32/F64 conversions report INVALID for a signaling NaN and INPUT_DENORM for an
  unflushed subnormal. Narrowing adds OVERFLOW, UNDERFLOW and INEXACT. CLAMP suppresses these
  causes, and RDNA4 OMOD keeps only OVERFLOW of the rounding causes.
- FP16, FP32 and FP64 truncation to integers reports INVALID for NaN or out-of-range inputs
  and INPUT_DENORM. CLAMP without OMOD adds INEXACT for a discarded fraction, including the
  GFX10 SDWA encodings whose CLAMP/OMOD the decoder forwards (gfx1010, MODE 0xf0).
- Unary NORM_I16/U16_F16, PACK_B32_F16 and the RDNA4 FP8/BF8 PK/SR narrowing report INVALID
  and INPUT_DENORM. CLAMP suppresses all three groups of causes. For FP8/BF8 it preserves the
  converted data. A nonzero OMOD suppresses the unary normalization causes only before gfx12.
  PACK CLAMP also clamps each half to [0,1].
- I32/U32 to FP64, FLOOR/NEAREST I32_F32, packed normalized conversions, PK_RTZ_F16_F32,
  PK_I16/U16_F32 and PK_U8_F32 accept explicit reporting and leave status unchanged.

The `_gfx10` F32/I16/U16-to-F16 SDWA forms round to FP16 before an effective OMOD in every
mode (gfx1010/gfx1030 give `0x7c00` for U16 65535 with `div:2` at MODE 0 and `0x77ff` with only
FP16_OVFL), so both strict modes accept them; the encoded OMOD suppresses their causes. The
`_gfx1250` conversion and PACK exports keep their previous qualification and do not report RDNA4
causes.
For GFX10 unary NORM, OP_SEL has no effect. With OP_SEL[3] set, packed
NORM writes the converted A value to the high half and clears the low
half. The [conversion tests](tests/conversion/normalized_test.cpp) check
both wave widths. The RDNA replay also checks conversion results and TRAPSTS.

## Scalar floating point

gfx12 scalar arithmetic, FMA, comparisons, rounding and conversions use rj-arith in
every semantics. Strict FP-status mode (mode 3, `bit_exact_strict_with_fp_status`)
accumulates the gfx1201 `EXCP_FLAG_USER` causes and requires a status pointer. These
unsuffixed entry points have no DX10_CLAMP gate: with DX10_CLAMP set,
`rj_internal_arith_s_cmp_u_f32` still reports INVALID for a signaling NaN. The VM owns SGPR/SCC
writes and trap delivery. gfx1150 and gfx1250 use the architecture-specific library
policies documented below; the gfx1250 entry points reject mode 3. `S_CVT_PK_RTZ_F16_F32`
accepts mode 3 and leaves the status register unchanged.

On gfx1201, V_S_EXP, LOG, RCP, RSQ and SQRT with an FP16 operand
select a register or literal half with OP_SEL[0]. OP_SEL[3] copies
the half result into both halves of the destination SGPR. These
instructions execute even with an empty EXEC mask. On gfx1100,
gfx1151 and gfx1201, narrow aperture selectors 235 through 238
deliver the low address word.

## Older native FP16 FMA

Gfx908/gfx90a native and legacy FMA and gfx908 fused MAC use the inherited
gfx11 numeric model and the existing scalar/AVX2/AVX-512 paths.
Source/destination half selection, partial EXEC, guest rounding/denormals, IEEE
NaN quieting and round-before-OMOD remain profile-specific bindings. They do not
gain new empirical qualification or FP-status reporting; active explicit strict
decoded requests are rejected. Loose and Best Effort remain supported.
Gfx1010/gfx1030 FMA/FMAC and literal FMAMK/FMAAK instead use the ordinary RDNA
`_gfx11` FP16 model and accept modes 2 and 3. RDNA 3.5 also accepts both strict modes.
Native gfx1151 captures cover ordinary, literal and DPP encodings.

Gfx90a separately rounded MAD/MAC uses its own rj-arith model, described below;
it is not folded into native FMA. Packed/mixed half arithmetic is also migrated.
Graphics still has live legacy users; decoded division uses rj-arith.

## gfx908 FP16 MAD

Ordinary/legacy MAD and literal MADMK/MADAK on gfx908 and CDNA3 reuse the rounded
FP32-intermediate half-MAD model, including scalar/AVX2/AVX-512 dispatch, source/destination
halves, output modifiers, FP16_OVFL, aliases and partial EXEC. This inherited approximation
supports Loose/`bit_exact_best_effort`, not explicit bit-exact or FP-status semantics. Gfx90a's
separately rounded half MAD/MAC remains a different model and is not enabled through these entry
points.

Loose uses FP32-intermediate MAD. Guest rounding, forced intermediate flushing, IEEE NaN quieting,
FP16_OVFL and final output modifiers are retained. This is software-model reuse, not new empirical
qualification; strict modes reject and FP status is unchanged. The native half FMA migration is
independent.

## Older-profile integer dot products

rocjitsu routes the integer DOT2/DOT4/DOT8 forms present on gfx908, gfx90a,
gfx1030 and gfx1150 through the existing scalar, AVX2 and AVX-512-v4 backends.
This includes the old-destination DOTC forms where present, half selectors,
signedness and saturation. Gfx1010 has no such integer-dot instructions.
Floating-point DOT2 forms migrate as described below.

## Older host-model floating dots

gfx908 and gfx90a FP16-input FP32-output DOT2/DOT2C use the same pair-sum-then-accumulate model as
gfx942, including packed source selectors, modifiers, destination overlap and partial EXEC. Loose
uses the existing scalar, AVX2 and AVX-512-v4 implementations; strict bit-exact modes remain
unsupported. This transfers the inherited software model without new empirical qualification.
gfx1030 `v_dot2_f32_f16` and `v_dot2c_f32_f16` (`_gfx1030`, Wave32/Wave64) retain the pair-sum host
model in Loose and use the RX 6800 XT empirical exact model in modes 1-3 without FP status
(infinite-precision single-rounded IEEE-754 RNE with full sticky bit, FP16 subnormals preserved,
subnormal FP32 `C` flushed to signed zero, IEEE zero-sum sign, NaN priority `a0 > b0 > a1 > b1 > c`
widening/quieting payloads ahead of `0*Inf` and `Inf - Inf` -> `0xffc00000`, independent of guest
`MODE` and `CLAMP`, across scalar, AVX2 and AVX-512-v4); mode 3 leaves TRAPSTS unchanged.
gfx1150 uses the distinct model described below.
On RX 6800 XT, decoded gfx1030 DOT2C DPP16 uses each source's encoded `NEG` bit to negate its low
FP16 half and its encoded `ABS` bit to negate its high FP16 half, rather than taking an absolute
value. The decoded binding forwards these as packed-half negations in Loose and modes 1-3.
Captures from `dot2c-dpp-signs-20261204/probe.hip` cover all 16 modifier combinations, positive and
negative halves, Wave32/64 and MODE `0`/`0x2f0`; an ordinary FP32 DPP ADD positive control confirms
that its ABS bit still clears the sign. The superseded HostF32 packed-dot and accumulating emitters
have no remaining production users and are removed.

## gfx1150 floating dots

FP16/BF16 DOT2 with FP32 or true16 output and the FP16 DOT2ACC inherit the unsuffixed gfx1100
arithmetic in both waves. On gfx1151 both strict modes produce the captured
results and preserve TRAPSTS. Guest rounding and denormal controls are ignored.
The shared adapters handle FP16 overflow, inline replication, modifiers, selected
C/D halves and DPP.

The old true16-dot emitter loses its last production users and is deleted.
Its semantic classes now route directly to the shared library binding, along
with the migrated HostF32 packed and accumulating forms on CDNA1/2 and RDNA2.

## gfx1251 packed U64

The three packed U64 forms (ADD_NC, SUB_NC, LSHL_ADD) use scalar, AVX2 and
AVX-512 paths for all semantics. ADD/SUB include independent half-element
negation and mathematical U64 saturation. LSHL_ADD retains the inherited
active count range0..4, checked before writes by rocjitsu; no expanded hardware
claim is made for other counts. Scalar carriers replicate the appropriate
U64 data or U32 count. Existing decoder and simulator coverage is retained.
## gfx1150 scalar floating point

The RDNA 3.5 ISA, [section 6.8, SALU Floating Point](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content),
describes the scalar instructions and their relationship to VALU operations.
The [paired regression](../../tests/scalar_f16_constant_test.cpp) compares
all 58 scalar instructions with one active vector lane, including signaling
NaNs and subnormals under matching MODE settings. Narrow scalar writes
zero-extend. True16 vector writes preserve the unselected half.

All 58 `_gfx1150` scalar FP wrappers used by rocjitsu (30 arithmetic, selection,
FMA, rounding and conversion forms and 28 comparisons) support Loose and all three bit-exact modes.
Numerics follow the inherited software model, including guest rounding,
IEEE-dependent NaN quieting and legacy MIN/MAX selection. MODE.DX10_CLAMP gates
every cause: with `RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF` set the wrappers use the gfx1201
cause model and OR new causes into the status word; with the clamp set they report
nothing. So with DX10_CLAMP set, `rj_internal_arith_s_cmp_u_f32` reports INVALID for a
signaling NaN and `rj_internal_arith_s_cmp_u_f32_gfx1150` suppresses it; with the clamp off
the gfx1150 predicate reports it too. Mode 3 requires status storage. The cause model
matches the gfx1151 captures. Scalar operations have one SGPR value per operand,
so there is no lane-vector SIMD backend to select.

### gfx908 floating comparisons

All FP16/FP32/FP64 relational CMP/CMPX forms, including F/TRU, use shared scalar, AVX2 and AVX-512
numeric predicates. Loose and numeric-only modes leave status untouched;
`bit_exact_strict_with_fp_status` remains unsupported. This carries the existing emulator model
without claiming new empirical qualification.

### gfx90a floating comparisons

FP16/FP32/FP64 relational CMP/CMPX, including F/TRU, use the existing shared comparison APIs and
scalar, AVX2 and AVX-512 backends. CLAMP does not add a classifier on this target.
`bit_exact_strict_with_fp_status` remains unsupported. The VM owns explicit SGPR/VCC and EXEC
commits, including both mask writes for CMPX. This migration does not newly qualify a numerical
model.

## Older-target FP16 arithmetic

gfx908/gfx90a ADD/SUB/SUBREV/MUL/LDEXP use the shared CDNA half-arithmetic backends. gfx908/gfx90a
SDWA scales before rounding; ordinary forms round before OMOD. These targets introduce no
FP-status reporting for these operations. RDNA3.5 supports FP16 arithmetic and LDEXP
in both strict modes.

For GFX10 FP16 ADD/SUB/SUBREV/MUL, the direct wave entries and decoded
instructions use the same measured RDNA arithmetic in all three bit-exact
policies. Only the status-reporting policy updates TRAPSTS. With IEEE and
DX10_CLAMP clear, adding 1.0 to `0x7c01` preserves the signaling NaN and
raises INVALID on gfx1010 and gfx1030. SUBREV negates the first
source and returns `0xfc01`. Loose keeps the inherited numeric paths.

gfx1010/gfx1030 LDEXP uses the gfx942 variant for Loose, and RDNA3's unsuffixed entry, with its
strict modes and TRAPSTS causes, for `bit_exact_best_effort`, `bit_exact_strict` and
`bit_exact_strict_with_fp_status`.

All these migrations include VOP2/VOP3, DPP/SDWA, selected halves, destination
preservation and aliases where supported. Scalar, AVX2 and AVX-512 numeric
paths are shared. Loose may use fewer intermediate roundings. Strict modes
remain unsupported for the older CDNA models in this section. Operand staging
and destination-byte placement remain in the VM; retired VM classifiers and
SDWA arithmetic adapters are removed, while helpers with remaining users stay.

### Older-target half selection

Gfx908/gfx90a MIN/MAX/MIN3/MAX3/MED3 reuse the existing CDNA selection model;
gfx1010/gfx1030/gfx1150 reuse Radeon NaN priority and median zero ordering. Gfx1150 also routes
MINMAX/MAXMIN. SDWA retains rounded-result scaling and byte placement. Gfx908/gfx90a add no
target empirical qualification or FP status; strict decoded requests reject on those targets.
Gfx1010/gfx1030/gfx1150 MIN/MAX use the unsuffixed RDNA entries, and MIN3/MAX3/MED3 (plus gfx1150
MINMAX/MAXMIN) the `_gfx10` entries, in modes 2 and 3. Mode 3 raises INVALID for signaling NaNs and
INPUT_DENORM per selection stage; CLAMP, OMOD or DX10_CLAMP set suppress ternary causes.

## Legacy selection SDWA output

Unpacked legacy MIN/MAX FP16/FP32, unsuffixed and gfx942, accept `ALU_SDWA`
for inherited scaling of the rounded result and subsequent clamp. Scalar, AVX2
and AVX-512 preserve guest rounding, selected halves, aliases and EXEC. Numerical
policy lives in the library; byte placement and observations remain in the VM.
Ordinary selection and its FP-status/qualification behavior are unchanged.

## BF16 SDWA widening

Unsuffixed BF16-to-FP32 widening accepts `CVT_SDWA` for inherited output scaling
and clamp, including normalization of tiny inputs before scaling. Scalar, AVX2
and AVX-512 share this model. Loose and `bit_exact_best_effort` support it;
`bit_exact_strict` and `bit_exact_strict_with_fp_status` reject this unqualified
encoding policy on the unsuffixed entry points (which reject both strict modes for
every BF16 widening encoding). `_gfx950` BF16 widening
(`v_cvt_f32_bf16_gfx950`) instead ignores SDWA `OMOD` across all guest `MODE`
presets while honoring source modifiers, `CLAMP`, output denormal flushing (not
input flushing), and `sNaN` quieting across scalar, AVX2, and AVX-512, raising no architectural `TRAPSTS`
and accepting both `bit_exact_strict` and `bit_exact_strict_with_fp_status`
(whereas narrowing `v_cvt_{pk,sr}_f16_f32_gfx950`, `v_cvt_pk_bf16_f32_gfx950` and
`v_cvt_sr_bf16_f32` raise `TRAPSTS` and reject `bit_exact_strict_with_fp_status`). Ordinary widening retains its
existing qualification. The VM stages inputs and places output bytes.

Unsuffixed packed RTZ conversion also accepts `CVT_SDWA`. It finalizes already-
rounded halves and applies inherited clamp without multiplying again; scalar,
AVX2 and AVX-512 share the finalizer. The gfx12 API keeps rejecting this selector.

### gfx10 native floating comparisons

FP16/FP32/FP64 CMP/CMPX, including F/TRU, use the library on gfx1010 and gfx1030 for both
waves through the `_gfx10` entries. All 16 predicates accept mode 3: with DX10_CLAMP clear they
raise INVALID for signaling NaNs (any NaN under CLAMP) and INPUT_DENORM on lanes active on entry,
including CMPX lanes that compare false; DX10_CLAMP set suppresses both. Constant F/T read
operands only when reporting with DX10_CLAMP clear. Modes 0–2 never report. Scalar, AVX2 and
AVX-512 paths remain wide.

The VM preserves ignored VOP3 OPSEL and normalized SDWA source halves.

## Older Radeon FP64 arithmetic

RDNA1–4 ADD, MUL and FMA provide strict values and FP exception causes. The
FP64 arithmetic core retains guard and sticky bits for guest-directed rounding
and evaluates tininess at unbounded exponent precision. Both wave widths and
all three host implementations were compared against gfx1010, gfx1036, gfx1100,
gfx1151 and gfx1201. Loose and best-effort retain their
existing architecture-specific numeric paths. LDEXP qualifies independently.

## gfx1251 packed FP64

Their arithmetic reuses existing scalar/AVX2/v4 FP64 paths; packed selection fixups and masked
stores are also SIMD. Directed AVX2 arithmetic uses its inherited integer fallback. Strict numeric
and required FP-status semantics remain unsupported. All float values, per-element signs, CLAMP,
scalar carriers, EXEC and overlap are supported. This is inherited behavior, not new empirical
hardware qualification.

## gfx908 and gfx90a integer matrix instructions

Each target's five signed-byte MFMA forms have scalar, AVX2 and AVX-512-v4
implementations. gfx908 uses wrapping integer arithmetic and ignores FP
controls. gfx90a wraps under `FP16_OVFL=0`; under `FP16_OVFL=1` it saturates the
signed I32 accumulation after every 4-element K pass, as MI210 does on mixed-sign
inputs for all five forms, ignoring the other FP controls. gfx90a retains its adjacent
M-lane A broadcasts; gfx908 retains the inherited full-wave mapping. This migration does
not qualify the older targets' floating-point MFMA models.

## gfx90a FP64 MFMA

Both gfx90a FP64 MFMA instructions use the existing two dense FP64 library operations, with
scalar, AVX2 and AVX-512 implementations. Strict bit-exact modes remain unsupported. The binding
ignores BLGP on gfx90a instead of forwarding the newer targets' sign controls. EXEC and guest FP
controls do not affect this inherited model.

## gfx1150 dense WMMA

All six gfx1150 dense WMMA forms, in Wave32 and Wave64, use the existing gfx11 library operations:
FP16/BF16 factors with FP32 or packed output, and IU8/IU4 factors with INT32 output. Loose uses
the existing faster arithmetic. Native gfx1151 tests cover tuple remapping,
16-lane replication of A and B, signedness, saturation and the selected output
half. Scalar, AVX2 and applicable AVX-512 paths are shared. Integer gfx11 WMMA also uses the shared AVX-512 VNNI
kernel at the Zen4 CPU level, in both wave sizes and with staged saturation.

## gfx1251 FP64 WMMA

The Wave32 FP64 WMMA instruction uses the library's shared dense FP64 scalar, AVX2 and AVX-512-v4
kernels. Loose retain the inherited fixed nearest-even fused arithmetic with preserved subnormals;
guest FP controls do not alter it. Explicit strict modes remain unsupported pending qualification.
The decoder still requires a complete Wave32 EXEC and validates tuples before operand reads. The
whole-tile library API has no EXEC parameter.

## gfx908 and gfx90a FP32 matrix instructions

The five FP32-input MFMA forms on each older CDNA target use rj-arith in Loose,
`bit_exact_best_effort` semantics, with scalar, AVX2 and AVX-512-v4 paths. `bit_exact_strict` and
`bit_exact_strict_with_fp_status` are not qualified. gfx90a retains its adjacent-block A
broadcasts and independent guest input/output denormal controls; gfx908 retains full-wave
broadcasts and preserves denormals. Both ignore overflow saturation. This does not qualify their
FP16/BF16 or FP64 forms, which remain separate instruction families.

## gfx12 dual MUL FP status

The gfx1201 ordinary and dual FP32 MUL entries report INVALID, INPUT_DENORM,
OVERFLOW, UNDERFLOW and INEXACT under the guest rounding and denormal controls.
Wave32 dual MUL uses the pair's incoming EXEC in either slot. The dual pair
accumulates both slots' causes into the incoming EXCP_FLAG_USER.

## Ordinary FP32 DX9-zero multiplication and FMA

Gfx1010/gfx1036 legacy multiply and gfx1100/gfx1151/gfx1201 DX9-zero multiply
return zero for zero times infinity or signaling NaN. The signaling NaN
raises INVALID. A preserved subnormal opposite zero raises INPUT_DENORM.
Range, OMOD, CLAMP and pre-gfx12 DX10 gates follow ordinary MUL. Captured
legacy FMA/FMAC on gfx1036, DX9 FMA/FMAC on gfx1100 and DX9 FMA on
gfx1201 preserve the seven FP exception bits. They use the existing
status-preserving FMA ABI. Native gfx1151 DX9 FMA and FMAC also preserve TRAPSTS.

## Ordinary FP32 binary arithmetic and DPP

Ordinary FP32 ADD/SUB/SUBREV/MUL on gfx1010, gfx1036, gfx1100 and gfx1151
use the pre-gfx12 status model. DX10_CLAMP suppresses their causes. Gfx1201 ADD and MUL use their RDNA4 status model.
For measured ADD/SUB/SUBREV/MUL DPP8 and DPP16 encodings, rj-arith routes source A and
uses the effective destination mask for every cause and write. Source A can
be read from a lane whose destination is excluded. Native captures cover both
wave widths, including sparse EXEC, FI, BOUND_CTRL, and row/bank suppression.
A row or bank disabled by ROW_MASK or BANK_MASK raises no cause even when FI
fetches a valid source: for `v_mul_f32_dpp row_shr:1` with a routed FLT_MAX × 2,
gfx1010, gfx1100 and gfx1201 captures (MODE 0x2f0, gfx12 0xf0) report
OVERFLOW|INEXACT only when the destination row and bank are enabled.
SDWA has separate form and placement requirements. Gfx90a and gfx908 keep their
existing numeric models.

## Older native FP32 FMA

Native FMA and FMAC on gfx908/gfx90a support Loose and Best Effort.
Gfx1010/gfx1030 FMA, FMAC, FMAMK and FMAAK use the pre-GFX12
reporting entry point in both strict modes. VOP3 FMAC reads the old
destination as the addend, including when a source aliases it. Its
register and literal forms were compared with both GPUs. GFX10 has
no SDWA form of FP32 FMAC. Ordinary RDNA 3 and RDNA 3.5 FP32 FMA and FMAC use the pre-GFX12
reporting entry point, including VOP3 FMAC with the old destination as the
addend. Both strict modes accept these forms.

## Older Legacy/DX9 arithmetic

Legacy FP32 MUL on gfx908/gfx90a uses the inherited multiply model with
guest denormal preparation, positive-zero products and unconditional NaN
quieting. The scalar, AVX2 and AVX-512 paths support Loose and Best Effort.
GFX10 legacy MUL uses the shared RDNA DX9 entry in all bit-exact policies.
RDNA3.5 DX9 MUL and DX9 FMA/FMAC also use the shared entries. Legal SDWA
MUL forms retain their selected destination placement.

## Older FP32 power-of-two scaling

FP32 LDEXP on gfx908/gfx90a reuses the gfx942 API's
inherited always-quiet NaN, guest rounding and older output-modifier policy.
Scalar, AVX2 and AVX-512 paths support arbitrary encodings; SIMD repairs only
subnormal/boundary lanes. Loose and Best Effort use the inherited model
without FP status; explicit exact modes remain unqualified. gfx1010/gfx1030
FP16/FP32/FP64 LDEXP keep that gfx942 model only for Loose; `bit_exact_best_effort`,
`bit_exact_strict` and `bit_exact_strict_with_fp_status` use RDNA3's unsuffixed entries.
`bit_exact_strict_with_fp_status` reports TRAPSTS causes with DX10_CLAMP clear and no OMOD
or CLAMP. RDNA3.5 also uses the shared FP32 LDEXP entry in both strict modes.
The integer exponent does not receive floating-point source modifiers.

## Older native math

Gfx908/gfx90a FP32 RCP, RCP_IFLAG, RSQ and SQRT (`_gfx908`) use rj-arith's inherited scalar and
SIMD models. FP32 EXP/LOG/SIN/COS (`_gfx908`) also use these models on gfx908/gfx90a, as do CDNA1/2
EXP_LEGACY/LOG_LEGACY (`_gfx908`).
Explicit empirical semantics remain unqualified. Gfx1010/gfx1030 FP32 SQRT uses the RDNA status
classifier with the GFX10 SDWA output policy. RDNA3.5 uses the shared FP16/FP32/FP64 math and division
entries in both strict modes. The VM retains operand access,
destination placement and trap delivery.

The `_gfx908`/gfx942/gfx950 FP32 and `_gfx908`/gfx942/gfx950 FP16 native math APIs also own SDWA
output controls in scalar, AVX2 and AVX-512 paths. FP32 SIN/RCP_IFLAG retain guest-mode output
(preserving `sNaN` at `IEEE=0` on `gfx942`/`gfx950` `V_SIN_F32` while quieting NaNs on `_gfx908`);
other FP32 math uses nearest-output scaling. FP16 finalizes an already-scaled
half without a second multiplication. These controls do not change ordinary
encodings, and gfx1250 does not accept the SDWA selector. See
[the API contract](include/rj_arith/detail/rj_arith_math.h) for details.

The gfx942 integral/decomposition APIs (TRUNC/CEIL/FLOOR/RNDNE, FREXP_MANT
and FRACT, FP16/FP32) also own inherited SDWA rounded-output scaling and clamp.
They share the native-unary scalar/AVX2/v4 output passes. Ordinary arithmetic
and its existing strict-mode/FP-status support are unchanged.

Older FP64 native-math migration also routes TRIG_PREOP on gfx908/gfx90a through the inherited
1201-bit table and existing scalar/AVX2/AVX-512 implementations. Loose remains the supported
semantics; strict bit-exact requests are not newly qualified. GFX10 TRIG_PREOP is described in
the RDNA TRIG_PREOP_F64 section below.

## gfx950 dense FP32/FP64 MFMA, FP16 DOT2, and mixed FMA

MI350X (gfx950) dense FP32 MFMA (`32x32x1_2b`, `16x16x1_4b`, `4x4x1_16b`,
`32x32x2`, `16x16x4`) and FP64 MFMA (`16x16x4`, `4x4x4_4b`) have dedicated
`_gfx950` Wave64 entry points calibrated against physical MI350X `wave2_3f` and
`wave3c` captures. Loose uses the fast SIMD reductions. In
bit-exact modes, FP32 MFMA uses sequential RNE fused multiply-add, honors
independent `FP_DENORM_32` input and output subnormal flushing at each step
(`v_mfma_f32_4x4x1_16b_f32`: `0x806043d5 * 0xff000000 + 0x0046078c -> 0x3fc087aa`
with input subnormals kept vs `0x00000000` when input-flushed, and
`v_mfma_f32_16x16x4_f32` across all 20 asymmetric `MODE` presets, e.g. `wave3c`
`w=2, row=4, col=15` `0x00000051` at `FP_DENORM_32=2` vs `0x000000a2` at `3` and
`w=0, row=4, col=5` `0x8173c5a5` at `FP_DENORM_32=1` vs `0x8173bbab` at `3`,
and `wave4c` isolated initial-`C` `A[0]=0x00800000, B[0]=3f800000,
C[0][0]=0x00000001` returning `0x00800000` at `MODE=0x200`/`0x220` vs
`0x00800001` at `0x210`/`0x230`) while ignoring guest rounding and `FP16_OVFL`
(`0xdf800000 * 0xff000000 + 0xff7fffff -> 0x7f800000` under both `FP16_OVFL=0`
and `1`), prioritizes `0 * Inf` (`0xffc00000`) ahead of `NaN(C)` while quieting
`sNaN` in `A, B, C`, and applies CDNA4 adjacent-block `CBSZ`/`ABID` broadcasting
(clamping `1 << cbsz > 64 / M` to lanes `0..15`) in both Loose and
exact modes.
FP64 MFMA exact mode uses sequential RNE fused multiply-add, ignores guest `MODE`,
prioritizes `0 * Inf` (`0xfff8000000000000`) ahead of `NaN(C)`, and applies
`CBSZ` (`|A|, |B|, |C|`; e.g.
`v_mfma_f64_4x4x4_4b_f64` wave 1 lane 0 yields `0xc02f5485490e821b` at `cbsz=0`,
`0x40268d6532f05171` at `cbsz=1`, and `0xc020cea71cc4b49c` at `cbsz=4`) before
`BLGP` (`-A, -B, -C`; with `A = -2, B = -3, C = -5` MI350X returns `-29` at
`blgp=1` and `19` at `cbsz=1 blgp=1`), for all 64 `CBSZ`/`BLGP` combinations in
`bit_exact_strict`. `bit_exact_strict_with_fp_status` returns `UNSUPPORTED_FP_STATUS` on FP64 MFMA because CDNA4
DGEMM arithmetic exceptions have no `TRAPSTS` output on the matrix API.

MI350X `v_dot2_f32_f16` and `v_dot2c_f32_f16` (`_gfx950`, Wave32/Wave64) retain
fast pair-sum SIMD in Loose and use the 2-product 24-bit aligned
fixed-point dot with nearest-even normalization and canonical `-qNaN`
(`0xffc00000`) in `bit_exact_best_effort`, `bit_exact_strict`, and
`bit_exact_strict_with_fp_status` (preserving `TRAPSTS` in `bit_exact_strict_with_fp_status`),
independent of guest `MODE` and `CLAMP`.
MI300X and MI350X `v_mad_mix_f32`, `v_mad_mixlo_f16`, and `v_mad_mixhi_f16`
(`_gfx942` and `_gfx950`, Wave32/Wave64) retain the fast FP32-intermediate SIMD
path in Loose and route exact modes (including
`bit_exact_strict_with_fp_status`, leaving `trapsts` unchanged because
MI300X/MI350X `V_MAD_MIX_*` / `V_FMA_MIX_*` never raise `TRAPSTS`) to
single-rounded mixed FMA across guest rounding, independent input/output and
split `F16`/`F32` input denormal flushing (`m300_w3c` and `wave3c` 20-mode
sweeps), `DX10_CLAMP_OFF`, `FP16_OVFL`, and `MODE.IEEE=0/1` (preserving `sNaN`
on FP32 output under `IEEE=0` while quieting `sNaN` on FP16 output), rejecting
DPP flags.

### RDNA FP32 SQRT with DPP and RCP_IFLAG

Decoded `V_SQRT_F32` passes the DPP8 or DPP16 descriptor and original EXEC to the
Wave32 or Wave64 SQRT entry. In mode 3, only eligible destinations contribute causes.
A source in a disabled destination bank can still supply an enabled lane. For DPP16, an
inactive source with FI=0 and BC=0 preserves the old destination. With BC=1 it supplies
+0 before source modifiers. Destination values, sticky flags and MODE were checked on
gfx1010, gfx1036, gfx1100 and gfx1201, including VOP3-DPP on gfx1100 and gfx1201.

Native gfx1151 `V_SQRT_F32` results and TRAPSTS agree with the gfx1100 model,
including DPP8 and DPP16.

RDNA1/2 FP32 RCP_IFLAG uses the GFX10 export and preserves the GFX10 SDWA
numeric path. Native gfx1151 RCP_IFLAG agrees with the gfx1100 value and
status model. The direct ABI and decoded E32 and
mul:2 forms have native result/status witnesses on gfx1010, gfx1036, gfx1100
and gfx1201. The captured GFX10/11 instructions raise INT_DIV0 for signed
zeros and subnormals when DX10_CLAMP, CLAMP and encoded OMOD are clear.
GFX12 CLAMP also suppresses the cause. Decoded RDNA DPP8 and DPP16 pass the
original EXEC and the encoded route to the arithmetic entry. A DPP16 row or
bank can suppress a destination while its source still feeds another lane.
An unreadable source with BC clear suppresses the destination; BC set injects
zero, which can itself raise INT_DIV0. Empty EXEC preserves destination and status.

### RDNA SQRT_F16 and SQRT_F64

The scalar and vector TRANS numerical cores match native gfx1010, gfx1036,
gfx1100, gfx1151 and gfx1201 results at both wave widths. FP16 results preserve the unselected half, including on GFX10 SDWA
and GFX11/12 true16 forms. Mode 3 requires a status pointer. CDNA SQRT
retains its previous numerical, error and status policies.

A preserved positive subnormal raises INPUT_DENORM. Negative nonzero inputs
after sign modification and input flushing raise INVALID, as do signaling
NaNs. Finite positive inputs other than powers of four raise INEXACT. Both
formats obey their own FP16/64 denormal fields. Encoded CLAMP suppresses
all causes. GFX10/11 also suppress them under DX10 or encoded OMOD, even
when the effective OMOD is zero. GFX12 OMOD suppresses only INEXACT.

### RDNA FP64 reciprocal and reciprocal square root

The FP64 TRANS wave kernels implement RDNA RCP and RSQ at both wave widths.
A flushed or zero input raises FLOAT_DIV0. A preserved subnormal contributes
INPUT_DENORM, with INVALID taking priority for negative RSQ and signaling
NaN. RSQ raises INEXACT on finite positive inputs other than powers of four.
RCP reports overflow or underflow from its rounded approximation. The tests
check both words of the result, including cross-register aliases. At MODE
0xf0, RCP of the largest finite F64 returns 0x0004000000000001 and raises
UNDERFLOW and INEXACT. GFX10/11 DX10 or encoded OMOD suppresses all causes.
GFX12 OMOD suppresses UNDERFLOW and INEXACT while preserving range overflow.
CLAMP suppresses all causes. RDNA 3.5 inherits the CLAMP and OMOD rules
from gfx1100. The gfx1151 replay varies DX10_CLAMP with both instruction
modifiers clear.
GFX10 decoded Loose retains the inherited host model for RCP, RSQ and
SQRT. All three bit-exact policies use the RDNA TRANS core.

### RDNA ordinary reciprocal, inverse-root, logarithm and exponential

The F16/F32 forms of V_RCP, V_RSQ, V_LOG and V_EXP use the existing exact
numeric wave kernels on all five decoded RDNA profiles. GFX10 uses dedicated
entries for SDWA. GFX10/11 suppress causes under DX10 or encoded OMOD.
GFX12 OMOD retains opcode-specific domain and overflow causes. CLAMP
suppresses all causes. Reciprocal, inverse root and logarithm report
FLOAT_DIV0 for a pole. The corresponding RCP_IFLAG cause is INT_DIV0.
F16 honors the half denormal controls. These ordinary F32 instructions
always flush input subnormals. The scalar- and vector-destination forms on
GFX12 share the same per-input classifier for these four operations.

Mode 3 requires a writable status pointer for an active calculation.
Direct and encoded value and status witnesses cover gfx1010, gfx1036,
gfx1100 and gfx1201, including both wave widths and both sticky seeds for
the encoded forms. Encoded gfx1151 results agree with the gfx1100 model. CDNA
keeps its inherited numerical, status and error contracts.

## RDNA1 (`gfx1010`) FP32 MAC/MAD

RDNA1 (`gfx1010`) separately rounded FP32 MAC/MAD (`V_MAC_F32`, `V_MAC_LEGACY_F32`, `V_MAD_F32`,
`V_MAD_LEGACY_F32`, `V_MADAK_F32`, `V_MADMK_F32`) route to
`rj_internal_arith_v_mad_{f32,legacy_f32}_w{32,64}_gfx1010`, calibrated against RX 5700 XT (`gfx1010`)
IEEE=1, IEEE=0, and SDWA captures across scalar, AVX2, and AVX-512-v4. Mode 2
(`BIT_EXACT_STRICT`) enforces unconditional input, intermediate product, and output denormal
flushing with unbounded-exponent tininess (`0x3f7fffff * 0x00800000 -> +0.0` across all rounding
and denormal modes), guest FP32 directed rounding, legacy `0 * Inf = +0` / `0 * NaN = +0` after
input flush, IEEE=0 signaling-NaN pass-through vs IEEE=1 quieting, IEEE=0 active `OMOD` regardless
of guest `MODE.FP_DENORM_F32`, and `CLAMP` / `DX10_CLAMP_OFF`. Mode 3 preserves TRAPSTS,
Loose retains the existing approximate path, and CDNA1/CDNA2 unsuffixed
MAD entries remain unqualified for strict modes.

The 2026-12-03 RX 5700 XT probe (`probe4_rdna1_mad_interp.hip`, Probe 4A) additionally
distinguishes final-add flushing (`00800000 * 3f800000 + 80800001` produces negative zero) and
product rounding before the tininess decision (`3f7ffffe * 00800001` produces `00800000` under
RNE/RU and zero under RD/RTZ). These witnesses run in mode 2 on both wave sizes and CPU paths.

Follow-up: Loose still suppresses OMOD when guest output denormals are preserved,
even with IEEE clear. For example, `0.5 * 1 + 0` with `mul:2` returns `0.5`
in Loose, while the hardware and qualified model return `1.0`. This pre-existing
Loose discrepancy is retained here for a separate numerical correction.

## RDNA1 (gfx1010) and RDNA2 (gfx1030) VINTRP interpolation

RDNA1 (`gfx1010`, RX 5700 XT) `V_INTERP_P1_F32`/`V_INTERP_P2_F32` (`_gfx1010`),
RDNA2 (`gfx1030`, RX 6800 XT) `V_INTERP_P1_F32`/`V_INTERP_P2_F32` (`_gfx1030`),
and the shared `gfx10` stages `V_INTERP_MOV_F32`, `V_INTERP_P1LL_F16`,
`V_INTERP_P1LV_F16`, and `V_INTERP_P2_F16` (`_gfx10`, bit-identical across
RX 5700 XT `gfx1010` and RX 6800 XT `gfx1030`) are calibrated against hardware
the expanded `interp2.hip` captures retained in
`interp-gfx10-probe/hw-gfx1010.bin` and
`hw-gfx1030.bin`, with their `.in` operand files: 16 opcode/modifier variants,
256 iterations of 32 lanes, and 20 `HW_REG_MODE` configurations (`0x300`,
`0x301`, `0x302`, `0x303`, `0x330`, `0x331`, `0x332`, `0x333`, `0x3c0`,
`0x3c1`, `0x3c2`, `0x3c3`, `0x3f0`, `0x3f1`, `0x3f2`, `0x3f3`, `0x1f0`,
`0x2f0`, `0x0f0`, `0x000`), totaling 2,621,440 result words per GPU. These
numerical captures are separate from the later FP-status probes. The earlier
`interp.hip` probe used five MODE settings (`0xf0`, `0x00`, `0xf3`, `0x3c`,
`0x30`); the counts above refer to the expanded corpus.

Mode 2 succeeds across scalar, AVX2, and AVX-512. Gfx1030 FP32 P1/P2 reuse the fused FMA cause
classifier in mode 3, which requires valid status storage. CLAMP, encoded OMOD and DX10 suppress
causes. MOV, the FP16 stages and `_gfx1010` FP32 P1/P2 accept mode 3 and preserve status. The retained no-status hardware probe covers
Wave32 (64 MODE settings, seven inputs, three status seeds). The Dec 3 `rdna-full-silicon-audit-1203` probe5A adds
normal-input product underflow, add-only overflow, addend signaling NaN/denormal and Inf
cancellation, with arithmetic positive controls. Probe6C independently covers Wave64 partial EXEC
at lane 1 and lane 33, MODE `0x2f0`, initial status zero: P1/P2 leave status zero while MUL raises
INVALID for lane 33. This does not extend the Wave32 seeded sweep to every Wave64 configuration.
These probes record status; value checks use the separate numerical witnesses or exact arithmetic
expectations. `V_INTERP_P1_F32` and `V_INTERP_P2_F32` use fused FMA honoring guest
`MODE.FP_DENORM` on RDNA2 (`_gfx1030`) and unfused multiply-round-add with unconditional
input/product/sum denormal flushing (honoring `MODE.FP_ROUND` and `MODE.IEEE`) on RDNA1
(`_gfx1010`). `V_INTERP_P2_F16` uses mixed-FMA `A > B > C` NaN priority and the FP16 output
denormal flush threshold (`2^-14 - 2^-26` in RNE, `2^-14 - 2^-25` in RTP); `V_INTERP_MOV_F32`
copies the selected coefficient after ABS/NEG and preserves signaling NaN payloads.
Source sign modifiers apply to the LDS coefficient and implicit addend on both generations.
P2_F16 applies enabled OMOD to the selected half before CLAMP. On RDNA1, Loose retains fused arithmetic and,
like mode 2, applies OMOD whenever IEEE is clear, even when guest MODE requests preserved output
denormals. For example, at `MODE=0x0f0`, P1/P2 evaluating `2 * 1 + 0` with `mul:2` produce `4` in
both Loose and Strict. Unqualified `_gfx10` `V_INTERP_P1_F32`/`V_INTERP_P2_F32` remain
loose-only.

The RX 5700 XT capture `rdna-full-silicon-audit-1203/out4_gfx1010.txt`, probe4B,
qualifies product tininess after 24-bit rounding with an unbounded exponent:
`00800000 * 3f7fffff + 0` flushes to zero in all four rounding modes, while
`3f7ffffe * 00800001 + 0` reaches `00800000` only in RNE/RTP. Separate product
and final-add witnesses cover rounding and flush boundaries; CPU tests rotate
these hardware literals across both wave halves and sparse EXEC masks.

RX 6800 XT DOT2/DOT2C captures in `rdna-full-silicon-audit-1203/out3_gfx1030.txt`
confirm the `2^28 + 2^-28 - 2^28 -> 2^-28` residual. The decoded RDNA2 DOT2C
adapter narrows inline FP32 SRC0 constants into the low FP16 half (zero high
half); inline integers, literals, and SGPR packed words retain their bit pattern.
These are gfx1030 observations, not a shared architecture-wide DOT2 policy.

### Routed RDNA exponent and division instructions

| ISA | Native DPP8 and DPP16 arithmetic |
| --- | --- |
| RDNA1 and RDNA2 | VOP2 LDEXP_F16 |
| RDNA3, RDNA3.5 and RDNA4 | VOP2/VOP3 LDEXP_F16, VOP3 LDEXP_F32 and DIV_FIXUP_F16 |

The caller supplies the original source VGPRs and EXEC. The selected source
lane and the effective destination lanes control both output and exception
classification. The integer exponent and remaining FIXUP operands stay in their
destination lane and are read only in lanes that write; memory-wait prediction
uses the same lanes, so a lane that DPP16 skips with BOUND_CTRL clear neither
reads B or C nor writes D. The gfx11 route is shared with gfx115x. Native W32/W64
captures cover gfx1010, gfx1036, gfx1100, gfx1151 and gfx1201.

GFX10 SDWA LDEXP_F16 uses the register adapter for source byte selection and
sign extension and for destination placement (PRESERVE, PAD or SEXT).
The GFX10 exports accept RJ_INTERNAL_ARITH_ALU_SDWA for these normalized operands.
Numeric scaling and local status use the same raw modifier and guest MODE
rules as the ordinary GFX10 instruction.

### RDNA ordinary sine and cosine

F16 and F32 SIN/COS use a turn as the angle unit. Quarter turns produce exact
0 or ±1. A preserved F32 subnormal input to COS also produces an exact 1
with no cause. F16 COS raises INPUT_DENORM and INEXACT for the same class.
SIN can additionally raise UNDERFLOW. The GFX10/11 and GFX12 paths share
the integer numeric kernels and classify their published results. DX10 and
encoded OMOD mute every cause before GFX12. GFX12 OMOD preserves INVALID
and INPUT_DENORM. CLAMP mutes all causes. Hardware coverage includes
gfx1010, gfx1036, gfx1100 and gfx1201 at both widths. The gfx1151
[exception digests](tests/math/trig_test.cpp) use default instruction modifiers.

### RDNA TRIG_PREOP_F64

The FP64 operand contributes its 11 exponent bits from the high word. The
integer operand contributes its low five selector bits. All 65,536 combinations,
including infinity and NaN encodings, preserve the status word on gfx1010,
gfx1036, gfx1100 and gfx1201 with both wave widths. The gfx1151 replay
samples both widths and all four encodings. The captured table has
1,184 bits and a second bank for exponents from 1968. On GFX10 loose arithmetic
uses the inherited lookup and guest rounding. All three bit-exact modes use
the RDNA lookup and its fixed output scaling. RDNA3.5 shares the gfx1100 model.

The conversion review repair uses Probe 1A/1B/6D (2026-12-03,
`rdna-full-silicon-audit-1203/out1_gfx1010.txt` and `out1_gfx1030.txt`):
RDNA1/2 SDWA F16 narrowing precedes OMOD, including FP16_OVFL saturation;
PKRTZ ignores OMOD/CLAMP. Both Wave32/Wave64 APIs are tested against literal
narrowing results and preserve mode-2 status. CDNA1/2 callers are isolated
through `_gfx9` before this change; their inherited prescaling remains intact.
