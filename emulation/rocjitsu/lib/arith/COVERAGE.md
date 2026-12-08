# Coverage per architecture

Approximate coverage of distinct library operations used by Rocjitsu, with
default modifiers and FP mode (not the entire GPU ISA). GPU mnemonics that map
to the same operation count once: FMA, FMAC, FMAMK and FMAAK share one FMA entry.
These tables cover the matrix, FP, DOT and math families;
conversion and graphics operations are not included in these percentages.

## RDNA3

| Instructions | Loose | Bit-exact | FP status |
|---|---:|---:|---:|
| Matrix (WMMA) | 100% | 100% | N/A |
| FP arithmetic | 100% | 92% | 8% |
| Math (RCP, RSQ, SQRT, etc.) | 100% | 93% | 7% |
| Dot products | 100% | 100% | 0% |

## RDNA4

| Instructions | Loose | Bit-exact | FP status |
|---|---:|---:|---:|
| Matrix (WMMA, SWMMAC) | 100% | 100% | N/A |
| FP arithmetic | 100% | 94% | 20% |
| Math (RCP, RSQ, SQRT, etc.) | 100% | 93% | 20% |
| Dot products | 100% | 100% | 50% |

Percentages are rounded to the nearest 10%, or nearest 1% below 10% and above 90%.
Bit-exact coverage excludes loose fallbacks. FP status measures bit-exact
execution with reporting, counting only instructions that can produce FP status;
N/A means none in that family do. Support for nondefault modifiers and FP modes
varies by instruction.

## FP arithmetic and DOT counts

These counts group the APIs called by generated handlers by library operation, combining
Wave32/Wave64 and encoding variants. Bit-exact means `bit_exact_strict` succeeds with default
controls. FP status counts only APIs with a `trapsts` or `excp_flag_user` output;
`bit_exact_strict_with_fp_status` succeeding on an API without that output is not FP-status coverage.

| Architecture/family | Bit-exact mnemonics | FP-status mnemonics |
|---|---:|---:|
| RDNA3 FP | 57/62 | 5/59 |
| RDNA4 FP | 73/78 | 12/75 |
| RDNA3 DOT | 8/8 | 0/4 |
| RDNA4 DOT | 12/12 | 2/4 |

The RDNA3 FP-status count includes `DIV_FIXUP_F32/F64` and all three mixed FMA results,
which preserve status. RDNA4 adds `DIV_FIXUP_F16`, `DIV_FMAS_F32/F64`, `FMA_F16`, `MUL_F32`,
`PK_FMA_F16`, and `PK_FMAC_F16`. `DIV_SCALE_F32/F64` and `FMA_DX9_ZERO_F32`
have no FP-status output and are excluded from these denominators. Conversions and
`PACK_B32_F16` are outside these counts; see [RDNA conversion and pack status](#rdna-conversion-and-pack-status).

FP64 ADD/MUL/FMA, TRUNC/CEIL/RNDNE/FLOOR, FRACT, FREXP_MANT and FREXP_EXP, the FP16/FP32
FRACT forms and VINTERP accept `bit_exact_strict` on RDNA3 and RDNA4 since the gfx1100 and gfx1201
captures match their single numeric model; Compatibility resolves to `bit_exact_strict` for them.
The RDNA FP16/FP32/FP64 and normalized/packed/byte conversions and PACK_B32_F16 also accept
`bit_exact_strict`; their status contract is described below. The CDNA3 (`_gfx942`) and CDNA4
(`_gfx950`) FP64 ADD/MUL/FMA/FMAC and TRUNC/CEIL/RNDNE/FLOOR/FRACT/FREXP_MANT (plus CDNA4
`FREXP_EXP_I32_F64`), conversion
(excluding SDWA F16 prescaling), PACK_B32_F16 and unmodified CVT_PKACCUM_U8_F32 entry points
likewise accept `bit_exact_strict` and resolve Compatibility to `bit_exact_strict` against MI300X and MI350X captures.
The gfx1250 (`_gfx1250`) entry points of the shared conversion, PACK and FP64 kernels, and the
RDNA1/2 (`_gfx10`) FP64 arithmetic entry points, stay loose-only until their captures are
reviewed per instruction.

RDNA3.5 (gfx1150/gfx1151) arithmetic, rounding, transcendentals, division helpers,
packed FP16 binary operations, DX9 multiply/FMA, MULLIT, and VOPD dual FP32 slots
share RDNA3's unsuffixed exact entry points (mode 2). Comparison, conversion,
VINTERP, mixed/native-half/packed FMA, DOT, and SALU qualification are a separate
change; this reroute alone does not qualify every RDNA3.5 FP instruction.
Compatibility ordinary FP32 ADD/SUB/SUBREV/MUL/FMA and VOPD ADD/SUB/SUBREV/MUL/
FMAC/FMAAK/FMAMK retain the gfx1150 status wrappers, including DX10_CLAMP
suppression. Ordinary FMAC/literal FMA and VOPD DX9 MUL keep their shared numeric
routes; the legacy gfx1150 DX9 wrapper changes numerics without adding status. Mode 2 uses the shared numeric path. This
assumes gfx1150/gfx1151 match gfx1100; replay against gfx1100 captures does not
constitute native RDNA3.5 hardware qualification. The old emitters' 42 unreachable RDNA3.5 SDWA branches disappear
as a consequence of selecting the shared emitters; no separate SDWA cleanup is
included beyond that routing consequence.

FP16 ADD/SUB/SUBREV/MUL, MULLIT and the RDNA4 V_S_EXP_F16/V_S_LOG_F16 carry their hardware
rules (first-source NaN priority, FP16 rounding before OMOD, the RDNA3 signaling-NaN and OMOD
gates, MULLIT's operand substitution before an exact multiply) on the exact path, so they
accept mode 2 on RDNA3, RDNA3.5, and RDNA4 and Compatibility resolves to mode 2. Loose keeps its
approximations and may differ from hardware on NaN selection and OMOD overflow. The gfx1250
(`_gfx1250`) and RDNA2 (`_gfx10`) FP16 arithmetic entries and the gfx1250 MULLIT entry run the
same rules in Compatibility but stay loose-only until their captures are reviewed.

For DOT, integer instructions and FP8/BF8 DOT4 have no FP-status output and are
excluded. RDNA4 FP32-output `DOT2_F32_F16/BF16` accepts `bit_exact_strict_with_fp_status` and leaves flags
unchanged, matching its documented gfx1201 behavior; true16-output DOT2 rejects
`bit_exact_strict_with_fp_status`. The 50% figure describes these two supported contracts out of four,
not the ability to raise a flag on half of all DOT mnemonics.

## CDNA and gfx1250

gfx1250 FP32 ADD/SUB/SUBREV use their `_gfx1250` entry points with no
Compatibility FP causes. MUL retains inherited input-denormal/range reporting
without adding gfx12 INVALID causes; OMOD retains its legacy cause suppression.
Both explicit strict modes remain unqualified for these operations.

gfx950 unscaled OCP FP8/BF8 widening (`v_cvt_{f32,pk_f32}_{fp8,bf8}_gfx950`),
narrowing (`v_cvt_{pk,sr}_{fp8,bf8}_f32_gfx950`), and BF16/FP16 conversion
(`v_cvt_f32_bf16_gfx950`, `v_cvt_{pk,sr}_{bf16,f16}_f32_gfx950`) entry points
are calibrated against MI350X hardware captures and accept `bit_exact_strict`; gfx950
VALU FP16/FP32/FP64/packed arithmetic, rounding, exponent/mantissa, half MAD/MAC
(including literal `FMAAK`/`FMAMK`/`MADAK`/`MADMK` and `FREXP_EXP_I32_F64`),
and `TRIG_PREOP_F64` (`_gfx950`, plus the VOP3/register FP32/FP16 FMA/binary/
exponent bindings on `cdna4`) are likewise calibrated against MI350X captures in
Compatibility and `bit_exact_strict` (unbounded-exponent FP16 tininess, IEEE-gated sNaN
preservation, negative quiet NaN on invalid FP16 operations, two-step flushed
half MAD/MAC, `[31:16]` preservation on `V_FMA_F16`/`V_MAD_F16` vs zero-extension
on `V_FMA_LEGACY_F16`/`V_MAD_LEGACY_F16`/`V_MAC_F16`/`V_MADMK_F16`/`V_MADAK_F16`,
and the 1184-bit `TRIG_PREOP`
table; `v_trig_preop_f64_gfx950` accepts `bit_exact_strict_with_fp_status` in both the C API and decoded VM
leaving `TRAPSTS` unchanged, and `v_mad{,_legacy}_f16_gfx950` accept `bit_exact_strict_with_fp_status` in the
direct C API while decoded `V_MAD_F16`/`V_MAD_LEGACY_F16`/`V_MAC_F16`/`V_MADMK_F16`/
`V_MADAK_F16` still report `UnsupportedOperandValue`, with the remaining VALU FP
operations and uncaptured DPP/SDWA still rejected in `bit_exact_strict_with_fp_status` / strict modes); gfx950 signed-byte dense MFMA and
sparse SMFMAC entry points saturate signed accumulation per hardware pass under
`RJ_ARITH_FP16_OVFL` and ignore `CBSZ`/`ABID`/`BLGP` on single-batch dense forms
while unsuffixed shared forms preserve gfx942 behavior.

gfx950 FP16 SFU (`v_{rcp,rsq,sqrt,exp,log,sin,cos}_f16_gfx950`), FP32 SFU
(`v_{rcp,rcp_iflag,rsq,sqrt,exp,log,sin,cos}_f32_gfx950`), FP64 TRANS
(`v_{rcp,rsq,sqrt}_f64_gfx950`), and IEEE division helpers
(`v_div_scale_{f32,f64}_gfx950`, `v_div_fmas_{f32,f64}_gfx950`, and
`v_div_fixup_{f16,legacy_f16,f32,f64}_gfx950`) are calibrated against MI350X
hardware captures and accept `bit_exact_strict` across register, non-`row_newbcast`
`DPP16`, and non-prescaled `SDWA` encodings (plus active register `OMOD` on
`v_{rcp,exp}_f32_gfx950`, active `SDWA` `OMOD` with preserved FP32 subnormals on `v_{rcp,rsq}_f32_gfx950`, and
`bit_exact_strict_with_fp_status` on unmodified `DIV_SCALE`, which has no architectural FP-status output),
while legacy `V_{EXP,LOG}_LEGACY_F32`, `DIV_SCALE` `OMOD`/`CLAMP`,
`row_newbcast` `DPP16`, and uncaptured effective `OMOD` paths remain rejected
in `bit_exact_strict`.

### Matrix instructions

CDNA matrix support covers twenty dense and twelve sparse gfx942 MFMA/SMFMAC
forms (FP16/BF16, dense XF32, and FNUZ FP8/BF8), fourteen dense and eight sparse
gfx950 half-input forms plus eight dense and twelve sparse OCP FP8/BF8 forms,
and five gfx1250 half-input WMMA forms plus sixteen FP8/BF8 K64/K128 forms.
gfx942 FP8/BF8 uses FNUZ; gfx950 and gfx1250 use OCP.
All have scalar, AVX2 and AVX-512-v4 approximate implementations. Loose and
Compatibility retain those paths. The twenty dense gfx942 MFMA forms (with
default CBSZ/ABID/BLGP controls) and the twelve sparse gfx942 `V_SMFMAC_F32_*`
forms (across all CBSZ/ABID metadata selectors) support the integer empirical
model contributed in #14809 for both `FP16_OVFL` clear and set (flushing NaN to
+0.0 and clamping +-Inf to +-MAX_FLOAT after each internal K-step). Exact modes
use that model; `bit_exact_best_effort` falls back outside its qualified controls.
All-negative-zero sums (+0), negative subnormal underflow to +0, subnormal C
preservation, XF32 NaNs with payload only in bits 12:0 (truncating to infinity),
BF16 2^128 product overflow, and subnormal BF16 product outputs and ties are all
MI300X hardware-captured. This qualification does not extend to gfx950
dense/sparse half and fixed-FP8 forms or gfx1250, whose strict modes remain
unsupported. On gfx950, the four mixed-format MXFP matrix instructions
(`V_MFMA_F32_{16X16X128,32X32X64}_F8F6F4` and
`V_MFMA_SCALE_F32_{16X16X128,32X32X64}_F8F6F4`) support MI350X-calibrated
`bit_exact_strict` and `bit_exact_strict_with_fp_status` across all 25 `(FP8, BF8, FP6, BF6, FP4)` format pairs,
scale byte selectors and `FP16_OVFL` states when `NEG_C`/`ABS_C` C modifiers are
clear (13-bit chunk alignment, 16-product passes when an 8-bit input is present
and 32-product passes for subbyte pairs, `ce < te - 25` far-C drop, canonical
`0xffc00000` NaN under `FP16_OVFL=0`, and per-pass NaN-to-+0.0 flush / +-Inf
clamp to +-MAX_FLOAT when `FP16_OVFL=1`), while Compatibility and Loose retain
their fast SIMD/scalar paths.
Comparison and register-routing instructions also use rj-arith. Other families
are migrating independently; an entry point's header documents its supported
semantics and controls.

### Scaled low-precision conversions

All 49 CDNA4 (`_gfx950`) `V_CVT_SCALEF32_*` instructions (short and wide `PK32`
widening from FP8/BF8/FP6/BF6/FP4 to F32/F16/BF16, plus short and wide
`PK`/`2XPK16`/`PK32`/`SR` narrowing to FP8/BF8/FP6/BF6/FP4) are calibrated
against MI350X hardware captures across scalar, AVX2 and AVX-512-v4, accept
explicit strict modes (no FP status output; Compatibility resolves to `bit_exact_strict`),
and honor guest denormal flushing (`FP_FLUSH_OUTPUT_DENORMALS` on widening and
`FP_FLUSH_INPUT_DENORMALS` on narrowing). The gfx1250 (`_gfx1250`) E8M0 scaled
`PK8`/`PK16` entry points remain loose-only.

### Floating-point selection

CDNA3/4 legacy MIN/MAX and MIN3/MAX3/MED3 support FP16/FP32, with binary
FP64 MIN/MAX as well: CDNA3 (`_gfx942`) uses second-NaN priority and equates
signed zeros in MED3's largest-source match, while CDNA4 (`_gfx950`) uses
first-NaN priority on F16/packed-F16 MIN/MAX and F16/F32 MIN3/MAX3/MED3 and
orders `-0.0 < +0.0` in MED3, calibrated against MI350X captures. gfx950 also
has propagating FP32 MINIMUM3/MAXIMUM3 and MI350X-calibrated packed FP16
MINIMUM3/MAXIMUM3 (`_gfx950`, preserving quieted first-NaN payloads and
selected denormals). gfx1250 supports numeric and propagating binary/ternary
selection, including packed FP16 forms. Loose and Compatibility retain their
respective numerical and output-control policies, with scalar, AVX2 and AVX-512
paths.

Gfx1250 binary FP32 selection uses `_gfx1250` entry points to preserve its
numeric-only Compatibility policy separately from gfx12's reporting policy.
FP-status reporting is not implemented for these CDNA selection entry points, so
explicit `bit_exact_strict_with_fp_status` stops execution. `bit_exact_strict` also rejects effective OMOD scaling on
gfx950 propagating FP32 ternary selection. Selected NaN inputs are also rejected
for gfx1250 packed FP16 MINIMUM3/MAXIMUM3 and gfx1250 packed FP16
MINIMUM/MAXIMUM, pending target qualification. Rejection leaves
the destination unchanged; Compatibility continues to support these cases.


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

## Comparison Compatibility ownership

Gfx12 signaling FP comparisons classify Compatibility causes inside rj-arith,
including the inherited whole-wave nonfinite gate. The VM owns operand views,
VCC/EXEC writes and trap delivery. Ordinary Compatibility comparisons remain
numeric-only; explicit reporting qualification is unchanged. Gfx1010/gfx1030
FP16/FP32/FP64 comparisons classify their Compatibility CLAMP signaling
inside rj-arith. The VM owns VCC/EXEC publication and trap delivery.

Gfx1150 floating relational predicates retain their `_gfx1150` wrappers.
Compatibility reports DX10_CLAMP-gated INVALID and reads constant-predicate inputs
when needed for that status. DPP masks constrain operand reads and scoreboard
dependencies. Mode 2 forwards to the shared RDNA3 scalar/AVX2/AVX-512 comparator
without status reporting. RDNA3 equivalence is assumed for gfx1150/gfx1151;
validation against gfx1100 captures is not native RDNA3.5 qualification.
Strict FP-status mode (mode 3) remains unsupported.

Gfx950 (MI350X) FP16/FP32/FP64 comparisons (`V_CMP_*` and `V_CMPX_*`, including
`F`/`TRU`, VOP3 `CLAMP`, and SDWA) are empirically calibrated across all 16
predicates in both numeric and `TRAPSTS` reporting modes (`BitExactStrictWithFpStatus`
and `Compatibility`). Guest `MODE.DX10_CLAMP == 1` suppresses `TRAPSTS` causes
(captured on MI350X at `MODE = 0x3f0` with `IEEE = 1`; `0x1f0` with `IEEE = 0`
follows the same `DX10_CLAMP` gate pending a dedicated `0x1f0` capture);
`MODE.DX10_CLAMP == 0` (`RJ_ARITH_FP_DX10_CLAMP_OFF`) accumulates `INVALID`
(signaling NaNs, or any NaN with `CLAMP`) and `INPUT_DENORM` (unflushed finite
subnormal pairs, suppressed when paired with `±Inf` or `NaN`).

## RDNA integer-to-float conversions and mixed FMA controls

On gfx1010, gfx1036 and gfx1100, I/U32 to FP32 can raise INEXACT. I/U16
to FP16 can raise INEXACT and OVERFLOW. Both widths suppress all causes when
DX10_CLAMP is set, CLAMP is encoded, or the encoded OMOD is nonzero. The numeric
path still uses the effective OMOD. The decoded bridge selects the destination
rounding field. The new RDNA1–3.5 reporting exports accumulate into a supplied
Compatibility status pointer and accept null for numeric-only Compatibility.
The gfx10 integer-to-half SDWA form retains its separate qualification gate.

The gfx1010/gfx1036 mixed FMA bridge selects input denormal mode separately for
each FP16 or FP32 operand. A half destination selects the FP16 output denormal
and rounding fields. A word destination selects the FP32 fields.

## RDNA conversion and pack status

These rules cover the unsuffixed RDNA3 exports, which RDNA3.5 also calls, the `_gfx12` RDNA4
exports and the `_gfx10` RDNA1/2 exports. Explicit `bit_exact_strict_with_fp_status` needs
status storage when EXEC is nonempty. Compatibility accumulates into supplied storage and
computes only the numeric result when the pointer is null. Before gfx12, causes require
DX10_CLAMP_OFF; conversions also suppress them for an encoded OMOD.

- F16/F32 and F32/F64 conversions report INVALID for a signaling NaN and INPUT_DENORM for an
  unflushed subnormal. Narrowing adds OVERFLOW, UNDERFLOW and INEXACT. CLAMP suppresses these
  causes, and RDNA4 OMOD keeps only OVERFLOW of the rounding causes.
- FP16, FP32 and FP64 truncation to integers reports INVALID for NaN or out-of-range inputs
  and INPUT_DENORM. CLAMP without OMOD adds INEXACT for a discarded fraction, including the
  GFX10 SDWA encodings whose CLAMP/OMOD the decoder forwards (gfx1010, MODE 0xf0).
- Unary NORM_I16/U16_F16, PACK_B32_F16 and the RDNA4 FP8/BF8 PK/SR narrowing report INVALID
  and INPUT_DENORM. CLAMP suppresses the unary normalization and PACK_B32_F16 causes on every
  target; a nonzero OMOD suppresses the unary normalization causes only before gfx12. PACK
  CLAMP also clamps each half to [0,1].
- I32/U32 to FP64, FLOOR/NEAREST I32_F32, packed normalized conversions, PK_RTZ_F16_F32,
  PK_I16/U16_F32 and PK_U8_F32 accept explicit reporting and leave status unchanged.

The `_gfx10` F32-to-F16 SDWA form with an effective OMOD returns UNSUPPORTED_SEMANTICS in
explicit `bit_exact_strict` and `bit_exact_strict_with_fp_status`; its rounding/OMOD order is
not qualified. Unscaled SDWA, Compatibility and Loose are unchanged.
The RDNA1/2 PK_U8_F32 DPP extension stays loose-only. The `_gfx1250` conversion and PACK exports
keep their previous qualification and do not report RDNA4 causes in Compatibility.
Replay against gfx1100 does not qualify RDNA3.5 natively.

## Scalar floating point

gfx12 scalar arithmetic, comparisons, rounding and conversions use rj-arith in
every semantics, including Compatibility. Compatibility retains the inherited
scalar FP-status model. The seven unary gfx12 conversions accumulate the same causes in
`bit_exact_strict_with_fp_status`. Integer destinations suppress fractional INEXACT.
Scalar comparisons and rounding also support explicit reporting.
The VM owns SGPR/SCC writes and trap delivery. gfx1150 and gfx1250 use the
architecture-specific library policies documented below.

## Older native FP16 FMA

Gfx908/gfx90a native and legacy FMA and gfx908 fused MAC, plus gfx1010/gfx1030
FMA/FMAC and literal FMA, use the inherited gfx11 numeric model in
Compatibility and the existing scalar/AVX2/AVX-512 paths. Source/destination
half selection, partial EXEC, guest rounding/denormals, IEEE NaN quieting and
round-before-OMOD remain profile-specific bindings. They do not gain new
empirical qualification or FP-status reporting; active explicit strict decoded
requests are rejected. Loose and allow-Loose remain supported. Gfx1150 instead
shares the unsuffixed RDNA 3 exact-capable path (mode 2) on the basis of ISA
identity with gfx1100 captures.

Gfx90a separately rounded MAD/MAC uses its own rj-arith model, described below;
it is not folded into native FMA. Packed/mixed half arithmetic is also migrated.
Graphics still has live legacy users; decoded division uses rj-arith.

## gfx908 FP16 MAD

Ordinary/legacy MAD and literal MADMK/MADAK on gfx908 and CDNA3 reuse the rounded
FP32-intermediate half-MAD model, including scalar/AVX2/AVX-512 dispatch,
source/destination halves, output modifiers, FP16_OVFL, aliases and partial EXEC.
This inherited approximation supports Compatibility/Loose/`bit_exact_best_effort`, not
explicit bit-exact or FP-status semantics. Gfx90a's separately rounded half
MAD/MAC remains a different model and is not enabled through these entry points.

### gfx90a half MAD/MAC Compatibility

MAD/MAD_LEGACY, MAC and literal MADMK/MADAK use the inherited two-half-rounding
model in Compatibility, sharing existing scalar/AVX2/AVX-512 half MUL and ADD.
Loose uses FP32-intermediate MAD. Guest rounding, forced intermediate flushing,
IEEE NaN quieting, FP16_OVFL and final output modifiers are retained. This is
software-model reuse, not new empirical qualification; strict modes reject and
FP status is unchanged. The native half FMA migration is independent.

## Older-profile integer dot products

Rocjitsu routes the integer DOT2/DOT4/DOT8 forms present on gfx908, gfx90a,
gfx1030 and gfx1150 through the existing scalar, AVX2 and AVX-512-v4 backends.
This includes the old-destination DOTC forms where present, half selectors,
signedness and saturation. Gfx1010 has no such integer-dot instructions.
Floating-point DOT2 forms migrate as described below.

## Older host-model floating dots

gfx908, gfx90a and gfx1030 FP16-input FP32-output DOT2/DOT2C use the same
pair-sum-then-accumulate model as gfx942, including packed source selectors,
modifiers, destination overlap and partial EXEC. Compatibility and Loose use
the existing scalar, AVX2 and AVX-512-v4 implementations; strict bit-exact modes
remain unsupported. This transfers the inherited software model without new
empirical qualification. gfx1150 uses the distinct model described below.
The superseded HostF32 packed-dot and accumulating emitters have no remaining
production users and are removed.

## gfx1150 floating dots

FP16/BF16 DOT2 with FP32 or true16 output and the FP16 DOT2ACC share the
unsuffixed RDNA 3 arithmetic in both waves, accepting Loose, Compatibility, and
strict bit-exact numeric mode (mode 2) on the basis of ISA identity with gfx1100
captures. Guest rounding/denormal controls remain ignored; FP16 overflow, inline
replication, modifiers, selected C/D halves and DPP continue through the shared
adapters. Strict FP-status reporting (mode 3) remains unsupported.

The old true16-dot emitter loses its last production users and is deleted.
Its semantic classes now route directly to the shared library binding, along
with the migrated HostF32 packed and accumulating forms on CDNA1/2 and RDNA2.

## gfx1251 packed U64

The three packed U64 forms (ADD_NC, SUB_NC, LSHL_ADD) use scalar, AVX2 and
AVX-512 paths for all semantics. ADD/SUB include independent half-element
negation and mathematical U64 saturation. LSHL_ADD retains the inherited
active count range0..4, checked before writes by Rocjitsu; no expanded hardware
claim is made for other counts. Scalar carriers replicate the appropriate
U64 data or U32 count. Existing decoder and simulator coverage is retained.
## gfx1150 scalar floating point

The RDNA 3.5 ISA, [section 6.8, SALU Floating Point](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content),
describes the scalar instructions and their relationship to VALU operations.
The paired scalar/VALU regression for signaling NaNs and subnormals under
matching MODE settings remains a separate test follow-up.

All 58 scalar FP forms used by Rocjitsu support Loose, Compatibility, and strict
bit-exact numeric mode (mode 2, `RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT`).
Compatibility preserves the inherited software model, including guest rounding,
IEEE-dependent NaNs and FP status; strict FP-status mode (mode 3) remains
unsupported on the 30 gfx1150-specific arithmetic, selection, rounding and
conversion entry points, while comparisons share the existing raw-bit predicates.
Scalar operations have one SGPR value per operand, so there is no lane-vector
SIMD backend to select.
### gfx908 floating comparisons

All FP16/FP32/FP64 relational CMP/CMPX forms, including F/TRU, use shared
scalar, AVX2 and AVX-512 numeric predicates. Wave64-only gfx908 APIs preserve
Compatibility's CLAMP-only INVALID classification, including quiet NaNs and
constant predicates. Loose and numeric-only modes leave status untouched;
`bit_exact_strict_with_fp_status` remains unsupported. This carries the existing emulator model without
claiming new empirical qualification. Other older profiles migrate separately.
### gfx90a floating comparisons

FP16/FP32/FP64 relational CMP/CMPX, including F/TRU, use the existing shared
comparison APIs and scalar, AVX2 and AVX-512 backends. Compatibility carries
raw ordering, guest input flushing and the existing absence of FP-status
reporting; CLAMP does not add a classifier on this target. `bit_exact_strict_with_fp_status` remains
unsupported. The VM owns explicit SGPR/VCC and EXEC commits, including both
mask writes for CMPX. This migration does not newly qualify a numerical model.

## Older-target FP16 arithmetic

gfx908/gfx90a ADD/SUB/SUBREV/MUL/LDEXP use the shared CDNA
half-arithmetic backends. Compatibility retains destination-rounding tininess,
unconditional signaling-NaN quieting and guest rounding/denormal/overflow
controls. gfx908/gfx90a SDWA scales before rounding; ordinary forms round
before OMOD. These targets introduce no FP-status reporting for these operations.
gfx1150 shares RDNA 3's unsuffixed exact-capable FP16 arithmetic and LDEXP entry
points (mode 2).

gfx1010/gfx1030 ADD/SUB/SUBREV/MUL use explicit model variants; LDEXP reuses
the gfx942 variant. gfx1010 retains encoded-result tininess and quiets input
signaling NaNs; gfx1030 retains the gfx11 numeric model. Compatibility reports
the inherited TRAPSTS causes for gfx1010 ADD and all four gfx1030 binary
operations. Those calls require a valid status pointer; Loose leaves it unused.

All these migrations include VOP2/VOP3, DPP/SDWA, selected halves, destination
preservation and aliases where supported. Scalar, AVX2 and AVX-512 numeric
paths are shared. Loose keeps its established arithmetic freedoms. Strict modes
remain unsupported for the older CDNA and RDNA1/2 models in this section;
gfx1150 mode 2 uses the RDNA3 model under the equivalence assumption above. Operand staging
and destination-byte placement remain in the VM; retired VM classifiers and
SDWA arithmetic adapters are removed, while helpers with remaining users stay.

### Older-target half selection

Gfx908/gfx90a MIN/MAX/MIN3/MAX3/MED3 reuse the existing CDNA selection model;
gfx1010/gfx1030/gfx1150 reuse Radeon NaN priority and median zero ordering.
Gfx1150 also routes MINMAX/MAXMIN and shares the unsuffixed RDNA 3 exact-capable
path (mode 2). Compatibility, Loose and allow-Loose use scalar/AVX2/AVX-512
kernels with decoded half selection, aliases and EXEC. SDWA retains
rounded-result scaling and byte placement. Older gfx908/gfx90a/gfx1010/gfx1030
migrations add no target empirical qualification or FP status; strict decoded
requests reject on those targets.

## Legacy selection SDWA output

Unpacked legacy MIN/MAX FP16/FP32, unsuffixed and gfx942, accept `ALU_SDWA`
for inherited scaling of the rounded result and subsequent clamp. Scalar, AVX2
and AVX-512 preserve guest rounding, selected halves, aliases and EXEC. Numerical
policy lives in the library; byte placement and observations remain in the VM.
Ordinary selection and its FP-status/qualification behavior are unchanged.

## BF16 SDWA widening

BF16-to-FP32 widening accepts `CVT_SDWA` for inherited output scaling and
clamp, including normalization of tiny inputs before scaling. Scalar, AVX2 and
AVX-512 share this model. Compatibility, Loose and `bit_exact_best_effort` support it; `bit_exact_strict` and `bit_exact_strict_with_fp_status` reject this unqualified encoding policy. Ordinary widening
retains its existing qualification. The VM stages inputs and places output bytes.

Unsuffixed packed RTZ conversion also accepts `CVT_SDWA`. It finalizes already-
rounded halves and applies inherited clamp without multiplying again; scalar,
AVX2 and AVX-512 share the finalizer. The gfx12 API keeps rejecting this selector.

### gfx10 native floating comparisons

FP32/FP64 relational CMP/CMPX, including F/TRU, use the library on gfx1010
and gfx1030 for both waves. Shared gfx908/gfx10 status composition preserves
Compatibility's CLAMP-only INVALID policy. F/T predicates retain strict
FP-status support for this simple classification; other predicates still reject
that mode. Loose skips reporting. Scalar, AVX2 and AVX-512 paths remain wide.

Gfx1010/gfx1030 FP16 relational comparisons now use the same shared CLAMP-only
Compatibility status composition as native precisions, on both wave sizes.
The VM preserves ignored VOP3 OPSEL and normalized SDWA source halves. F/T
predicates, including CMPX F/T, accept strict FP-status mode; other predicates
reject it. Gfx1150 retains its Compatibility signaling wrapper around the
unsuffixed RDNA3 numeric comparator, as described above.

## Older Radeon FP64 arithmetic

Rocjitsu uses rj-arith for ADD, MUL, FMA and LDEXP on gfx1010 and gfx1030,
for both wave widths. These bindings retain the inherited guest
rounding, denormal, NaN and output-modifier policies. gfx1030 FMA keeps its
existing Radeon model; the other bindings reuse the CDNA-named entry points
because their preexisting numerical models agree. This reuse does not establish
new hardware bit-exact qualification. Compatibility and Loose support these
bindings, with scalar, AVX2 and AVX-512-v4 paths. gfx1150 instead shares
RDNA 3's unsuffixed exact-capable FP64 arithmetic, division, rounding,
transcendental, and `TRIG_PREOP` entry points (mode 2).

## gfx1251 packed FP64

ADD/MUL/FMA and MIN_NUM/MAX_NUM use the inherited MODE-aware model in
Compatibility, Loose and allowed-fallback semantics. Their arithmetic reuses
existing scalar/AVX2/v4 FP64 paths; packed selection fixups and masked stores
are also SIMD. Directed AVX2 arithmetic uses its inherited integer fallback.
Strict numeric and required FP-status semantics remain unsupported. All float
values, per-element signs, CLAMP, scalar carriers, EXEC and overlap are supported.
This is inherited behavior, not new empirical hardware qualification.

## gfx908 and gfx90a integer matrix instructions

Each target's five signed-byte MFMA forms have scalar, AVX2 and AVX-512-v4
implementations. All semantics use wrapping integer arithmetic and ignore FP
controls. gfx90a retains its adjacent M-lane A broadcasts; gfx908 retains the
inherited full-wave mapping. The target suffix also distinguishes the ignored
FP16_OVFL control from the newer MFMA saturation contract. This migration does
not qualify the older targets' floating-point MFMA models.

## gfx90a FP64 MFMA

Both gfx90a FP64 MFMA instructions use the existing two dense FP64 library
operations, with scalar, AVX2 and AVX-512 implementations. Loose, `bit_exact_best_effort`
and Compatibility are supported; strict bit-exact modes remain unsupported.
The binding ignores BLGP on gfx90a instead of forwarding the newer targets'
sign controls. EXEC and guest FP controls do not affect this inherited model.
Compatibility retains legacy FP32 widening for inline accumulators.

## gfx1150 dense WMMA

All six gfx1150 dense WMMA forms, in Wave32 and Wave64, use the existing gfx11
library operations: FP16/BF16 factors with FP32 or packed output, and IU8/IU4
factors with INT32 output. Compatibility retains the legacy ordered DOT2 model
and packed narrowing, or integer group saturation. Loose uses the existing
faster arithmetic. The gfx1150 binding preserves its operand-tuple remapping.
This reuses the inherited gfx11 model; it is not a new gfx1150 hardware
qualification. Existing scalar, AVX2 and applicable AVX-512 paths are shared.
Integer gfx11 WMMA also uses the shared AVX-512 VNNI kernel at the Zen4 CPU
level, in both wave sizes and with staged saturation.

## gfx1251 FP64 WMMA

The Wave32 FP64 WMMA instruction uses the library's shared dense FP64 scalar,
AVX2 and AVX-512-v4 kernels. Compatibility and Loose retain the inherited fixed
nearest-even fused arithmetic with preserved subnormals; guest FP controls do
not alter it. Explicit strict modes remain unsupported pending qualification.
The decoder still requires a complete Wave32 EXEC and validates tuples before
operand reads. The whole-tile library API has no EXEC parameter.

## gfx908 and gfx90a FP32 matrix instructions

The five FP32-input MFMA forms on each older CDNA target use rj-arith in
Loose, `bit_exact_best_effort` and Compatibility semantics, with scalar, AVX2 and
AVX-512-v4 paths. `bit_exact_strict` and `bit_exact_strict_with_fp_status` are not qualified. gfx90a retains
its adjacent-block A broadcasts and independent guest input/output denormal
controls; gfx908 retains full-wave broadcasts and preserves denormals.
Both ignore overflow saturation. This does not qualify their FP16/BF16 or
FP64 forms, which remain separate instruction families.

## gfx12 dual MUL FP status

Gfx12 dual MUL Compatibility classification is library-owned and retains the
legacy FMA-style guest-policy model, including input-denormal causes beside
NaNs. Other dual operations retain their existing Compatibility policy. This
ownership change does not expand qualification for the strict bit-exact modes.

## Older ordinary FP32 binary arithmetic

ADD, SUB, SUBREV and MUL on gfx90a/gfx1010/gfx1030 use the existing numerical
models and scalar/AVX2 backends; Compatibility also uses the existing AVX-512
paths where eligible. Loose retains the AVX2 arithmetic path. Compatibility retains
the inherited MUL exception classifier; its qualification is separate from explicit FP-status
semantics. SDWA retains output scaling, clamp and destination-byte placement.
DPP can suppress all stores while Compatibility MUL still accumulates its
execution-participating causes. Gfx908 ADD/MUL have additional status policies
and remain a separate migration; gfx1150 vector and VOPD FP32 arithmetic share
RDNA 3's unsuffixed exact-capable entry points (mode 2).

## Older native FP32 FMA

Native FMA and FMAC on gfx908/gfx90a/gfx1010/gfx1030 use the existing FP32
FMA implementation, as do gfx1010/gfx1030 FMAMK/FMAAK literal forms. These
bindings preserve the inherited Compatibility model and provide Loose paths,
using scalar, AVX2 and AVX-512-v4 arithmetic. Reusing the model does not establish
new hardware qualification. Separately rounded MAC/MAD remain a separate
migration; gfx1150 FP32 FMA shares RDNA 3's unsuffixed exact entry point (mode 2).

## Older Legacy/DX9 arithmetic

Legacy FP32 MUL on gfx908/gfx90a/gfx1010/gfx1030
shares the inherited multiply model: guest denormal preparation, positive-zero
products and unconditional NaN quieting. Both wave APIs support Loose, allow-Loose and Compatibility, with scalar,
AVX2 and AVX-512 paths; strict exact modes are unsupported. gfx1150 DX9 MUL and
DX9 FMA/FMAC share RDNA 3's unsuffixed DX9 entry points (mode 2).
Legal SDWA MUL forms retain their selected destination placement.

## Older FP32 power-of-two scaling

FP32 LDEXP on gfx908/gfx90a/gfx1010/gfx1030 reuses the gfx942 API's
inherited always-quiet NaN, guest rounding and older output-modifier policy.
Scalar, AVX2 and AVX-512 paths support arbitrary encodings; SIMD repairs only
subnormal/boundary lanes. Compatibility and allow-Loose use the inherited model;
explicit exact modes remain unqualified. gfx1150 shares RDNA 3's unsuffixed
FP32 LDEXP entry point (mode 2).
The integer exponent does not receive floating-point source modifiers.

## Older native math

Gfx908/gfx90a/gfx1010/gfx1030 FP32 RCP, RCP_IFLAG, RSQ and SQRT use
rj-arith's inherited scalar and SIMD models. FP32 EXP/LOG/SIN/COS also use
these models on the same targets, as do CDNA1/2 EXP_LEGACY/LOG_LEGACY.
Compatibility preserves their
existing numeric and FP-status policy; explicit empirical semantics remain
unqualified. gfx1150 shares RDNA 3's unsuffixed exact-capable FP16/FP32/FP64
math and division entry points (mode 2). The VM retains operand access, destination placement and trap delivery.

The gfx942/gfx950 FP32 and FP16 native math APIs also own SDWA output controls
in scalar, AVX2 and AVX-512 paths. FP32 SIN/RCP_IFLAG retain guest-mode output;
other FP32 math uses nearest-output scaling. FP16 finalizes an already-scaled
half without a second multiplication. These controls do not change ordinary
encodings, and gfx1250 does not accept the SDWA selector. See
[the API contract](include/rj_arith/detail/rj_arith_math.h) for details.

The gfx942 integral/decomposition APIs (TRUNC/CEIL/FLOOR/RNDNE, FREXP_MANT
and FRACT, FP16/FP32) also own inherited SDWA rounded-output scaling and clamp.
They share the native-unary scalar/AVX2/v4 output passes. Ordinary arithmetic
and its existing strict-mode/FP-status support are unchanged.

Older FP64 native-math migration also routes TRIG_PREOP on gfx908/gfx90a and
gfx1010/gfx1030 through the inherited 1201-bit table and existing
scalar/AVX2/AVX-512 implementations. Compatibility/Loose remain the supported
semantics; strict bit-exact requests are not newly qualified.

## gfx950 dense FP32/FP64 MFMA, FP16 DOT2, and mixed FMA

MI350X (gfx950) dense FP32 MFMA (`32x32x1_2b`, `16x16x1_4b`, `4x4x1_16b`,
`32x32x2`, `16x16x4`) and FP64 MFMA (`16x16x4`, `4x4x4_4b`) have dedicated
`_gfx950` Wave64 entry points calibrated against physical MI350X `wave2_3f` and
`wave3c` captures, keeping Compatibility on the fast Loose SIMD reductions. In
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
(clamping `1 << cbsz > 64 / M` to lanes `0..15`) in both Loose/Compatibility and
exact modes.
FP64 MFMA exact mode uses sequential RNE fused multiply-add, ignores guest `MODE`,
prioritizes `0 * Inf` (`0xfff8000000000000`) ahead of `NaN(C)`, and applies
`CBSZ` (`|A|, |B|, |C|`, qualified for `cbsz <= 4` in `bit_exact_strict`; e.g.
`v_mfma_f64_4x4x4_4b_f64` wave 1 lane 0 yields `0xc02f5485490e821b` at `cbsz=0`,
`0x40268d6532f05171` at `cbsz=1`, and `0xc020cea71cc4b49c` at `cbsz=4`) before
`BLGP` (`-A, -B, -C`, retained in Loose/Compatibility and rejected when nonzero
in `bit_exact_strict`). `bit_exact_strict_with_fp_status` returns `UNSUPPORTED_FP_STATUS` on FP64 MFMA because CDNA4
DGEMM arithmetic exceptions have no `TRAPSTS` output on the matrix API.

MI350X `v_dot2_f32_f16` and `v_dot2c_f32_f16` (`_gfx950`, Wave32/Wave64) retain
fast pair-sum SIMD in Compatibility/Loose and use the 2-product 24-bit aligned
fixed-point dot with nearest-even normalization and canonical `-qNaN`
(`0xffc00000`) in exact modes without FP status, independent of guest `MODE` and
`CLAMP`, returning `UNSUPPORTED_FP_STATUS` in `bit_exact_strict_with_fp_status`.
MI350X `v_mad_mix_f32`, `v_mad_mixlo_f16`, and `v_mad_mixhi_f16` (`_gfx950`,
Wave32/Wave64) retain the fast FP32-intermediate SIMD path in Compatibility/Loose
and route exact modes (including `bit_exact_strict_with_fp_status`, leaving
`trapsts` unchanged because MI350X `V_MAD_MIX_*` never raises `TRAPSTS`) to
single-rounded mixed FMA across guest rounding, independent input/output and
split `F16`/`F32` input denormal flushing (`wave2_3f` row 2 and `wave3c` 20-mode
sweep), `DX10_CLAMP_OFF`, `FP16_OVFL`, and `MODE.IEEE=0/1` (preserving `sNaN` on
FP32 output under `IEEE=0` while quieting `sNaN` on FP16 output), rejecting DPP
flags.

### RDNA3.5 decoded RCP_IFLAG/SQRT qualification

The RDNA3.5 `V_RCP_IFLAG_F32` and `V_SQRT_F32` decoded routes use the shared
RDNA numeric implementations in mode 2. Active mode-3 requests are refused
before operand staging or writes: the inherited status classifiers do not yet
match captured subnormal, signaling-NaN, inexact, and modifier-suppression behavior.
Empty EXEC remains a no-op. Compatibility and Loose retain their current policy.
This restriction does not change the shared library APIs used by other targets.

## RDNA1 (`gfx1010`) FP32 MAC/MAD

RDNA1 (`gfx1010`) separately rounded FP32 MAC/MAD (`V_MAC_F32`,
`V_MAC_LEGACY_F32`, `V_MAD_F32`, `V_MAD_LEGACY_F32`, `V_MADAK_F32`,
`V_MADMK_F32`) route to `rj_arith_v_mad_{f32,legacy_f32}_w{32,64}_gfx1010`,
calibrated against RX 5700 XT (`gfx1010`) IEEE=1, IEEE=0, and SDWA captures
across scalar, AVX2, and AVX-512-v4. Both Compatibility and mode 2
(`BIT_EXACT_STRICT`) enforce unconditional input, intermediate
product, and output denormal flushing with unbounded-exponent tininess
(`0x3f7fffff * 0x00800000 -> +0.0` across all rounding and denormal modes),
guest FP32 directed rounding, legacy `0 * Inf = +0` / `0 * NaN = +0` after
input flush, IEEE=0 signaling-NaN pass-through vs IEEE=1 quieting, IEEE=0
active `OMOD` regardless of guest `MODE.FP_DENORM_F32`, and `CLAMP` /
`DX10_CLAMP_OFF`. Mode 3 returns `UNSUPPORTED_FP_STATUS`, Loose retains the
existing approximate path, and CDNA1/CDNA2 unsuffixed MAD entries remain
unqualified for strict modes.

The 2026-12-03 RX 5700 XT probe (`probe4_rdna1_mad_interp.hip`, Probe 4A)
additionally distinguishes final-add flushing (`00800000 * 3f800000 + 80800001`
produces negative zero) and product rounding before the tininess decision
(`3f7ffffe * 00800001` produces `00800000` under RNE/RU and zero under RD/RTZ).
These witnesses run in Compatibility and mode 2 on both wave sizes and CPU paths.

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

Compatibility resolves to mode 2
(`RJ_ARITH_SEMANTICS_BIT_EXACT_STRICT`), mode 2 succeeds across
scalar, AVX2 (`V3`), and AVX-512 (`V4`); mode 3 returns
`RJ_ARITH_ERROR_UNSUPPORTED_FP_STATUS` except `_gfx1010` FP32 P1/P2, which
accept mode 3 and preserve status. The retained no-status hardware probe covers
Wave32 (64 MODE settings, seven inputs, three status seeds). The Dec 3
`rdna-full-silicon-audit-1203` probe5A adds normal-input product underflow,
add-only overflow, addend signaling NaN/denormal and Inf cancellation, with
arithmetic positive controls. Probe6C independently covers Wave64 partial EXEC
at lane 1 and lane 33, MODE `0x2f0`, initial status zero: P1/P2 leave status zero
while MUL raises INVALID for lane 33. This does not extend the Wave32 seeded
sweep to every Wave64 configuration. These probes record status; value checks
use the separate numerical witnesses or exact arithmetic expectations. `V_INTERP_P1_F32`
and `V_INTERP_P2_F32` use fused FMA honoring guest `MODE.FP_DENORM` on RDNA2
(`_gfx1030`) and unfused multiply-round-add with unconditional input/product/sum
denormal flushing (honoring `MODE.FP_ROUND` and `MODE.IEEE`) on RDNA1
(`_gfx1010`). `V_INTERP_P2_F16` uses mixed-FMA `A > B > C` NaN priority and the
FP16 output denormal flush threshold (`2^-14 - 2^-26` in RNE, `2^-14 - 2^-25`
in RTP); `V_INTERP_MOV_F32` performs a raw bitwise copy in every semantics mode.
On RDNA1, Loose retains fused arithmetic and, like Compatibility and mode 2,
applies OMOD whenever IEEE is clear, even when guest MODE requests preserved
output denormals. For example, at `MODE=0x0f0`, P1/P2 evaluating `2 * 1 + 0`
with `mul:2` produce `4` in all three semantics modes.
Unqualified `_gfx10` `V_INTERP_P1_F32`/`V_INTERP_P2_F32` remain loose-only.

The RX 5700 XT capture `rdna-full-silicon-audit-1203/out4_gfx1010.txt`, probe4B,
qualifies product tininess after 24-bit rounding with an unbounded exponent:
`00800000 * 3f7fffff + 0` flushes to zero in all four rounding modes, while
`3f7ffffe * 00800001 + 0` reaches `00800000` only in RNE/RTP. Separate product
and final-add witnesses cover rounding and flush boundaries; CPU tests rotate
these hardware literals across both wave halves and sparse EXEC masks.
