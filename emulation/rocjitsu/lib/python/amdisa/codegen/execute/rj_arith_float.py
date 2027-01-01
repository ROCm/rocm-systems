# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rj-arith floating arithmetic bindings with explicit guest-mode and state policy."""

from . import ExecuteContext
from .rj_arith_names import wave_api
from .rj_arith_graphics import CUBE_NAMES

PSEUDO_SCALAR_NAMES = {
    f'V_S_{operation}_F{bits}'
    for operation in ('EXP', 'LOG', 'RCP', 'RSQ', 'SQRT')
    for bits in (16, 32)
}

GFX1250_BF16_MATH = {
    'V_' + op + '_BF16'
    for op in ('RCP', 'RSQ', 'SQRT', 'EXP', 'LOG', 'SIN', 'COS', 'TANH')
}


UNARY_F32 = {
    'V_TRUNC_F32',
    'V_CEIL_F32',
    'V_RNDNE_F32',
    'V_FLOOR_F32',
    'V_FRACT_F32',
    'V_RCP_F32',
    'V_RCP_IFLAG_F32',
    'V_SQRT_F32',
    'V_RSQ_F32',
    'V_EXP_F32',
    'V_LOG_F32',
    'V_SIN_F32',
    'V_COS_F32',
    'V_FREXP_EXP_I32_F32',
    'V_FREXP_MANT_F32',
}

CDNA_LEGACY_MATH_F32 = {'V_EXP_LEGACY_F32', 'V_LOG_LEGACY_F32'}

# Older targets reuse the inherited software model, without new empirical qualification.
OLDER_SPECIAL_F32 = {
    'V_EXP_F32',
    'V_LOG_F32',
    'V_SIN_F32',
    'V_COS_F32',
} | CDNA_LEGACY_MATH_F32
# Older profiles reuse the inherited numeric/status model, without new empirical qualification.
OLDER_ROOT_F32 = {'V_RCP_F32', 'V_RCP_IFLAG_F32', 'V_RSQ_F32', 'V_SQRT_F32'}
OLDER_MATH_ARCHS = ('cdna1', 'cdna2', 'rdna1', 'rdna2')

CDNA_MATH_F32 = {
    'V_RCP_F32',
    'V_RCP_IFLAG_F32',
    'V_RSQ_F32',
    'V_SQRT_F32',
    'V_EXP_F32',
    'V_LOG_F32',
    'V_SIN_F32',
    'V_COS_F32',
}

# These architectures inherit host FP64 reciprocal/root arithmetic, not an
# empirically validated GPU model. Loose uses that path.
CDNA_MATH_F64 = {'V_RCP_F64', 'V_RSQ_F64', 'V_SQRT_F64'}
ROUNDING_F64 = {f'V_{op}_F64' for op in ('TRUNC', 'CEIL', 'RNDNE', 'FLOOR')}

UNARY_F64 = {
    'V_TRUNC_F64',
    'V_CEIL_F64',
    'V_RNDNE_F64',
    'V_FLOOR_F64',
    'V_FRACT_F64',
    'V_FREXP_MANT_F64',
    'V_FREXP_EXP_I32_F64',
    'V_RCP_F64',
    'V_RSQ_F64',
    'V_SQRT_F64',
}

PACKED_CONVERSION_NAMES = {
    'V_CVT_PK_RTZ_F16_F32',
    'V_CVT_PK_I16_F32',
    'V_CVT_PK_U16_F32',
}

NORMALIZED_NAMES = {
    'V_CVT_PK_NORM_I16_F32',
    'V_CVT_PK_NORM_U16_F32',
    'V_CVT_PK_NORM_I16_F16',
    'V_CVT_PK_NORM_U16_F16',
    'V_CVT_NORM_I16_F16',
    'V_CVT_NORM_U16_F16',
}

# Architecture suffix of conversion entry points. RDNA3/3.5 use the qualified
# unsuffixed entries, RDNA4 _gfx12, CDNA3 _gfx942 and CDNA4 _gfx950.
# CDNA1/2 retain isolated loose-only _gfx9 entries; RDNA1/2 use _gfx10
# with numeric mode 2 qualified by captures and measured mode-3 status;
# gfx1250 remains unqualified.
CONVERSION_ARCH_SUFFIX = {
    'rdna3': '',
    'rdna3_5': '',
    'rdna4': '_gfx12',
    'cdna1': '_gfx9',
    'cdna2': '_gfx9',
    'cdna3': '_gfx942',
    'cdna4': '_gfx950',
    'cdna5': '_gfx1250',
    'rdna1': '_gfx10',
    'rdna2': '_gfx10',
}

# RDNA1 and RDNA2 retain separate legacy entry points for loose numeric modes.
FMA64_ARCH_SUFFIX = {
    'rdna2': '_gfx10',
    'rdna3': '',
    'rdna3_5': '',
    'rdna4': '_gfx12',
    'cdna3': '_gfx942',
    'cdna4': '_gfx950',
    'cdna5': '_gfx1250',
    'cdna1': '_gfx950',
    'cdna2': '_gfx950',
    'rdna1': '_gfx1010',
}

CONVERSION16_NAMES = {
    'V_CVT_F16_I16',
    'V_CVT_F16_U16',
    'V_CVT_I16_F16',
    'V_CVT_U16_F16',
    'V_CVT_F16_F32',
    'V_CVT_F32_F16',
}

CONVERSION32_NAMES = {
    'V_CVT_F32_I32',
    'V_CVT_F32_U32',
    'V_CVT_I32_F32',
    'V_CVT_U32_F32',
    'V_CVT_NEAREST_I32_F32',
    'V_CVT_FLOOR_I32_F32',
}

CONVERSION64_NAMES = {
    'V_CVT_F64_I32',
    'V_CVT_F64_U32',
    'V_CVT_I32_F64',
    'V_CVT_U32_F64',
    'V_CVT_F64_F32',
    'V_CVT_F32_F64',
}

FLOAT16_CONVERSION_NAMES = {
    'V_CVT_F32_BF16',
    'V_CVT_PK_BF16_F32',
    'V_CVT_SR_BF16_F32',
    'V_CVT_SR_PK_BF16_F32',
    'V_CVT_PK_F16_F32',
    'V_CVT_SR_F16_F32',
    'V_CVT_SR_PK_F16_F32',
}

SCALED_FP6_NARROW_NAMES = {
    f'V_CVT_SCALEF32_{prefix}{dst}_{src}'
    for dst in ('FP6', 'BF6')
    for src in ('F32', 'F16', 'BF16')
    for prefix in (('2XPK16_' if src == 'F32' else 'PK32_'), 'SR_PK32_')
}


WIDE_SCALED_NARROW_GFX1250_NAMES = {
    f'V_CVT_SCALEF32_{prefix}{dst}_{src}'
    for dst in ('FP6', 'BF6', 'FP4', 'FP8', 'BF8')
    for src in ('F32', 'F16', 'BF16')
    for prefix in (
        ('PK16_', 'SR_PK16_') if dst in ('FP6', 'BF6') else ('PK8_', 'SR_PK8_')
    )
}


SCALED_NARROW_NAMES = {
    f'V_CVT_SCALEF32_{rounding}_{dst}_{src}'
    for rounding in ('PK', 'SR')
    for dst in ('FP8', 'BF8')
    for src in ('F32', 'F16', 'BF16')
} | {
    f'V_CVT_SCALEF32_{rounding}_FP4_{src}'
    for rounding in ('PK', 'SR_PK')
    for src in ('F32', 'F16', 'BF16')
}


WIDE_SCALED_WIDEN_GFX1250_NAMES = {
    f'V_CVT_SCALE_{"PK16" if src in ("FP6", "BF6") else "PK8"}_{dst}_{src}'
    for src in ('FP4', 'FP8', 'BF8', 'FP6', 'BF6')
    for dst in ('F32', 'F16', 'BF16')
}


SCALED_FP6_WIDEN_NAMES = {
    f'V_CVT_SCALEF32_PK32_{dst}_{src}'
    for dst in ('F32', 'F16', 'BF16')
    for src in ('FP6', 'BF6')
}


SCALED_WIDEN_NAMES = {
    f'V_CVT_SCALEF32_PK_{dst}_{src}'
    for dst in ('F32', 'F16', 'BF16')
    for src in ('FP4', 'FP8', 'BF8')
} | {f'V_CVT_SCALEF32_{dst}_{src}' for dst in ('F32', 'F16') for src in ('FP8', 'BF8')}


FP8_NARROW_NAMES = {
    'V_CVT_PK_FP8_F32',
    'V_CVT_PK_BF8_F32',
    'V_CVT_SR_FP8_F32',
    'V_CVT_SR_BF8_F32',
    'V_CVT_PK_FP8_F16',
    'V_CVT_PK_BF8_F16',
    'V_CVT_SR_FP8_F16',
    'V_CVT_SR_BF8_F16',
}

FP8_WIDEN_NAMES = {
    'V_CVT_F32_FP8',
    'V_CVT_F32_BF8',
    'V_CVT_PK_F32_FP8',
    'V_CVT_PK_F32_BF8',
    'V_CVT_F16_FP8',
    'V_CVT_F16_BF8',
    'V_CVT_PK_F16_FP8',
    'V_CVT_PK_F16_BF8',
}

BYTE_NIBBLE_CONVERSION_NAMES = {f'V_CVT_F32_UBYTE{byte}' for byte in range(4)} | {
    'V_CVT_OFF_F32_I4'
}

BIT_PACK_NAMES = {'V_PACK_B32_F16', 'V_CVT_PK_U8_F32'}

# GFX10 VOP1 conversions that read only the low half of SRC0.
GFX10_LOW_HALF_SOURCE_NAMES = {
    'V_CVT_F32_F16',
    'V_CVT_F16_I16',
    'V_CVT_F16_U16',
    'V_CVT_I16_F16',
    'V_CVT_U16_F16',
    'V_CVT_NORM_I16_F16',
    'V_CVT_NORM_U16_F16',
}


def byte_conversion_native_dpp(arch: str, is_vop3: bool) -> bool:
    return arch.startswith('rdna') and (not is_vop3 or arch not in ('rdna1', 'rdna2'))


def conversion_source_byte_mask(
    arch: str, mnemonic: str, enc_name: str
) -> tuple[int, bool] | None:
    """SRC0 bytes read by the non-SDWA rj-arith conversion, for wait prediction.

    The flag tells whether DPP encodings use the native route and read the same bytes.
    """
    if mnemonic in BYTE_NIBBLE_CONVERSION_NAMES:
        native = byte_conversion_native_dpp(arch, enc_name.upper() != 'ENC_VOP1')
        return 1 << conversion_source_byte(mnemonic), native
    if (
        arch in ('rdna1', 'rdna2')
        and enc_name.upper() == 'ENC_VOP1'
        and mnemonic in GFX10_LOW_HALF_SOURCE_NAMES
    ):
        return 0x3, True
    return None


def conversion_source_byte(mnemonic: str) -> int:
    return 0 if mnemonic == 'V_CVT_OFF_F32_I4' else int(mnemonic[-1])


SELECTION_F64 = {
    'rdna3': {'V_MIN_F64', 'V_MAX_F64'},
    'rdna3_5': {'V_MIN_F64', 'V_MAX_F64'},
    'rdna4': {'V_MIN_NUM_F64', 'V_MAX_NUM_F64', 'V_MINIMUM_F64', 'V_MAXIMUM_F64'},
}

BINARY_F64 = {
    arch: names | {'V_ADD_F64', 'V_MUL_F64'} for arch, names in SELECTION_F64.items()
}
# CDNA legacy selection has its own NaN-priority policy. Only arithmetic shares
# the existing FP64 entry points until that policy has a dedicated API.
for _arch in ('cdna3', 'cdna4', 'cdna5'):
    BINARY_F64[_arch] = {'V_ADD_F64', 'V_MUL_F64'}

# gfx9 native FP64 arithmetic shares the inherited CDNA model. Selection and
# unrelated FP32 operations keep their independent migration gates.
for _arch in ('cdna1', 'cdna2'):
    BINARY_F64[_arch] = {'V_ADD_F64', 'V_MUL_F64'}

# Older Radeon shares the inherited CDNA FP64 scalar/output policy. RDNA2 FMA
# already uses the existing Radeon entry point and is deliberately unchanged.
OLDER_RADEON_F64 = ('rdna1', 'rdna2')
for _arch in OLDER_RADEON_F64:
    BINARY_F64[_arch] = {'V_ADD_F64', 'V_MUL_F64'}

CDNA_FP64_ARITHMETIC = {'V_ADD_F64', 'V_MUL_F64', 'V_FMA_F64', 'V_LDEXP_F64'}
OLDER_LDEXP_F32 = {'cdna1', 'cdna2', 'rdna1', 'rdna2'}

# These older spellings share the inherited CDNA Legacy-MUL arithmetic model.
OLDER_LEGACY_MULTIPLY_F32 = {
    arch: 'V_MUL_LEGACY_F32' for arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
}
DX9_FMA_F32 = {'V_FMA_DX9_ZERO_F32', 'V_FMAC_DX9_ZERO_F32'}

# These profiles share ordinary binary arithmetic and the inherited MUL causes.
# gfx908 ADD has additional status policies.
OLDER_BINARY_F32 = ('cdna2', 'rdna1', 'rdna2')
ORDINARY_BINARY_F32 = {'V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32'}

BINARY_ARITHMETIC_F32 = {
    'V_LDEXP_F32',
    'V_ADD_F32',
    'V_MUL_F32',
    'V_SUB_F32',
    'V_SUBREV_F32',
    'V_MUL_DX9_ZERO_F32',
}
SELECTION_F32 = {
    'rdna3': {'V_MIN_F32', 'V_MAX_F32'},
    'rdna3_5': {'V_MIN_F32', 'V_MAX_F32'},
    'rdna4': {'V_MIN_NUM_F32', 'V_MAX_NUM_F32', 'V_MINIMUM_F32', 'V_MAXIMUM_F32'},
}
BINARY_F32 = BINARY_ARITHMETIC_F32 | SELECTION_F32['rdna3'] | SELECTION_F32['rdna4']
GFX10_LEGACY_FMA = {'V_FMA_LEGACY_F32', 'V_FMAC_LEGACY_F32'}
for _arch in ('cdna3', 'cdna4', 'cdna5'):
    _selection = 'rdna4' if _arch == 'cdna5' else 'rdna3'
    SELECTION_F32[_arch] = SELECTION_F32[_selection]
    SELECTION_F64[_arch] = SELECTION_F64[_selection]
    BINARY_F64[_arch] |= SELECTION_F64[_arch]

# These profiles share the existing legacy CDNA or Radeon selection model.
# Arithmetic/scaling keep their separate migration gates.
OLDER_SELECTION_ARCHS = ('cdna1', 'cdna2', 'rdna1', 'rdna2')
OLDER_SELECTION_NAMES = {
    'V_MIN_F32',
    'V_MAX_F32',
    'V_MIN_F64',
    'V_MAX_F64',
    'V_MIN3_F32',
    'V_MAX3_F32',
    'V_MED3_F32',
}
for _arch in OLDER_SELECTION_ARCHS:
    SELECTION_F32[_arch] = SELECTION_F32['rdna3']
    SELECTION_F64[_arch] = SELECTION_F64['rdna3']
    BINARY_F64[_arch] = SELECTION_F64[_arch]

CDNA_BINARY_SELECTION = (
    SELECTION_F32['rdna3']
    | SELECTION_F32['rdna4']
    | SELECTION_F64['rdna3']
    | SELECTION_F64['rdna4']
)

# These older profiles share native FMA's inherited NaN/rounding model.
# gfx1150 additionally needs its separate FP-status policy.
OLDER_NATIVE_FMA = ('cdna1', 'cdna2', 'rdna1', 'rdna2')

FMA_F32 = {
    'V_FMA_F32',
    'V_FMAC_F32',
    'V_FMA_DX9_ZERO_F32',
    'V_FMAC_DX9_ZERO_F32',
    'V_FMAAK_F32',
    'V_FMAMK_F32',
}

# CDNA legacy multiplication/selection need their own policy audit. The ordinary
# fused arithmetic and exponent scaling share the existing guest-mode kernels.
CDNA_FP32_ARITHMETIC = (BINARY_ARITHMETIC_F32 | FMA_F32) - {
    'V_MUL_DX9_ZERO_F32',
    'V_FMA_DX9_ZERO_F32',
    'V_FMAC_DX9_ZERO_F32',
}

MIXED_FMA_NAMES = {'V_FMA_MIX_F32', 'V_FMA_MIXLO_F16', 'V_FMA_MIXHI_F16'}
MIXED_BF16_NAMES = {'V_FMA_MIX_F32_BF16', 'V_FMA_MIXLO_BF16', 'V_FMA_MIXHI_BF16'}

PACKED_FMA16_NAMES = {'V_PK_FMA_F16', 'V_PK_FMAC_F16'}

PACKED_TERNARY_SELECTION = {
    'V_PK_MINIMUM3_F16',
    'V_PK_MAXIMUM3_F16',
    'V_PK_MIN3_NUM_F16',
    'V_PK_MAX3_NUM_F16',
}

PACKED_BINARY16_NAMES = {
    'V_PK_ADD_F16',
    'V_PK_MUL_F16',
    'V_PK_MIN_F16',
    'V_PK_MAX_F16',
    'V_PK_MIN_NUM_F16',
    'V_PK_MAX_NUM_F16',
    'V_PK_MINIMUM_F16',
    'V_PK_MAXIMUM_F16',
}

DOT2_F32_NAMES = {
    'V_DOT2_F32_F16',
    'V_DOT2_F32_BF16',
    'V_DOT2ACC_F32_F16',
    'V_DOT2C_F32_F16',
    'V_DOT2C_F32_BF16',
}

DOT4_F32_NAMES = {
    'V_DOT4_F32_FP8_FP8',
    'V_DOT4_F32_FP8_BF8',
    'V_DOT4_F32_BF8_FP8',
    'V_DOT4_F32_BF8_BF8',
}

BINARY_ARITHMETIC_F16 = {
    'V_ADD_F16',
    'V_SUB_F16',
    'V_SUBREV_F16',
    'V_MUL_F16',
    'V_LDEXP_F16',
}


BINARY_SELECTION_F16 = {
    'V_MIN_F16',
    'V_MAX_F16',
    'V_MIN_NUM_F16',
    'V_MAX_NUM_F16',
    'V_MINIMUM_F16',
    'V_MAXIMUM_F16',
}

OLDER_HALF_SELECTION_TARGETS = {'cdna1', 'cdna2', 'rdna1', 'rdna2'}
LEGACY_HALF_BINARY_SELECTION = {'V_MIN_F16', 'V_MAX_F16'}
LEGACY_HALF_TERNARY_SELECTION = {
    f'V_{operation}_F16' for operation in ('MIN3', 'MAX3', 'MED3', 'MINMAX', 'MAXMIN')
}

CDNA_HALF_SELECTION = BINARY_SELECTION_F16 | (
    PACKED_BINARY16_NAMES - {'V_PK_ADD_F16', 'V_PK_MUL_F16'}
)

OLDER_HALF_ROUNDING_TARGETS = {'cdna1', 'cdna2', 'rdna1', 'rdna2'}
HALF_ROUNDING_NAMES = {f'V_{op}_F16' for op in ('TRUNC', 'CEIL', 'FLOOR', 'RNDNE')}
OLDER_HALF_FREXP_NAMES = {'V_FREXP_MANT_F16', 'V_FREXP_EXP_I16_F16'}
OLDER_HALF_TRANS_NAMES = {
    'V_RCP_F16',
    'V_RSQ_F16',
    'V_SQRT_F16',
    'V_EXP_F16',
    'V_LOG_F16',
}
OLDER_HALF_TRIG_NAMES = {'V_SIN_F16', 'V_COS_F16'}
SFU_F32_NAMES = {
    'V_RCP_IFLAG_F32',
    'V_RCP_F32',
    'V_RSQ_F32',
    'V_EXP_F32',
    'V_LOG_F32',
    'V_SIN_F32',
    'V_COS_F32',
}


def routes_native_dpp(arch: str, mnemonic: str) -> bool:
    """Return whether DPP16 executes through execute_dpp_sfu.

    The native route applies BOUND_CTRL to inactive sources regardless of the
    profile, so register footprints must use the same predicate.
    """
    return arch.startswith('rdna') and mnemonic in (
        SFU_F32_NAMES | OLDER_HALF_TRANS_NAMES | OLDER_HALF_TRIG_NAMES
    )


RDNA_NATIVE_ARITHMETIC_DPP_NAMES = {
    'V_ADD_F32',
    'V_SUB_F32',
    'V_SUBREV_F32',
    'V_MUL_F32',
    'V_MUL_LEGACY_F32',
    'V_MAC_F32',
    'V_FMAC_F32',
    'V_ADD_F16',
    'V_SUB_F16',
    'V_SUBREV_F16',
    'V_MUL_F16',
    'V_FMAC_F16',
    'V_PK_FMAC_F16',
    'V_FRACT_F32',
    'V_FRACT_F16',
}


def routes_native_arithmetic_dpp(arch: str, mnemonic: str) -> bool:
    """Return whether RDNA VOP1/VOP2 DPP16 executes through a native arithmetic handler.

    Like the SFU route, these handlers apply BOUND_CTRL to inactive sources
    regardless of the profile, so register footprints must use the same predicate.
    """
    return arch.startswith('rdna') and mnemonic in RDNA_NATIVE_ARITHMETIC_DPP_NAMES


UNARY_F16 = {
    'V_TRUNC_F16',
    'V_CEIL_F16',
    'V_RNDNE_F16',
    'V_FLOOR_F16',
    'V_RCP_F16',
    'V_RSQ_F16',
    'V_SQRT_F16',
    'V_EXP_F16',
    'V_LOG_F16',
    'V_FRACT_F16',
    'V_FREXP_MANT_F16',
    'V_FREXP_EXP_I16_F16',
    'V_SIN_F16',
    'V_COS_F16',
}

# CDNA1/3/4 MAD retains a rounded FP32 intermediate rather than half FMA.
MAD_F16 = {'V_MAD_F16', 'V_MAD_LEGACY_F16', 'V_MADMK_F16', 'V_MADAK_F16'}

CDNA_MATH_F16 = {
    'V_RCP_F16',
    'V_RSQ_F16',
    'V_SQRT_F16',
    'V_EXP_F16',
    'V_LOG_F16',
    'V_SIN_F16',
    'V_COS_F16',
}

FMA_F16 = {
    'V_FMA_F16',
    'V_FMAC_F16',
    'V_FMAAK_F16',
    'V_FMAMK_F16',
    'V_FMA_LEGACY_F16',
    'V_MAC_F16',
}

BINARY_F16 = BINARY_ARITHMETIC_F16 | BINARY_SELECTION_F16

HALF_DOT_NAMES = {'V_DOT2_F16_F16', 'V_DOT2_BF16_BF16'}

TERNARY_SELECTION_RDNA3 = {
    f'V_{op}_F{width}'
    for op in ('MIN3', 'MAX3', 'MINMAX', 'MAXMIN', 'MED3')
    for width in (16, 32)
}

TERNARY_SELECTION_RDNA4 = {
    f'V_{op}_F{width}'
    for op in (
        'MIN3_NUM',
        'MAX3_NUM',
        'MINMAX_NUM',
        'MAXMIN_NUM',
        'MINIMUM3',
        'MAXIMUM3',
        'MINIMUMMAXIMUM',
        'MAXIMUMMINIMUM',
        'MED3_NUM',
    )
    for width in (16, 32)
}

CDNA_TERNARY_SELECTION = {
    f'V_{op}_F{width}' for op in ('MIN3', 'MAX3', 'MED3') for width in (16, 32)
}

# MI300X (CDNA3) legacy selection matches MI350X: first of two NaNs at IEEE=0 (including
# V_PK_MIN/MAX_F16), -0 ordered below +0 in MED3, F16 MIN3/MAX3/MED3 forms keep D[31:16]
# (MI300A/MI300X), and mode-3 TRAPSTS input causes match _gfx950.
CDNA3_GFX950_SELECTION = {
    'V_MIN_F16',
    'V_MAX_F16',
    'V_PK_MIN_F16',
    'V_PK_MAX_F16',
} | CDNA_TERNARY_SELECTION

FLOAT_NAMES = (
    CUBE_NAMES
    | BINARY_F16
    | BINARY_F32
    | BINARY_F64['rdna3']
    | BINARY_F64['rdna4']
    | BIT_PACK_NAMES
    | BYTE_NIBBLE_CONVERSION_NAMES
    | CONVERSION16_NAMES
    | CONVERSION32_NAMES
    | CONVERSION64_NAMES
    | DOT2_F32_NAMES
    | DOT4_F32_NAMES
    | FMA_F16
    | FMA_F32
    | FP8_NARROW_NAMES
    | FP8_WIDEN_NAMES
    | HALF_DOT_NAMES
    | MIXED_FMA_NAMES
    | NORMALIZED_NAMES
    | PACKED_BINARY16_NAMES
    | PACKED_CONVERSION_NAMES
    | PACKED_FMA16_NAMES
    | PSEUDO_SCALAR_NAMES
    | TERNARY_SELECTION_RDNA3
    | TERNARY_SELECTION_RDNA4
    | UNARY_F16
    | UNARY_F32
    | UNARY_F64
    | {'V_MULLIT_F32', 'V_TRIG_PREOP_F64', 'V_FMA_F64', 'V_LDEXP_F64'}
)


class RjArithBody(str):
    """An emitted body whose arithmetic belongs to rj-arith."""

    native_sdwa: str = ''
    native_dpp: str = ''
    native_dpp_complete: bool = False
    masked_ternary: bool = False
    native_sdwa: str = ''

    # Optional routing tried before generic DPP staging; it falls through.
    dpp_prefix: str = ''


def has_selection_dpp(arch: str, op: str) -> bool:
    if not arch.startswith('rdna') or not op.endswith(('_F16', '_F32')):
        return False
    return (
        op.startswith(('V_FREXP_', 'V_TRUNC_', 'V_CEIL_', 'V_FLOOR_', 'V_RNDNE_'))
        or op in SELECTION_F32.get(arch, set())
        or op in BINARY_SELECTION_F16
        or op in TERNARY_SELECTION_RDNA3
        or op in TERNARY_SELECTION_RDNA4
    )


def with_selection_dpp(
    ctx: ExecuteContext, func: str, lines: list[str] | str
) -> RjArithBody:
    text = lines if isinstance(lines, str) else '\n'.join(lines)
    body = text if isinstance(text, RjArithBody) else RjArithBody(text)
    arch, op = ctx.arch_name, ctx.inst.name
    if not has_selection_dpp(arch, op) or (ctx.is_vop3 and arch in ('rdna1', 'rdna2')):
        return body
    bits = 16 if op.endswith('_F16') else 32
    guest_rounding = not ('_EXP_' in op or (bits == 16 and '_MANT_' in op))
    body.native_dpp = (
        f'  amdgpu::arith::execute_dpp_selection<{bits}, {str(guest_rounding).lower()}>('
        f'*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)}, {str(arch != "rdna4").lower()}, '
        f'{ctx.dst_ops[0]}, {", ".join(ctx.src_ops)});\n'
    )
    return body


def routes_native_division_dpp(arch: str, mnemonic: str, is_vop3: bool) -> bool:
    """Whether DPP forms execute through execute_dpp_ldexp_or_fixup.

    Native DPP applies BOUND_CTRL to inactive sources, so the encoding footprint
    must use the same predicate.
    """
    if not arch.startswith('rdna') or mnemonic not in {
        'V_LDEXP_F16',
        'V_LDEXP_F32',
        'V_DIV_FIXUP_F16',
    }:
        return False
    return arch not in ('rdna1', 'rdna2') or (not is_vop3 and mnemonic == 'V_LDEXP_F16')


def with_division_dpp(ctx: ExecuteContext, body: str) -> RjArithBody:
    result = body if isinstance(body, RjArithBody) else RjArithBody(body)
    mnemonic = ctx.inst.name
    arch = ctx.arch_name
    if not routes_native_division_dpp(arch, mnemonic, ctx.is_vop3):
        return result
    func = 'rj_internal_arith_' + mnemonic.lower()
    if arch in ('rdna1', 'rdna2'):
        func += '_gfx10'
    elif arch == 'rdna4':
        func += '_gfx12'
    half = str(mnemonic.endswith('F16')).lower()
    result.native_dpp = (
        f'  amdgpu::arith::execute_dpp_ldexp_or_fixup<{half}>(*this, wf, {wave_api(func, 32)}, '
        f'{wave_api(func, 64)}, {str(arch != "rdna4").lower()}, '
        f'{ctx.dst_ops[0]}, {", ".join(ctx.src_ops)});\n'
    )
    return result


def gen_pseudo_scalar(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch not in ('rdna4', 'cdna5')
        or mnemonic not in PSEUDO_SCALAR_NAMES
        or not is_vop3
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    half = mnemonic.endswith('F16')
    return '\n'.join(
        [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            *(
                [
                    '      ((inst_.opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
                    '      ((inst_.opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u) |',
                ]
                if arch == 'rdna4' and half
                else []
            ),
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            f'  amdgpu::arith::execute_pseudo_scalar(wf, rj_internal_arith_{mnemonic.lower()}'
            f'{"_gfx1250" if arch == "cdna5" else ""},',
            f'      wf.cu().arithmetic_flags(),',
            f'      modifiers, {dst[0]}, {src[0]}, {str(half).lower()});',
        ]
    )


# RCP_IFLAG and SQRT carry their legacy exception policies into rj-arith;
# other entries here have no legacy classifier.


def gen_float_unary32_existing(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    older = arch in OLDER_MATH_ARCHS and mnemonic in (
        OLDER_SPECIAL_F32 | OLDER_ROOT_F32
    )
    cdna = older or arch in ('cdna3', 'cdna4', 'cdna5')
    names = (CDNA_MATH_F32 | {'V_FREXP_EXP_I32_F32'}) if cdna else UNARY_F32
    if arch == 'cdna5':
        names = names | {'V_TANH_F32'}
    if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
        names = names | CDNA_LEGACY_MATH_F32
    if mnemonic not in names or (
        not older
        and arch
        not in (
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    cdna_math_or_legacy = CDNA_MATH_F32 | CDNA_LEGACY_MATH_F32
    suffix = (
        '_gfx1250'
        if arch == 'cdna5'
        else (
            '_gfx908'
            if arch in ('cdna1', 'cdna2') and mnemonic in cdna_math_or_legacy
            else (
                '_gfx950'
                if arch == 'cdna4' and mnemonic in cdna_math_or_legacy
                else '_gfx942' if cdna else '_gfx12' if arch == 'rdna4' else ''
            )
        )
    )
    if (mnemonic in SFU_F32_NAMES or mnemonic == 'V_SQRT_F32') and arch in (
        'rdna1',
        'rdna2',
    ):
        suffix = '_gfx10'
    if mnemonic == 'V_FREXP_EXP_I32_F32':
        suffix = '_gfx12' if arch in ('rdna4', 'cdna5') else ''
    if mnemonic in ('V_FREXP_MANT_F32', 'V_FREXP_EXP_I32_F32') and arch in (
        'rdna3',
        'rdna3_5',
    ):
        suffix = '_gfx11' if mnemonic == 'V_FREXP_MANT_F32' else '_gfx10'
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    wave64 = (
        'nullptr'
        if arch == 'cdna5' and mnemonic != 'V_FREXP_EXP_I32_F32'
        else wave_api(func, 64)
    )
    lines = (
        cdna_qualification_guard(arch)
        if mnemonic == 'V_FREXP_EXP_I32_F32'
        or (older and arch in ('cdna1', 'cdna2') and mnemonic in CDNA_MATH_F32)
        else []
    )
    if arch == 'cdna4' and not is_vop3 and mnemonic in cdna_math_or_legacy:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_DPP && dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&',
            '      dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX && wf.exec()) {',
            '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '      wf.report_instruction_execution_error(',
            '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '      return;',
            '    }',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_') and not arch.startswith('rdna'):
            # The inherited CDNA integer path discards these modifiers. On RDNA they gate causes.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    rdna_sqrt = mnemonic == 'V_SQRT_F32' and arch.startswith('rdna')
    helper = 'execute_float_unary32'
    receiver = 'wf'
    if arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4') and not is_vop3:
        helper = (
            'execute_cdna_float_unary<false>'
            if mnemonic.startswith('V_FREXP_EXP_')
            else 'execute_cdna_float_unary'
        )
        receiver = '*this, wf'
    lines += [
        f'  amdgpu::arith::{helper}({receiver}, {wave_api(func, 32)}, {wave64},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str(older or arch in ("rdna3", "rdna3_5", "cdna3", "cdna4")).lower()}, /*guest_rounding=*/{str(guest_rounding).lower()});',
    ]
    body = with_selection_dpp(ctx, func, lines)
    if arch in ('cdna3', 'cdna4') and not is_vop3 and mnemonic in CDNA_LEGACY_MATH_F32:
        reject_inactive_dpp = arch == 'cdna3' and not (
            ctx.profile and ctx.profile.dpp_bound_ctrl_applies_to_inactive_sources
        )
        if reject_inactive_dpp:
            body.dpp_prefix = (
                '  if (inst_.src0 == amdgpu::SRC_DPP && wf.exec()) {\n'
                '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;\n'
                '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||\n'
                '        (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT && dpp_fi_ &&\n'
                '         amdgpu::dpp::dpp_selects_inactive_source(\n'
                '             wf.wf_size(), dpp_ctrl_, dpp_row_mask_, dpp_bank_mask_, wf.exec()))) {\n'
                '      wf.report_instruction_execution_error(\n'
                '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
                '      return;\n'
                '    }\n'
                '  }\n'
            )
        else:
            body.dpp_prefix = (
                '  if (inst_.src0 == amdgpu::SRC_DPP && wf.exec() &&\n'
                '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==\n'
                '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {\n'
                '    wf.report_instruction_execution_error(\n'
                '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
                '    return;\n'
                '  }\n'
            )
    if rdna_sqrt:
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_sqrt_f32(*this, wf, {wave_api(func, 32)}, {wave64},\n'
            f'      {dst[0]}, {src[0]}, {str(arch != "rdna4").lower()});\n'
        )
    elif routes_native_dpp(arch, mnemonic):
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_sfu<32>(*this, wf, {wave_api(func, 32)}, {wave64},\n'
            f'      {dst[0]}, {src[0]}, {str(arch != "rdna4").lower()});\n'
        )
    return body


def sdwa_integral_api(arch, func, lanes, is_integral):
    if arch not in ('rdna1', 'rdna2') or not is_integral:
        return wave_api(func, lanes)
    # Bit-exact modes use the RDNA model; the inherited gfx908 one quiets sNaNs with IEEE clear.
    return (
        f'((wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) == '
        f'RJ_INTERNAL_ARITH_SEMANTICS_LOOSE ? {wave_api(func + "_gfx908", lanes)} : {wave_api(func, lanes)})'
    )


def gen_float_unary32_rounding(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    older = (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic in ROUNDING_F32
    )
    if (not older and arch not in ('rdna3', 'rdna4')) or mnemonic not in UNARY_F32:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '_gfx908' if older else '')
    )
    if arch in ('rdna1', 'rdna2'):
        func = 'rj_internal_arith_' + mnemonic.lower()
    lines = cdna_qualification_guard(arch) if older and arch == 'cdna5' else []
    if older and not is_vop3:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_float_round_sdwa(*this, wf, {sdwa_integral_api(arch, func, 32, True)}, {sdwa_integral_api(arch, func, 64, True)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_'):
            # Integer results ignore floating-point output modifiers.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    lines += [
        f'  amdgpu::arith::execute_float_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((older and arch != "cdna5") or arch == "rdna3").lower()}, /*guest_rounding=*/{str(guest_rounding).lower()});',
    ]
    return with_selection_dpp(ctx, func, lines)


def gen_float_unary32_exponent(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    inherited_exponent = (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FREXP_EXP_I32_F32'
    )
    if (
        not inherited_exponent and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F32:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '')
    )
    if arch in ('rdna1', 'rdna2'):
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx10'
    elif arch == 'cdna5':
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'

    # Reusing the model does not establish empirical qualification on new targets.
    lines = (
        cdna4_qualification_guard(e32_routed=not is_vop3)
        if arch == 'cdna4' and inherited_exponent
        else (
            unqualified_model_guard()
            if inherited_exponent and arch not in ('rdna1', 'rdna2')
            else []
        )
    )
    if inherited_exponent and not is_vop3:
        status_modifiers = (
            ', amdgpu::arith::sdwa_float_modifiers(*this)'
            if arch in ('rdna1', 'rdna2')
            else ''
        )
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_exponent_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]}{status_modifiers});',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_') and not arch.startswith('rdna'):
            # The inherited CDNA integer path discards these modifiers. On RDNA they gate causes.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    lines += [
        f'  amdgpu::arith::execute_float_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((inherited_exponent and arch != "cdna5") or arch == "rdna3").lower()}, /*guest_rounding=*/{str(guest_rounding).lower()});',
    ]
    return with_selection_dpp(ctx, func, lines)


def gen_float_unary32_mantissa(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    legacy_mant = (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FREXP_MANT_F32'
    )
    if (
        not legacy_mant and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F32:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '_gfx908' if legacy_mant else '')
    )
    if arch in ('rdna1', 'rdna2'):
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx10'
    elif arch == 'cdna5':
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'

    lines = []
    if legacy_mant and arch == 'cdna5':
        lines += [
            '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ]
    if legacy_mant and not is_vop3:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_float_unary_sdwa{"<true>" if arch.startswith("rdna") else ""}(*this, wf, {wave_api(func,32)}, {wave_api(func,64)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_'):
            # Integer results ignore floating-point output modifiers.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    lines += [
        f'  amdgpu::arith::execute_float_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((legacy_mant and arch != "cdna5") or arch == "rdna3").lower()}, /*guest_rounding=*/{str(guest_rounding).lower()});',
    ]
    return with_selection_dpp(ctx, func, lines)


def gen_float_unary32_fract(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    legacy_fract = (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FRACT_F32'
    )
    if (
        not legacy_fract and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F32:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + (
            '_gfx12'
            if arch in ('rdna4', 'cdna5')
            else '_gfx908' if legacy_fract else ''
        )
    )
    lines = []
    if legacy_fract and arch == 'cdna5':
        lines += [
            '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ]
    if legacy_fract and not is_vop3:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_float_unary_sdwa(*this,wf,{wave_api(func,32)},{wave_api(func,64)},',
            f'        wf.cu().arithmetic_flags(),{dst[0]},{src[0]});',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_'):
            # Integer results ignore floating-point output modifiers.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    lines += [
        f'  amdgpu::arith::execute_float_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((legacy_fract and arch != "cdna5") or arch == "rdna3").lower()}, /*guest_rounding=*/{str(guest_rounding).lower()});',
    ]
    return rdna_ordinary_arithmetic_body(ctx, func, lines)


def gen_float_unary32(ctx: ExecuteContext) -> str | None:
    if ctx.inst.name == 'V_FRACT_F32' and ctx.arch_name.startswith('rdna'):
        return rdna_fract_body(ctx)
    if ctx.inst.name == 'V_FRACT_F32' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        return gen_float_unary32_fract(ctx)
    if ctx.inst.name == 'V_FREXP_MANT_F32' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        return gen_float_unary32_mantissa(ctx)
    if ctx.inst.name == 'V_FREXP_EXP_I32_F32' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        return gen_float_unary32_exponent(ctx)
    if ctx.inst.name in ROUNDING_F32 and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        return gen_float_unary32_rounding(ctx)
    return gen_float_unary32_existing(ctx)


# FP64 unary operations use the shared guest-control adapter. Fixed-rounding
# cores and native math approximations apply guest rounding to OMOD, except
# RCP overflow, which produces signed infinity regardless of ROUND.


def gen_float_unary64_existing(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    legacy = arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2') and mnemonic in (
        ROUNDING_F64 | CDNA_MATH_F64
    )
    if (
        not legacy
        and arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5')
    ) or mnemonic not in UNARY_F64:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    suffix = '_gfx12' if arch in ('rdna4', 'cdna5') else ''
    if mnemonic in CDNA_MATH_F64:
        suffix = (
            '_gfx908'
            if legacy
            else {
                'rdna3': '',
                'rdna3_5': '',
                'rdna4': '_gfx12',
                'cdna3': '_gfx942',
                'cdna4': '_gfx950',
                'cdna5': '_gfx1250',
            }[arch]
        )
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    if arch in ('cdna3', 'cdna4') and mnemonic in {
        'V_TRUNC_F64',
        'V_CEIL_F64',
        'V_RNDNE_F64',
        'V_FLOOR_F64',
        'V_FRACT_F64',
        'V_FREXP_MANT_F64',
    }:
        func += '_gfx950' if arch == 'cdna4' else '_gfx942'
    if arch == 'cdna5' and mnemonic in ROUNDING_F64:
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'
    if (
        legacy
        and mnemonic not in CDNA_MATH_F64
        and not (arch in ('rdna1', 'rdna2') and mnemonic in ROUNDING_F64)
    ):
        func += '_gfx908'
    if mnemonic == 'V_FREXP_EXP_I32_F64' and arch in ('rdna3', 'rdna3_5'):
        func += '_gfx10'
    wave64 = (
        'nullptr'
        if arch == 'cdna5' and mnemonic in CDNA_MATH_F64
        else wave_api(func, 64)
    )
    wave32 = wave_api(func, 32)
    lines = []
    if legacy and arch.startswith('rdna') and mnemonic in CDNA_MATH_F64:
        # Use the qualified GFX10 TRANS values for every bit-exact policy.
        lines += [
            '  const uint64_t policy = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  const bool legacy_numeric = policy == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;',
        ]
        native = 'rj_internal_arith_' + mnemonic.lower()
        wave32 = f'legacy_numeric ? {wave32} : {wave_api(native, 32)}'
        wave64 = f'legacy_numeric ? {wave64} : {wave_api(native, 64)}'
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_') and not arch.startswith('rdna'):
            # The inherited CDNA integer path discards these modifiers. On RDNA they gate causes.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    lines += [
        f'  amdgpu::arith::execute_float_unary64(wf, {wave32}, {wave64},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str(legacy or arch in ("rdna3", "rdna3_5", "cdna3", "cdna4")).lower()});',
    ]
    return '\n'.join(lines)


def gen_float_unary64_exponent(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    inherited_exponent = (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FREXP_EXP_I32_F64'
    )
    if (
        not inherited_exponent and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F64:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '')
    )
    if arch in ('rdna1', 'rdna2'):
        func += '_gfx10'
    elif arch == 'cdna5':
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'
    # Reusing the model does not establish empirical qualification on new targets.
    lines = (
        cdna4_qualification_guard()
        if arch == 'cdna4' and inherited_exponent
        else (
            unqualified_model_guard()
            if inherited_exponent and not arch.startswith('rdna')
            else []
        )
    )
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_') and not arch.startswith('rdna'):
            # The inherited CDNA integer path discards these modifiers. On RDNA they gate causes.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    lines += [
        f'  amdgpu::arith::execute_float_unary64(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((inherited_exponent and arch != "cdna5") or arch == "rdna3").lower()});',
    ]
    return '\n'.join(lines)


def gen_float_unary64_mantissa(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    legacy_mant = (
        arch in ('cdna1', 'cdna2', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FREXP_MANT_F64'
    )
    if (
        not legacy_mant and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F64:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '_gfx908' if legacy_mant else '')
    )
    if arch in ('rdna1', 'rdna2'):
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx10'
    elif arch == 'cdna5':
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'
    lines = []
    if legacy_mant and arch == 'cdna5':
        lines += [
            '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_'):
            # Integer results ignore floating-point output modifiers.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    lines += [
        f'  amdgpu::arith::execute_float_unary64(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((legacy_mant and arch != "cdna5") or arch == "rdna3").lower()});',
    ]
    return '\n'.join(lines)


def gen_float_unary64_fract(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    legacy_fract = (
        arch in ('cdna1', 'cdna2', 'cdna5', 'rdna1', 'rdna2')
        and mnemonic == 'V_FRACT_F64'
    )
    if (
        not legacy_fract and arch not in ('rdna3', 'rdna4')
    ) or mnemonic not in UNARY_F64:
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + (
            '_gfx12'
            if arch in ('rdna4', 'cdna5')
            else '_gfx908' if legacy_fract else ''
        )
    )
    if mnemonic == 'V_FRACT_F64':
        if arch in ('rdna1', 'rdna2'):
            func = 'rj_internal_arith_v_fract_f64_gfx10'
        elif arch == 'cdna5':
            func = 'rj_internal_arith_v_fract_f64_gfx1250'
    lines = []
    if legacy_fract and arch == 'cdna5':
        lines += [
            '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ]
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        ]
        if mnemonic.startswith('V_FREXP_EXP_'):
            # Integer results ignore floating-point output modifiers.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    lines += [
        f'  amdgpu::arith::execute_float_unary64(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {str((legacy_fract and arch != "cdna5") or arch == "rdna3").lower()});',
    ]
    return '\n'.join(lines)


def gen_float_unary64(ctx: ExecuteContext) -> str | None:
    if ctx.inst.name == 'V_FRACT_F64' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
        'cdna3',
        'cdna4',
    ):
        return gen_float_unary64_fract(ctx)
    if ctx.inst.name == 'V_FREXP_MANT_F64' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
        'cdna3',
        'cdna4',
    ):
        return gen_float_unary64_mantissa(ctx)
    if ctx.inst.name == 'V_FREXP_EXP_I32_F64' and ctx.arch_name not in (
        'rdna3',
        'rdna3_5',
        'rdna4',
    ):
        return gen_float_unary64_exponent(ctx)
    return gen_float_unary64_existing(ctx)


def gen_packed_conversion(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name.replace('_PKRTZ_', '_PK_RTZ_')
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in PACKED_CONVERSION_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 2:
        return None
    func = 'rj_internal_arith_' + mnemonic.lower() + CONVERSION_ARCH_SUFFIX[arch]
    older_integer_pack = (
        arch in ('rdna1', 'rdna2') and mnemonic != 'V_CVT_PK_RTZ_F16_F32'
    )
    if older_integer_pack:
        # These targets share the numeric model, without its RDNA3 qualification.
        func = 'rj_internal_arith_' + mnemonic.lower()
    lines = inherited_half_qualification_guard(arch) if older_integer_pack else []
    lines += ['  uint64_t flags = wf.cu().arithmetic_flags();']
    if mnemonic == 'V_CVT_PK_RTZ_F16_F32':
        lines += [
            '  if (!(wf.fp_denorm_mode_f32() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;',
            '  if (!(wf.fp_denorm_mode_f16_f64() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;',
            '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
        ]
    modifiers = '0'
    if is_vop3:
        terms = [
            '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
            '((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u)',
            '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
            '((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
        ]
        if mnemonic == 'V_CVT_PK_RTZ_F16_F32':
            terms += ['(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)']
        lines += ['  const uint64_t modifiers = ' + ' | '.join(terms) + ';']
        modifiers = 'modifiers'
    route_setup = lines.copy()
    if arch in ('rdna1', 'rdna2') and not is_vop3:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_packed_rtz_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        flags, {dst[0]}, {src[0]}, {src[1]});',
            '    return;',
            '  }',
        ]
    lines += [
        f'  amdgpu::arith::execute_float_pack(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      flags, {modifiers},',
        f'      {dst[0]}, {src[0]}, {src[1]}, /*half_sources=*/false);',
    ]
    body = RjArithBody('\n'.join(lines))
    if arch.startswith('rdna') and (not is_vop3 or arch not in ('rdna1', 'rdna2')):
        if not is_vop3:
            route_setup += [
                '  const uint64_t compact_signs = (uint64_t{dpp_modifiers_.absolute & 3u} * RJ_INTERNAL_ARITH_ALU_ABS_A) |',
                '      (uint64_t{dpp_modifiers_.negate & 3u} * RJ_INTERNAL_ARITH_ALU_NEG_A);',
            ]
            modifiers = 'compact_signs'
        body.native_dpp_complete = True
        body.native_dpp = (
            '\n'.join(
                route_setup
                + [
                    '  const auto route = amdgpu::arith::decode_native_dpp(*this, wf);',
                    f'  amdgpu::arith::execute_float_pack<true>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                    f'      flags, {modifiers}, {dst[0]}, {src[0]}, {src[1]}, false, 0xf, route);',
                ]
            )
            + '\n'
        )
    return body


def gen_normalized(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name.replace('_PKNORM_', '_PK_NORM_')
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in NORMALIZED_NAMES
    ):
        return None
    packed = '_PK_' in mnemonic
    half = mnemonic.endswith('_F16')
    if len(dst) != 1 or len(src) != (2 if packed else 1):
        return None
    # Packed-half forms have RDNA4-specific entries; the other RDNA forms share one entry.
    zero_extend_low = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
    legacy_e32 = zero_extend_low or arch in ('rdna1', 'rdna2')
    func = 'rj_internal_arith_' + mnemonic.lower()
    if half and arch == 'rdna4':
        func += '_gfx12'
    if arch != 'rdna3' and arch != 'rdna4':
        func += CONVERSION_ARCH_SUFFIX[arch]
    lines = ['  uint64_t flags = wf.cu().arithmetic_flags();']
    if half:
        lines += [
            '  if (!(wf.fp_denorm_mode_f16_f64() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;'
        ]
    if not packed and arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5'):
        lines.append(
            '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
        )
    flags_end = len(lines)
    if not packed and not is_vop3 and legacy_e32:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            '    amdgpu::arith::execute_normalized_sdwa(*this, wf,',
            f'        {wave_api(func, 32)}, {wave_api(func, 64)}, flags, {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    source_setup = len(lines)
    terms = []
    # GFX10 supports OP_SEL on packed-half normalization only. Its unary
    # VOP1-in-VOP3 form always reads and writes the low half.
    gfx10 = arch in ('rdna1', 'rdna2')
    select_half = half and (packed or not gfx10)
    if is_vop3:
        if select_half:
            lines += ['  const uint32_t opsel = amdgpu::vop3_opsel(inst_);']
        if packed or arch.startswith('rdna'):
            terms += ['(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)']
        if not packed and arch.startswith('rdna'):
            # OMOD has no numeric effect, but suppresses unary FP status before gfx12.
            terms += ['(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)']
        for i, operand in enumerate('AB' if packed else 'A'):
            terms += [
                f'((inst_.abs & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_ABS_{operand} : 0u)',
                f'((inst_.neg & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_NEG_{operand} : 0u)',
            ]
            if select_half:
                terms += [
                    f'((opsel & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_HIGH_{operand} : 0u)'
                ]
        if select_half and (not packed or arch.startswith('rdna')):
            terms += [
                '((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)',
            ]
    source_operand, destination_operand = src[0], dst[0]
    if not packed and not is_vop3 and not legacy_e32:
        for operand, flag in ((src[0], 'A'), (dst[0], 'D')):
            terms += [
                f'((amdgpu::e32_packed_vgpr_operand({operand}) && ({operand}.encoding_value() & 0x80)) ? RJ_INTERNAL_ARITH_ALU_HIGH_{flag} : 0u)'
            ]
        lines += [
            f'  auto word_source = amdgpu::e32_word_operand({src[0]});',
            f'  auto word_destination = amdgpu::e32_word_operand({dst[0]});',
        ]
        source_operand, destination_operand = 'word_source', 'word_destination'
    lines += [
        '  const uint64_t modifiers = ' + (' | '.join(terms) if terms else '0u') + ';'
    ]
    route_lines = lines[:flags_end] + lines[source_setup:]
    if not packed:
        destination_bytes = '(modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : ' + (
            '0xF' if zero_extend_low else '0x3'
        )
        byte_masks = [
            '  const uint8_t source_bytes = (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 0xC : 0x3;',
            f'  const uint8_t destination_bytes = {destination_bytes};',
        ]
        lines += byte_masks
        if arch.startswith('rdna'):
            lines += [
                f'  amdgpu::arith::execute_float_conversion(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                f'      {destination_operand}, {source_operand}, source_bytes, destination_bytes);',
            ]
        else:
            lines += [
                f'  amdgpu::arith::execute_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                f'      {destination_operand}, {source_operand}, source_bytes, destination_bytes);',
            ]
    elif half:
        lines += [
            f'  amdgpu::arith::execute_float_pack(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
            f'      {dst[0]}, {src[0]}, {src[1]}, /*half_sources=*/true);',
        ]
    else:
        lines += [
            f'  amdgpu::arith::execute_binary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
            f'      {dst[0]}, {src[0]}, {src[1]});',
        ]
    body = RjArithBody('\n'.join(lines))
    if arch.startswith('rdna') and (not is_vop3 or arch not in ('rdna1', 'rdna2')):
        body.native_dpp_complete = True
        if packed:
            route_lines += [
                '  const auto route = amdgpu::arith::decode_native_dpp(*this, wf);',
                f'  amdgpu::arith::execute_float_pack<true>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'      flags, modifiers, {dst[0]}, {src[0]}, {src[1]}, {str(half).lower()}, 0xf, route);',
            ]
        else:
            route_lines += byte_masks + [
                f'  amdgpu::arith::execute_dpp_conversion<true>(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'      flags, modifiers, {destination_operand}, {source_operand}, source_bytes, destination_bytes);',
            ]
        body.native_dpp = '\n'.join(route_lines) + '\n'
    return body


def gen_conversion16(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in CONVERSION16_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    output, source = mnemonic.split('_')[-2:]
    zero_extend_low = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
    legacy_e32 = zero_extend_low or arch in ('rdna1', 'rdna2')
    func = 'rj_internal_arith_' + mnemonic.lower() + CONVERSION_ARCH_SUFFIX[arch]
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.ieee_mode()) flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;',
    ]
    if arch == 'cdna4' and not is_vop3:
        lines = [
            '  if (inst_.src0 == amdgpu::SRC_DPP && dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&',
            '      dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX && wf.exec()) {',
            '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '      wf.report_instruction_execution_error(',
            '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '      return;',
            '    }',
            '  }',
        ] + lines
    if arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5') or (
        arch not in ('rdna4', 'cdna5') and output.startswith('F')
    ):
        lines += [
            '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
        ]
    if output == 'F16':
        lines += ['  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;']
    for fmt, bit, flag in ((source, 1, 'INPUT'), (output, 2, 'OUTPUT')):
        if fmt.startswith('F'):
            denorm = 'fp_denorm_mode_f32' if fmt == 'F32' else 'fp_denorm_mode_f16_f64'
            lines += [
                f'  if (!(wf.{denorm}() & {bit})) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_{flag}_DENORMALS;'
            ]
    if output.startswith('F'):
        rounding = 'fp_round_mode_f32' if output == 'F32' else 'fp_round_mode_f16_f64'
        lines += [f'  flags |= uint64_t(wf.{rounding}()) << 24;']
    flags_end = len(lines)
    if legacy_e32 and not is_vop3:
        result_format = (
            'F16' if output == 'F16' else 'F32' if output == 'F32' else 'NONE'
        )
        # gfx1010 captures: SDWA CLAMP adds truncation INEXACT exactly as in VOP3.
        if result_format == 'NONE' and arch in ('rdna1', 'rdna2'):
            result_format += ', true'
        # SDWA owns placement after conversion, so use the whole-result variant.
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_conversion16_sdwa<amdgpu::sdwa::ResultFormat::{result_format}>(*this, wf,',
            f'        {wave_api(func, 32)}, {wave_api(func, 64)}, flags, {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    operands_begin = len(lines)
    terms = []
    source_operand, destination_operand = src[0], dst[0]
    if is_vop3:
        # GFX10 ignores OPSEL here; CDNA VOP3 retains source and destination half selection.
        selector = (
            'amdgpu::vop3_opsel(inst_)' if arch not in ('rdna1', 'rdna2') else '0u'
        )
        lines += [f'  const uint32_t opsel = {selector};']
        terms += [
            '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
        ]
        if source != 'F32':
            terms += ['((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)']
        if output != 'F32':
            terms += ['((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)']
        if source.startswith('F'):
            terms += [
                '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
                '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
            ]
    elif not legacy_e32:
        # E32 true16 selectors combine the register and half. Expose the word
        # to bulk access and pass half selection separately; staged operands
        # already contain the selected half and must remain untouched.
        for operand, fmt, flag in ((src[0], source, 'A'), (dst[0], output, 'D')):
            if fmt != 'F32':
                terms += [
                    f'((amdgpu::e32_packed_vgpr_operand({operand}) && '
                    f'({operand}.encoding_value() & 0x80)) ? RJ_INTERNAL_ARITH_ALU_HIGH_{flag} : 0u)'
                ]
        lines += [
            '  // Keep packed E32 halves on the bulk register-access path.',
            f'  auto word_source = amdgpu::e32_word_operand({src[0]});',
            f'  auto word_destination = amdgpu::e32_word_operand({dst[0]});',
        ]
        source_operand, destination_operand = 'word_source', 'word_destination'
    lines += [
        '  const uint64_t modifiers = ' + (' | '.join(terms) if terms else '0u') + ';'
    ]
    source_bytes = (
        '0xF'
        if source == 'F32'
        else '(modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 0xC : 0x3'
    )
    destination_bytes = (
        '0xF'
        if output == 'F32'
        else '(modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0x3'
    )
    if zero_extend_low and output != 'F32':
        destination_bytes = '(modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0xF'
    lines += [
        f'  const uint8_t source_bytes = {source_bytes};',
        f'  const uint8_t destination_bytes = {destination_bytes};',
    ]
    route_setup = lines[:flags_end] + lines[operands_begin:]
    lines += [
        f'  amdgpu::arith::execute_float_conversion(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      flags, modifiers, {destination_operand}, {source_operand},',
        '      source_bytes, destination_bytes);',
    ]
    body = RjArithBody('\n'.join(lines))
    if arch.startswith('rdna') and (not is_vop3 or arch not in ('rdna1', 'rdna2')):
        body.native_dpp_complete = True
        body.native_dpp = (
            '\n'.join(
                route_setup
                + [
                    f'  amdgpu::arith::execute_dpp_conversion<{str(source.startswith("F")).lower()}>(*this, wf,',
                    f'      {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                    f'      {destination_operand}, {source_operand}, source_bytes, destination_bytes);',
                ]
            )
            + '\n'
        )
    return body


def gen_conversion32(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = {
        'V_CVT_RPI_I32_F32': 'V_CVT_NEAREST_I32_F32',
        'V_CVT_FLR_I32_F32': 'V_CVT_FLOOR_I32_F32',
    }.get(ctx.inst.name, ctx.inst.name)
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in CONVERSION32_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    to_float = mnemonic in ('V_CVT_F32_I32', 'V_CVT_F32_U32')
    fixed_round = mnemonic in ('V_CVT_NEAREST_I32_F32', 'V_CVT_FLOOR_I32_F32')
    pre_gfx12 = arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5')
    reports = not fixed_round and (not to_float or pre_gfx12 or arch == 'rdna4')
    # Fixed-rounding forms share one RDNA entry.
    func = 'rj_internal_arith_' + mnemonic.lower()
    if not (fixed_round and arch == 'rdna4'):
        func += CONVERSION_ARCH_SUFFIX[arch]
    # Before gfx12, DX10_CLAMP suppresses integer-to-float conversion causes.
    status_controls = pre_gfx12 and not fixed_round
    rdna_flags = status_controls or arch in ('cdna2', 'rdna3', 'cdna3', 'cdna4')
    ignored = 'RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF'
    if not to_float:
        ignored += ' | RJ_INTERNAL_ARITH_FP_ROUND_MASK'
    mask = '' if status_controls else f' & ~({ignored})'
    if status_controls and not to_float:
        mask = ' & ~RJ_INTERNAL_ARITH_FP_ROUND_MASK'
    lines = [
        '  const uint64_t flags = amdgpu::arith::float32_flags(',
        f'      wf, wf.cu().arithmetic_flags(), {str(rdna_flags).lower()}){mask};',
    ]
    modifiers = []
    if is_vop3:
        modifiers += ['(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)']
        if not fixed_round:
            modifiers += ['(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)']
        if not to_float:
            modifiers += [
                '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
                '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
            ]
    lines += [
        '  const uint64_t modifiers = '
        + (' | '.join(modifiers) if modifiers else '0u')
        + ';'
    ]
    route_setup = lines.copy()
    if arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4') and not is_vop3:
        result_format = 'F32' if to_float else 'NONE'
        # gfx1010 captures: SDWA CLAMP adds truncation INEXACT exactly as in VOP3.
        if reports and not to_float and arch in ('rdna1', 'rdna2'):
            result_format += ', true'
        sdwa_guard = (
            [
                '    if (wf.exec() && (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
                '            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                '      wf.report_instruction_execution_error(',
                '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                '      return;',
                '    }',
            ]
            if fixed_round and arch in ('cdna3', 'cdna4')
            else []
        )
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            *sdwa_guard,
            f'    amdgpu::arith::execute_conversion32_sdwa<amdgpu::sdwa::ResultFormat::{result_format}>(*this, wf,',
            f'        {wave_api(func, 32)}, {wave_api(func, 64)}, flags, {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    if reports:
        lines += [
            f'  amdgpu::arith::execute_float_conversion(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'      flags, modifiers, {dst[0]}, {src[0]});',
        ]
    else:
        lines += [
            f'  amdgpu::arith::execute_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'      flags, modifiers, {dst[0]}, {src[0]});',
        ]
    body = RjArithBody('\n'.join(lines))
    if arch.startswith('rdna') and (not is_vop3 or arch not in ('rdna1', 'rdna2')):
        body.native_dpp_complete = True
        body.native_dpp = (
            '\n'.join(
                route_setup
                + [
                    f'  amdgpu::arith::execute_dpp_conversion<{str(not to_float).lower()}>(*this, wf,',
                    f'      {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers, {dst[0]}, {src[0]});',
                ]
            )
            + '\n'
        )
    elif fixed_round and arch in ('cdna3', 'cdna4') and not is_vop3:
        body.dpp_prefix = (
            '  if (inst_.src0 == amdgpu::SRC_DPP && wf.exec() &&\n'
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==\n'
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {\n'
            '    wf.report_instruction_execution_error(\n'
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
            '    return;\n'
            '  }\n'
        )
    return body


def gen_conversion64(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in CONVERSION64_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    output, source = mnemonic.split('_')[-2:]
    from_integer = source in ('I32', 'U32')
    to_double = output == 'F64'
    func = 'rj_internal_arith_' + mnemonic.lower() + CONVERSION_ARCH_SUFFIX[arch]
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.ieee_mode()) flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;',
    ]
    if not from_integer:
        denorm = 'fp_denorm_mode_f16_f64' if source == 'F64' else 'fp_denorm_mode_f32'
        lines += [
            f'  if (!(wf.{denorm}() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;'
        ]
    if output.startswith('F'):
        denorm = 'fp_denorm_mode_f16_f64' if to_double else 'fp_denorm_mode_f32'
        lines += [
            f'  if (!(wf.{denorm}() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;'
        ]
    if output.startswith('F'):
        rounding = 'fp_round_mode_f32' if output == 'F32' else 'fp_round_mode_f16_f64'
        lines += [f'  flags |= uint64_t(wf.{rounding}()) << 24;']
    if arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5') or (
        arch not in ('rdna4', 'cdna5') and output.startswith('F')
    ):
        lines += [
            '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
        ]
    modifiers = '0u'
    if is_vop3:
        modifiers = '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) | (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)'
        if not from_integer:
            modifiers += ' | ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) | ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)'
    lines += [f'  const uint64_t modifiers = {modifiers};']
    if from_integer:
        lines += [
            f'  amdgpu::arith::execute_widen32_to_pair(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'      flags, modifiers, {dst[0]}, {src[0]}, 0xF);',
        ]
    else:
        lines += [
            f'  amdgpu::arith::execute_float_conversion(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'      flags, modifiers, {dst[0]}, {src[0]});',
        ]
    return '\n'.join(lines)


def gen_float16_conversion(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    name = ctx.inst.name
    if arch not in ('cdna4', 'cdna5') or name not in FLOAT16_CONVERSION_NAMES:
        return None
    widen = name == 'V_CVT_F32_BF16'
    single_sr = name in ('V_CVT_SR_BF16_F32', 'V_CVT_SR_F16_F32')
    packed_sr = name in ('V_CVT_SR_PK_BF16_F32', 'V_CVT_SR_PK_F16_F32')
    if (single_sr and arch != 'cdna4') or (packed_sr and arch != 'cdna5'):
        return None
    operands = 1 if widen else 3 if packed_sr else 2
    if (
        len(ctx.dst_ops) != 1
        or len(ctx.src_ops) != operands
        or (not widen and not ctx.is_vop3)
    ):
        return None
    # MI455X BF16 widening and packed RNE narrowing match the MI350X models;
    # packed SR differs only in keeping infinities under FP16_OVFL.
    # Single SR BF16 exists only on CDNA4, so its one model is unsuffixed.
    if name == 'V_CVT_SR_BF16_F32':
        suffix = ''
    elif arch == 'cdna4' or name in ('V_CVT_F32_BF16', 'V_CVT_PK_BF16_F32'):
        suffix = '_gfx950'
    elif name == 'V_CVT_SR_PK_BF16_F32':
        suffix = '_gfx1250'
    else:
        suffix = ''
    func = 'rj_internal_arith_' + name.lower() + suffix
    selector = 'amdgpu::vop3_opsel(inst_)' if ctx.is_vop3 else '0u'
    mode = (
        f'({selector} & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u'
        if widen
        else (
            f'({selector} & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u'
            if single_sr
            else '0u'
        )
    )
    if widen and arch == 'cdna4' and ctx.is_vop3:
        mode = (
            f'({mode}) | ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) | '
            '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) | '
            '(uint64_t(inst_.omod) << RJ_INTERNAL_ARITH_ALU_OMOD_SHIFT) | '
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)'
        )
    elif not widen and not packed_sr:
        mode = f'({mode}) | ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) | ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)'
        if not single_sr:
            mode += ' | ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) | ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u)'
    source_operand = ctx.src_ops[0]
    prefix = []
    if widen and not ctx.is_vop3 and arch == 'cdna4':
        prefix = [
            '  if (inst_.src0 == amdgpu::SRC_DPP && dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&',
            '      dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX && wf.exec()) {',
            '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '      wf.report_instruction_execution_error(',
            '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '      return;',
            '    }',
            '  }',
        ]
    elif widen and not ctx.is_vop3 and arch == 'cdna5':
        source_operand = 'word_source'
        prefix = [f'  auto word_source = amdgpu::e32_word_operand({ctx.src_ops[0]});']
        mode = f'(amdgpu::e32_packed_vgpr_operand({ctx.src_ops[0]}) && ({ctx.src_ops[0]}.encoding_value() & 0x80)) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u'
    if (
        arch == 'cdna5'
        and ctx.is_vop3
        and name in ('V_CVT_F32_BF16', 'V_CVT_SR_PK_BF16_F32')
    ):
        # The gfx1250 models drop ABS/NEG on the FP32/BF16 sources and no MI455X capture sets
        # them, so strict modes refuse those encodings rather than return unsigned results.
        source_bits = 1 if widen else 3
        prefix = prefix + [
            f'  if (((inst_.abs | inst_.neg) & {source_bits}) && wf.exec()) {{',
            '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '      wf.report_instruction_execution_error(',
            '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '      return;',
            '    }',
            '  }',
        ]
    if widen:
        lines = prefix + [
            '  uint64_t flags = amdgpu::arith::float32_flags(wf, wf.cu().arithmetic_flags(), /*rdna3=*/true);',
            '  if (wf.fp16_ovfl()) { flags |= RJ_INTERNAL_ARITH_FP16_OVFL; }',
        ]
    else:
        lines = prefix + [
            '  uint64_t flags = wf.cu().arithmetic_flags();',
            '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
        ]
    if name in ('V_CVT_PK_BF16_F32', 'V_CVT_SR_BF16_F32', 'V_CVT_SR_PK_BF16_F32'):
        lines.append(
            '  if (!(wf.fp_denorm_mode_f32() & 1)) { flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS; }'
        )
    if name == 'V_CVT_PK_F16_F32':
        if arch == 'cdna4':
            lines.append('  flags |= uint64_t(wf.fp_round_mode_f16_f64()) << 24;')
        lines.append(
            '  if (!(wf.fp_denorm_mode_f16_f64() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;'
        )
    lines.append(f'  const uint64_t modifiers = {mode};')
    if widen and not ctx.is_vop3 and arch == 'cdna4':
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_bf16_widen_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        flags, {ctx.dst_ops[0]}, {ctx.src_ops[0]});',
            '    return;',
            '  }',
        ]
    adapter = (
        'execute_unary32'
        if widen
        else 'execute_ternary32' if packed_sr else 'execute_binary32'
    )
    extra = (
        ', (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_A) ? 0xC : 0x3'
        if widen
        else (
            ', (modifiers & RJ_INTERNAL_ARITH_ALU_HIGH_D) ? 0xC : 0x3'
            if single_sr
            else ''
        )
    )
    operands = ', '.join(ctx.dst_ops + [source_operand] + ctx.src_ops[1:])
    lines += [
        f'  amdgpu::arith::{adapter}(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      flags, modifiers, {operands}{extra});',
    ]
    return '\n'.join(lines)


def gen_wide_scaled_narrow(ctx: ExecuteContext) -> str | None:
    """Bind gfx950/gfx1250 narrowing with architecture-specific tuple resolution."""
    name = ctx.inst.name
    gfx1250 = ctx.arch_name == 'cdna5'
    names = WIDE_SCALED_NARROW_GFX1250_NAMES if gfx1250 else SCALED_FP6_NARROW_NAMES
    if ctx.arch_name not in ('cdna4', 'cdna5') or name not in names or not ctx.is_vop3:
        return None
    stochastic = '_SR_' in name
    f32 = name.endswith('_F32')
    interleaved = f32 and not stochastic and not gfx1250
    ternary = stochastic or interleaved
    if len(ctx.dst_ops) != 1 or len(ctx.src_ops) != (3 if ternary else 2):
        return None
    func = 'rj_internal_arith_' + name.lower() + ('_gfx1250' if gfx1250 else '_gfx950')
    registers = [('destination', ctx.dst_ops[0]), ('source_a', ctx.src_ops[0])]
    if interleaved:
        registers.append(('source_b', ctx.src_ops[1]))
    lines = []
    for label, operand in registers:
        if gfx1250:
            lines += [
                f'  auto {label}_offset = Isa::resolved_vgpr_offset(wf, {operand}.opr_type_, {operand}.encoding_value_, {operand}.vgpr_msb_role());',
                f'  if (!{label}_offset) {{ wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue); return; }}',
                f'  const uint32_t {label}_base = wf.vgpr_alloc().base + *{label}_offset;',
            ]
            continue
        lines += [
            f'  auto {label}_offset = Isa::resolved_vgpr_offset({operand}.opr_type_, {operand}.encoding_value_);',
            f'  if (!{label}_offset) {{ wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue); return; }}',
            f'  const uint32_t {label}_base = wf.vgpr_alloc().base + amdgpu::apply_gpr_idx(wf, *{label}_offset, {operand}.vgpr_msb_role());',
        ]
    source_b = 'source_b_base' if interleaved else '0'
    pk8 = gfx1250 and '_PK8_' in name
    words = (
        (8 if f32 else 4)
        if pk8
        else ((16 if f32 else 8) if gfx1250 else (32 if f32 and stochastic else 16))
    )
    seed = '&' + ctx.src_ops[1] if stochastic else 'nullptr'
    policy = ', true' if gfx1250 else ''
    if pk8:
        policy += ', 1' if '_FP4_' in name else ', 2'
    flags = 'wf.cu().arithmetic_flags()'
    if pk8 and '_FP4_' not in name:
        flags += ' | (wf.fp16_ovfl() ? RJ_INTERNAL_ARITH_FP16_OVFL : 0)'
    if not gfx1250:
        denorm = (
            'fp_denorm_mode_f16_f64' if name.endswith('_F16') else 'fp_denorm_mode_f32'
        )
        flags += f' | (!(wf.{denorm}() & 1) ? RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS : 0)'
    wave64 = 'nullptr' if gfx1250 else wave_api(func, 64)
    lines += [
        f'  amdgpu::arith::execute_wide_scaled_narrow<{str(ternary).lower()}{policy}>(wf, {wave_api(func, 32)}, {wave64},',
        f'      {flags}, destination_base, source_a_base, {source_b}, {words},',
        f'      {str(interleaved).lower()}, {seed}, {ctx.src_ops[-1]});',
    ]
    return '\n'.join(lines)


def gen_scaled_narrow(ctx: ExecuteContext) -> str | None:
    """Bind gfx950 scaled narrowing without adding numerical source modifiers."""
    name = ctx.inst.name
    if ctx.arch_name != 'cdna4' or name not in SCALED_NARROW_NAMES or not ctx.is_vop3:
        return None
    fp4 = '_FP4_' in name
    stochastic = '_SR_' in name
    f32 = name.endswith('_F32')
    operands = 3 if stochastic or f32 else 2
    if len(ctx.dst_ops) != 1 or len(ctx.src_ops) != operands:
        return None
    func = 'rj_internal_arith_' + name.lower() + '_gfx950'
    # MI350X Wave 5 opposite-denorm captures prove SR_PK_FP4_BF16 follows
    # FP_DENORM_MODE_F16_F64, unlike the status-silent BF16 narrowing forms.
    denorm = (
        'fp_denorm_mode_f16_f64'
        if name.endswith('_F16') or name == 'V_CVT_SCALEF32_SR_PK_FP4_BF16'
        else 'fp_denorm_mode_f32'
    )
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
        f'  if (!(wf.{denorm}() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;',
    ]
    if not fp4 and not name.endswith('_BF16'):
        lines += [
            '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
        ]
    if stochastic or fp4:
        lines += [
            '  const unsigned byte = (inst_.op_sel >> 2) & 3;',
            '  const uint64_t modifiers = uint64_t(byte) << 16;',
            '  const uint8_t destination_bytes = uint8_t(1u << byte);',
        ]
    else:
        lines += [
            '  const uint64_t modifiers = (inst_.op_sel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0;',
            '  const uint8_t destination_bytes = (inst_.op_sel & 8) ? 0xC : 0x3;',
        ]
    source_bytes = '0x3' if stochastic and not f32 and not fp4 else '0xF'
    if fp4 and stochastic and f32:
        # This encoding names a VGPR pair, not a numeric 64-bit immediate.
        lines += [
            f'  if (!Isa::resolved_vgpr_offset({ctx.src_ops[0]}.opr_type_, {ctx.src_ops[0]}.encoding_value_))',
            '    { wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue); return; }',
        ]
        source_bytes = None
    ternary = operands == 3
    pair_a = fp4 and stochastic and f32
    special_policy = (
        f', false, {str(fp4).lower()}, {str(stochastic).lower()}'
        if fp4 or stochastic
        else ''
    )
    second = f'&{ctx.src_ops[1]}' if ternary else 'nullptr'
    narrow = ''
    if not f32 and source_bytes == '0xF':
        bf16 = str(name.endswith('_BF16')).lower()
        narrow = (
            f', amdgpu::pk16_src_needs_narrowing(inst_.src0, '
            f'{ctx.src_ops[0]}.size_bits()), {bf16}'
        )
    lines += [
        f'  amdgpu::arith::execute_scaled_conversion<true, {str(ternary).lower()}, {str(pair_a).lower()}{special_policy}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      flags, modifiers, {ctx.dst_ops[0]}, {ctx.src_ops[0]}, {second}, {ctx.src_ops[-1]}, {source_bytes or "0xF"}, destination_bytes{narrow});',
    ]
    return '\n'.join(lines)


def gen_wide_scaled_widen(ctx: ExecuteContext) -> str | None:
    """Bind wide gfx950 conversions after resolving multi-VGPR operands."""
    gfx1250 = ctx.arch_name == 'cdna5'
    names = WIDE_SCALED_WIDEN_GFX1250_NAMES if gfx1250 else SCALED_FP6_WIDEN_NAMES
    if (
        ctx.arch_name not in ('cdna4', 'cdna5')
        or ctx.inst.name not in names
        or not ctx.is_vop3
        or len(ctx.dst_ops) != 1
        or len(ctx.src_ops) != 2
    ):
        return None
    dst, source, scale = ctx.dst_ops[0], ctx.src_ops[0], ctx.src_ops[1]
    func = (
        'rj_internal_arith_'
        + ctx.inst.name.lower()
        + ('_gfx1250' if gfx1250 else '_gfx950')
    )
    lines = ['  auto &cu = wf.cu();']
    for label, operand in (('destination', dst), ('source', source)):
        resolver_args = f'{operand}.opr_type_, {operand}.encoding_value_'
        if gfx1250:
            # This overload applies gfx1250 VGPR bank selection before preflight.
            resolver_args = f'wf, {resolver_args}, {operand}.vgpr_msb_role()'
        offset = (
            f'*{label}_offset'
            if gfx1250
            else f'amdgpu::apply_gpr_idx(wf, *{label}_offset, {operand}.vgpr_msb_role())'
        )
        lines += [
            f'  auto {label}_offset = Isa::resolved_vgpr_offset({resolver_args});',
            f'  if (!{label}_offset) {{ wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue); return; }}',
            f'  const uint32_t {label}_base = wf.vgpr_alloc().base + {offset};',
        ]
    pk8 = '_PK8_' in ctx.inst.name
    elements = (8 if pk8 else 16) if gfx1250 else 32
    input_words = (
        (1 if ctx.inst.name.endswith('_FP4') else 2) if pk8 else (3 if gfx1250 else 6)
    )
    words = elements if '_F32_' in ctx.inst.name else elements // 2
    layout = 'f8' if ctx.inst.name.endswith(('_FP8', '_BF8')) else 'f4_f6'
    selection = f', amdgpu::CvtScaleSelection::{layout}(inst_.opsel)' if gfx1250 else ''
    mode = '0'
    wave64 = 'nullptr' if gfx1250 else wave_api(func, 64)
    lines += [
        '  uint64_t flags = cu.arithmetic_flags();',
        '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
    ]
    if not gfx1250:
        denorm = (
            'fp_denorm_mode_f16_f64'
            if '_F16_' in ctx.inst.name
            else 'fp_denorm_mode_f32'
        )
        lines += [
            f'  if (!(wf.{denorm}() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;'
        ]
    lines += [
        f'  amdgpu::arith::execute_wide_scaled_widen<{str(gfx1250).lower()}>(wf, {wave_api(func, 32)}, {wave64},',
        f'      flags, destination_base, source_base, {scale}, {words}, {mode}, {input_words}{selection});',
    ]
    return '\n'.join(lines)


def gen_scaled_widen(ctx: ExecuteContext) -> str | None:
    """Bind gfx950 single/pair scale conversions, preserving their OPSEL layout."""
    if (
        ctx.arch_name != 'cdna4'
        or ctx.inst.name not in SCALED_WIDEN_NAMES
        or not ctx.is_vop3
        or len(ctx.dst_ops) != 1
        or len(ctx.src_ops) != 2
    ):
        return None
    name = ctx.inst.name
    packed = '_PK_' in name
    fp4 = name.endswith('_FP4')
    pair = '_PK_F32_' in name
    half = not packed and '_F16_' in name
    func = 'rj_internal_arith_' + name.lower() + '_gfx950'
    denorm = 'fp_denorm_mode_f16_f64' if '_F16_' in name else 'fp_denorm_mode_f32'
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
        f'  if (!(wf.{denorm}() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;',
    ]
    if packed and not fp4:
        lines += [
            '  uint64_t modifiers = (inst_.op_sel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0;',
            '  const uint8_t source_bytes = (inst_.op_sel & 1) ? 0xC : 0x3;',
        ]
    else:
        lines += [
            '  uint64_t modifiers = uint64_t(inst_.op_sel & 3) << 16;',
            '  const uint8_t source_bytes = uint8_t(1u << (inst_.op_sel & 3));',
        ]
    if half:
        lines += [
            '  modifiers |= (inst_.op_sel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0;',
            '  const uint8_t destination_bytes = (inst_.op_sel & 8) ? 0xC : 0x3;',
        ]
    elif not pair:
        lines += ['  const uint8_t destination_bytes = 0xF;']
    lines += [
        f'  amdgpu::arith::execute_scaled_conversion<false, false, false, {str(pair).lower()}>(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      flags, modifiers, {ctx.dst_ops[0]}, {ctx.src_ops[0]}, nullptr, {ctx.src_ops[1]}, source_bytes, {"0xF" if pair else "destination_bytes"});',
    ]
    return '\n'.join(lines)


def gen_fp8_narrow(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch not in ('rdna4', 'cdna3', 'cdna4', 'cdna5')
        or mnemonic not in FP8_NARROW_NAMES
        or not is_vop3
    ):
        return None
    half = mnemonic.endswith('_F16')
    if half and arch != 'cdna5':
        return None
    stochastic = '_SR_' in mnemonic
    if len(dst) != 1 or len(src) != (1 if half and not stochastic else 2):
        return None
    suffix = ''
    if arch == 'cdna3':
        suffix = '_gfx942'
    elif arch in ('cdna4', 'cdna5'):
        suffix = '_gfx1250' if arch == 'cdna5' else '_gfx950'
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    selector = 'inst_.opsel' if arch == 'rdna4' else 'amdgpu::vop3_opsel(inst_)'
    lines = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
    ]
    if arch == 'rdna4':
        lines += [
            '  if (!(wf.fp_denorm_mode_f32() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;'
        ]
    lines += [
        '  uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
        '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u);',
    ]
    if arch in ('cdna3', 'cdna4'):
        # MI350X split-MODE captures (w3c_asym_denorm_mxfp.bin, 0x200..0x2f0 and
        # 0x000/0x030/0x0c0/0x0f0) establish that FP8/BF8 narrowing follows
        # MODE.FP_DENORM_16_64[1] (MODE[7]) exclusively and ignores FP_DENORM_32.
        # The MI300X FNUZ corpus (all 16 FP_DENORM values) shows the same split.
        lines += [
            '  if (!(wf.fp_denorm_mode_f16_f64() & 2)) { flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS; }',
        ]
    if half:
        # MI455X flushes FP16 subnormal sources when MODE.FP_DENORM_16_64[0] (MODE[6]) is clear
        # (corpus_8192 and gpu0_valu d00/d22/d30 vs d11/d33); FP16_OVFL saturates as for FP32.
        lines += [
            '  if (!(wf.fp_denorm_mode_f16_f64() & 1)) { flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS; }',
        ]
        if stochastic:
            lines += [
                f'  modifiers |= ({selector} & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u;'
            ]
    if arch in ('rdna4', 'cdna5'):
        # On RDNA4 CLAMP suppresses input exceptions. On gfx1250 it selects
        # E5M3 for FP8 and remains unqualified for both formats in strict modes.
        lines += ['  modifiers |= inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u;']
    if stochastic:
        lines += [
            f'  const unsigned byte = ({selector} >> 2) & 3;',
            '  modifiers |= uint64_t(byte) << 16;',
            '  const uint8_t destination_bytes = uint8_t(1u << byte);',
        ]
    else:
        lines += [
            '  modifiers |= ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
            '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
            f'      (({selector} & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u);',
            f'  const uint8_t destination_bytes = ({selector} & 8) ? 0xC : 0x3;',
        ]
    if arch == 'rdna4':
        operands = ', '.join(dst + src)

        def emit(routed: bool) -> str:
            route = '<true>' if routed else ''
            descriptor = (
                ', amdgpu::arith::decode_native_dpp(*this, wf)' if routed else ''
            )
            return '\n'.join(
                lines
                + [
                    f'  amdgpu::arith::execute_float_pack{route}(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                    f'      {operands}, /*half_sources=*/false, destination_bytes{descriptor});',
                ]
            )

        body = RjArithBody(emit(False))
        body.native_dpp_complete = True
        body.native_dpp = emit(True) + '\n'
        return body
    else:
        adapter = 'execute_unary32' if half and not stochastic else 'execute_binary32'
        operands = ', '.join(dst + src)
        source_bytes = ', 0xF' if half and not stochastic else ''
        lines += [
            f'  amdgpu::arith::{adapter}(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
            f'      {operands}{source_bytes}, destination_bytes);',
        ]
    return '\n'.join(lines)


def gen_fp8_widen(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch not in ('rdna4', 'cdna3', 'cdna4', 'cdna5')
        or mnemonic not in FP8_WIDEN_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    half = '_F16_' in mnemonic
    if half and arch != 'cdna5':
        return None
    packed = '_PK_' in mnemonic
    suffix = ''
    if half:
        suffix = ''
    elif arch == 'cdna3':
        suffix = '_gfx942'
    elif arch in ('cdna4', 'cdna5'):
        suffix = '_gfx1250' if arch == 'cdna5' else '_gfx950'
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    selector = 'amdgpu::vop3_opsel(inst_)' if is_vop3 else '0u'
    source_operand, destination_operand = src[0], dst[0]
    lines = []
    if half and not is_vop3:
        operand = src[0] if packed else dst[0]
        bit = 1 if packed else 8
        selector = f'(amdgpu::e32_packed_vgpr_operand({operand}) && ({operand}.encoding_value() & 0x80)) ? {bit}u : 0u'
        lines += [
            f'  auto word_source = amdgpu::e32_word_operand({src[0]});',
            f'  auto word_destination = amdgpu::e32_word_operand({dst[0]});',
        ]
        source_operand, destination_operand = 'word_source', 'word_destination'
    lines += [f'  const unsigned selector = {selector};']
    flags = 'wf.cu().arithmetic_flags()'
    if half:
        lines += [
            '  uint64_t flags = wf.cu().arithmetic_flags();',
            '  if (wf.fp16_ovfl()) flags |= RJ_INTERNAL_ARITH_FP16_OVFL;',
            '  if (!(wf.fp_denorm_mode_f16_f64() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;',
        ]
        flags = 'flags'
    if packed:
        lines += [
            '  const uint64_t modifiers = (selector & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u;',
        ]
    else:
        lines += [
            '  const unsigned byte = ((selector & 1) << 1) | ((selector & 2) >> 1);',
            '  const uint64_t modifiers = (uint64_t(byte) << 16)'
            + (
                ' | (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)'
                if is_vop3
                and mnemonic.endswith('_FP8')
                and (suffix == '_gfx1250' or half)
                else ''
            )
            + (
                ' | ((selector & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)'
                if half
                else ''
            )
            + ';',
        ]
    source_bytes = '(selector & 1) ? 0xC : 0x3' if packed else 'uint8_t(1u << byte)'
    route_setup = list(lines)
    lines += [f'  const uint8_t source_bytes = {source_bytes};']
    if not packed and not is_vop3 and arch in ('cdna3', 'cdna4'):
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_fp8_widen_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    adapter = 'execute_widen32_to_pair' if packed and not half else 'execute_unary32'
    destination = ', (selector & 8) ? 0xC : 0x3' if half and not packed else ''
    operands = f'{destination_operand}, {source_operand}, source_bytes{destination}'
    body = RjArithBody(
        '\n'.join(
            lines
            + [
                f'  amdgpu::arith::{adapter}(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'      {flags}, modifiers,',
                f'      {operands});',
            ]
        )
    )
    if arch == 'rdna4' and not packed:
        # The physical DPP read observes the whole word. The byte selection
        # occurs inside the conversion ABI after routing.
        body.native_dpp_complete = True
        body.native_dpp = (
            '\n'.join(
                route_setup
                + [
                    '  amdgpu::arith::execute_dpp_conversion<false>(*this, wf,',
                    f'      {wave_api(func, 32)}, {wave_api(func, 64)}, {flags}, modifiers, {destination_operand}, {source_operand});',
                ]
            )
            + '\n'
        )
    return body


def gen_byte_nibble_conversion(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in BYTE_NIBBLE_CONVERSION_NAMES
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    byte = conversion_source_byte(mnemonic)
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') else '')
    )
    modifiers = (
        '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) | (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)'
        if is_vop3
        else '0u'
    )
    sdwa = []
    if arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4') and not is_vop3:
        sdwa = [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_byte_conversion_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        flags, {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    setup = [
        '  uint64_t flags = wf.cu().arithmetic_flags();',
        '  if (wf.ieee_mode()) flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;',
        '  if (!(wf.fp_denorm_mode_f32() & 2)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_OUTPUT_DENORMALS;',
        f'  const uint64_t modifiers = {modifiers};',
    ]
    body = RjArithBody(
        '\n'.join(
            setup
            + sdwa
            + [
                f'  amdgpu::arith::execute_unary32(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, flags, modifiers,',
                f'      {dst[0]}, {src[0]}, {1 << byte});',
            ]
        )
    )
    if byte_conversion_native_dpp(arch, is_vop3):
        body.native_dpp_complete = True
        body.native_dpp = (
            '\n'.join(
                setup
                + [
                    f'  amdgpu::arith::execute_dpp_conversion<false>(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                    f'      flags, modifiers, {dst[0]}, {src[0]}, {1 << byte});',
                ]
            )
            + '\n'
        )
    return body


def gen_bit_pack(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if mnemonic == 'V_CVT_PKACCUM_U8_F32' and arch in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
    ):
        if not is_vop3 or len(dst) != 1 or len(src) != 2:
            return None
        if arch in ('cdna3', 'cdna4'):
            suffix = CONVERSION_ARCH_SUFFIX[arch]
            return '\n'.join(
                [
                    '  uint64_t flags = wf.cu().arithmetic_flags();',
                    '  if (!(wf.fp_denorm_mode_f32() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;',
                    '  flags |= uint64_t(wf.fp_round_mode_f32()) << 24;',
                    '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
                    '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
                    '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                    '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
                    f'  amdgpu::arith::execute_byte_pack(wf, rj_internal_arith_v_cvt_pkaccum_u8_f32_w32{suffix},',
                    f'      rj_internal_arith_v_cvt_pkaccum_u8_f32_w64{suffix}, flags, modifiers,',
                    f'      {dst[0]}, {src[0]}, {src[1]}, {dst[0]});',
                ]
            )
        return '\n'.join(
            [
                '  amdgpu::arith::execute_byte_pack(wf, rj_internal_arith_v_cvt_pkaccum_u8_f32_w32,',
                '      rj_internal_arith_v_cvt_pkaccum_u8_f32_w64, wf.cu().arithmetic_flags(), 0,',
                f'      {dst[0]}, {src[0]}, {src[1]}, {dst[0]});',
            ]
        )
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in BIT_PACK_NAMES
        or not is_vop3
    ):
        return None
    half = mnemonic == 'V_PACK_B32_F16'
    if len(dst) != 1 or len(src) != (2 if half else 3):
        return None
    func = 'rj_internal_arith_' + mnemonic.lower() + CONVERSION_ARCH_SUFFIX[arch]
    lines = ['  uint64_t flags = wf.cu().arithmetic_flags();']
    denorm = 'fp_denorm_mode_f16_f64' if half else 'fp_denorm_mode_f32'
    lines += [
        f'  if (!(wf.{denorm}() & 1)) flags |= RJ_INTERNAL_ARITH_FP_FLUSH_INPUT_DENORMALS;'
    ]
    if half:
        lines += ['  if (wf.ieee_mode()) flags |= RJ_INTERNAL_ARITH_FP_IEEE_MODE;']
        if arch in ('cdna3', 'cdna4'):
            lines += [
                '  if (inst_.clamp && wf.exec() &&',
                '      (flags & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
                '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                '    wf.report_instruction_execution_error(',
                '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                '    return;',
                '  }',
                '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;',
            ]
        elif arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5'):
            lines += [
                '  if (!wf.dx10_clamp()) flags |= RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF;'
            ]
    if not half:
        lines += ['  flags |= uint64_t(wf.fp_round_mode_f32()) << 24;']
    terms = []
    if half:
        lines += ['  const uint32_t opsel = amdgpu::vop3_opsel(inst_);']
    for i, operand in enumerate('AB' if half else 'A'):
        terms += [
            f'((inst_.abs & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_ABS_{operand} : 0u)',
            f'((inst_.neg & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_NEG_{operand} : 0u)',
        ]
        if half:
            terms += [
                f'((opsel & {1 << i}) ? RJ_INTERNAL_ARITH_ALU_HIGH_{operand} : 0u)'
            ]
    if not half or arch.startswith('rdna'):
        terms += ['(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)']
    lines += ['  const uint64_t modifiers = ' + ' | '.join(terms) + ';']
    helper = 'execute_float_pack' if half else 'execute_byte_pack'
    operands = ', '.join(dst + src) + (', /*half_sources=*/true' if half else '')

    def emit(call: str, arguments: str, setup: tuple[str, ...] = ()) -> str:
        return '\n'.join(
            [
                *lines,
                *setup,
                f'  amdgpu::arith::{call}(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                '      flags, modifiers,',
                f'      {arguments});',
            ]
        )

    body = RjArithBody(emit(helper, operands))
    if arch in ('rdna3', 'rdna3_5', 'rdna4'):
        body.native_dpp_complete = True
        body.native_dpp = (
            emit(
                'execute_float_pack<true>' if half else helper,
                operands + (', 0xf, route' if half else ', &route'),
                ('  const auto route = amdgpu::arith::decode_native_dpp(*this, wf);',),
            )
            + '\n'
        )
    return body


def gen_float_binary64(ctx: ExecuteContext) -> str | None:
    # The integer exponent occupies one VGPR, not a floating-point pair.
    if ctx.inst.name == 'V_LDEXP_F64':
        return gen_float64_word(ctx)
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    allowed = BINARY_F64.get(arch, set())
    if arch in ('cdna1', 'cdna2', *OLDER_RADEON_F64):
        allowed = allowed | {'V_ADD_F64', 'V_MUL_F64', 'V_LDEXP_F64'}
    if mnemonic not in allowed:
        return None
    if len(dst) != 1 or len(src) != 2:
        return None
    func = 'rj_internal_arith_' + mnemonic.lower()
    if arch in OLDER_RADEON_F64 and mnemonic in ('V_ADD_F64', 'V_MUL_F64'):
        func += '_gfx10'
    elif arch.startswith('cdna') and mnemonic in {'V_ADD_F64', 'V_MUL_F64'}:
        func += (
            '_gfx1250'
            if arch == 'cdna5'
            else '_gfx942' if arch == 'cdna3' else '_gfx950'
        )
    elif arch in ('rdna4', 'cdna5') and mnemonic in {'V_ADD_F64', 'V_MUL_F64'}:
        func += '_gfx12'
    # MI300X and MI350X legacy selection returns the first NaN, like the unsuffixed entries.
    if (arch in ('cdna1', 'cdna2') and mnemonic in SELECTION_F64[arch]) or (
        mnemonic == 'V_LDEXP_F64'
        and arch in ('cdna1', 'cdna2', 'cdna3', *OLDER_RADEON_F64)
    ):
        func += '_gfx942'
    elif mnemonic == 'V_LDEXP_F64' and arch == 'cdna4':
        func += '_gfx950'
    lines = (
        [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        if is_vop3
        else ['  const uint64_t modifiers = 0;']
    )
    if arch == 'cdna5' and mnemonic in SELECTION_F64[arch]:
        func += '_gfx1250'
    if (
        arch in OLDER_SELECTION_ARCHS
        and not (arch in OLDER_RADEON_F64 and mnemonic in {'V_ADD_F64', 'V_MUL_F64'})
        and not (arch.startswith('rdna') and mnemonic in SELECTION_F64[arch])
    ):
        lines = inherited_half_qualification_guard(arch) + lines
    if arch in ('cdna3', 'cdna4') and mnemonic in SELECTION_F64[arch] and is_vop3:
        # Guard unmeasured VOP3 modifier combinations in mode 3 before writeback.
        unmeasured = (
            'inst_.omod == 3' if arch == 'cdna3' else '(inst_.omod != 0 || inst_.clamp)'
        )
        lines = [
            f'  if ({unmeasured} && wf.exec() &&',
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(',
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ] + lines
    lines += [
        f'  amdgpu::arith::execute_float_binary64(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        '      wf.cu().arithmetic_flags(), modifiers,',
        f'      {dst[0]}, {src[0]}, {src[1]}, {str(arch not in ("rdna4", "cdna5")).lower()});',
    ]
    return '\n'.join(lines)


def gen_float_fma64(ctx: ExecuteContext) -> str | None:
    """Emit VOP3 FP64 FMA, or decline unsupported architectures/forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if (
        arch
        not in (
            'rdna1',
            'rdna2',
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna1',
            'cdna2',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic != 'V_FMA_F64'
        or not is_vop3
    ):
        return None
    if len(dst) != 1 or len(src) != 3:
        return None
    suffix = FMA64_ARCH_SUFFIX[arch]
    func = 'rj_internal_arith_v_fma_f64' + suffix
    return '\n'.join(
        [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
            '      ((inst_.abs & 4) ? RJ_INTERNAL_ARITH_ALU_ABS_C : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
            '      ((inst_.neg & 4) ? RJ_INTERNAL_ARITH_ALU_NEG_C : 0u) |',
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            f'  amdgpu::arith::execute_float_ternary64(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            '      wf.cu().arithmetic_flags(), modifiers,',
            f'      {dst[0]}, {src[0]}, {src[1]}, {src[2]}, {str(arch in ("rdna1", "rdna2", "rdna3", "rdna3_5", "cdna1", "cdna2", "cdna3", "cdna4")).lower()});',
        ]
    )


def gen_float64_word(ctx: ExecuteContext) -> str | None:
    """Bind FP64 LDEXP and the architecture-specific TRIG_PREOP output policy."""
    arch, mnemonic = ctx.arch_name, ctx.inst.name
    older = arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
    if (
        arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5')
        and not older
    ):
        return None
    if not ctx.is_vop3 or mnemonic not in {'V_LDEXP_F64', 'V_TRIG_PREOP_F64'}:
        return None
    if len(ctx.dst_ops) != 1 or len(ctx.src_ops) != 2:
        return None
    ldexp = mnemonic == 'V_LDEXP_F64'
    legacy_preop = not ldexp and (older or arch.startswith('cdna'))
    suffix = (
        '_gfx950'
        if arch == 'cdna4'
        else (
            '_gfx908'
            if older and not ldexp
            else (
                '_gfx942'
                if older or arch == 'cdna3'
                else (
                    '_gfx1250'
                    if legacy_preop
                    else '_gfx12' if arch in ('rdna4', 'cdna5') else ''
                )
            )
        )
    )
    if ldexp and arch in ('rdna1', 'rdna2', 'cdna5'):
        suffix = '_gfx1250' if arch == 'cdna5' else '_gfx10'
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    wave32 = wave_api(func, 32)
    wave64 = 'nullptr' if arch == 'cdna5' and legacy_preop else wave_api(func, 64)
    rounding = ', /*preop_rounding=*/true' if legacy_preop else ''
    rdna3_policy = older or arch in ('rdna3', 'rdna3_5', 'cdna3', 'cdna4')
    guard = (
        cdna4_qualification_guard()
        if arch == 'cdna4' and ldexp
        else cdna_qualification_guard(arch) if ldexp else []
    )
    if legacy_preop and arch in ('rdna1', 'rdna2'):
        # The inherited model scales a different table tail under guest ROUND.
        # Only loose arithmetic uses that table.
        guard += [
            '  const uint64_t policy = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  const bool legacy_numeric = policy == RJ_INTERNAL_ARITH_SEMANTICS_LOOSE;',
        ]
        native = 'rj_internal_arith_v_trig_preop_f64'
        wave32 = f'legacy_numeric ? {wave32} : {wave_api(native, 32)}'
        wave64 = f'legacy_numeric ? {wave64} : {wave_api(native, 64)}'
        rounding = ', /*preop_rounding=*/legacy_numeric'
    lines = guard + [
        '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
        '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
        '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        f'  amdgpu::arith::execute_float64_word(wf, {wave32}, {wave64}, wf.cu().arithmetic_flags(), modifiers,',
        f'      {ctx.dst_ops[0]}, {ctx.src_ops[0]}, {ctx.src_ops[1]}, {str(rdna3_policy).lower()}, /*ldexp=*/{str(ldexp).lower()}{rounding});',
    ]
    return '\n'.join(lines)


# MUL carries its inherited nearest-even exception classifier into rj-arith.


def gen_older_ldexp32(ctx: ExecuteContext) -> str | None:
    """Scale a floating source by an unmodified signed integer exponent."""
    if (
        ctx.arch_name not in OLDER_LDEXP_F32
        or ctx.inst.name != 'V_LDEXP_F32'
        or not ctx.is_vop3
        or len(ctx.dst_ops) != 1
        or len(ctx.src_ops) != 2
    ):
        return None
    # The inherited LDEXP operation ignores source modifiers on its integer exponent.
    suffix = '_gfx10' if ctx.arch_name.startswith('rdna') else '_gfx942'
    return '\n'.join(
        [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            f'  amdgpu::arith::execute_float_binary32(wf, rj_internal_arith_v_ldexp_f32_w32{suffix},',
            f'      rj_internal_arith_v_ldexp_f32_w64{suffix}, wf.cu().arithmetic_flags(), modifiers,',
            f'      {ctx.dst_ops[0]}, {ctx.src_ops[0]}, {ctx.src_ops[1]},',
            '      /*rdna3=*/true);',
        ]
    )


def gen_float_binary32(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    older_legacy_mul = mnemonic == OLDER_LEGACY_MULTIPLY_F32.get(arch)
    # gfx90a's Legacy MUL has only the VOP3 encoding.
    if older_legacy_mul and arch == 'cdna2' and not is_vop3:
        return None
    legacy_mul = (
        older_legacy_mul
        or (arch in ('cdna3', 'cdna4') and mnemonic == 'V_MUL_LEGACY_F32')
        or (arch == 'cdna5' and mnemonic == 'V_MUL_DX9_ZERO_F32')
    )
    ordinary = {'V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32'}
    gfx908 = arch == 'cdna1' and mnemonic in ordinary
    cdna_binary = (
        arch in ('cdna3', 'cdna4', 'cdna5') and mnemonic in CDNA_FP32_ARITHMETIC
    )
    if not legacy_mul and mnemonic not in BINARY_F32:
        return None
    allowed = SELECTION_F32.get(arch, set())
    if arch in ('rdna3', 'rdna3_5', 'rdna4'):
        allowed = allowed | BINARY_ARITHMETIC_F32
    elif arch in ('cdna3', 'cdna4', 'cdna5'):
        allowed = allowed | CDNA_FP32_ARITHMETIC
    if arch in OLDER_BINARY_F32 or gfx908:
        allowed = allowed | ordinary
    if not legacy_mul and mnemonic not in allowed:
        return None
    if len(dst) != 1 or len(src) != 2:
        return None
    arithmetic = mnemonic in BINARY_ARITHMETIC_F32
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + (
            '_gfx1250'
            if legacy_mul and arch == 'cdna5'
            else (
                '_gfx950'
                if legacy_mul and arch == 'cdna4'
                else '_gfx12' if arch in ('rdna4', 'cdna5') and arithmetic else ''
            )
        )
    )
    if gfx908 and mnemonic in ('V_ADD_F32', 'V_MUL_F32'):
        func += '_gfx908'
    if older_legacy_mul:
        func = 'rj_internal_arith_v_mul_legacy_f32'
    # MI300X and MI350X legacy selection returns the first NaN, like the unsuffixed entries. In
    # bit-exact modes those also apply SDWA OMOD/CLAMP as VOP3 does, which both GPUs match.
    if arch in ('cdna1', 'cdna2') and mnemonic in SELECTION_F32[arch]:
        func += '_gfx942'
    if arch == 'cdna5' and mnemonic in SELECTION_F32.get(arch, set()):
        func += '_gfx1250'
    if arch == 'cdna5' and mnemonic in {
        'V_ADD_F32',
        'V_SUB_F32',
        'V_SUBREV_F32',
        'V_MUL_F32',
    }:
        func = 'rj_internal_arith_' + mnemonic.lower() + '_gfx1250'
    if arch in ('cdna3', 'cdna4') and mnemonic == 'V_LDEXP_F32':
        func += '_gfx950' if arch == 'cdna4' else '_gfx942'
    if arch == 'cdna5' and mnemonic == 'V_LDEXP_F32':
        func = 'rj_internal_arith_v_ldexp_f32_gfx1250'
    calibrated_cdna4 = arch == 'cdna4' and (
        mnemonic
        in {'V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32', 'V_LDEXP_F32'}
        or legacy_mul
    )
    lines = (
        cdna4_qualification_guard(
            e32_routed=not is_vop3,
            reject_active_fp32_sdwa_omod=not is_vop3,
        )
        if calibrated_cdna4
        else (
            cdna_qualification_guard(arch)
            if mnemonic
            in {'V_ADD_F32', 'V_SUB_F32', 'V_SUBREV_F32', 'V_MUL_F32', 'V_LDEXP_F32'}
            else []
        )
    )
    if (
        arch in OLDER_SELECTION_ARCHS
        and not arch.startswith('rdna')
        and mnemonic in SELECTION_F32[arch]
    ):
        lines = inherited_half_qualification_guard(arch) + lines
    if arch == 'cdna4' and mnemonic in SELECTION_F32[arch] and is_vop3:
        # MI350X V_MIN/MAX_F32 VOP3 captures cover plain, clamp, and mul:2; guard mul:4/div:2 in mode 3.
        lines = [
            '  if (inst_.omod >= 2 && wf.exec() &&',
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(',
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ] + lines
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            *(
                ['      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |']
                if mnemonic != 'V_LDEXP_F32'
                else []
            ),
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            *(
                ['      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |']
                if mnemonic != 'V_LDEXP_F32'
                else []
            ),
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        modifiers = 'modifiers'
    if older_legacy_mul:
        if arch in ('rdna1', 'rdna2') and not is_vop3:
            lines += [
                '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
                f'    amdgpu::arith::execute_sdwa_binary32(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'        wf.cu().arithmetic_flags(), 0, {dst[0]}, {src[0]}, {src[1]}, true);',
                '    return;',
                '  }',
            ]
        return rdna_ordinary_arithmetic_body(
            ctx,
            func,
            lines
            + [
                f'  amdgpu::arith::execute_legacy_multiply32(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'      wf.cu().arithmetic_flags(), {modifiers}, {dst[0]}, {src[0]}, {src[1]});',
            ],
        )
    wave32 = wave_api(func, 32)
    wave64 = wave_api(func, 64)
    if arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5') and mnemonic in ordinary:
        wave32, wave64 = (wave_api(func + "_gfx10", w) for w in (32, 64))
    controls = f'/*rdna3=*/{str(arch in ("rdna3", "rdna3_5", "cdna1", "cdna3", "cdna4", *OLDER_BINARY_F32)).lower()}'
    helper, receiver = 'execute_float_binary32', 'wf'
    if arch in ('cdna3', 'cdna4') and not is_vop3:
        helper, receiver = 'execute_cdna_binary32', '*this, wf'
    if (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4', 'rdna1', 'rdna2')
        and not is_vop3
        and mnemonic in SELECTION_F32[arch]
    ):
        helper, receiver = 'execute_sdwa_selection<32>', '*this, wf'
        # MI300X applies SDWA OMOD/CLAMP to MIN/MAX F32 exactly as VOP3 does.
        if arch == 'cdna3':
            helper = 'execute_sdwa_selection<32, true>'
    if gfx908 and not is_vop3:
        helper, receiver = 'execute_cdna1_binary32', '*this, wf'
    if (
        (arch in OLDER_BINARY_F32 or cdna_binary and arch != 'cdna5')
        and not is_vop3
        and mnemonic in ordinary
    ):
        helper, receiver = 'execute_sdwa_binary32', '*this, wf'
    lines += [
        f'  amdgpu::arith::{helper}({receiver}, {wave32}, {wave64},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {src[1]},',
        f'      {controls});',
    ]
    if arch.startswith('rdna') and mnemonic in (
        'V_MUL_DX9_ZERO_F32',
        'V_MUL_LEGACY_F32',
    ):
        return rdna_ordinary_arithmetic_body(ctx, func, lines)
    body = with_selection_dpp(
        ctx, func, rdna_ordinary_arithmetic_body(ctx, func, lines)
    )
    if arch in ('cdna3', 'cdna4') and not is_vop3 and mnemonic in SELECTION_F32[arch]:
        body.dpp_prefix = (
            '  if ((inst_.src0 == amdgpu::SRC_DPP || inst_.src0 == amdgpu::SRC_SDWA) && wf.exec() &&\n'
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==\n'
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {\n'
            '    wf.report_instruction_execution_error(\n'
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
            '    return;\n'
            '  }\n'
        )
    if arch.startswith('rdna') and mnemonic in ordinary:
        native = (
            'rj_internal_arith_'
            + mnemonic.lower()
            + ('_gfx12' if arch == 'rdna4' else '_gfx10')
        )
        uniform_rhs = '<true>' if arch == 'rdna3_5' and mnemonic == 'V_ADD_F32' else ''
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_binary_f32{uniform_rhs}(*this, wf, {wave_api(native, 32)}, '
            f'{wave_api(native, 64)}, {dst[0]}, {src[0]}, {src[1]}, {str(arch != "rdna4").lower()});\n'
        )

    return body


def gen_float_mad32(ctx: ExecuteContext) -> str | None:
    """Bind separately rounded older MAD forms, keeping implicit/literal roles."""
    if ctx.arch_name not in ('cdna1', 'cdna2', 'rdna1'):
        return None
    name = ctx.inst.name
    if name not in {
        'V_MAC_F32',
        'V_MAC_LEGACY_F32',
        'V_MAD_F32',
        'V_MAD_LEGACY_F32',
        'V_MADMK_F32',
        'V_MADAK_F32',
    }:
        return None
    second = 'src1' if ctx.is_vop3 else 'vsrc1'
    a, b, c = 'src0', second, 'src2'
    accumulate = name.startswith('V_MAC')
    if accumulate:
        c = 'vdst'
    elif name == 'V_MADMK_F32':
        b, c = 'simm32', second
    elif name == 'V_MADAK_F32':
        c = 'simm32'
    func = 'rj_internal_arith_v_mad' + ('_legacy' if 'LEGACY' in name else '') + '_f32'
    if ctx.arch_name == 'rdna1':
        func += '_gfx1010'
    lines = [] if ctx.arch_name == 'rdna1' else unqualified_half_guard()
    modifiers = '0'
    if ctx.is_vop3:
        terms = []
        for index, operand in enumerate('AB' if accumulate else 'ABC'):
            terms += [
                f'((inst_.abs & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_ABS_{operand} : 0u)',
                f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_NEG_{operand} : 0u)',
            ]
        terms += [
            '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
        ]
        lines.append('  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';')
        modifiers = 'modifiers'
    lines += [
        '  amdgpu::arith::execute_float_fma32<false>(wf,',
        f'      {wave_api(func, 32)},',
        f'      {wave_api(func, 64)}, wf.cu().arithmetic_flags(), {modifiers}, vdst, {a}, {b}, {c}, true);',
    ]
    body = RjArithBody('\n'.join(lines))
    if ctx.arch_name == 'rdna1' and name == 'V_MAC_F32' and not ctx.is_vop3:
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_float_operands<false, true, true>(*this, wf, '
            f'{wave_api(func, 32)}, {wave_api(func, 64)}, true, vdst, {a}, {b}, vdst);\n'
        )
    return body


def gen_float_fma32(ctx: ExecuteContext) -> str | None:
    """Emit FP32 FMA, FMAC and literal forms; decline unsupported forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    cdna_dx9 = arch == "cdna5" and mnemonic == "V_FMA_DX9_ZERO_F32"
    if (
        not cdna_dx9
        and not (arch == 'rdna2' and mnemonic in GFX10_LEGACY_FMA)
        and (
            arch
            not in (
                'rdna3',
                'rdna3_5',
                'rdna4',
                'cdna3',
                'cdna4',
                'cdna5',
                *OLDER_NATIVE_FMA,
            )
            or mnemonic not in FMA_F32
        )
    ):
        return None
    if arch in OLDER_NATIVE_FMA and 'DX9_ZERO' in mnemonic:
        return None
    if arch in ('rdna4', 'cdna5') and mnemonic == 'V_FMAC_DX9_ZERO_F32':
        return None
    if (
        not cdna_dx9
        and arch.startswith('cdna')
        and mnemonic not in CDNA_FP32_ARITHMETIC
    ):
        return None
    pre_gfx12 = arch in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5') and (
        mnemonic in ('V_FMA_F32', 'V_FMAC_F32', 'V_FMAAK_F32', 'V_FMAMK_F32')
    )
    accumulate = mnemonic in ('V_FMAC_F32', 'V_FMAC_DX9_ZERO_F32', 'V_FMAC_LEGACY_F32')
    if len(dst) != 1 or len(src) != (2 if accumulate else 3):
        return None
    # The FMA API explicitly represents the accumulator/literal input, so
    # staging the destination cannot discard its old value.
    inputs = src + dst if accumulate else src
    dx9 = 'DX9_ZERO' in mnemonic or mnemonic in GFX10_LEGACY_FMA
    func = 'rj_internal_arith_v_fma' + ('_dx9_zero' if dx9 else '') + '_f32'
    if arch == 'cdna5' and not dx9:
        func += '_gfx1250'
    elif arch in ('rdna4', 'cdna5'):
        func += '_gfx12'
    lines = (
        unqualified_half_guard()
        if arch in OLDER_NATIVE_FMA and not pre_gfx12
        else (
            cdna4_qualification_guard(
                e32_routed=not is_vop3
                and mnemonic not in ('V_FMAMK_F32', 'V_FMAAK_F32')
            )
            if arch == 'cdna4'
            and mnemonic in ('V_FMA_F32', 'V_FMAC_F32', 'V_FMAMK_F32', 'V_FMAAK_F32')
            else cdna_qualification_guard(arch)
        )
    )
    modifiers = '0'
    if is_vop3:
        lines += [
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
        ]
        if not accumulate:
            lines += [
                '      ((inst_.abs & 4) ? RJ_INTERNAL_ARITH_ALU_ABS_C : 0u) |',
                '      ((inst_.neg & 4) ? RJ_INTERNAL_ARITH_ALU_NEG_C : 0u) |',
            ]
        lines += [
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        modifiers = 'modifiers'
    wave32 = wave_api(func, 32)
    wave64 = wave_api(func, 64)
    if pre_gfx12:
        gfx10_w32, gfx10_w64 = (wave_api(func + '_gfx10', width) for width in (32, 64))
        if (not is_vop3 and mnemonic == 'V_FMAC_F32') or (
            is_vop3 and arch in ('rdna3', 'rdna3_5')
        ):
            # DPP and SDWA retain their separate decoded routes and policy gates.
            lines += [
                '  const bool routed = inst_.src0 == amdgpu::SRC_DPP ||',
                '      amdgpu::dpp::is_src_dpp8(inst_.src0) || inst_.src0 == amdgpu::SRC_SDWA;',
            ]
            if arch in ('rdna1', 'rdna2'):
                lines += [
                    '  if (routed) {',
                    *['  ' + line for line in unqualified_half_guard()],
                    '  }',
                ]
            wave32 = f'(routed ? {wave32} : {gfx10_w32})'
            wave64 = f'(routed ? {wave64} : {gfx10_w64})'
        else:
            wave32, wave64 = gfx10_w32, gfx10_w64
    lines += [
        f'  amdgpu::arith::execute_float_fma32<{str(dx9).lower()}>(wf,',
        f'      {wave32},',
        f'      {wave64},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {", ".join(inputs)},',
        f'      {str(arch in OLDER_NATIVE_FMA or arch in ("rdna2", "rdna3", "rdna3_5", "cdna3", "cdna4")).lower()});',
    ]
    body = RjArithBody(rdna_ordinary_arithmetic_body(ctx, func, lines))
    if arch.startswith('rdna') and mnemonic in ('V_FMA_F32', 'V_FMAC_F32'):
        target = func + '_gfx10' if arch != 'rdna4' else func

        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_float_operands<false, true, {str(accumulate).lower()}>(*this, wf, '
            f'{wave_api(target, 32)}, {wave_api(target, 64)}, {str(arch != "rdna4").lower()}, '
            f'{dst[0]}, {", ".join(inputs)});\n'
        )
    if mnemonic == 'V_FMA_DX9_ZERO_F32' and arch in ('rdna3', 'rdna3_5', 'rdna4'):
        # Fused DX9 has a silent, status-parameterless ABI even for VOP3 DPP.
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_float_operands<false, true, false, true>(*this, wf, '
            f'{wave_api(func, 32)}, {wave_api(func, 64)}, {str(arch != "rdna4").lower()}, '
            f'{dst[0]}, {", ".join(inputs)});\n'
        )
    return body


def gen_mixed_fma(ctx: ExecuteContext) -> str | None:
    """Emit mixed FP16/FP32 FMA, or decline unsupported forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    enc_name = ctx.enc_name
    opsel_exprs = ctx.opsel_exprs
    hi_c_expr = ctx.op_sel_hi_2_expr
    older_radeon = arch in ('rdna1', 'rdna2')
    bf16 = arch == 'cdna5' and mnemonic in MIXED_BF16_NAMES
    legacy_mad = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4') and mnemonic in {
        'V_MAD_MIX_F32',
        'V_MAD_MIXLO_F16',
        'V_MAD_MIXHI_F16',
    }
    if (
        not bf16
        and not legacy_mad
        and (
            (not older_radeon and arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna5'))
            or mnemonic not in MIXED_FMA_NAMES
        )
    ):
        return None
    if enc_name != 'ENC_VOP3P' or len(dst) != 1 or len(src) != 3:
        return None
    low, high = opsel_exprs
    terms = ['(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)']
    narrow = []
    for index, source in enumerate('ABC'):
        selected = f'({high} & {1 << index})' if index < 2 else hi_c_expr
        terms += [
            f'({selected} ? RJ_INTERNAL_ARITH_MIX_{"BF16" if bf16 else "F16"}_{source} : 0u)',
            f'(({low} & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_HIGH_{source} : 0u)',
            f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_NEG_{source} : 0u)',
            f'((inst_.neg_hi & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_ABS_{source} : 0u)',
        ]
        narrow += [
            f'({selected} && amdgpu::is_inline_float_src(inst_.src{index}) ? {1 << index}u : 0u)'
        ]
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + (
            '_gfx908'
            if arch == 'cdna1'
            else (
                '_gfx942'
                if arch == 'cdna3'
                else (
                    '_gfx950'
                    if arch == 'cdna4'
                    # gfx1250 shares RDNA4's mixed-FMA values but not its qualified exception
                    # status, so it routes through the isolated _gfx1250 entries.
                    else (
                        '_gfx1250'
                        if not bf16 and arch == 'cdna5'
                        else '_gfx12' if not bf16 and arch == 'rdna4' else ''
                    )
                )
            )
        )
    )
    byte_mask = (
        '0xF'
        if mnemonic in ('V_FMA_MIX_F32', 'V_MAD_MIX_F32', 'V_FMA_MIX_F32_BF16')
        else '0xC' if 'MIXHI' in mnemonic else '0x3'
    )
    if bf16:
        return '\n'.join(
            [
                '  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';',
                f'  amdgpu::arith::execute_mixed_bf16(wf, {wave_api(func, 32)},',
                '      wf.cu().arithmetic_flags(), modifiers,',
                f'      {dst[0]}, {", ".join(src)}, {byte_mask});',
            ]
        )
    lines = [
        '  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';',
        '  const unsigned narrow_sources = ' + ' | '.join(narrow) + ';',
    ]
    operands = ', '.join(dst + src)
    pre12 = older_radeon or arch in (
        'rdna3',
        'rdna3_5',
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
    )
    profile = f'{str(pre12).lower()}, {str(arch == "cdna1").lower()}'

    def emit(native: bool) -> str:
        extra = ', &route' if native else ''
        setup = (
            ['  const auto route = amdgpu::arith::decode_native_dpp(*this, wf);']
            if native
            else []
        )
        return '\n'.join(
            lines
            + setup
            + [
                f'  amdgpu::arith::execute_mixed_fma(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                '      wf.cu().arithmetic_flags(), modifiers,',
                f'      {operands}, narrow_sources, {byte_mask}, {profile}{extra});',
            ]
        )

    body = RjArithBody(emit(False))
    if arch in ('rdna3', 'rdna3_5', 'rdna4'):
        body.native_dpp_complete = True
        body.native_dpp = emit(True) + '\n'
    return body


def inherited_half_qualification_guard(arch: str) -> list[str]:
    """Reject strict requests when reuse does not establish target qualification."""
    if not arch.startswith('cdna') and arch not in ('rdna1', 'rdna2'):
        return []
    return unqualified_half_guard()


def unqualified_half_guard() -> list[str]:
    """Skip empty EXEC; reject active strict requests for an unqualified model."""
    return [
        '  if (!wf.exec()) {',
        '    return;',
        '  }',
        '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
        '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
        '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
        '    wf.report_instruction_execution_error(',
        '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
        '    return;',
        '  }',
    ]


def cdna_qualification_guard(arch: str) -> list[str]:
    """Skip empty EXEC before rejecting unqualified strict CDNA requests."""
    if not arch.startswith('cdna'):
        return []
    return inherited_half_qualification_guard(arch)


def rdna_fract_body(ctx: ExecuteContext) -> RjArithBody | None:
    """Bind ordinary and routed native FRACT with guest rounding for every encoding."""
    if len(ctx.dst_ops) != 1 or len(ctx.src_ops) != 1:
        return None
    arch = ctx.arch_name
    bits = 16 if ctx.inst.name.endswith('F16') else 32
    gfx10 = arch in ('rdna1', 'rdna2')
    pre12 = str(arch != 'rdna4').lower()
    func = (
        'rj_internal_arith_'
        + ctx.inst.name.lower()
        + ('_gfx11' if arch != 'rdna4' else '_gfx1201')
    )
    dst, src = ctx.dst_ops[0], ctx.src_ops[0]
    lines = []
    if gfx10 and not ctx.is_vop3:
        sdwa_func = 'rj_internal_arith_' + ctx.inst.name.lower() + '_gfx10'
        # FP16 SDWA always publishes causes; FP32 SDWA opts in.
        sdwa = (
            'execute_half_unary_sdwa'
            if bits == 16
            else 'execute_float_unary_sdwa<true>'
        )
        tag = ', RJ_INTERNAL_ARITH_ALU_SDWA' if bits == 16 else ''
        lines.extend(
            [
                '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
                f'    amdgpu::arith::{sdwa}(*this, wf, {wave_api(sdwa_func, 32)}, {wave_api(sdwa_func, 64)},',
                f'        wf.cu().arithmetic_flags(), {dst}, {src}{tag});',
                '    return;',
                '  }',
            ]
        )
    mode = '0'
    if ctx.is_vop3:
        terms = [
            '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
            '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
            '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
        ]
        if bits == 16 and not gfx10:
            terms.append(
                '(uint64_t(amdgpu::vop3_opsel(inst_) & 9) * RJ_INTERNAL_ARITH_ALU_HIGH_A)'
            )
        lines.append('  const uint64_t modifiers = ' + ' | '.join(terms) + ';')
        mode = 'modifiers'
    lines.extend(
        [
            f'  amdgpu::arith::execute_float_unary{bits}(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'      wf.cu().arithmetic_flags(), {mode}, {dst}, {src}, {pre12}, /*guest_rounding=*/true);',
        ]
    )
    result = RjArithBody('\n'.join(lines))
    if gfx10 and ctx.is_vop3:
        return result
    result.native_dpp = (
        f'  amdgpu::arith::execute_dpp_sfu<{bits}, true>(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)}, '
        f'{dst}, {src}, {pre12});\n'
    )
    return result


def rdna_ordinary_arithmetic_body(
    ctx: ExecuteContext, numeric_func: str, lines: list[str]
) -> str:
    """Select the qualified RDNA arithmetic ABI and the native handler for legal DPP forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    body = '\n'.join(lines)
    if arch not in ('rdna1', 'rdna2', 'rdna3', 'rdna3_5', 'rdna4') or mnemonic not in {
        'V_ADD_F16',
        'V_SUB_F16',
        'V_SUBREV_F16',
        'V_MUL_F16',
        'V_FMA_F16',
        'V_PK_ADD_F16',
        'V_PK_MUL_F16',
        'V_PK_FMA_F16',
        'V_MUL_LEGACY_F32',
        'V_MUL_DX9_ZERO_F32',
        *GFX10_LEGACY_FMA,
        'V_FMAC_F16',
        'V_FMAAK_F16',
        'V_FMAMK_F16',
        'V_PK_FMAC_F16',
    }:
        return body
    if mnemonic in GFX10_LEGACY_FMA:
        # These guard-only gfx10 bindings reuse the already status-preserving DX9 FMA ABI.
        new_func = numeric_func
    else:
        native_name = (
            'v_mul_dx9_zero_f32' if mnemonic == 'V_MUL_LEGACY_F32' else mnemonic.lower()
        )
        if mnemonic in ('V_FMAC_F16', 'V_FMAAK_F16', 'V_FMAMK_F16'):
            native_name = 'v_fma_f16'
        new_func = (
            'rj_internal_arith_'
            + native_name
            + ('_gfx1201' if arch == 'rdna4' else '_gfx11')
        )
    native_half = mnemonic in {
        'V_ADD_F16',
        'V_SUB_F16',
        'V_SUBREV_F16',
        'V_MUL_F16',
        'V_FMA_F16',
        'V_FMAC_F16',
    }
    native_dx9 = mnemonic in {'V_MUL_DX9_ZERO_F32', 'V_MUL_LEGACY_F32'}
    native_packed = mnemonic == 'V_PK_FMAC_F16' and not ctx.is_vop3
    routed = (
        ctx.enc_name in ('ENC_VOP1', 'ENC_VOP2')
        or arch in ('rdna3', 'rdna3_5', 'rdna4')
    ) and not (native_half or native_dx9 or native_packed)
    guard = '\n'.join(unqualified_half_guard())
    if guard in body:
        body = body.replace(
            guard, '  if (routed) {\n' + guard + '\n  }' if routed else ''
        )
    for width in (32, 64):
        old, new = wave_api(numeric_func, width), wave_api(new_func, width)
        if old != new:
            body = body.replace(old, f'(routed ? {old} : {new})' if routed else new)
    if routed:
        body = (
            '  const bool routed = inst_.src0 == amdgpu::SRC_DPP || '
            'amdgpu::dpp::is_src_dpp8(inst_.src0) || inst_.src0 == amdgpu::SRC_SDWA;\n'
        ) + body
    if native_packed:
        split = arch not in ('rdna1', 'rdna2')
        target = new_func if split else 'rj_internal_arith_v_pk_fmac_f16_gfx10'
        result = RjArithBody(body)

        result.native_dpp = (
            f'  amdgpu::arith::execute_dpp_packed_fmac<{str(split).lower()}>(*this, wf, {wave_api(target, 32)}, {wave_api(target, 64)}, '
            f'{str(arch != "rdna4").lower()}, {", ".join([*ctx.dst_ops, *ctx.src_ops])});\n'
        )
        return result
    if native_dx9:
        result = RjArithBody(body)

        result.native_dpp = (
            f'  amdgpu::arith::execute_dpp_binary_f32(*this, wf, {wave_api(new_func, 32)}, {wave_api(new_func, 64)}, '
            f'{", ".join([*ctx.dst_ops, *ctx.src_ops])}, {str(arch != "rdna4").lower()});\n'
        )
        return result
    if native_half:
        result = RjArithBody(body)
        if ctx.is_vop3 and arch in ('rdna1', 'rdna2'):
            return result
        acc = mnemonic == 'V_FMAC_F16'
        operands = [*ctx.dst_ops, *ctx.src_ops, *(ctx.dst_ops if acc else [])]

        result.native_dpp = (
            f'  amdgpu::arith::execute_dpp_float_operands<true, true, {str(acc).lower()}>(*this, wf, '
            f'{wave_api(new_func, 32)}, {wave_api(new_func, 64)}, {str(arch != "rdna4").lower()}, '
            f'{", ".join(operands)});\n'
        )
        return result
    return body


def gen_packed_fma16(ctx: ExecuteContext) -> str | None:
    """Emit packed FP16 ternary arithmetic/selection or accumulator forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    enc_name = ctx.enc_name
    opsel_exprs = ctx.opsel_exprs
    hi_c_expr = ctx.op_sel_hi_2_expr
    older = arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
    selection = mnemonic in PACKED_TERNARY_SELECTION
    if selection:
        if arch not in ('cdna4', 'cdna5') or (arch == 'cdna4' and '_NUM_' in mnemonic):
            return None
    elif (
        not older
        and arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5')
    ) or mnemonic not in PACKED_FMA16_NAMES:
        return None
    accumulate = mnemonic == 'V_PK_FMAC_F16'
    count = 2 if accumulate else 3
    if len(dst) != 1 or len(src) != count:
        return None
    if not accumulate and enc_name != 'ENC_VOP3P':
        return None
    lines = []
    terms = []
    if accumulate:
        if 'VOP3' in enc_name:
            terms = [
                '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
                '((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u)',
                '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
                '((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u)',
                '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
            ]
        if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
            omod = (
                'inst_.omod'
                if 'VOP3' in enc_name
                else '(inst_.src0 == amdgpu::SRC_SDWA ? sdwa_omod_ : 0u)'
            )
            terms.append(f'(uint64_t({omod}) * RJ_INTERNAL_ARITH_ALU_OMOD_2)')
    else:
        low, high = opsel_exprs
        terms = ['(inst_.clamp ? RJ_INTERNAL_ARITH_PK_CLAMP : 0u)']
        for index, source in enumerate('ABC'):
            selected = f'({high} & {1 << index})' if index < 2 else hi_c_expr
            terms += [
                f'(({low} & {1 << index}) ? RJ_INTERNAL_ARITH_PK_LO_{source}_HIGH : 0u)',
                f'({selected} ? 0u : RJ_INTERNAL_ARITH_PK_HI_{source}_LOW)',
                f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_PK_NEG_LO_{source} : 0u)',
                f'((inst_.neg_hi & {1 << index}) ? RJ_INTERNAL_ARITH_PK_NEG_HI_{source} : 0u)',
            ]
    lines.append(
        '  const uint64_t modifiers = '
        + (' |\n      '.join(terms) if terms else '0')
        + ';'
    )
    narrow, replicate = [], []
    for index, operand in enumerate(src):
        # VOP2's B is a VGPR field, never an inline selector.
        if accumulate and 'VOP3' not in enc_name and index == 1:
            continue
        selector = f'inst_.src{index}'
        narrow.append(
            f'(amdgpu::pk16_src_needs_narrowing({selector}, {operand}.size_bits()) ? {1 << index}u : 0u)'
        )
        # GFX10 PK_FMAC consumes the packed inline word as encoded. Its upper
        # half is zero for FP16 inline constants and positive integer selectors.
        if accumulate and arch not in ('rdna1', 'rdna2'):
            replicate.append(
                f'(amdgpu::dot2_src_needs_half_replication({selector}) ? {1 << index}u : 0u)'
            )
    lines.append('  const unsigned narrow_sources = ' + ' | '.join(narrow) + ';')
    lines.append(
        '  const unsigned replicate_sources = '
        + (' | '.join(replicate) if replicate else '0')
        + ';'
    )
    if not selection:
        lines = (
            cdna4_qualification_guard(e32_routed=accumulate and 'VOP3' not in enc_name)
            if arch == 'cdna4'
            else inherited_half_qualification_guard(arch)
        ) + lines
    func = (
        'rj_internal_arith_' + mnemonic.lower()
        if selection
        else 'rj_internal_arith_v_pk_fma' + ('c' if accumulate else '') + '_f16'
    )
    if arch == 'cdna4':
        func += '_gfx950'
    elif not selection and arch in ('rdna4', 'cdna5'):
        func += '_gfx1250' if arch == 'cdna5' else '_gfx12'
    elif accumulate and arch in ('cdna1', 'cdna2', 'cdna3'):
        func += '_gfx942'
    if (
        accumulate
        and arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
        and 'VOP3' not in enc_name
    ):
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            '    amdgpu::arith::execute_packed_fmac_sdwa(*this, wf,',
            f'        {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        wf.cu().arithmetic_flags(), modifiers, {dst[0]}, {src[0]}, {src[1]});',
            '    return;',
            '  }',
        ]
    addend = dst[0] if accumulate else src[2]
    lines += [
        f'  amdgpu::arith::execute_packed_fma16<{str(accumulate).lower()}>(wf,',
        f'      {wave_api(func, 32)},',
        f'      {wave_api(func, 64)},',
        '      wf.cu().arithmetic_flags(), modifiers,',
        f'      {dst[0]}, {src[0]}, {src[1]}, {addend}, {str(older or arch in ("rdna3", "rdna3_5", "cdna3", "cdna4")).lower()},',
        '      narrow_sources, replicate_sources);',
    ]
    if older:
        lines = ['  if (!wf.exec()) {', '    return;', '  }'] + lines
    return rdna_ordinary_arithmetic_body(ctx, func, lines)


def cdna4_qualification_guard(
    *,
    e32_routed: bool = False,
    reject_active_fp32_sdwa_omod: bool = False,
    reject_sdwa: bool = False,
) -> list[str]:
    """Reject mode 3 on active CDNA4 waves, and mode 2 on uncaptured DPP/SDWA routes."""
    mode2_terms: list[str] = []
    if e32_routed:
        mode2_terms.append(
            '(inst_.src0 == amdgpu::SRC_DPP &&\n'
            '        dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&\n'
            '        dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX)'
        )
    if reject_sdwa:
        mode2_terms.append('inst_.src0 == amdgpu::SRC_SDWA')
    elif reject_active_fp32_sdwa_omod:
        mode2_terms.append(
            '(inst_.src0 == amdgpu::SRC_SDWA && sdwa_omod_ && !wf.ieee_mode() &&\n'
            '        !(wf.fp_denorm_mode_f32() & 2))'
        )
    mode2_cond = (
        ' ||\n      (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT &&\n'
        '       (' + ' ||\n        '.join(mode2_terms) + '))'
        if mode2_terms
        else ''
    )
    return [
        '  if (!wf.exec()) {',
        '    return;',
        '  }',
        '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
        f'  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS{mode2_cond}) {{',
        '    wf.report_instruction_execution_error(',
        '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
        '    return;',
        '  }',
    ]


def gen_packed_binary16(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    enc_name = ctx.enc_name
    opsel_exprs = ctx.opsel_exprs
    older = arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
    if (
        not older
        and arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5')
        or mnemonic not in PACKED_BINARY16_NAMES
    ):
        return None
    if (
        arch.startswith('cdna')
        and mnemonic not in CDNA_HALF_SELECTION
        and mnemonic not in ('V_PK_ADD_F16', 'V_PK_MUL_F16')
    ):
        return None
    if enc_name != 'ENC_VOP3P' or len(dst) != 1 or len(src) != 2:
        return None
    legacy = mnemonic in ('V_PK_MIN_F16', 'V_PK_MAX_F16')
    arithmetic = mnemonic in ('V_PK_ADD_F16', 'V_PK_MUL_F16')
    if not arithmetic and legacy != (
        older or arch in ('rdna3', 'rdna3_5', 'cdna3', 'cdna4')
    ):
        return None
    low, high = opsel_exprs
    terms = ['(inst_.clamp ? RJ_INTERNAL_ARITH_PK_CLAMP : 0u)']
    narrow = []
    for index, source in enumerate('AB'):
        terms += [
            f'(({low} & {1 << index}) ? RJ_INTERNAL_ARITH_PK_LO_{source}_HIGH : 0u)',
            f'(({high} & {1 << index}) ? 0u : RJ_INTERNAL_ARITH_PK_HI_{source}_LOW)',
            f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_PK_NEG_LO_{source} : 0u)',
            f'((inst_.neg_hi & {1 << index}) ? RJ_INTERNAL_ARITH_PK_NEG_HI_{source} : 0u)',
        ]
        narrow.append(
            f'(amdgpu::pk16_src_needs_narrowing(inst_.src{index}, {src[index]}.size_bits()) ? {1 << index}u : 0u)'
        )
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + ('_gfx12' if arch in ('rdna4', 'cdna5') and arithmetic else '')
    )
    if not arithmetic and arch.startswith('rdna'):
        func += '_gfx10' if legacy else '_gfx12'
    if arch == 'cdna5' and mnemonic == 'V_PK_ADD_F16':
        func = 'rj_internal_arith_v_pk_add_f16_gfx1250'
    if not arithmetic and arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4'):
        func += (
            '_gfx950'
            if arch == 'cdna4'
            or (arch == 'cdna3' and mnemonic in CDNA3_GFX950_SELECTION)
            else '_gfx942'
        )
    if arch == 'cdna5' and mnemonic in ('V_PK_MINIMUM_F16', 'V_PK_MAXIMUM_F16'):
        func += '_gfx1250'
    if (older or arch in ('cdna3', 'cdna4')) and mnemonic == 'V_PK_ADD_F16':
        func = 'rj_internal_arith_v_pk_add_f16_' + (
            'gfx950' if arch == 'cdna4' else 'gfx942'
        )
    if (older or arch.startswith('cdna')) and mnemonic == 'V_PK_MUL_F16':
        func = 'rj_internal_arith_v_pk_mul_f16_' + (
            'gfx1250' if arch == 'cdna5' else 'gfx950' if arch == 'cdna4' else 'gfx942'
        )
    lines = [
        '  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';',
        '  const unsigned narrow_sources = ' + ' | '.join(narrow) + ';',
        f'  amdgpu::arith::execute_packed_binary16(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        '      wf.cu().arithmetic_flags(), modifiers,',
        f'      {dst[0]}, {src[0]}, {src[1]}, {str(older or arch in ("rdna3", "rdna3_5", "cdna3", "cdna4")).lower()}, narrow_sources);',
    ]
    if older and (arithmetic or arch.startswith('cdna')):
        # Reuse preserves the inherited model; it does not qualify older targets.
        lines = inherited_half_qualification_guard('cdna1') + lines
    if arch == 'cdna5' and mnemonic == 'V_PK_ADD_F16':
        lines = inherited_half_qualification_guard(arch) + lines
    return rdna_ordinary_arithmetic_body(ctx, func, lines)


def emit_masked_ternary32(
    func: str, setup: list[str], flags: str, operands: str, *, native_dpp: bool
) -> RjArithBody:
    """Use the same input mask and DPP route for execution and wait prediction."""

    def emit(routed: bool) -> str:
        helper = 'execute_dpp_ternary32' if routed else 'execute_ternary32'
        tail = (
            'amdgpu::arith::decode_native_dpp(*this, wf)'
            if routed
            else ('0xF, 0xF, wf.exec() & wf.vgpr_write_mask()')
        )
        return '\n'.join(
            [
                *setup,
                f'  amdgpu::arith::{helper}(wf, {wave_api(func, 32)}, {wave_api(func, 64)}, {flags}, modifiers,',
                f'      {operands}, {tail});',
            ]
        )

    body = RjArithBody(emit(False))
    if native_dpp:
        body.native_dpp = emit(True) + '\n'
    body.masked_ternary = True
    return body


def emit_dot_body(
    func, setup, ordinary_helper, ordinary_args, dpp_helper, dpp_args, dpp_flags=None
):
    """Keep packed source formats and arithmetic controls in both encodings."""

    def body(helper, args, routed):
        suffix = ', amdgpu::arith::decode_native_dpp(*this, wf)' if routed else ''
        return '\n'.join(
            [
                *setup,
                f'  amdgpu::arith::{helper}(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
                f'      wf.cu().arithmetic_flags(), {dpp_flags if routed and dpp_flags else "modifiers"}, {args}{suffix});',
            ]
        )

    result = RjArithBody(body(ordinary_helper, ordinary_args, False))
    if dpp_helper:
        result.native_dpp = body(dpp_helper, dpp_args, True) + '\n'
    return result


def older_rdna_routes_native_dpp(arch: str, mnemonic: str, enc_name: str) -> bool:
    """Return whether an RDNA1/2 encoding executes DPP through decode_native_dpp.

    Wait prediction must apply BOUND_CTRL to inactive sources for these opcodes.
    """
    return arch == 'rdna2' and mnemonic == 'V_DOT2C_F32_F16' and enc_name == 'ENC_VOP2'


def gen_float_dot32(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    enc_name = ctx.enc_name
    opsel_exprs = ctx.opsel_exprs
    if (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna2',
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna3',
            'cdna4',
        )
        or len(dst) != 1
    ):
        return None
    if mnemonic in DOT4_F32_NAMES:
        if arch != 'rdna4' or enc_name != 'ENC_VOP3P' or len(src) != 3:
            return None
        # RDNA4 ISA 7.7: only C has sign modifiers; NEG_HI[2] is ABS_C.
        low, high = opsel_exprs
        func = 'rj_internal_arith_' + mnemonic.lower()
        setup = [
            '  const uint64_t modifiers = ((inst_.neg & 4) ? RJ_INTERNAL_ARITH_DOT_NEG_C : 0u) |',
            '      ((inst_.neg_hi & 4) ? RJ_INTERNAL_ARITH_DOT_ABS_C : 0u) |',
            f'      (({low} & 1) ? RJ_INTERNAL_ARITH_DOT_LO_A_HIGH : 0u) |',
            f'      (({low} & 2) ? RJ_INTERNAL_ARITH_DOT_LO_B_HIGH : 0u) |',
            f'      (({high} & 1) ? 0u : RJ_INTERNAL_ARITH_DOT_HI_A_LOW) |',
            f'      (({high} & 2) ? 0u : RJ_INTERNAL_ARITH_DOT_HI_B_LOW);',
        ]
        return emit_masked_ternary32(
            func,
            setup,
            'wf.cu().arithmetic_flags()',
            f'{dst[0]}, {", ".join(src)}',
            native_dpp=True,
        )
    if mnemonic not in DOT2_F32_NAMES:
        return None
    # Older CDNA inherits the pair-sum-then-add host model; RDNA2 routes to its
    # empirical gfx1030 exact model while sharing the same DOT2/DOT2C operand layout.
    host_model = arch in ('cdna1', 'cdna2', 'rdna2', 'cdna3', 'cdna4')
    dotc = mnemonic in ('V_DOT2C_F32_F16', 'V_DOT2C_F32_BF16')
    if dotc and not host_model:
        return None
    if arch != 'cdna4' and host_model and mnemonic.endswith('_BF16'):
        return None
    accumulate = mnemonic == 'V_DOT2ACC_F32_F16' or dotc
    if dotc:
        if enc_name not in ('ENC_VOP2', 'ENC_VOP3') or len(src) != 2:
            return None
    elif accumulate:
        if arch not in ('rdna3', 'rdna3_5') or enc_name != 'ENC_VOP2' or len(src) != 2:
            return None
    elif enc_name != 'ENC_VOP3P' or len(src) != 3:
        return None
    bf16 = mnemonic.endswith('_BF16')
    terms = []
    if dotc and arch == 'rdna2' and enc_name == 'ENC_VOP2':
        # RX 6800 XT DPP16 repurposes NEG/ABS as low/high FP16 negation.
        # In particular, the encoded ABS bit toggles rather than clears a sign.
        for index, source in enumerate('AB'):
            terms += [
                f'((inst_.src0 == amdgpu::SRC_DPP && (dpp_modifiers_.negate & {1 << index})) ? RJ_INTERNAL_ARITH_DOT_NEG_LO_{source} : 0u)',
                f'((inst_.src0 == amdgpu::SRC_DPP && (dpp_modifiers_.absolute & {1 << index})) ? RJ_INTERNAL_ARITH_DOT_NEG_HI_{source} : 0u)',
            ]
    if not accumulate:
        low, high = opsel_exprs
        terms = [
            '((inst_.neg & 4) ? RJ_INTERNAL_ARITH_DOT_NEG_C : 0u)',
            '((inst_.neg_hi & 4) ? RJ_INTERNAL_ARITH_DOT_ABS_C : 0u)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_DOT_CLAMP : 0u)',
        ]
        for index, source in enumerate('AB'):
            terms += [
                f'(({low} & {1 << index}) ? RJ_INTERNAL_ARITH_DOT_LO_{source}_HIGH : 0u)',
                f'(({high} & {1 << index}) ? 0u : RJ_INTERNAL_ARITH_DOT_HI_{source}_LOW)',
                f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_DOT_NEG_LO_{source} : 0u)',
                f'((inst_.neg_hi & {1 << index}) ? RJ_INTERNAL_ARITH_DOT_NEG_HI_{source} : 0u)',
            ]
    narrow, replicate = [], []
    # RX 6800 XT DOT2C narrows an inline FP32 SRC0 into the low FP16 half.
    # Keep older CDNA operand handling unchanged; its inline policy is separate.
    for index in range(0 if dotc and arch != 'rdna2' else 1 if accumulate else 2):
        selector = f'inst_.src{index}'
        if bf16 and not host_model:
            broadcast = f'amdgpu::dot2_src_needs_half_replication({selector})'
            replicate.append(f'({broadcast} ? {1 << index}u : 0u)')
            # BF16 broadcasts upper16(FP32). GFX11 integer inline constants
            # also use upper16; GFX12 integer constants instead use low16.
            condition = (
                broadcast
                if arch in ('rdna3', 'rdna3_5')
                else f'amdgpu::is_inline_float_src({selector})'
            )
        else:
            condition = f'amdgpu::pk16_src_needs_narrowing({selector}, {src[index]}.size_bits())'
        narrow.append(f'({condition} ? {1 << index}u : 0u)')
    func = (
        'rj_internal_arith_v_dot2_f32_'
        + ('bf16' if bf16 else 'f16')
        + (
            (
                '_gfx950'
                if arch == 'cdna4'
                else '_gfx1030' if arch == 'rdna2' else '_gfx942'
            )
            if host_model
            else '_gfx12' if arch == 'rdna4' else ''
        )
    )
    addend = dst[0] if accumulate else src[2]
    setup = [
        '  const uint64_t modifiers = '
        + (' |\n      '.join(terms) if terms else '0')
        + ';',
        '  const unsigned narrow_sources = '
        + (' | '.join(narrow) if narrow else '0')
        + ';',
        '  const unsigned replicate_sources = '
        + (' | '.join(replicate) if replicate else '0')
        + ';',
    ]
    args = f'{dst[0]}, {src[0]}, {src[1]}, {addend}, {str(bf16).lower()}, narrow_sources, replicate_sources'
    routable = older_rdna_routes_native_dpp(arch, mnemonic, enc_name) or (
        arch in ('rdna3', 'rdna3_5', 'rdna4')
    )
    return emit_dot_body(
        func,
        setup,
        'execute_dot2_f32',
        args,
        'execute_dot2_f32<true>' if routable else '',
        args,
        # RDNA2 DOT2C already folds its DPP NEG/ABS half negations into modifiers.
        (
            'modifiers | amdgpu::arith::dpp_dot2_acc_signs(dpp_modifiers_)'
            if accumulate and arch != 'rdna2'
            else None
        ),
    )


def gen_half_dot(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    if arch not in ('rdna3', 'rdna3_5', 'rdna4') or mnemonic not in HALF_DOT_NAMES:
        return None
    if not is_vop3 or len(dst) != 1 or len(src) != 3:
        return None
    func = (
        'rj_internal_arith_' + mnemonic.lower() + ('_gfx12' if arch == 'rdna4' else '')
    )
    bf16 = str(mnemonic == 'V_DOT2_BF16_BF16').lower()
    lines = [
        '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);',
        '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
        '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
        '      ((inst_.abs & 4) ? RJ_INTERNAL_ARITH_ALU_ABS_C : 0u) |',
        '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
        '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
        '      ((inst_.neg & 4) ? RJ_INTERNAL_ARITH_ALU_NEG_C : 0u) |',
        '      ((opsel & 4) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0u) |',
        '      ((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u);',
    ]
    narrow, replicate = [], []
    for index in range(2):
        selector = f'inst_.src{index}'
        narrow.append(
            f'(amdgpu::pk16_src_needs_narrowing({selector}, {src[index]}.size_bits()) ? {1 << index}u : 0u)'
        )
        replicate.append(
            f'(amdgpu::dot2_src_needs_half_replication({selector}) ? {1 << index}u : 0u)'
        )
    replicate.append('(amdgpu::dot2_src_needs_half_replication(inst_.src2) ? 4u : 0u)')
    lines += [
        '  const unsigned narrow_sources = ' + ' | '.join(narrow) + ';',
        '  const unsigned replicate_sources = ' + ' | '.join(replicate) + ';',
    ]
    args = f'{dst[0]}, {", ".join(src)}, {bf16}, narrow_sources, replicate_sources'
    return emit_dot_body(
        func, lines, 'execute_dot2_f16', args, 'execute_dot2_f16<true>', args
    )


def gen_float_binary16(ctx: ExecuteContext) -> str | None:
    """Route half arithmetic and selection with each profile's output policy."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    older_selection = (
        arch in OLDER_HALF_SELECTION_TARGETS
        and mnemonic in LEGACY_HALF_BINARY_SELECTION
    )
    if (
        not older_selection
        and not (
            arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
            and mnemonic in BINARY_ARITHMETIC_F16
        )
        and (
            arch not in ('rdna3', 'rdna3_5', 'rdna4', 'cdna3', 'cdna4', 'cdna5')
            or mnemonic not in BINARY_F16
        )
    ):
        return None
    if (
        arch.startswith('cdna')
        and mnemonic not in CDNA_HALF_SELECTION | BINARY_ARITHMETIC_F16
    ):
        return None
    if len(dst) != 1 or len(src) != 2:
        return None
    if (
        not older_selection
        and mnemonic in ('V_MIN_F16', 'V_MAX_F16')
        and arch
        not in (
            'rdna3',
            'rdna3_5',
            'cdna3',
            'cdna4',
        )
    ):
        return None
    if mnemonic in BINARY_SELECTION_F16 - {'V_MIN_F16', 'V_MAX_F16'} and arch not in (
        'rdna4',
        'cdna5',
    ):
        return None
    func = 'rj_internal_arith_' + mnemonic.lower()
    if mnemonic in BINARY_ARITHMETIC_F16 - {'V_LDEXP_F16'}:
        # RDNA3 and RDNA3.5 own the unsuffixed F16 ADD/SUB/SUBREV/MUL entries and RDNA4 the _gfx12
        # entries; all three accept bit-exact semantics. CDNA3/CDNA4, gfx1250 and RDNA2 call
        # loose-only entries until their captures are reviewed per instruction.
        func += {
            'rdna1': '_gfx1010',
            'rdna2': '_gfx1030',
            'rdna3_5': '',
            'cdna1': '_gfx908',
            'cdna2': '_gfx908',
            'rdna3': '',
            'rdna4': '_gfx12',
            'cdna3': '_gfx942',
            'cdna4': '_gfx950',
            'cdna5': '_gfx1250',
        }[arch]
    elif mnemonic == 'V_LDEXP_F16':
        func += (
            '_gfx12'
            if arch in ('rdna4', 'cdna5')
            else (
                '_gfx950'
                if arch == 'cdna4'
                else '_gfx942' if arch.startswith('cdna') else ''
            )
        )
    if arch in ('rdna1', 'rdna2') and mnemonic == 'V_LDEXP_F16':
        func = 'rj_internal_arith_v_ldexp_f16_gfx10'
    if arch == 'cdna5' and mnemonic == 'V_LDEXP_F16':
        func = 'rj_internal_arith_v_ldexp_f16_gfx1250'
    lines = (
        cdna4_qualification_guard(
            e32_routed=not is_vop3,
            reject_sdwa=(not is_vop3 and mnemonic == 'V_LDEXP_F16'),
        )
        if arch == 'cdna4' and mnemonic in BINARY_ARITHMETIC_F16
        else (
            inherited_half_qualification_guard(arch)
            if (older_selection and not arch.startswith('rdna'))
            or (arch == 'cdna5' and mnemonic == 'V_LDEXP_F16')
            else []
        )
    )
    if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4') and mnemonic in CDNA_HALF_SELECTION:
        func += (
            '_gfx950'
            if arch == 'cdna4'
            or (arch == 'cdna3' and mnemonic in CDNA3_GFX950_SELECTION)
            else '_gfx942'
        )
        if arch == 'cdna4' and is_vop3:
            lines += [
                '  if ((inst_.omod != 0 || inst_.clamp) && wf.exec() &&',
                '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
                '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                '    wf.report_instruction_execution_error(',
                '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                '    return;',
                '  }',
            ]
    if arch == 'cdna5' and mnemonic in CDNA_HALF_SELECTION:
        func += '_gfx1250'
    modifiers = '0'
    if (
        arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2', 'cdna3', 'cdna4')
        and not is_vop3
        and mnemonic in BINARY_ARITHMETIC_F16
    ):
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_float_binary16_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]}, {src[1]}, {str((arch in ("cdna1", "cdna2", "cdna3", "cdna4") and mnemonic != "V_LDEXP_F16") or (arch in ("rdna1", "rdna2") and (mnemonic == "V_LDEXP_F16" or mnemonic in BINARY_ARITHMETIC_F16))).lower()});',
            '    return;',
            '  }',
        ]
    if is_vop3:
        lines += [
            (
                '  const uint32_t opsel = 0;'
                if arch in ('rdna1', 'rdna2')
                else '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);'
            ),
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            *(
                [
                    '      ((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u) |',
                ]
                if mnemonic != "V_LDEXP_F16"
                else []
            ),
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            *(
                [
                    '      ((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u) |',
                ]
                if mnemonic != "V_LDEXP_F16"
                else []
            ),
            '      ((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
            '      ((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u) |',
            '      ((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u) |',
            '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
            '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
        ]
        modifiers = 'modifiers'
    if older_selection and arch in ('rdna1', 'rdna2') and not is_vop3:
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_sdwa_float_binary16(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        {dst[0]}, {src[0]}, {src[1]});',
            '    return;',
            '  }',
        ]
    helper = 'execute_float_binary16'
    receiver = 'wf'
    if (
        arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
        and not is_vop3
        and mnemonic in CDNA_HALF_SELECTION
    ):
        helper = 'execute_sdwa_selection<16>'
        receiver = '*this, wf'
    lines += [
        f'  amdgpu::arith::{helper}({receiver}, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {src[0]}, {src[1]}, {str(arch in ("rdna1", "rdna2", "rdna3", "rdna3_5", "cdna1", "cdna2", "cdna3", "cdna4")).lower()}'
        + (', true' if arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4') else '')
        + ');',
    ]
    body = with_selection_dpp(
        ctx, func, rdna_ordinary_arithmetic_body(ctx, func, lines)
    )
    if arch in ('cdna3', 'cdna4') and not is_vop3 and mnemonic in CDNA_HALF_SELECTION:
        body.dpp_prefix = (
            '  if ((inst_.src0 == amdgpu::SRC_DPP || inst_.src0 == amdgpu::SRC_SDWA) && wf.exec() &&\n'
            '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==\n'
            '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {\n'
            '    wf.report_instruction_execution_error(\n'
            '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
            '    return;\n'
            '  }\n'
        )
    return body


def gen_float_fma16(ctx: ExecuteContext) -> str | None:
    """Emit FP16 FMA or CDNA MAD, including accumulating and literal forms."""
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    literal_mad = mnemonic in ('V_MADMK_F16', 'V_MADAK_F16')
    literal_fma = mnemonic in ('V_FMAAK_F16', 'V_FMAMK_F16')
    legacy_mad = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4') and mnemonic in MAD_F16
    legacy_mad |= arch in ('cdna2', 'cdna4') and mnemonic == 'V_MAC_F16'
    if not legacy_mad and (
        arch
        not in (
            'cdna1',
            'cdna2',
            'rdna1',
            'rdna2',
            'rdna3_5',
            'rdna3',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
        or mnemonic not in FMA_F16
    ):
        return None
    if legacy_mad and mnemonic != 'V_MAC_F16' and is_vop3 == literal_mad:
        return None
    if mnemonic in ('V_FMA_LEGACY_F16', 'V_MAC_F16') and arch not in (
        'cdna1',
        'cdna2',
        'cdna3',
        'cdna4',
    ):
        return None
    accumulate = mnemonic in ('V_FMAC_F16', 'V_MAC_F16')
    if len(dst) != 1 or len(src) != (2 if accumulate else 3):
        return None
    # Literal operands already appear in multiplication/addition order. FMAC
    # supplies old D explicitly so output staging cannot discard its addend.
    inputs = src + dst if accumulate else src
    func = 'rj_internal_arith_v_fma_f16'
    if arch in ('rdna4', 'cdna5'):
        func += '_gfx1250' if arch == 'cdna5' else '_gfx12'
    if legacy_mad:
        func = 'rj_internal_arith_' + (
            'v_mad_f16' if literal_mad or accumulate else mnemonic.lower()
        )
        if arch == 'cdna2':
            func += '_gfx90a'
        elif arch == 'cdna4':
            func += '_gfx950'
    modifiers = '0'
    older = arch in ('cdna1', 'cdna2', 'rdna1', 'rdna2')
    if arch == 'cdna4':
        lines = (
            []
            if legacy_mad
            else (
                cdna_qualification_guard(arch)
                if literal_fma
                else cdna4_qualification_guard(
                    e32_routed=not is_vop3 and not literal_mad
                )
            )
        )
    else:
        lines = inherited_half_qualification_guard(arch) if not legacy_mad else []
        if older and not legacy_mad:
            # Empty decoded EXEC is a no-op; active requests retain qualification checks
            # even when a staged DPP mask suppresses all destination stores.
            lines = unqualified_half_guard()
    if is_vop3:
        terms = [
            '((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u)',
            '((inst_.abs & 2) ? RJ_INTERNAL_ARITH_ALU_ABS_B : 0u)',
            '((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u)',
            '((inst_.neg & 2) ? RJ_INTERNAL_ARITH_ALU_NEG_B : 0u)',
            '((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u)',
            '((opsel & 2) ? RJ_INTERNAL_ARITH_ALU_HIGH_B : 0u)',
            '((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)',
            '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
            '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
        ]
        if accumulate:
            terms += ['((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0u)']
        else:
            terms += [
                '((opsel & 4) ? RJ_INTERNAL_ARITH_ALU_HIGH_C : 0u)',
                '((inst_.abs & 4) ? RJ_INTERNAL_ARITH_ALU_ABS_C : 0u)',
                '((inst_.neg & 4) ? RJ_INTERNAL_ARITH_ALU_NEG_C : 0u)',
            ]
        lines += [
            (
                '  const uint32_t opsel = 0;'
                if arch in ('rdna1', 'rdna2') and accumulate
                else '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);'
            ),
            '  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';',
        ]
        modifiers = 'modifiers'
    # MI100, MI210, MI300A and MI350X keep VDST[31:16] for V_MAD_F16 and V_FMA_F16
    # low-half writes; the legacy, accumulating and literal forms clear it.
    zero_extend_low = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4') and mnemonic in (
        'V_FMA_LEGACY_F16',
        'V_MAD_LEGACY_F16',
        'V_MAC_F16',
        'V_MADMK_F16',
        'V_MADAK_F16',
    )
    lines += [
        f'  amdgpu::arith::execute_float_ternary16(wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {dst[0]}, {", ".join(inputs)}, {str(arch in ("cdna1", "cdna2", "rdna1", "rdna2", "rdna3_5", "rdna3", "cdna3", "cdna4")).lower()}'
        + (', true' if zero_extend_low else '')
        + ');',
    ]
    result = rdna_ordinary_arithmetic_body(ctx, func, lines)
    if arch == 'cdna4' and legacy_mad and not is_vop3 and not literal_mad:
        body = RjArithBody(result)
        body.dpp_prefix = (
            '  if (inst_.src0 == amdgpu::SRC_DPP && wf.exec()) {\n'
            '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;\n'
            '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS ||\n'
            '        (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT &&\n'
            '         dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&\n'
            '         dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX)) {\n'
            '      wf.report_instruction_execution_error(\n'
            '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);\n'
            '      return;\n'
            '    }\n'
            '  }\n'
        )
        return body
    return result


def gen_float_unary16(ctx: ExecuteContext) -> str | None:
    if ctx.inst.name == 'V_FRACT_F16' and ctx.arch_name.startswith('rdna'):
        return rdna_fract_body(ctx)
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    older = arch in OLDER_HALF_ROUNDING_TARGETS and mnemonic in (
        HALF_ROUNDING_NAMES
        | OLDER_HALF_FREXP_NAMES
        | {'V_FRACT_F16'}
        | OLDER_HALF_TRANS_NAMES
        | OLDER_HALF_TRIG_NAMES
    )
    cdna = arch in ('cdna3', 'cdna4', 'cdna5')
    names = (
        CDNA_MATH_F16 | GFX1250_BF16_MATH | {'V_TANH_F16'}
        if arch == 'cdna5'
        else CDNA_MATH_F16 if cdna else UNARY_F16
    )
    if cdna:
        names = names | {'V_FREXP_EXP_I16_F16'}
    if older:
        names = UNARY_F16
    if mnemonic not in names or (
        not older
        and arch
        not in (
            'rdna3',
            'rdna3_5',
            'rdna4',
            'cdna3',
            'cdna4',
            'cdna5',
        )
    ):
        return None
    if len(dst) != 1 or len(src) != 1:
        return None
    suffix = (
        '_gfx1250'
        if arch == 'cdna5'
        else (
            '_gfx950'
            if arch == 'cdna4' and mnemonic in CDNA_MATH_F16
            else '_gfx942' if cdna else '_gfx12' if arch == 'rdna4' else ''
        )
    )
    if mnemonic == 'V_FREXP_EXP_I16_F16':
        suffix = (
            '_gfx1250'
            if arch == 'cdna5'
            else (
                '_gfx12'
                if arch == 'rdna4'
                else '_gfx10' if arch.startswith('rdna') else ''
            )
        )
    rdna_round = arch in ('rdna1', 'rdna2') and mnemonic in HALF_ROUNDING_NAMES
    if older and not rdna_round and mnemonic != 'V_FREXP_EXP_I16_F16':
        suffix = '_gfx908'
    if mnemonic == 'V_FREXP_MANT_F16' and arch in ('rdna1', 'rdna2'):
        suffix = '_gfx10'
    half_sfu = mnemonic in OLDER_HALF_TRANS_NAMES | OLDER_HALF_TRIG_NAMES
    gfx10_sfu = half_sfu and arch in ('rdna1', 'rdna2')
    if gfx10_sfu:
        suffix = '_gfx10'
    func = 'rj_internal_arith_' + mnemonic.lower() + suffix
    wave64 = (
        'nullptr'
        if arch == 'cdna5' and mnemonic != 'V_FREXP_EXP_I16_F16'
        else wave_api(func, 64)
    )
    writer = ''
    modifiers = '0'
    lines = (
        ['  if (!wf.exec()) { return; }']
        if older
        else (
            []
            if arch in ('cdna3', 'cdna4') and mnemonic in CDNA_MATH_F16
            else (
                cdna4_qualification_guard(e32_routed=not is_vop3)
                if arch == 'cdna4' and mnemonic == 'V_FREXP_EXP_I16_F16'
                else cdna_qualification_guard(arch)
            )
        )
    )
    if (
        older
        and not gfx10_sfu
        and not rdna_round
        and not (arch.startswith('rdna') and mnemonic in OLDER_HALF_FREXP_NAMES)
    ):
        lines += [
            '  const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
            '  if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
            '      semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
            '    wf.report_instruction_execution_error(amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
            '    return;',
            '  }',
        ]
    old_cdna = arch in ('cdna1', 'cdna2', 'cdna3', 'cdna4')
    if older and not is_vop3:
        adapter = (
            'execute_half_exponent_sdwa'
            if mnemonic == 'V_FREXP_EXP_I16_F16'
            else 'execute_half_unary_sdwa'
        )
        sdwa_policy = (
            ', RJ_INTERNAL_ARITH_ALU_SDWA'
            if mnemonic in OLDER_HALF_TRANS_NAMES | OLDER_HALF_TRIG_NAMES
            else ''
        )
        if arch.startswith('rdna') and mnemonic == 'V_FREXP_EXP_I16_F16':
            sdwa_policy = ', amdgpu::arith::sdwa_float_modifiers(*this)'
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::{adapter}(*this, wf, {sdwa_integral_api(arch, func, 32, rdna_round)}, {sdwa_integral_api(arch, func, 64, rdna_round)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]}{sdwa_policy});',
            '    return;',
            '  }',
        ]
    if old_cdna and not is_vop3 and mnemonic == 'V_FREXP_EXP_I16_F16':
        lines += [
            '  if (inst_.src0 == amdgpu::SRC_SDWA) {',
            f'    amdgpu::arith::execute_half_exponent_sdwa(*this, wf, {wave_api(func, 32)}, {wave_api(func, 64)},',
            f'        wf.cu().arithmetic_flags(), {dst[0]}, {src[0]});',
            '    return;',
            '  }',
        ]
    source, destination = src[0], dst[0]
    if arch == 'cdna5' and mnemonic == 'V_FREXP_EXP_I16_F16' and not is_vop3:
        # e32 index bit7 selects a half. Staged DPP operands already selected it.
        lines += [
            f'  auto word_source = amdgpu::e32_word_operand({source});',
            f'  auto word_destination = amdgpu::e32_word_operand({destination});',
            '  const uint64_t modifiers =',
            f'      ((amdgpu::e32_packed_vgpr_operand({source}) && ({source}.encoding_value() & 0x80)) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
            f'      ((amdgpu::e32_packed_vgpr_operand({destination}) && ({destination}.encoding_value() & 0x80)) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u);',
        ]
        source, destination, modifiers = 'word_source', 'word_destination', 'modifiers'
    if is_vop3:
        lines += [
            '  const uint32_t opsel = amdgpu::vop3_opsel(inst_);',
            '  const uint64_t modifiers = ((inst_.abs & 1) ? RJ_INTERNAL_ARITH_ALU_ABS_A : 0u) |',
            '      ((inst_.neg & 1) ? RJ_INTERNAL_ARITH_ALU_NEG_A : 0u) |',
            '      ((opsel & 1) ? RJ_INTERNAL_ARITH_ALU_HIGH_A : 0u) |',
            '      ((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u) |',
        ]
        if older and arch in ('rdna1', 'rdna2'):
            lines[-2:] = []
            lines.remove('  const uint32_t opsel = amdgpu::vop3_opsel(inst_);')
        if mnemonic.startswith('V_FREXP_EXP_') and not arch.startswith('rdna'):
            # The inherited CDNA integer path discards these modifiers. On RDNA they gate causes.
            lines[-1] = lines[-1].removesuffix(' |') + ';'
        else:
            lines += [
                '      (uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2) |',
                '      (inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u);',
            ]
        modifiers = 'modifiers'
    if old_cdna and not older:
        if is_vop3 or mnemonic == 'V_FREXP_EXP_I16_F16':
            writer = ', amdgpu::arith::HalfUnaryWriter{true}'
        elif mnemonic != 'V_FREXP_EXP_I16_F16':
            if arch == 'cdna4' and mnemonic in CDNA_MATH_F16:
                lines += [
                    '  if (inst_.src0 == amdgpu::SRC_DPP && dpp_ctrl_ >= amdgpu::dpp::ROW_SHARE_BASE &&',
                    '      dpp_ctrl_ <= amdgpu::dpp::ROW_SHARE_MAX && wf.exec()) {',
                    '    const uint64_t semantics = wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK;',
                    '    if (semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT ||',
                    '        semantics == RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                    '      wf.report_instruction_execution_error(',
                    '          amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                    '      return;',
                    '    }',
                    '  }',
                ]
            lines += [
                '  const uint64_t modifiers = inst_.src0 == amdgpu::SRC_SDWA',
                '      ? RJ_INTERNAL_ARITH_ALU_SDWA | uint64_t(sdwa_omod_) * RJ_INTERNAL_ARITH_ALU_OMOD_2 |',
                '        (sdwa_clamp_ ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u) : 0;',
            ]
            modifiers = 'modifiers'
            writer = ', amdgpu::arith::sdwa_half_math_writer(*this)'
    guest_rounding = mnemonic.split('_')[1] in {
        'TRUNC',
        'CEIL',
        'FLOOR',
        'RNDNE',
        'FRACT',
    }
    lines += [
        f'  amdgpu::arith::execute_float_unary16(wf, {wave_api(func, 32)}, {wave64},',
        f'      wf.cu().arithmetic_flags(), {modifiers},',
        f'      {destination}, {source}, {str(older or arch in ("rdna3", "rdna3_5", "cdna3", "cdna4")).lower()}, /*guest_rounding=*/{str(guest_rounding).lower()}, /*zero_extend_low=*/{str(old_cdna).lower()}{writer});',
    ]
    body = with_selection_dpp(ctx, func, lines)
    if routes_native_dpp(arch, mnemonic):
        body.native_dpp_complete = True
        body.native_dpp = (
            f'  amdgpu::arith::execute_dpp_sfu<16>(*this, wf, {wave_api(func, 32)}, {wave64},\n'
            f'      {dst[0]}, {src[0]}, {str(arch != "rdna4").lower()});\n'
        )
    return body


def gen_float_ternary_selection(ctx: ExecuteContext) -> str | None:
    arch = ctx.arch_name
    mnemonic = ctx.inst.name
    dst = ctx.dst_ops
    src = ctx.src_ops
    is_vop3 = ctx.is_vop3
    names = {
        **dict.fromkeys(
            OLDER_SELECTION_ARCHS, {'V_MIN3_F32', 'V_MAX3_F32', 'V_MED3_F32'}
        ),
        'rdna3': TERNARY_SELECTION_RDNA3,
        'rdna3_5': TERNARY_SELECTION_RDNA3,
        'rdna4': TERNARY_SELECTION_RDNA4,
        'cdna3': CDNA_TERNARY_SELECTION,
        'cdna4': CDNA_TERNARY_SELECTION | {'V_MINIMUM3_F32', 'V_MAXIMUM3_F32'},
        'cdna5': TERNARY_SELECTION_RDNA4,
    }.get(arch, ())
    older_selection = (
        arch in OLDER_HALF_SELECTION_TARGETS
        and mnemonic in LEGACY_HALF_TERNARY_SELECTION
    )
    if older_selection:
        names = (
            CDNA_TERNARY_SELECTION
            if arch.startswith('cdna')
            else TERNARY_SELECTION_RDNA3
        )
    if mnemonic not in names or not is_vop3 or len(dst) != 1 or len(src) != 3:
        return None
    half = mnemonic.endswith('_F16')
    width = 16 if half else 32
    gfx950_entry = arch == 'cdna4' or (
        arch == 'cdna3' and mnemonic in CDNA3_GFX950_SELECTION
    )
    func = (
        'rj_internal_arith_'
        + mnemonic.lower()
        + (
            '_gfx950'
            if gfx950_entry
            else '_gfx942' if arch in ('cdna1', 'cdna2', 'cdna3') else ''
        )
    )
    reports = arch.startswith('rdna')
    if reports:
        func += '_gfx12' if arch == 'rdna4' else '_gfx10'
    lines = (
        inherited_half_qualification_guard(arch)
        if (older_selection or arch in OLDER_SELECTION_ARCHS) and not reports
        else (
            [
                '  if (inst_.omod == 3 && wf.exec() &&',
                '      (wf.cu().arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK) ==',
                '          RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_STRICT_WITH_FP_STATUS) {',
                '    wf.report_instruction_execution_error(',
                '        amdgpu::InstructionExecutionError::UnsupportedOperandValue);',
                '    return;',
                '  }',
            ]
            if arch == 'cdna3'
            else []
        )
    )
    wave32, wave64 = wave_api(func, 32), wave_api(func, 64)
    if half:
        lines.append('  const uint32_t opsel = amdgpu::vop3_opsel(inst_);')
    terms = []
    for index, letter in enumerate('ABC'):
        terms += [
            f'((inst_.abs & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_ABS_{letter} : 0u)',
            f'((inst_.neg & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_NEG_{letter} : 0u)',
        ]
        if half:
            terms.append(
                f'((opsel & {1 << index}) ? RJ_INTERNAL_ARITH_ALU_HIGH_{letter} : 0u)'
            )
    if half:
        terms.append('((opsel & 8) ? RJ_INTERNAL_ARITH_ALU_HIGH_D : 0u)')
    terms += [
        '(uint64_t(inst_.omod) * RJ_INTERNAL_ARITH_ALU_OMOD_2)',
        '(inst_.clamp ? RJ_INTERNAL_ARITH_ALU_CLAMP : 0u)',
    ]
    lines += [
        '  const uint64_t modifiers = ' + ' |\n      '.join(terms) + ';',
        f'  amdgpu::arith::execute_float_ternary{width}(wf, {wave32}, {wave64},',
        '      wf.cu().arithmetic_flags(), modifiers,',
        f'      {dst[0]}, {", ".join(src)}, {str(arch not in ("rdna4", "cdna5")).lower()}'
        # MI300A F16 MIN3/MAX3/MED3 preserve D[31:16]; older CDNA half selection clears it.
        + (
            ', true'
            if half and arch in ('cdna1', 'cdna2', 'cdna3') and not gfx950_entry
            else ''
        )
        + ');',
    ]
    return with_selection_dpp(ctx, func, lines)


ROUNDING_F32 = {'V_FLOOR_F32', 'V_CEIL_F32', 'V_TRUNC_F32', 'V_RNDNE_F32'}


def unqualified_model_guard() -> list[str]:
    """Reject strict requests for an inherited, unqualified target model."""
    return unqualified_half_guard()
