# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Check x86 compiler support and assign ISA flags to the matching backend sources.
# Keep the baseline dispatch code independent of these optional instruction sets.

include(CheckCXXCompilerFlag)

set(rj_arith_x86_64_v3_flags "-march=x86-64-v3")
set(rj_arith_x86_64_v4_flags "-march=x86-64-v4")
set(rj_arith_avx512vnni_flags ${rj_arith_x86_64_v4_flags} "-mavx512vnni")
set(rj_arith_x86_64_v4_bf16_flags ${rj_arith_x86_64_v4_flags} "-mavx512bf16")

# Format the feature flag lists as command-line strings for the compiler checks.
list(JOIN rj_arith_avx512vnni_flags " " rj_arith_avx512vnni_check_flags)
list(JOIN rj_arith_x86_64_v4_bf16_flags " " rj_arith_x86_64_v4_bf16_check_flags)

check_cxx_compiler_flag(
    "${rj_arith_x86_64_v3_flags}"
    RJ_ARITH_COMPILER_X86_64_V3
)
check_cxx_compiler_flag(
    "${rj_arith_x86_64_v4_flags}"
    RJ_ARITH_COMPILER_X86_64_V4
)
check_cxx_compiler_flag(
    "${rj_arith_x86_64_v4_bf16_check_flags}"
    RJ_ARITH_COMPILER_X86_64_V4_BF16
)
check_cxx_compiler_flag(
    "${rj_arith_avx512vnni_check_flags}"
    RJ_ARITH_COMPILER_AVX512VNNI
)

set(rj_arith_x86_64_v3_sources
    common/x86_64/sdwa_output_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_fp8_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_mixed_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/smfmac_float_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_gfx1250_float_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_f32_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_gfx1250_half_x86_64_v3.cpp
    wmma/x86_64/wmma_gfx1250_mixed_x86_64_v3.cpp
    wmma/x86_64/wmma_gfx1250_fp8_x86_64_v3.cpp
    wmma/x86_64/wmma_gfx1250_f32_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_half_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/gfx942_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/x86_64/dense_f64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/gfx1250_integer_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/matrix_i8_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/sparse_matrix_i8_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_bf16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/float16_conversion_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/nibble_pack_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/pair_move_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/legacy_mul_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/bf16_math_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/tanh_loose_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/byte_conversion_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion32_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/fp8_conversion_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/fp8_narrow_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/scaled_narrow_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/wide_scaled_narrow_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/integer_conversion_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/normalized_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/pack_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/packed_conversion_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/scaled_widen_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/wide_scaled_widen_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/class_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/float_compare_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/integer_compare_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/dot2_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/dot2_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/fp8_dot_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/fp8_dot_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/half_dot_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/half_dot_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/integer_dot_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/binary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_fixup_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_fmas_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_scale_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fma_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fp64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_f64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/frexp_exp_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_mad_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/x86_64/sdwa_output_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_binary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_exponent_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_fma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_fma_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_ldexp_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_minmax_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/ldexp_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_mad_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/minmax_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_fma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_fma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_bf16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/image_lod_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/bvh_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/cube_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp32_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp_gfx10_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/mullit_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/bit_count_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/bitfield_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/boolean_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/byte_shift_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/carry_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer16_ternary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_add_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/packed_u64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_mad_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_minmax_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_mul_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_ternary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/mad64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer64_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/sad_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/shift_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/cndmask_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_trans_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_trig_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_unary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/rcp_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/rcp_iflag_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/root_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trans_f64_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/exp_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/log_exact_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_preop_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/cdna_preop_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/unary_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/dpp_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/ds_routing_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/move_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/packed_permute_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/permlane_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/screen_partition_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/fp8_wmma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/integer_wmma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_exact8_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_exact16_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_float_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_integer_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_x86_64_v3.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_exact_x86_64_v3.cpp
)

set(rj_arith_x86_64_v4_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/fp8_wmma_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_x86_64_v4.cpp
    common/x86_64/sdwa_output_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_fp8_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_mixed_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/smfmac_float_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_gfx1250_float_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_f32_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_gfx1250_half_x86_64_v4.cpp
    wmma/x86_64/wmma_gfx1250_mixed_x86_64_v4.cpp
    wmma/x86_64/wmma_gfx1250_fp8_x86_64_v4.cpp
    wmma/x86_64/wmma_gfx1250_f32_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_half_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/gfx942_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/x86_64/dense_f64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/gfx1250_integer_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/matrix_i8_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/sparse_matrix_i8_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_bf16_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/cdna_dot_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/float16_conversion_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/nibble_pack_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/pair_move_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/legacy_mul_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/integer_dot_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/bf16_math_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/tanh_loose_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/byte_conversion_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion16_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion32_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/conversion64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/fp8_conversion_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/fp8_narrow_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/scaled_narrow_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/wide_scaled_narrow_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/integer_conversion_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/normalized_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/pack_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/packed_conversion_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/scaled_widen_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/conversion/x86_64/wide_scaled_widen_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/class_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/float_compare_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/compare/x86_64/integer_compare_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/dot2_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/dot2_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/fp8_dot_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/fp8_dot_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/half_dot_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/half_dot_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/binary_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fp64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_f64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_fma_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/packed_bf16_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/frexp_exp_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/selection_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_fixup_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_fmas_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/div_scale_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fma_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/fma_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_mad_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/x86_64/sdwa_output_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_fma_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_ldexp_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_binary_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/half_frexp_exp_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/ldexp_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_mad_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/fp/x86_64/mixed_fma_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/bvh_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/cube_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp16_loose_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp32_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/interp_gfx10_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/graphics/x86_64/mullit_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/bit_count_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/bitfield_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/boolean_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/byte_shift_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/carry_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_add_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/packed_u64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_minmax_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer16_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer16_ternary_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_mad_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/sad_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/shift_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_mul_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer_ternary_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/mad64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/integer/x86_64/integer64_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/cndmask_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_unary_loose_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_trig_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_unary_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/half_trans_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/rcp_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/unary_loose_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/root_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/exp_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/log_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/round_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/fract_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/frexp_mant_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trans_f64_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_exact_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_loose_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/trig_preop_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/math/x86_64/cdna_preop_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/dpp_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/ds_routing_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/move_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/packed_permute_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/permlane_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/register/x86_64/screen_partition_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/integer_wmma_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_exact8_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_exact16_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_float_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_integer_x86_64_v4.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_exact_x86_64_v4.cpp
)

set(rj_arith_x86_64_v4_bf16_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/dot2_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_fp8_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_half_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_mixed_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/fp8_wmma_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/swmmac_fp8_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_gfx1250_bf16_x86_64_v4_bf16.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_x86_64_v4_bf16.cpp
)

set(rj_arith_avx512vnni_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/dot/x86_64/integer_dot_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/gfx1250_integer_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/matrix_i8_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/sparse_matrix_i8_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mfma/x86_64/mfma_mixed_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/integer_wmma_avx512vnni.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/wmma/x86_64/wmma_gfx1250_mixed_avx512vnni.cpp
)

# Keep source selection, compile flags and feature definitions together for each ISA.
function(rj_arith_add_x86_64_backend feature)
    if(NOT RJ_ARITH_COMPILER_${feature})
        return()
    endif()
    string(TOLOWER "${feature}" backend)
    set(domain ${backend})
    if(feature STREQUAL "AVX512VNNI")
        set(domain x86_64_v4_vnni)
    endif()
    # Source-local CPU levels describe the flags for this translation unit.
    # RJ_ARITH_HAVE_* describes the backends linked into the baseline dispatcher.
    set(definitions
        RJ_ARITH_IMPL_NAMESPACE=${domain}
        RJ_ARITH_TARGET_X86_64_V3=1
    )
    if(NOT feature STREQUAL "X86_64_V3")
        list(APPEND definitions RJ_ARITH_TARGET_X86_64_V4=1)
    endif()
    if(feature STREQUAL "X86_64_V4_BF16" OR feature STREQUAL "AVX512VNNI")
        list(APPEND definitions RJ_ARITH_TARGET_${feature}=1)
    endif()
    target_sources(rj_arith PRIVATE ${rj_arith_${backend}_sources})
    set_source_files_properties(
        ${rj_arith_${backend}_sources}
        TARGET_DIRECTORY rj_arith
        PROPERTIES
            COMPILE_OPTIONS "${rj_arith_${backend}_flags}"
            COMPILE_DEFINITIONS "${definitions}"
    )
    target_compile_definitions(rj_arith PRIVATE RJ_ARITH_HAVE_${feature}=1)
endfunction()

foreach(feature IN ITEMS X86_64_V3 X86_64_V4 X86_64_V4_BF16 AVX512VNNI)
    rj_arith_add_x86_64_backend(${feature})
endforeach()

# The sparse layouts revisit packed input words. Contiguous loads and shuffles avoid
# the repeated gathers and scatters generated for these reductions on x86-64-v4.
if(RJ_ARITH_COMPILER_X86_64_V4)
    check_cxx_compiler_flag(
        "-mno-gather -mno-scatter"
        RJ_ARITH_COMPILER_NO_GATHER_SCATTER
    )
    if(RJ_ARITH_COMPILER_NO_GATHER_SCATTER)
        set_property(
            SOURCE
                mfma/x86_64/smfmac_float_x86_64_v4.cpp
                mfma/x86_64/sparse_matrix_i8_x86_64_v4.cpp
                wmma/x86_64/swmmac_gfx1250_float_x86_64_v4.cpp
            APPEND
            PROPERTY COMPILE_OPTIONS "-mno-gather" "-mno-scatter"
        )
    endif()
endif()
