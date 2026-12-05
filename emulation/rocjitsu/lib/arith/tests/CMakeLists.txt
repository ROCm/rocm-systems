# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Discover individual GoogleTest cases from each instruction category.
include(GoogleTest)

function(rj_arith_add_test target)
    add_executable(${target} ${ARGN})
    target_link_libraries(${target} PRIVATE rj_arith GTest::gtest_main)
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    rj_configure_target(${target} WARNINGS)
    rj_add_gtest_tests(${target} TEST_PREFIX "rj_arith.")
    if(RJ_INSTALL_TESTS)
        file(APPEND "${RJ_INSTALL_CTEST_FILE}" "include(\"${target}.cmake\")\n")
    endif()
endfunction()

rj_arith_add_test(
    rj_arith_compare_test
    compare/class_test.cpp
    compare/constant_test.cpp
    compare/float_equality_test.cpp
    compare/float_gfx1150_test.cpp
    compare/float_gfx908_test.cpp
    compare/float_gfx950_test.cpp
    compare/float_half_gfx10_test.cpp
    compare/float_native_gfx10_test.cpp
    compare/float_ordered_test.cpp
    compare/float_unordered_test.cpp
    compare/integer_equality_test.cpp
    compare/integer_ordering_test.cpp
)

rj_arith_add_test(
    rj_arith_conversion_test
    conversion/bf16_test.cpp
    conversion/byte_test.cpp
    conversion/float16_packed_test.cpp
    conversion/float16_test.cpp
    conversion/float32_test.cpp
    conversion/float64_test.cpp
    conversion/fp8_narrow_test.cpp
    conversion/fp8_widen_test.cpp
    conversion/inherited_goldens_test.cpp
    conversion/integer_pack_test.cpp
    conversion/nibble_pack_test.cpp
    conversion/normalized_test.cpp
    conversion/older_cdna_policy_test.cpp
    conversion/packed_test.cpp
    conversion/scaled_fp4_narrow_test.cpp
    conversion/scaled_fp8_narrow_test.cpp
    conversion/scaled_widen_test.cpp
    conversion/wide_scaled_narrow_test.cpp
    conversion/wide_scaled_widen_test.cpp
)

rj_arith_add_test(
    rj_arith_dot_test
    dot/cdna_test.cpp
    dot/dot2_test.cpp
    dot/fp8_test.cpp
    dot/half_test.cpp
    dot/integer_test.cpp
)

# DOT2 expectations follow the BF16 backend compiled into the library.
if(RJ_ARITH_ENABLE_X86_64 AND RJ_ARITH_COMPILER_X86_64_V4_BF16)
    set_property(
        SOURCE dot/dot2_test.cpp
        APPEND
        PROPERTY COMPILE_DEFINITIONS RJ_ARITH_HAVE_X86_64_V4_BF16=1
    )
endif()

rj_arith_add_test(
    rj_arith_dual_test
    dual/alu_test.cpp
    dual/dot_test.cpp
    dual/fused_test.cpp
    dual/gfx1150_test.cpp
    dual/gfx1250_test.cpp
)

rj_arith_add_test(
    rj_arith_fp_test
    fp/gfx1250_binary_test.cpp
    fp/gfx908_fp32_test.cpp
    fp/packed_f64_gfx1251_test.cpp
    fp/separately_rounded_mad_test.cpp
    fp/v_add_sub_test.cpp
    fp/v_div_fixup_test.cpp
    fp/v_div_fmas_test.cpp
    fp/v_div_scale_test.cpp
    fp/v_exponent_test.cpp
    fp/v_fma64_variants_test.cpp
    fp/v_fma_dx9_zero_test.cpp
    fp/v_fma_mix_bf16_test.cpp
    fp/v_fma_mix_test.cpp
    fp/v_fma_test.cpp
    fp/v_fmaak_test.cpp
    fp/v_fmac_test.cpp
    fp/v_fmamk_test.cpp
    fp/v_gfx10_half_binary_test.cpp
    fp/v_mad_f16_test.cpp
    fp/v_mad_mix_gfx908_test.cpp
    fp/v_mad_mix_test.cpp
    fp/v_min_max_cdna_test.cpp
    fp/v_min_max_med3_cdna_test.cpp
    fp/v_min_max_med3_num_test.cpp
    fp/v_min_max_med3_test.cpp
    fp/v_min_max_num_test.cpp
    fp/v_min_max_test.cpp
    fp/v_minimum_maximum3_test.cpp
    fp/v_minimum_maximum_test.cpp
    fp/v_minimummaximum_maximumminimum_test.cpp
    fp/v_minmax_maxmin_num_test.cpp
    fp/v_minmax_maxmin_test.cpp
    fp/v_mul_dx9_zero_f32_test.cpp
    fp/v_mul_legacy_f32_test.cpp
    fp/v_mul_test.cpp
    fp/v_pk_add_mul_f16_test.cpp
    fp/v_pk_add_mul_f32_test.cpp
    fp/v_pk_bf16_test.cpp
    fp/v_pk_fma_f16_test.cpp
    fp/v_pk_fma_f32_test.cpp
    fp/v_pk_fmac_f16_test.cpp
    fp/v_pk_selection_f16_test.cpp
    fp/v_rcp_rsq_sqrt_f64_test.cpp
    fp/v_round_f64_test.cpp
    fp/valu_gfx950_test.cpp
)

rj_arith_add_test(
    rj_arith_graphics_test
    graphics/bvh_test.cpp
    graphics/cube_test.cpp
    graphics/image_lod_test.cpp
    graphics/interp_gfx10_test.cpp
    graphics/interp_test.cpp
    graphics/mullit_test.cpp
)

rj_arith_add_test(
    rj_arith_integer_test
    integer/add_test.cpp
    integer/bit_count_test.cpp
    integer/bitfield_test.cpp
    integer/boolean_test.cpp
    integer/byte_shift_test.cpp
    integer/carry_test.cpp
    integer/combined_test.cpp
    integer/half_binary_test.cpp
    integer/half_ternary_test.cpp
    integer/integer64_test.cpp
    integer/mad64_test.cpp
    integer/mad_test.cpp
    integer/multiply_test.cpp
    integer/packed_binary_test.cpp
    integer/packed_ternary_test.cpp
    integer/packed_u64_gfx1251_test.cpp
    integer/sad_test.cpp
    integer/select_test.cpp
    integer/shift_test.cpp
)

rj_arith_add_test(
    rj_arith_math_test
    math/bf16_gfx1250_test.cpp
    math/cdna_half_test.cpp
    math/cdna_preop_test.cpp
    math/cdna_unary_test.cpp
    math/decompose_test.cpp
    math/inherited_goldens_test.cpp
    math/log_exp_test.cpp
    math/preop_test.cpp
    math/rcp_iflag_test.cpp
    math/root_reciprocal_test.cpp
    math/round_test.cpp
    math/tanh_gfx1250_test.cpp
    math/trig_test.cpp
)

rj_arith_add_test(
    rj_arith_mfma_test
    mfma/gfx942_exact_test.cpp
    mfma/gfx950_exact_test.cpp
    mfma/matrix_i8_test.cpp
    mfma/mfma_f64_test.cpp
    mfma/mfma_floating_test.cpp
    mfma/mfma_fp8_test.cpp
    mfma/mfma_mixed_test.cpp
    mfma/smfmac_float_test.cpp
    mfma/sparse_matrix_i8_test.cpp
)

rj_arith_add_test(
    rj_arith_register_test
    register/ds_test.cpp
    register/lane_test.cpp
    register/move_cndmask_test.cpp
    register/packed_permute_test.cpp
    register/pair_move_test.cpp
    register/permlane_test.cpp
    register/relative_test.cpp
    register/screen_partition_test.cpp
    register/swap_test.cpp
)

rj_arith_add_test(
    rj_arith_scalar_test
    scalar/arithmetic_test.cpp
    scalar/boolean_test.cpp
    scalar/compare_float_test.cpp
    scalar/compare_integer_test.cpp
    scalar/conversion_test.cpp
    scalar/count_test.cpp
    scalar/exec_test.cpp
    scalar/field_test.cpp
    scalar/fp_test.cpp
    scalar/gfx1150_fp_test.cpp
    scalar/move_test.cpp
    scalar/pack_test.cpp
    scalar/pseudo_test.cpp
    scalar/relative_test.cpp
    scalar/round_test.cpp
    scalar/shift_test.cpp
    scalar/state_test.cpp
)

rj_arith_add_test(
    rj_arith_wmma_test
    wmma/gfx1250_f32_test.cpp
    wmma/gfx1250_fp8_test.cpp
    wmma/gfx1250_half_test.cpp
    wmma/gfx1250_mixed_test.cpp
    wmma/gfx1250_sparse_float_test.cpp
    wmma/gfx1251_f64_test.cpp
    wmma/v_swmmac_bf16_16x16x32_bf16_w32_test.cpp
    wmma/v_swmmac_bf16_16x16x32_bf16_w64_test.cpp
    wmma/v_swmmac_f16_16x16x32_f16_w32_test.cpp
    wmma/v_swmmac_f16_16x16x32_f16_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf16_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf16_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf8_bf8_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf8_bf8_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf8_fp8_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_bf8_fp8_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_f16_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_f16_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_fp8_bf8_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_fp8_bf8_w64_test.cpp
    wmma/v_swmmac_f32_16x16x32_fp8_fp8_w32_test.cpp
    wmma/v_swmmac_f32_16x16x32_fp8_fp8_w64_test.cpp
    wmma/v_swmmac_i32_16x16x32_iu4_w32_test.cpp
    wmma/v_swmmac_i32_16x16x32_iu4_w64_test.cpp
    wmma/v_swmmac_i32_16x16x32_iu8_w32_test.cpp
    wmma/v_swmmac_i32_16x16x32_iu8_w64_test.cpp
    wmma/v_swmmac_i32_16x16x64_iu4_w32_test.cpp
    wmma/v_swmmac_i32_16x16x64_iu4_w64_test.cpp
    wmma/v_wmma_bf16_16x16x16_bf16_w32_gfx12_test.cpp
    wmma/v_wmma_bf16_16x16x16_bf16_w32_test.cpp
    wmma/v_wmma_bf16_16x16x16_bf16_w64_gfx12_test.cpp
    wmma/v_wmma_bf16_16x16x16_bf16_w64_test.cpp
    wmma/v_wmma_f16_16x16x16_f16_w32_gfx12_test.cpp
    wmma/v_wmma_f16_16x16x16_f16_w32_test.cpp
    wmma/v_wmma_f16_16x16x16_f16_w64_gfx12_test.cpp
    wmma/v_wmma_f16_16x16x16_f16_w64_test.cpp
    wmma/v_wmma_f32_16x16x16_bf16_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_bf16_w32_test.cpp
    wmma/v_wmma_f32_16x16x16_bf16_w64_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_bf16_w64_test.cpp
    wmma/v_wmma_f32_16x16x16_bf8_bf8_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_bf8_bf8_w64_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_bf8_fp8_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_bf8_fp8_w64_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_f16_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_f16_w32_test.cpp
    wmma/v_wmma_f32_16x16x16_f16_w64_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_f16_w64_test.cpp
    wmma/v_wmma_f32_16x16x16_fp8_bf8_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_fp8_bf8_w64_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12_test.cpp
    wmma/v_wmma_f32_16x16x16_fp8_fp8_w64_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x16_iu4_w32_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x16_iu4_w32_test.cpp
    wmma/v_wmma_i32_16x16x16_iu4_w64_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x16_iu4_w64_test.cpp
    wmma/v_wmma_i32_16x16x16_iu8_w32_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x16_iu8_w32_test.cpp
    wmma/v_wmma_i32_16x16x16_iu8_w64_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x16_iu8_w64_test.cpp
    wmma/v_wmma_i32_16x16x32_iu4_w32_gfx12_test.cpp
    wmma/v_wmma_i32_16x16x32_iu4_w64_gfx12_test.cpp
)

rj_arith_add_test(rj_arith_cpu_test common/cpu_test.cpp)
target_include_directories(rj_arith_cpu_test PRIVATE ${rj_arith_source_dir}/src)
target_compile_definitions(
    rj_arith_cpu_test
    PRIVATE
        RJ_ARITH_IMPL_NAMESPACE=test_cpu
        "$<FILTER:$<TARGET_PROPERTY:rj_arith,COMPILE_DEFINITIONS>,INCLUDE,^RJ_ARITH_HAVE_>"
)
add_subdirectory(headers)

# Standalone utilities.
add_subdirectory(benchmark)

if(UNIX AND CMAKE_NM AND RJ_ARITH_ENABLE_X86_64)
    add_test(
        NAME rj_arith.baseline_linkage_regression
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DCXX=${CMAKE_CXX_COMPILER}
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/linkage-fixtures
            -DAUDIT=${PROJECT_SOURCE_DIR}/cmake/rj_check_isa_symbols.cmake -P
            ${CMAKE_CURRENT_SOURCE_DIR}/common/baseline_linkage_test.cmake
    )
    add_test(
        NAME rj_arith.baseline_linkage
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DARCHIVE=$<TARGET_FILE:rj_arith>
            -P ${PROJECT_SOURCE_DIR}/cmake/rj_check_isa_symbols.cmake
    )
endif()
