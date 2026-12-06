# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Define instruction-family test binaries and discover their individual GoogleTest cases.
# Shared test utilities, standalone header checks, are wired here.

include(GoogleTest)

function(rj_arith_add_test target source)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE rj_arith GTest::gtest_main)
    target_include_directories(
        ${target}
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${rj_arith_source_dir}/src
    )
    rj_configure_target(${target} WARNINGS)
    rj_add_gtest_tests(${target} TEST_PREFIX "rj_arith.")
    if(RJ_INSTALL_TESTS)
        file(APPEND "${RJ_INSTALL_CTEST_FILE}" "include(\"${target}.cmake\")\n")
    endif()
endfunction()

rj_arith_add_test(rj_arith_gfx1250_binary_test fp/gfx1250_binary_test.cpp)
rj_arith_add_test(rj_arith_inherited_math_goldens_test math/inherited_goldens_test.cpp)

rj_arith_add_test(rj_arith_separately_rounded_mad_test fp/separately_rounded_mad_test.cpp)
rj_arith_add_test(rj_arith_valu_gfx950_test fp/valu_gfx950_test.cpp)

rj_arith_add_test(rj_arith_packed_f64_gfx1251_test fp/packed_f64_gfx1251_test.cpp)
rj_arith_add_test(rj_arith_older_cdna_conversion_policy_test conversion/older_cdna_policy_test.cpp)
rj_arith_add_test(rj_arith_conversion_inherited_goldens_test conversion/inherited_goldens_test.cpp)

rj_arith_add_test(rj_arith_packed_u64_gfx1251_test integer/packed_u64_gfx1251_test.cpp)
rj_arith_add_test(rj_arith_sparse_matrix_i8_test mfma/sparse_matrix_i8_test.cpp)
rj_arith_add_test(rj_arith_matrix_i8_test mfma/matrix_i8_test.cpp)
rj_arith_add_test(rj_arith_mfma_f64_test mfma/mfma_f64_test.cpp)
rj_arith_add_test(rj_arith_mfma_floating_test mfma/mfma_floating_test.cpp)
rj_arith_add_test(rj_arith_mfma_fp8_test mfma/mfma_fp8_test.cpp)
rj_arith_add_test(rj_arith_mfma_gfx942_exact_test mfma/gfx942_exact_test.cpp)
rj_arith_add_test(rj_arith_wmma_gfx1251_f64_test wmma/gfx1251_f64_test.cpp)
rj_arith_add_test(rj_arith_mfma_gfx950_exact_test mfma/gfx950_exact_test.cpp)
rj_arith_add_test(rj_arith_wmma_gfx1250_f32_test wmma/gfx1250_f32_test.cpp)
rj_arith_add_test(rj_arith_wmma_gfx1250_fp8_test wmma/gfx1250_fp8_test.cpp)
rj_arith_add_test(rj_arith_wmma_gfx1250_half_test wmma/gfx1250_half_test.cpp)

rj_arith_add_test(rj_arith_gfx1150_fp32_test fp/gfx1150_fp32_test.cpp)
rj_arith_add_test(rj_arith_gfx908_fp32_test fp/gfx908_fp32_test.cpp)

# One explicit source, executable and arithmetic test per instruction.
foreach(
    instruction
    IN
    ITEMS
        v_swmmac_bf16_16x16x32_bf16_w32
        v_swmmac_bf16_16x16x32_bf16_w64
        v_swmmac_f16_16x16x32_f16_w32
        v_swmmac_f16_16x16x32_f16_w64
        v_swmmac_f32_16x16x32_bf16_w32
        v_swmmac_f32_16x16x32_bf16_w64
        v_swmmac_f32_16x16x32_bf8_bf8_w32
        v_swmmac_f32_16x16x32_bf8_bf8_w64
        v_swmmac_f32_16x16x32_bf8_fp8_w32
        v_swmmac_f32_16x16x32_bf8_fp8_w64
        v_swmmac_f32_16x16x32_f16_w32
        v_swmmac_f32_16x16x32_f16_w64
        v_swmmac_f32_16x16x32_fp8_bf8_w32
        v_swmmac_f32_16x16x32_fp8_bf8_w64
        v_swmmac_f32_16x16x32_fp8_fp8_w32
        v_swmmac_f32_16x16x32_fp8_fp8_w64
        v_swmmac_i32_16x16x32_iu4_w32
        v_swmmac_i32_16x16x32_iu4_w64
        v_swmmac_i32_16x16x32_iu8_w32
        v_swmmac_i32_16x16x32_iu8_w64
        v_swmmac_i32_16x16x64_iu4_w32
        v_swmmac_i32_16x16x64_iu4_w64
        v_wmma_bf16_16x16x16_bf16_w32
        v_wmma_bf16_16x16x16_bf16_w32_gfx12
        v_wmma_bf16_16x16x16_bf16_w64
        v_wmma_bf16_16x16x16_bf16_w64_gfx12
        v_wmma_f16_16x16x16_f16_w32
        v_wmma_f16_16x16x16_f16_w32_gfx12
        v_wmma_f16_16x16x16_f16_w64
        v_wmma_f16_16x16x16_f16_w64_gfx12
        v_wmma_f32_16x16x16_bf16_w32
        v_wmma_f32_16x16x16_bf16_w32_gfx12
        v_wmma_f32_16x16x16_bf16_w64
        v_wmma_f32_16x16x16_bf16_w64_gfx12
        v_wmma_f32_16x16x16_bf8_bf8_w32_gfx12
        v_wmma_f32_16x16x16_bf8_bf8_w64_gfx12
        v_wmma_f32_16x16x16_bf8_fp8_w32_gfx12
        v_wmma_f32_16x16x16_bf8_fp8_w64_gfx12
        v_wmma_f32_16x16x16_f16_w32
        v_wmma_f32_16x16x16_f16_w32_gfx12
        v_wmma_f32_16x16x16_f16_w64
        v_wmma_f32_16x16x16_f16_w64_gfx12
        v_wmma_f32_16x16x16_fp8_bf8_w32_gfx12
        v_wmma_f32_16x16x16_fp8_bf8_w64_gfx12
        v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12
        v_wmma_f32_16x16x16_fp8_fp8_w64_gfx12
        v_wmma_i32_16x16x16_iu4_w32
        v_wmma_i32_16x16x16_iu4_w32_gfx12
        v_wmma_i32_16x16x16_iu4_w64
        v_wmma_i32_16x16x16_iu4_w64_gfx12
        v_wmma_i32_16x16x16_iu8_w32
        v_wmma_i32_16x16x16_iu8_w32_gfx12
        v_wmma_i32_16x16x16_iu8_w64
        v_wmma_i32_16x16x16_iu8_w64_gfx12
        v_wmma_i32_16x16x32_iu4_w32_gfx12
        v_wmma_i32_16x16x32_iu4_w64_gfx12
)
    string(REGEX REPLACE "^v_" "" test_name "${instruction}")
    set(target "rj_arith_${test_name}_test")
    rj_arith_add_test(${target} wmma/${instruction}_test.cpp)
endforeach()

# Group related operations, element types, wave widths and architectures; retain one test per entry point.
foreach(
    mnemonic
    IN
    ITEMS
        v_add_sub
        v_gfx10_half_binary
        v_round_f64
        v_div_fixup
        v_div_fmas
        v_div_scale
        v_fma_dx9_zero
        v_fma
        v_fma64_variants
        v_mad_f16
        v_fma_mix
        v_fma_mix_bf16
        v_fmaak
        v_fmac
        v_fmamk
        v_exponent
        v_min_max_med3
        v_min_max_med3_cdna
        v_min_max_med3_num
        v_min_max
        v_min_max_cdna
        v_min_max_num
        v_minimum_maximum3
        v_minimum_maximum
        v_minimummaximum_maximumminimum
        v_minmax_maxmin
        v_minmax_maxmin_num
        v_mul_dx9_zero_f32
        v_mul_legacy_f32
        v_mul
        v_mad_mix
        v_mad_mix_gfx908
        v_pk_add_mul_f16
        v_pk_add_mul_f32
        v_pk_bf16
        v_pk_fma_f16
        v_pk_fma_f32
        v_pk_fmac_f16
        v_pk_selection_f16
        v_rcp_rsq_sqrt_f64
)
    string(REGEX REPLACE "^v_" "" test_name "${mnemonic}")
    set(target "rj_arith_${test_name}_test")
    rj_arith_add_test(${target} fp/${mnemonic}_test.cpp)
endforeach()
target_compile_definitions(
    rj_arith_fma64_variants_test
    PRIVATE RJ_ARITH_IMPL_NAMESPACE=test_fma64
)

# Conversion layouts share contract checks; family references remain independent.
foreach(
    family
    IN
    ITEMS
        integer_pack
        bf16
        float16_packed
        nibble_pack
        byte
        float16
        float32
        float64
        normalized
        packed
        fp8_widen
        fp8_narrow
        scaled_widen
        wide_scaled_widen
        scaled_fp8_narrow
        scaled_fp4_narrow
        wide_scaled_narrow
)
    set(target "rj_arith_conversion_${family}_test")
    rj_arith_add_test(${target} conversion/${family}_test.cpp)
endforeach()

# Dot-product formats retain family-specific arithmetic and status expectations.
foreach(
    family
    IN
    ITEMS integer fp8 half dot2 cdna
)
    set(target "rj_arith_dot_${family}_test")
    rj_arith_add_test(${target} dot/${family}_test.cpp)
endforeach()

# Match the dispatcher's independently optional BF16 backend, not just the host tier.
if(RJ_ARITH_ENABLE_X86_64 AND RJ_ARITH_COMPILER_X86_64_V4_BF16)
    target_compile_definitions(
        rj_arith_dot_dot2_test
        PRIVATE RJ_ARITH_HAVE_X86_64_V4_BF16=1
    )
endif()

# Graphics families retain their independent interpolation and selection references.
foreach(family IN ITEMS cube interp mullit)
    set(target "rj_arith_graphics_${family}_test")
    rj_arith_add_test(${target} graphics/${family}_test.cpp)
endforeach()

# Register-only operations share routing and preservation checks.
foreach(
    family
    IN
    ITEMS
        move_cndmask
        pair_move
        swap
        ds
        permlane
        relative
        lane
        packed_permute
        screen_partition
)
    set(target "rj_arith_register_${family}_test")
    rj_arith_add_test(${target} register/${family}_test.cpp)
endforeach()

# Math families share unary layouts, with independent loose and exact references.
foreach(
    family
    IN
    ITEMS
        cdna_preop
        bf16_gfx1250
        tanh_gfx1250
        round
        root_reciprocal
        log_exp
        decompose
        trig
        rcp_iflag
        preop
        cdna_half
        cdna_unary
)
    set(target "rj_arith_math_${family}_test")
    rj_arith_add_test(${target} math/${family}_test.cpp)
endforeach()

# VOPD wrappers retain the ordinary instructions' arithmetic and status contracts.
foreach(
    family
    IN
    ITEMS alu fused dot gfx1150 gfx1250
)
    set(target "rj_arith_dual_${family}_test")
    rj_arith_add_test(${target} dual/${family}_test.cpp)
endforeach()

# Infrastructure has no all-entry-point registry; contracts live in family helpers.
rj_arith_add_test(rj_arith_cpu_test common/cpu_test.cpp)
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
            -DWORK=${CMAKE_CURRENT_BINARY_DIR}/linkage-fixtures -P
            ${CMAKE_CURRENT_SOURCE_DIR}/common/baseline_linkage_test.cmake
    )
    add_test(
        NAME rj_arith.baseline_linkage
        COMMAND
            ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DARCHIVE=$<TARGET_FILE:rj_arith>
            -P ${CMAKE_CURRENT_SOURCE_DIR}/common/baseline_linkage.cmake
    )
endif()

rj_arith_add_test(rj_arith_mfma_mixed_test mfma/mfma_mixed_test.cpp)

rj_arith_add_test(rj_arith_wmma_gfx1250_mixed_test wmma/gfx1250_mixed_test.cpp)
rj_arith_add_test(rj_arith_smfmac_float_test mfma/smfmac_float_test.cpp)

rj_arith_add_test(rj_arith_swmmac_gfx1250_float_test wmma/gfx1250_sparse_float_test.cpp)

# Related comparison predicates share a binary; every entry point has its own test.
foreach(
    family
    IN
    ITEMS
        constant
        integer_equality
        integer_ordering
        class
        float_equality
        float_gfx908
        float_native_gfx10
        float_half_gfx10
        float_ordered
        float_gfx950
        float_gfx1150
        float_unordered
)
    set(target "rj_arith_compare_${family}_test")
    rj_arith_add_test(${target} compare/${family}_test.cpp)
endforeach()

# Integer families share references and contract checks, with explicit API tests.
foreach(
    family
    IN
    ITEMS
        half_binary
        integer64
        byte_shift
        half_ternary
        add
        multiply
        select
        combined
        bitfield
        bit_count
        boolean
        mad
        packed_binary
        packed_ternary
        shift
        sad
        carry
        mad64
)
    set(target "rj_arith_integer_${family}_test")
    rj_arith_add_test(${target} integer/${family}_test.cpp)
endforeach()

# Scalar families keep required SCC/EXEC results distinct from FP status.
foreach(
    family
    IN
    ITEMS
        boolean
        shift
        move
        field
        count
        pack
        arithmetic
        compare_integer
        compare_float
        exec
        fp
        round
        conversion
        state
        relative
        pseudo
        gfx1150_fp
)
    set(target "rj_arith_scalar_${family}_test")
    rj_arith_add_test(${target} scalar/${family}_test.cpp)
endforeach()

rj_arith_add_test(rj_arith_interp_gfx10_test graphics/interp_gfx10_test.cpp)

if(RJ_ARITH_ENABLE_X86_64)
    foreach(tier IN ITEMS v3 v4)
        set(target rj_arith_bvh_rounding_${tier}_test)
        rj_arith_add_test(${target} graphics/bvh_rounding_test.cpp)
        target_compile_options(${target} PRIVATE -march=x86-64-${tier})
        target_compile_definitions(
            ${target}
            PRIVATE RJ_ARITH_IMPL_NAMESPACE=test_bvh_${tier}
        )
        if(tier STREQUAL "v4")
            target_compile_definitions(${target} PRIVATE RJ_ARITH_BVH_AVX512=1)
        endif()
    endforeach()
endif()

rj_arith_add_test(rj_arith_bvh_test graphics/bvh_test.cpp)

rj_arith_add_test(rj_arith_image_lod_test graphics/image_lod_test.cpp)
