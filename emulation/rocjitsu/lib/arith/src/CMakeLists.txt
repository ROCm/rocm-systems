# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Build the arithmetic library with optional x86-64 SIMD backends.
# Public include paths and implementation-only compiler settings are defined here.

add_library(
    rj_arith
    STATIC
    mfma/gfx942_exact.cpp
    mfma/mfma_half.cpp
    mfma/mfma_f32.cpp
    mfma/mfma_fp8.cpp
    mfma/mfma_mixed.cpp
    mfma/mfma_f64.cpp
    mfma/matrix_i8.cpp
    mfma/sparse_matrix_i8.cpp
    mfma/smfmac_float.cpp
    wmma/wmma_gfx1251_f64.cpp
    wmma/swmmac_gfx1250_float.cpp
    common/cpu_limit.cpp
    common/sdwa_dispatch.cpp
    conversion/float16_conversion.cpp
    conversion/byte_conversion.cpp
    conversion/conversion16.cpp
    conversion/conversion32.cpp
    conversion/conversion64.cpp
    conversion/fp8_conversion.cpp
    conversion/fp8_narrow.cpp
    conversion/scaled_narrow.cpp
    conversion/wide_scaled_narrow.cpp
    conversion/integer_conversion.cpp
    conversion/older_cdna.cpp
    conversion/normalized.cpp
    conversion/pack.cpp
    conversion/nibble_pack.cpp
    conversion/packed_conversion.cpp
    conversion/scaled_widen.cpp
    conversion/wide_scaled_widen.cpp
    compare/class.cpp
    compare/constant_compare.cpp
    compare/float_compare.cpp
    compare/float_compare_gfx950.cpp
    compare/float_compare_gfx1150.cpp
    compare/float_compare_gfx908.cpp
    compare/float_compare_gfx10.cpp
    compare/float_compare_half_gfx10.cpp
    compare/integer_compare.cpp
    dot/scalar_repair.cpp
    dot/dot.cpp
    dot/fp8_dot.cpp
    dot/half_dot.cpp
    dot/integer_dot.cpp
    dual/dual.cpp
    dual/dual_gfx1250.cpp
    dual/dual_gfx1150.cpp
    fp/scalar_repair.cpp
    fp/fma.cpp
    fp/fma_gfx1250.cpp
    fp/separately_rounded_mad.cpp
    fp/binary.cpp
    fp/gfx1150_fp32.cpp
    fp/gfx908_fp32.cpp
    fp/div_fixup.cpp
    fp/div_fmas.cpp
    fp/div_scale.cpp
    fp/packed_f64_gfx1251.cpp
    fp/fp64.cpp
    fp/frexp_exp.cpp
    fp/half_mad.cpp
    fp/rdna_dx9.cpp
    fp/rdna_half_arithmetic.cpp
    fp/half_binary.cpp
    fp/half_exponent.cpp
    fp/half_fma.cpp
    fp/half_minmax.cpp
    fp/ldexp.cpp
    fp/legacy_mul.cpp
    fp/minmax.cpp
    fp/mixed_fma_gfx908.cpp
    fp/mixed_mad.cpp
    fp/mixed_bf16.cpp
    fp/packed_bf16.cpp
    fp/mixed_fma.cpp
    fp/packed_f32.cpp
    fp/packed_fma.cpp
    dot/cdna_dot.cpp
    dot/dot.cpp
    dot/fp8_dot.cpp
    dot/half_dot.cpp
    dot/integer_dot.cpp
    dot/scalar_repair.cpp
    graphics/image_lod.cpp
    graphics/bvh.cpp
    graphics/cube.cpp
    graphics/interp_gfx10.cpp
    graphics/interp16.cpp
    graphics/interp32.cpp
    graphics/mullit.cpp
    integer/bit_count.cpp
    integer/bitfield.cpp
    integer/boolean.cpp
    integer/carry.cpp
    integer/integer64.cpp
    integer/byte_shift.cpp
    integer/integer16.cpp
    integer/integer16_ternary.cpp
    integer/packed_u64.cpp
    integer/integer_add.cpp
    integer/integer_mad.cpp
    integer/integer_minmax.cpp
    integer/integer_mul.cpp
    integer/integer_ternary.cpp
    integer/mad64.cpp
    integer/sad.cpp
    integer/shift.cpp
    register/cndmask.cpp
    math/cdna_half.cpp
    math/cdna_unary.cpp
    math/bf16_gfx1250.cpp
    math/half_trig.cpp
    math/half_unary.cpp
    math/rcp_iflag.cpp
    math/tanh_gfx1250.cpp
    math/trig.cpp
    math/cdna_trig_preop.cpp
    math/trig_preop.cpp
    math/rdna_fract.cpp
    math/unary.cpp
    register/dpp.cpp
    register/ds_permute.cpp
    register/ds_swizzle.cpp
    register/lane_transfer.cpp
    register/move.cpp
    register/pair_move.cpp
    register/packed_permute.cpp
    register/permlane.cpp
    register/screen_partition.cpp
    register/relative_move.cpp
    register/swap.cpp
    scalar/guest_mode.cpp
    scalar/pseudo_scalar.cpp
    scalar/scalar_boolean.cpp
    scalar/scalar_shift.cpp
    scalar/scalar_count.cpp
    scalar/scalar_compare.cpp
    scalar/scalar_convert.cpp
    scalar/scalar_exec.cpp
    scalar/scalar_field.cpp
    scalar/scalar_fma.cpp
    scalar/scalar_fp.cpp
    scalar/scalar_integer.cpp
    scalar/scalar_move.cpp
    scalar/scalar_pack.cpp
    scalar/scalar_relative_move.cpp
    scalar/scalar_round.cpp
    wmma/swmmac16.cpp
    wmma/swmmac8.cpp
    wmma/swmmac_float.cpp
    wmma/swmmac_integer.cpp
    wmma/wmma_gfx1250_mixed.cpp
    wmma/wmma_gfx1250_fp8.cpp
    wmma/wmma_gfx1250_f32.cpp
    wmma/wmma_gfx1250_half.cpp
    wmma/wmma.cpp
    wmma/wmma_fp8_integer.cpp
    wmma/wmma_replicated.cpp
)

target_include_directories(rj_arith PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(rj_arith PUBLIC rj_arith_headers rj_cpu)
if(UNIX)
    target_link_libraries(rj_arith PRIVATE m)
endif()
rj_configure_target(rj_arith WARNINGS)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rj_arith PRIVATE -ffp-contract=off)
    # Only scalar-result native math needs this errno-free sqrt optimization.
    set_property(
        SOURCE scalar/pseudo_scalar.cpp
        APPEND
        PROPERTY COMPILE_OPTIONS -fno-math-errno
    )
endif()
# Reset the CPU model for baseline sources. Explicit ISA feature flags (such as
# -mavx2) remain the enclosing build's responsibility; -march does not cancel them.
get_target_property(rj_arith_baseline_sources rj_arith SOURCES)
set_source_files_properties(
    ${rj_arith_baseline_sources}
    PROPERTIES COMPILE_DEFINITIONS RJ_ARITH_IMPL_NAMESPACE=baseline
)
if(RJ_ARITH_ENABLE_X86_64)
    target_compile_options(rj_arith PRIVATE -march=x86-64)
    include(${CMAKE_CURRENT_SOURCE_DIR}/x86_64.cmake)
    if(RJ_ENABLE_ASAN AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Clang's ASan global metadata reports false ODR violations for
        # compiler-created vector constants in the optional x86 helper objects
        # when the hook test loads the hook DSO during GoogleTest discovery.
        # Keep ASan global redzones enabled for baseline rj_arith sources.
        set(rj_arith_asan_hook_odr_sources
            ${rj_arith_x86_64_v3_sources}
            ${rj_arith_x86_64_v4_sources}
            ${rj_arith_x86_64_v4_bf16_sources}
            ${rj_arith_avx512vnni_sources}
        )
        set_property(
            SOURCE ${rj_arith_asan_hook_odr_sources} TARGET_DIRECTORY rj_arith
            APPEND
            PROPERTY COMPILE_OPTIONS -mllvm -asan-globals=0
        )
    endif()
endif()
