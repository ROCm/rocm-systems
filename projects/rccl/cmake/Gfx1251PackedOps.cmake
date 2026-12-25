# cmake/Gfx1251PackedOps.cmake
#
# Compiler flags for ENABLE_GFX1251_PACKED_64BIT_OPS. projects/rccl and projects/rccl-tests both declare that option and
# include this file, so both builds disable the same ops. rccl-tests' src/Makefile declares it too and reads the
# RCCL_GFX1251_PACKED_64BIT_FEATURES line below, so keep that set() on one line.
#
# The compiler uses gfx1251's packed 64-bit ops (v_pk_add_f64, v_pk_fma_f64, v_pk_add_nc_u64, ...) throughout the
# device code. gfx1250 does not support them: gfx1251 code run on gfx1250 under HSA_OVERRIDE_GFX_VERSION=12.5.1 takes
# HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION. To enable testing gfx1251 on gfx1250, that path is disabled by default.
# Every compile that emits gfx1251 device code must take these flags. In RCCL that is the device linker's
# (cmake/DeviceLinker.cmake), the rccl target with ENABLE_DEVICE_LINKER=OFF (src/CMakeLists.txt) and the tests
# (test/CMakeLists.txt); in rccl-tests, src/ and verifiable/.
# Clang cannot pass -Xclang to a single offload arch (-Xarch_gfx1251 rejects it), so multi-arch compiles pass them to
# every arch. Disabling a feature the target lacks is a no-op; the x86 host compile prints "not a recognized feature"
# and ignores them.
#
# Inputs: ENABLE_GFX1251_PACKED_64BIT_OPS, GPU_TARGETS.
# Outputs:
#   RCCL_GFX1251_FLAGS: for commands that build gfx1251 code.
#   RCCL_GFX1251_COMPILE_OPTIONS: target_compile_options() form for targets built for all of GPU_TARGETS, empty unless
#   GPU_TARGETS includes gfx1251. SHELL: keeps CMake from de-duplicating the repeated -Xclang.

set(RCCL_GFX1251_PACKED_64BIT_FEATURES packed-fp64-single-sgpr-ops packed-u64-single-sgpr-ops)
set(RCCL_GFX1251_FLAGS "")
set(RCCL_GFX1251_COMPILE_OPTIONS "")
if(NOT ENABLE_GFX1251_PACKED_64BIT_OPS)
  set(_rccl_builds_gfx1251 OFF)
  foreach(_gpu IN LISTS GPU_TARGETS)
    if(_gpu MATCHES "^gfx1251(:|$)")
      set(_rccl_builds_gfx1251 ON)
    endif()
  endforeach()
  foreach(_feat IN LISTS RCCL_GFX1251_PACKED_64BIT_FEATURES)
    list(APPEND RCCL_GFX1251_FLAGS -Xclang -target-feature -Xclang -${_feat})
    if(_rccl_builds_gfx1251)
      list(APPEND RCCL_GFX1251_COMPILE_OPTIONS "SHELL:-Xclang -target-feature -Xclang -${_feat}")
    endif()
  endforeach()
endif()
