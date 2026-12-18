# ---------------------------------------------------------------------------
# src/algorithms/direct_a2a/: host-only tests for the standalone gfx1151 path.
# ---------------------------------------------------------------------------
set_source_files_properties(
  ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc
  PROPERTIES GENERATED TRUE)
# hipify renames .cu to .cu.cpp
set(_MICRO_DIRECT_A2A_DEFS
  DIRECT_A2A_ALL_REDUCE_CC_PATH="${RCCL_HOST_HIPIFY_DIR}/src/algorithms/direct_a2a/all_reduce/direct_a2a_all_reduce.cu.cpp")

# direct_a2a_all_reduce.cu defines a __global__ kernel; an embedded empty GPU binary keeps clang from referencing
# an undefined __hip_fatbin_<cuid>, as the src/algorithms/dda/ launcher tests do.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/empty_gpubinary" "")

rccl_add_unit_micro_binary(rccl-UnitTestsMicroDirectA2aInit algorithms/direct_a2a/direct-a2a-init-test.cc
  OBJECT_PREFIX rccl-direct-a2a-obj
  COMMON_DEFS ${_MICRO_DIRECT_A2A_DEFS}
  SOURCES
    fakes/bootstrap_stubs.cc
    fakes/comm_fakes.cc
    fakes/env_fakes.cc
    fakes/hip_fakes.cc
    fakes/nccl_fakes.cc
    fakes/utils_fakes.cc
    ${RCCL_HOST_HIPIFY_DIR}/src/misc/archinfo.cc)
target_compile_options(rccl-UnitTestsMicroDirectA2aInit PRIVATE
  "SHELL:-Xclang -fcuda-include-gpubinary -Xclang ${CMAKE_CURRENT_BINARY_DIR}/empty_gpubinary")
