# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
# Adapted from NVIDIA NCCL ir/CMakeLists.txt (v2.29.2-1).
#
# See LICENSE.txt for license information
#
# LLVM IR / bitcode generation for RCCL device APIs (HIP / AMDGPU).
#
# This file is meant to be pulled in from the top-level RCCL CMakeLists.txt
# via:
#     option(NCCL_EMIT_LLVM_IR "Generate LLVM IR/bitcode for device APIs" OFF)
#     option(NCCL_EMIT_LTO_IR  "Generate LTO IR for device APIs"          OFF)
#     if(NCCL_EMIT_LLVM_IR OR NCCL_EMIT_LTO_IR)
#       add_subdirectory(bindings/ir)
#     endif()
#     if(NCCL_EMIT_LLVM_IR)
#       add_dependencies(llvm_ir copy_nccl_device_headers)
#       add_custom_target(rccl_with_ir ALL DEPENDS rccl llvm_ir)
#     endif()
#     if(NCCL_EMIT_LTO_IR)
#       add_dependencies(ltoir copy_nccl_device_headers)
#       add_custom_target(rccl_with_ltoir ALL DEPENDS rccl ltoir)
#     endif()
#
# The output mirrors the standalone bindings/ir/Makefile:
#   ${CMAKE_BINARY_DIR}/lib/librccl_device.bc          (final clean bitcode)
#   ${CMAKE_BINARY_DIR}/lib/librccl_device.<arch>.bc   (one per BITCODE_LIB_ARCH{,S})
#   ${CMAKE_BINARY_DIR}/obj/llvm_ir/*.bc.{un,}optimized
#   ${CMAKE_BINARY_DIR}/obj/llvm_ir/librccl_device.ll  (textual IR)
#   ${CMAKE_BINARY_DIR}/lib/librccl_device.ltoir       (LTO IR, deferred inlining)
#   ${CMAKE_BINARY_DIR}/include/nccl_device_wrapper.h  (public C wrapper)
#
# NCCL's src/nccl_device_ir.cu + nccl_device_ir.h (the ncclIr* ABI) only
# build with Clang CUDA or NVCC (#error otherwise, PTX inline asm), so the
# HIP bitcode is still built from RCCL's nccl_device_wrapper{,__impl}.h.
# The shared ReduceCopy type lists now live in src/util.h.
#
# Two independent knobs, matching NCCL and the standalone Makefile:
#   NCCL_EMIT_LLVM_IR -> target llvm_ir -> librccl_device.bc
#   NCCL_EMIT_LTO_IR  -> target ltoir   -> librccl_device.ltoir
# Everything up to the "Compiler flags" section below is shared by both and
# must stay outside either guard.

##### Source and output paths #####
set(LLVM_SRC      ${CMAKE_CURRENT_SOURCE_DIR}/nccl_device_wrapper__impl.h)
set(LLVM_IMPL_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/util.h
)
set(OBJDIR        ${CMAKE_BINARY_DIR}/obj/llvm_ir)
set(LIBDIR        ${CMAKE_BINARY_DIR}/lib)
set(INCLUDEDIR    ${CMAKE_BINARY_DIR}/include)

set(UNOPTIMIZED_BC ${OBJDIR}/librccl_device.bc.unoptimized)
set(OPTIMIZED_BC   ${OBJDIR}/librccl_device.bc.optimized)
set(LLVM_IR_FILE   ${OBJDIR}/librccl_device.ll)
set(FINAL_BC       ${LIBDIR}/librccl_device.bc)

set(LTO_IR_RAW     ${OBJDIR}/librccl_device.ltoir.raw)
set(FINAL_LTO_IR   ${LIBDIR}/librccl_device.ltoir)

set(WRAPPER_HEADER ${INCLUDEDIR}/nccl_device_wrapper.h)

##### Build configuration #####
# Default GPU architecture for the bitcode artifact. Override via:
#     cmake -DNCCL_EMIT_LLVM_IR=ON -DBITCODE_LIB_ARCH=gfx942 ...
# IR_ARCH (NCCL's unified IR architecture option) is accepted as an alias.
# Unset after use so a later -DIR_ARCH applies even when BITCODE_LIB_ARCH is cached.
if(DEFINED IR_ARCH)
  if(NOT IR_ARCH STREQUAL "")
    if(DEFINED CACHE{BITCODE_LIB_ARCH} AND NOT BITCODE_LIB_ARCH STREQUAL IR_ARCH)
      message(STATUS "RCCL IR: IR_ARCH=${IR_ARCH} overrides BITCODE_LIB_ARCH=${BITCODE_LIB_ARCH}")
    endif()
    set(BITCODE_LIB_ARCH "${IR_ARCH}" CACHE STRING
        "AMDGPU architecture for the LLVM bitcode (e.g. gfx942, gfx950)" FORCE)
  endif()
  unset(IR_ARCH CACHE)
endif()
set(BITCODE_LIB_ARCH "gfx950" CACHE STRING
    "AMDGPU architecture for the LLVM bitcode (e.g. gfx942, gfx950)")
set(BITCODE_CXX_STD  "c++17"  CACHE STRING
    "C++ standard for the LLVM bitcode build")
# The device code differs per architecture (inline asm, and SDMA packet formats:
# gfx1250 uses the OSS7 MI4 packets, gfx942/gfx950 do not), so a consumer serving
# several MI systems links one bitcode per architecture. Every arch listed here,
# plus BITCODE_LIB_ARCH, is emitted as lib/librccl_device.<arch>.bc; plain
# lib/librccl_device.bc stays the BITCODE_LIB_ARCH build.
set(BITCODE_LIB_ARCHS "" CACHE STRING
    "Additional AMDGPU architectures emitted as lib/librccl_device.<arch>.bc (e.g. gfx942;gfx1250)")
set(RCCL_IR_BITCODE_ARCHS ${BITCODE_LIB_ARCH} ${BITCODE_LIB_ARCHS})
list(REMOVE_DUPLICATES RCCL_IR_BITCODE_ARCHS)

# LTO IR knobs, mirroring NCCL's LTO_IR_ARCH / LTO_IR_CXX_STD. Both default
# to the bitcode library's settings, so the two artifacts stay in step
# unless deliberately diverged.
set(LTO_IR_ARCH    "" CACHE STRING
    "AMDGPU architecture for the LTO IR artifact (empty = BITCODE_LIB_ARCH)")
set(LTO_IR_CXX_STD "" CACHE STRING
    "C++ standard for the LTO IR build (empty = BITCODE_CXX_STD)")
if(NOT LTO_IR_ARCH)
  set(LTO_IR_ARCH "${BITCODE_LIB_ARCH}")
endif()
if(NOT LTO_IR_CXX_STD)
  set(LTO_IR_CXX_STD "${BITCODE_CXX_STD}")
endif()

# ROCM_PATH is normally set by the top-level CMakeLists.txt; provide a
# safe default so this file is also usable standalone (cmake -P style).
if(NOT DEFINED ROCM_PATH OR ROCM_PATH STREQUAL "")
  set(ROCM_PATH "/opt/rocm")
endif()
# TheRock SDKs place LLVM tools under lib/llvm/bin; traditional ROCm under llvm/bin.
set(ROCM_LLVM_BIN "${ROCM_PATH}/lib/llvm/bin" "${ROCM_PATH}/llvm/bin")

##### Locate ROCm LLVM toolchain #####
# RCCL's cmake_minimum_required is 3.16, which predates
# `find_program(... REQUIRED)`, so check each one explicitly.
# Search ROCm's LLVM alone first so clang/opt/llvm-dis/llvm-as stay on the same
# toolchain even when CMAKE_PREFIX_PATH or PATH holds another LLVM.
find_program(CLANG_EXECUTABLE    NAMES amdclang++ clang++ PATHS ${ROCM_LLVM_BIN} NO_DEFAULT_PATH)
find_program(OPT_EXECUTABLE      NAMES opt                PATHS ${ROCM_LLVM_BIN} NO_DEFAULT_PATH)
find_program(LLVM_DIS_EXECUTABLE NAMES llvm-dis           PATHS ${ROCM_LLVM_BIN} NO_DEFAULT_PATH)
find_program(LLVM_AS_EXECUTABLE  NAMES llvm-as            PATHS ${ROCM_LLVM_BIN} NO_DEFAULT_PATH)
# Some ROCm installs ship no llvm-as (the rocm/dev-ubuntu-22.04:7.2 image, for
# one). opt with no passes assembles textual IR to bitcode in the same way.
if(NOT LLVM_AS_EXECUTABLE AND OPT_EXECUTABLE)
  set(LLVM_AS_EXECUTABLE "${OPT_EXECUTABLE}" CACHE FILEPATH "llvm-as, or opt where ROCm has no llvm-as" FORCE)
endif()
# Anything still missing: the default search, as before.
find_program(CLANG_EXECUTABLE    NAMES amdclang++ clang++ HINTS ${ROCM_LLVM_BIN})
find_program(OPT_EXECUTABLE      NAMES opt                HINTS ${ROCM_LLVM_BIN})
find_program(LLVM_DIS_EXECUTABLE NAMES llvm-dis           HINTS ${ROCM_LLVM_BIN})
find_program(LLVM_AS_EXECUTABLE  NAMES llvm-as            HINTS ${ROCM_LLVM_BIN})

# llvm-dis/llvm-as are only used by the llvm_ir recipe's textual round-trip;
# the ltoir recipe needs clang and opt alone. Only require what is actually
# going to be invoked, so a toolchain missing llvm-dis can still build the
# LTO IR artifact.
set(_required_ir_tools CLANG_EXECUTABLE OPT_EXECUTABLE)
if(NCCL_EMIT_LLVM_IR)
  list(APPEND _required_ir_tools LLVM_DIS_EXECUTABLE LLVM_AS_EXECUTABLE)
endif()

foreach(_tool ${_required_ir_tools})
  if(NOT ${_tool})
    message(FATAL_ERROR
      "RCCL IR (NCCL_EMIT_LLVM_IR=${NCCL_EMIT_LLVM_IR}, "
      "NCCL_EMIT_LTO_IR=${NCCL_EMIT_LTO_IR}): could not locate ${_tool} "
      "under ${ROCM_LLVM_BIN}. Install the ROCm LLVM toolchain or override "
      "${_tool} on the command line.")
  endif()
endforeach()

message(STATUS "RCCL IR: clang     = ${CLANG_EXECUTABLE}")
message(STATUS "RCCL IR: opt       = ${OPT_EXECUTABLE}")
if(NCCL_EMIT_LLVM_IR)
  message(STATUS "RCCL IR: llvm-dis  = ${LLVM_DIS_EXECUTABLE}")
  message(STATUS "RCCL IR: llvm-as   = ${LLVM_AS_EXECUTABLE}")
  message(STATUS "RCCL IR: bitcode   = ${BITCODE_LIB_ARCH} (${BITCODE_CXX_STD})")
  if(BITCODE_LIB_ARCHS)
    message(STATUS "RCCL IR: per-arch  = ${RCCL_IR_BITCODE_ARCHS}")
  endif()
endif()
if(NCCL_EMIT_LTO_IR)
  message(STATUS "RCCL IR: lto ir    = ${LTO_IR_ARCH} (${LTO_IR_CXX_STD})")
endif()

##### Device API defines #####
# Enable all ReduceCopy type and block-size combinations in generated IR.
set(NCCL_DEVICE_DEFINES
  -DNCCL_DEVICE_PERMIT_EXPERIMENTAL_CODE=1
)

##### GIN backends compiled into the device library #####
# ncclGinCallImpl dispatches on the communicator's GIN backend at run time, but
# only over the backends compiled in; any other backend is __builtin_unreachable.
# With rocSHMEM GIN enabled the library carries proxy and Anvil SDMA, so one
# bitcode serves both (SDMA within a node or MI450 fabric pod, proxy across
# nodes). rocSHMEM GDA stays off: its QP code has no bitcode form, and
# rccl_gin_config.h would otherwise turn it on together with SDMA.
# gin_anvil_sdma.h includes "sdma/anvil_device.hpp", which src/CMakeLists.txt
# copies from rocSHMEM into the build tree (copy_sdma_device_headers).
if(ENABLE_ROCSHMEM_GIN AND ROCSHMEM_SOURCE_DIR)
  set(RCCL_IR_GIN_ANVIL_SDMA 1)
  message(STATUS "RCCL IR: GIN       = proxy + anvil_sdma")
else()
  set(RCCL_IR_GIN_ANVIL_SDMA 0)
  message(STATUS "RCCL IR: GIN       = proxy (ENABLE_ROCSHMEM_GIN off: no anvil_sdma)")
endif()
list(APPEND NCCL_DEVICE_DEFINES
  -DNCCL_GIN_PROXY_ENABLE=1
  -DNCCL_GIN_ANVIL_SDMA_ENABLE=${RCCL_IR_GIN_ANVIL_SDMA}
  -DNCCL_GIN_ROCSHMEM_GDA_ENABLE=0
)

##### Include paths #####
# Point at the hipify staging directory so this build sees exactly the
# same headers librccl.so is compiled from. HIPIFY_DIR is defined in
# src/CMakeLists.txt without CACHE/PARENT_SCOPE so it isn't visible from
# this sibling subdirectory; we re-derive the same well-known path.
# The dependency on the hipify pass having actually run must be wired
# up by the parent (`add_dependencies(llvm_ir copy_nccl_device_headers)`).
set(IR_HIPIFY_DIR "${PROJECT_BINARY_DIR}/hipify")

set(RCCL_INCLUDES
  -I${CMAKE_BINARY_DIR}/include              # generated rccl.h / nccl.h
  -I${IR_HIPIFY_DIR}/src/include
  -I${IR_HIPIFY_DIR}/src/include/nccl_device
  -I${IR_HIPIFY_DIR}/src/device
)
if(RCCL_IR_GIN_ANVIL_SDMA)
  list(APPEND RCCL_INCLUDES -I${PROJECT_BINARY_DIR}/include/nccl_device/gin/anvil_sdma)
endif()

set(ROCM_INCLUDES
  -I${ROCM_PATH}/include
)

# util.h moved to src/; searched after the hipify dirs so it cannot shadow
# same-named RCCL headers (src/include/core.h, gin.h).
set(IR_SRC_INCLUDES
  -I${CMAKE_CURRENT_SOURCE_DIR}/src
)

##### Stage the public wrapper header into build/include #####
# Owned by one utility target so the copy runs once under -j, not once per dependent target.
set(WRAPPER_HEADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/nccl_device_wrapper.h)

add_custom_command(
  OUTPUT ${WRAPPER_HEADER}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${INCLUDEDIR}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${WRAPPER_HEADER_SRC} ${WRAPPER_HEADER}
  DEPENDS ${WRAPPER_HEADER_SRC}
  COMMENT "Staging nccl_device_wrapper.h -> ${WRAPPER_HEADER}"
  VERBATIM
)

add_custom_target(nccl_device_wrapper_header DEPENDS ${WRAPPER_HEADER})

# ===========================================================================
# Bitcode library (NCCL_EMIT_LLVM_IR) -> librccl_device.bc
# ===========================================================================
if(NCCL_EMIT_LLVM_IR)

##### Compiler flags #####
# HIP device-only compilation. --offload-device-only is the modern,
# target-agnostic spelling of NCCL's --cuda-device-only.
# Clang supports extended device lambdas but does not define nvcc's feature
# macro; the ReduceCopy device APIs require it.
set(COMMON_CLANG_FLAGS
  -std=${BITCODE_CXX_STD}
  -x hip
  --rocm-path=${ROCM_PATH}
  --offload-device-only
  ${RCCL_INCLUDES}
  ${ROCM_INCLUDES}
  ${IR_SRC_INCLUDES}
  -D__clang_llvm_bitcode_lib__
  -D__CUDACC_EXTENDED_LAMBDA__
  ${NCCL_DEVICE_DEFINES}
  -D__HIP_PLATFORM_AMD__=1
)

# -funroll-loops: without it -O1 stamps every loop llvm.loop.unroll.disable, which binds the
# consumer's (FlyDSL's) link, so constant-trip loops such as the SDMA packet writes stay rolled.
set(CLANG_FLAGS
  -c -emit-llvm -O1 -funroll-loops
  ${COMMON_CLANG_FLAGS}
)

# Steps 1-4 for one architecture: <objdir>/librccl_device.{bc.unoptimized,
# bc.optimized,ll} and <final_bc>. Called below, after the public API list
# that step 2 needs.
function(rccl_ir_add_bitcode arch objdir final_bc)
  set(_unopt ${objdir}/librccl_device.bc.unoptimized)
  set(_opt   ${objdir}/librccl_device.bc.optimized)
  set(_ll    ${objdir}/librccl_device.ll)

  ##### Step 1: clang -> unoptimized bitcode #####
  add_custom_command(
    OUTPUT ${_unopt}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${objdir}
    COMMAND ${CLANG_EXECUTABLE} ${CLANG_FLAGS} --offload-arch=${arch} ${LLVM_SRC} -o ${_unopt}
    # Track both the impl TU (clang's direct input) and the wrapper header it
    # transitively includes (plus src/util.h's type lists). Without the wrapper
    # header dep, editing nccl_device_wrapper.h would not retrigger this
    # command. Ordering against the staging copy comes from
    # add_dependencies(llvm_ir nccl_device_wrapper_header) below.
    DEPENDS ${LLVM_SRC} ${LLVM_IMPL_HEADERS} ${WRAPPER_HEADER_SRC}
    COMMENT "Generating unoptimized LLVM bitcode for ${arch}..."
    VERBATIM
  )

  ##### Step 2: opt -> optimized bitcode (see RCCL_DEVICE_BC_PUBLIC_API) #####
  add_custom_command(
    OUTPUT ${_opt}
    COMMAND ${OPT_EXECUTABLE}
            --passes=internalize,inline,globaldce
            -internalize-public-api-list=${RCCL_DEVICE_BC_PUBLIC_API_CSV}
            ${_unopt} -o ${_opt}
    DEPENDS ${_unopt}
    COMMENT "Optimizing LLVM bitcode for ${arch} (internalize/inline/globaldce)..."
    VERBATIM
  )

  ##### Step 3: llvm-dis -> textual IR (kept for inspection) #####
  # AMDGPU has no equivalent of NCCL's "nvvm-reflect-ftz" metadata, so
  # the awk/sed scrubbing pass that NCCL applies between dis and as is
  # intentionally omitted.
  add_custom_command(
    OUTPUT ${_ll}
    COMMAND ${LLVM_DIS_EXECUTABLE} ${_opt} -o ${_ll}
    DEPENDS ${_opt}
    COMMENT "Disassembling ${arch} bitcode -> textual LLVM IR..."
    VERBATIM
  )

  ##### Step 4: llvm-as -> final bitcode artifact in build/lib #####
  get_filename_component(_libdir ${final_bc} DIRECTORY)
  get_filename_component(_name ${final_bc} NAME)
  add_custom_command(
    OUTPUT ${final_bc}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_libdir}
    COMMAND ${LLVM_AS_EXECUTABLE} ${_ll} -o ${final_bc}
    DEPENDS ${_ll}
    COMMENT "Assembling final bitcode -> ${_name}..."
    VERBATIM
  )
endfunction()

##### Step 2 public surface #####
# Internalize everything outside the public surface, then inline and drop
# dead globals. NCCL's recipe uses "-internalize-public-api-list=nccl*",
# but opt's `internalize` pass takes EXACT symbol names, not globs -- the
# literal token "nccl*" matches no symbol, so every wrapper thunk gets
# internalized and dropped to internal linkage. We list the public surface
# explicitly instead. As in the LTO IR step below, NCCL_IR_EXPORT's
# `used, retain` already puts every thunk in @llvm.used, which internalize
# never internalizes, so a name missing here is still exported: the list
# records the surface, and test_barrier_session_exports and nccl4py's
# test_flydsl_ir_export_lists check it.
#
# Keep this set equal to the NCCL_IR_EXPORT definitions in
# nccl_device_wrapper{,__impl}.h and to RCCL_DEVICE_BC_PUBLIC_API in the
# standalone Makefile. Groups follow the [A]/[B]/[C] sections of
# nccl_device_wrapper.h; the pointer-taking (_P) and explicit-argument (_X)
# shims exist because a scalar FFI (FlyDSL) cannot pass ncclCoopAny, handles
# or ncclTeam by value.
set(RCCL_DEVICE_BC_PUBLIC_API
    # [A] Session sizes and alignments, peer pointers (no ncclCoopAny)
    ncclLsaBarrierSession_C_size
    ncclGinBarrierSession_C_size
    ncclBarrierSession_C_size
    ncclLsaBarrierSession_C_alignof
    ncclGinBarrierSession_C_alignof
    ncclBarrierSession_C_alignof
    ncclGetPeerPointerTeam

    # [B] ncclCoopAny: initialise a coop in caller storage, query, sync
    ncclCoopAnyInitThread
    ncclCoopAnyInitWarp
    ncclCoopAnyInitLanes
    ncclCoopAnyInitWarpSpan
    ncclCoopAnyInitCta
    ncclCoopThreadRank
    ncclCoopSize
    ncclCoopNumThreads
    ncclCoopSync

    # [B] LSA barrier session, upstream by-value signatures
    ncclLsaBarrierSessionInit
    ncclLsaBarrierSessionArrive
    ncclLsaBarrierSessionWait
    ncclLsaBarrierSessionSync
    ncclLsaBarrierSessionDestroy

    # [C] GIN and composite barrier sessions, upstream by-value signatures
    ncclGinBarrierSessionInit
    ncclGinBarrierSessionInitAllContexts
    ncclGinBarrierSessionSync
    ncclGinBarrierSessionDestroy
    ncclBarrierSessionInit
    ncclBarrierSessionSync
    ncclBarrierSessionDestroy

    # [C] ncclDevComm field accessors (world team flattened to scalars)
    ncclDevComm_Rank
    ncclDevComm_NRanks
    ncclDevComm_LsaRank
    ncclDevComm_LsaSize
    ncclDevComm_sizeof
    ncclDevComm_WorldTeam_NRanks_P
    ncclDevComm_WorldTeam_Rank_P
    ncclDevComm_WorldTeam_Stride_P

    # [C] LSA barrier session, pointer-taking shims + handle.
    # Destroy (above) writes the session epoch back to the barrier resource
    # buffer; without it the barrier stops synchronising from the second launch.
    ncclLsaBarrierHandle_sizeof
    ncclDevComm_LsaBarrier_P
    ncclLsaBarrierSessionInitH_P
    ncclLsaBarrierSessionArrive_P
    ncclLsaBarrierSessionWait_P
    ncclLsaBarrierSessionSync_P

    # [C] Multimem
    ncclDevComm_LsaMultimem_P

    # [C] Resource buffers
    ncclGetResourceBufferLocalPointer_X
    ncclGetResourceBufferLsaPointer_X
    ncclGetResourceBufferPeerPointer_X

    # [C] GIN context (ncclGin_C in caller storage)
    ncclGin_C_sizeof
    ncclGin_C_alignof
    ncclGin_BackendMaskAll
    ncclGin_C_init_P
    ncclGin_C_initRSM_P
    ncclGin_C_connectionId_P
    ncclGin_C_contextId_P
    ncclGin_C_ginHandle_P
    ncclGin_C_signalShadows_P

    # [C] GIN data path
    ncclGinPut_P
    ncclGinPutValue_P
    ncclGinSignal_P
    ncclGinFlush_P

    # [C] GIN signals and counters
    ncclGinReadSignal_P
    ncclGinReadCounter_P
    ncclGinResetSignal_P
    ncclGinResetCounter_P
    ncclGinWaitSignal_P
    ncclGinWaitCounter_P
    ncclGinGetSignalShadowPtr_P

    # [C] GIN and composite (LSA + GIN) barrier sessions, pointer-taking shims
    ncclDevComm_WorldGinBarrier_P
    ncclDevComm_RailGinBarrier_P
    ncclDevComm_HybridRailGinBarrier_P
    ncclDevComm_HybridLsaBarrier_P
    ncclGinBarrierSessionInit_P
    ncclGinBarrierSessionSync_P
    ncclBarrierSessionInit_P
    ncclBarrierSessionInitWorld_P
    ncclBarrierSessionSync_P
)
# [D] ReduceCopy: one thunk per op and type, matching NCCL_IR_TYPES /
# NCCL_IR_MULTIMEM_TYPES in src/util.h.
set(RCCL_IR_ALL_TYPES      I8 U8 I32 U32 I64 U64 F16 F32 F64 BF16)
set(RCCL_IR_MULTIMEM_TYPES I32 U32 I64 U64 F16 F32 F64 BF16)
foreach(_op ncclLsaReduceSum ncclLsaCopy ncclLsaReduceSumCopy ncclLocalReduceSumCopy)
  foreach(_ty ${RCCL_IR_ALL_TYPES})
    list(APPEND RCCL_DEVICE_BC_PUBLIC_API ${_op}_${_ty})
  endforeach()
endforeach()
foreach(_op ncclMultimemReduceSum ncclMultimemCopy ncclMultimemReduceSumCopy)
  foreach(_ty ${RCCL_IR_MULTIMEM_TYPES})
    list(APPEND RCCL_DEVICE_BC_PUBLIC_API ${_op}_${_ty})
  endforeach()
endforeach()
string(REPLACE ";" "," RCCL_DEVICE_BC_PUBLIC_API_CSV "${RCCL_DEVICE_BC_PUBLIC_API}")

##### Per-architecture bitcode #####
# BITCODE_LIB_ARCH keeps the historical paths (obj/llvm_ir/librccl_device.*,
# lib/librccl_device.bc); every arch, BITCODE_LIB_ARCH included, also gets
# lib/librccl_device.<arch>.bc, which the FlyDSL loader prefers. Each is built
# in its own obj/llvm_ir/<arch>/, not copied from librccl_device.bc: the
# ir-device suite's Makefile rewrites the historical paths for whatever ARCH it
# runs, so a copy would carry that arch's code under this arch's name.
# The loader would also prefer a per-arch file an earlier configure emitted for
# an arch since dropped from the list, which nothing rebuilds, so remove those.
# Only archs this build emitted are removed: the ir-device suite runs the
# standalone Makefile against the same lib/.
foreach(_arch ${RCCL_IR_BITCODE_ARCHS_EMITTED})
  list(FIND RCCL_IR_BITCODE_ARCHS "${_arch}" _idx)
  if(_idx EQUAL -1 AND EXISTS ${LIBDIR}/librccl_device.${_arch}.bc)
    message(STATUS "RCCL IR: removing librccl_device.${_arch}.bc: ${_arch} is not in BITCODE_LIB_ARCH{,S}")
    file(REMOVE ${LIBDIR}/librccl_device.${_arch}.bc)
  endif()
endforeach()
set(RCCL_IR_BITCODE_ARCHS_EMITTED "${RCCL_IR_BITCODE_ARCHS}" CACHE INTERNAL
    "Archs emitted as lib/librccl_device.<arch>.bc by the last configure")
rccl_ir_add_bitcode(${BITCODE_LIB_ARCH} ${OBJDIR} ${FINAL_BC})
set(FINAL_BC_PER_ARCH)
foreach(_arch ${RCCL_IR_BITCODE_ARCHS})
  set(_arch_bc ${LIBDIR}/librccl_device.${_arch}.bc)
  rccl_ir_add_bitcode(${_arch} ${OBJDIR}/${_arch} ${_arch_bc})
  list(APPEND FINAL_BC_PER_ARCH ${_arch_bc})
endforeach()
set(FINAL_BC_PER_ARCH ${FINAL_BC_PER_ARCH} PARENT_SCOPE)

##### Public target #####
add_custom_target(llvm_ir
  DEPENDS ${FINAL_BC} ${OPTIMIZED_BC} ${FINAL_BC_PER_ARCH}
  COMMENT "RCCL LLVM IR / bitcode generation"
)
add_dependencies(llvm_ir nccl_device_wrapper_header)

##### Post-build summary #####
add_custom_command(TARGET llvm_ir POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E echo "RCCL LLVM IR and bitcode generated successfully:"
  COMMAND ${CMAKE_COMMAND} -E echo "  C++ Standard:      ${BITCODE_CXX_STD}"
  COMMAND ${CMAKE_COMMAND} -E echo "  GPU Architecture:  ${BITCODE_LIB_ARCH}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Unoptimized BC:    ${UNOPTIMIZED_BC}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Optimized BC:      ${OPTIMIZED_BC}"
  COMMAND ${CMAKE_COMMAND} -E echo "  LLVM IR (textual): ${LLVM_IR_FILE}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Final BC:          ${FINAL_BC}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Per-arch BC:       ${FINAL_BC_PER_ARCH}"
  COMMAND ${CMAKE_COMMAND} -E echo "  GIN anvil_sdma:    ${RCCL_IR_GIN_ANVIL_SDMA}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Wrapper Header:    ${WRAPPER_HEADER}"
  VERBATIM
)

endif() # NCCL_EMIT_LLVM_IR

# ===========================================================================
# LTO IR (NCCL_EMIT_LTO_IR) -> librccl_device.ltoir
# ===========================================================================
# Same TU as the .bc; -O3 -Xclang -disable-llvm-passes defers inlining to the consumer's link
# (-O3, not -O1: -O1 stamps llvm.loop.unroll.disable; see bindings/ir/Makefile).
if(NCCL_EMIT_LTO_IR)

##### Compiler flags #####
set(LTO_IR_CLANG_FLAGS
  -c -emit-llvm -O3 -Xclang -disable-llvm-passes
  -std=${LTO_IR_CXX_STD}
  -x hip
  --rocm-path=${ROCM_PATH}
  --offload-device-only
  --offload-arch=${LTO_IR_ARCH}
  ${RCCL_INCLUDES}
  ${ROCM_INCLUDES}
  ${IR_SRC_INCLUDES}
  -D__clang_llvm_bitcode_lib__
  -D__NCCL_DEVICE_LTOIR_LIB__
  -D__CUDACC_EXTENDED_LAMBDA__
  ${NCCL_DEVICE_DEFINES}
  -D__HIP_PLATFORM_AMD__=1
)

# Track staged device headers explicitly; DEPFILE support for custom commands
# is not available with every generator supported by RCCL's CMake minimum.
file(GLOB_RECURSE RCCL_DEVICE_HEADER_DEPS CONFIGURE_DEPENDS
  "${CMAKE_BINARY_DIR}/include/*.h"
  "${CMAKE_BINARY_DIR}/include/*.hpp"
  "${CMAKE_BINARY_DIR}/include/*.cuh"
  "${IR_HIPIFY_DIR}/src/include/*.h"
  "${IR_HIPIFY_DIR}/src/include/*.hpp"
  "${IR_HIPIFY_DIR}/src/include/*.cuh"
  "${IR_HIPIFY_DIR}/src/device/*.h"
  "${IR_HIPIFY_DIR}/src/device/*.hpp"
  "${IR_HIPIFY_DIR}/src/device/*.cuh"
)

##### Step 1: clang -> raw LTO IR #####
add_custom_command(
  OUTPUT ${LTO_IR_RAW}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${OBJDIR}
  COMMAND ${CLANG_EXECUTABLE} ${LTO_IR_CLANG_FLAGS} ${LLVM_SRC} -o ${LTO_IR_RAW}
  DEPENDS ${LLVM_SRC} ${LLVM_IMPL_HEADERS} ${WRAPPER_HEADER_SRC}
          ${RCCL_DEVICE_HEADER_DEPS}
  COMMENT "Generating LTO IR (deferred inlining) for ${LTO_IR_ARCH}..."
  VERBATIM
)

##### Step 2: opt -> internalized LTO IR #####
# internalize ONLY. Adding `inline` or `globaldce` here would undo the whole
# point of the artifact and collapse it back into something equivalent to the
# .bc. No -internalize-public-api-list is needed: NCCL_IR_EXPORT carries
# `used, retain`, so @llvm.used already names the public surface and
# internalize honours it as its root set.
add_custom_command(
  OUTPUT ${FINAL_LTO_IR}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${LIBDIR}
  COMMAND ${OPT_EXECUTABLE} --passes=internalize ${LTO_IR_RAW} -o ${FINAL_LTO_IR}
  DEPENDS ${LTO_IR_RAW}
  COMMENT "Internalizing LTO IR -> librccl_device.ltoir..."
  VERBATIM
)

##### Public target #####
add_custom_target(ltoir
  DEPENDS ${FINAL_LTO_IR}
  COMMENT "RCCL LTO IR generation"
)
add_dependencies(ltoir nccl_device_wrapper_header)

# Asking for the variant builds the library it is a variant of, so both build
# systems answer `--target ltoir` the same way. This is target-level ordering
# (the CMake equivalent of make's order-only `|`), deliberately NOT a DEPENDS
# entry on the custom command above -- a DEPENDS would make .ltoir regenerate
# every time .bc changes, which it has no reason to do.
if(NCCL_EMIT_LLVM_IR)
  add_dependencies(ltoir llvm_ir)
endif()

##### Post-build summary #####
add_custom_command(TARGET ltoir POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E echo "RCCL LTO IR generated successfully:"
  COMMAND ${CMAKE_COMMAND} -E echo "  C++ Standard:      ${LTO_IR_CXX_STD}"
  COMMAND ${CMAKE_COMMAND} -E echo "  GPU Architecture:  ${LTO_IR_ARCH}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Raw LTO IR:        ${LTO_IR_RAW}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Final LTO IR:      ${FINAL_LTO_IR}"
  COMMAND ${CMAKE_COMMAND} -E echo "  Wrapper Header:    ${WRAPPER_HEADER}"
  VERBATIM
)

endif() # NCCL_EMIT_LTO_IR
