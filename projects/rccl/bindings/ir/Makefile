#
# Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
# Adapted from NVIDIA NCCL ir/Makefile (v2.29.2-1).
#
# See LICENSE.txt for more license information
#
# LLVM IR / bitcode generation for RCCL device APIs.
#
# This Makefile compiles a single force-instantiation translation unit
# (nccl_device_wrapper__impl.h) with HIP/clang in device-only mode and
# emits a portable LLVM bitcode file (librccl_device.bc) plus a public
# C-style wrapper header (nccl_device_wrapper.h). The bitcode is intended
# to be linked by downstream code generators (Triton, MLIR, etc.) that
# need RCCL device-side primitives without recompiling RCCL from source.
#
# Usage (standalone, from projects/rccl/bindings/ir):
#     make NCCL_EMIT_LLVM_IR=1 BITCODE_LIB_ARCH=gfx942
#     make NCCL_EMIT_LLVM_IR=1 RCCL_ROOT=/path/to/projects/rccl BUILDDIR=/path/to/build
#     make NCCL_EMIT_LLVM_IR=0 NCCL_EMIT_LTO_IR=1 LTO_IR_ARCH=gfx942 ltoir
#
# Prerequisites:
#   - ROCm LLVM toolchain (clang++, opt, llvm-dis, llvm-as) under
#     $(ROCM_PATH)/llvm/bin (default ROCM_PATH=/opt/rocm).
#   - The RCCL CMake build has populated the hipify staging directory at
#     $(BUILDDIR)/hipify (same headers librccl.so and CMake llvm_ir use).
#     Example: cmake --build $(BUILDDIR) --target hipify_all
#   - With ENABLE_ROCSHMEM_GIN=ON, also the rocSHMEM sdma/ headers the Anvil
#     SDMA GIN backend compiles against:
#     cmake --build $(BUILDDIR) --target copy_sdma_device_headers
#

# EMIT_LLVM_IR is the name before NCCL 2.32.6; it still applies when
# NCCL_EMIT_LLVM_IR is not set. Unset, IR generation is on.
NCCL_EMIT_LLVM_IR ?= $(EMIT_LLVM_IR)

# Shared by llvm_ir and ltoir; kept outside the NCCL_EMIT_LLVM_IR guard.

##### Knob defaults #####
# NCCL_EMIT_LLVM_IR has no default (standalone `make llvm_ir` works unset); LTO IR is opt-in.
NCCL_EMIT_LTO_IR ?= 0

##### Source #####
# NCCL's src/nccl_device_ir.cu (the ncclIr* ABI) only builds with Clang CUDA
# or NVCC (#error otherwise, PTX inline asm), so the HIP bitcode is still built
# from RCCL's nccl_device_wrapper{,__impl}.h. The shared ReduceCopy type lists
# now live in src/util.h.
LLVM_SRC := nccl_device_wrapper__impl.h
LLVM_IMPL_HEADERS := src/util.h

##### RCCL root (bindings/ir -> projects/rccl) #####
RCCL_ROOT ?= $(abspath ../..)

##### Build directories (mirror RCCL CMake layout) #####
BUILDDIR   ?= $(RCCL_ROOT)/build
HIPIFY_DIR := $(BUILDDIR)/hipify
HIPIFY_INC := $(HIPIFY_DIR)/src/include
OBJDIR     := $(BUILDDIR)/obj/llvm_ir
LIBDIR     := $(BUILDDIR)/lib
INCDIR     := $(BUILDDIR)/include

##### ROCm toolchain #####
ROCM_PATH ?= /opt/rocm
ROCM_LLVM ?= $(ROCM_PATH)/llvm

CLANG    ?= $(ROCM_LLVM)/bin/clang++
OPT      ?= $(ROCM_LLVM)/bin/opt
LLVM_DIS ?= $(ROCM_LLVM)/bin/llvm-dis
LLVM_AS  ?= $(ROCM_LLVM)/bin/llvm-as

##### Build configuration #####
# Default GPU architecture; override on the command line, e.g.:
#     make BITCODE_LIB_ARCH=gfx942
# IR_ARCH (NCCL's unified IR architecture option) is accepted as an alias.
IR_ARCH          ?= gfx950
BITCODE_LIB_ARCH ?= $(IR_ARCH)
# Additional architectures, as in CMakeLists.txt: every arch here, plus
# BITCODE_LIB_ARCH, is emitted as $(LIBDIR)/librccl_device.<arch>.bc, e.g.
#     make BITCODE_LIB_ARCH=gfx950 BITCODE_LIB_ARCHS="gfx942 gfx1250"
BITCODE_LIB_ARCHS ?=
RCCL_IR_BITCODE_ARCHS := $(BITCODE_LIB_ARCH) $(filter-out $(BITCODE_LIB_ARCH),$(BITCODE_LIB_ARCHS))

# RCCL device APIs are C++17.
BITCODE_CXX_STD  ?= gnu++17

##### Final artifacts #####
# Defined unconditionally so `clean` removes them whatever the knobs are
# set to. The intermediates live under OBJDIR, which clean removes wholesale.
FINAL_BC       := $(LIBDIR)/librccl_device.bc
FINAL_BC_PER_ARCH := $(foreach a,$(RCCL_IR_BITCODE_ARCHS),$(LIBDIR)/librccl_device.$(a).bc)
FINAL_LTO_IR   := $(LIBDIR)/librccl_device.ltoir

WRAPPER_HEADER := $(INCDIR)/nccl_device_wrapper.h

##### Device API defines #####
# Enable all ReduceCopy type and block-size combinations in generated IR.
NCCL_DEVICE_DEFINES := -DNCCL_DEVICE_PERMIT_EXPERIMENTAL_CODE=1

##### GIN backends compiled into the device library #####
# As in CMakeLists.txt: proxy always, Anvil SDMA when the RCCL build has
# ENABLE_ROCSHMEM_GIN=ON, rocSHMEM GDA never (its QP code has no bitcode form).
# That build's answer is NCCL_GIN_ANVIL_SDMA_AVAILABLE in its generated
# rccl_gin_config.h. hipify_all does not stage the rocSHMEM sdma/ headers SDMA
# needs, so check_hipify fails when they are missing rather than emit a
# proxy-only bitcode for a library whose communicators run SDMA. A build tree
# without that header falls back to whether the sdma/ headers are staged.
# Override with RCCL_IR_GIN_ANVIL_SDMA=0|1.
GIN_CONFIG_H    := $(HIPIFY_INC)/nccl_device/gin/rccl_gin_config.h
SDMA_DEVICE_INC := $(INCDIR)/nccl_device/gin/anvil_sdma
SDMA_DEVICE_HDR := $(SDMA_DEVICE_INC)/sdma/anvil_device.hpp
RCCL_GIN_ANVIL_SDMA_AVAILABLE := $(lastword $(shell grep -s 'define NCCL_GIN_ANVIL_SDMA_AVAILABLE' '$(GIN_CONFIG_H)'))
RCCL_IR_GIN_ANVIL_SDMA ?= $(or $(RCCL_GIN_ANVIL_SDMA_AVAILABLE),$(if $(wildcard $(SDMA_DEVICE_HDR)),1,0))
NCCL_DEVICE_DEFINES += \
	-DNCCL_GIN_PROXY_ENABLE=1 \
	-DNCCL_GIN_ANVIL_SDMA_ENABLE=$(RCCL_IR_GIN_ANVIL_SDMA) \
	-DNCCL_GIN_ROCSHMEM_GDA_ENABLE=0

##### Include paths #####
# Match bindings/ir/CMakeLists.txt: compile against the hipify-staged
# headers librccl.so is built from, not raw src/include.
RCCL_INCLUDES := \
	-I$(INCDIR) \
	-I$(HIPIFY_INC) \
	-I$(HIPIFY_INC)/nccl_device \
	-I$(HIPIFY_DIR)/src/device
ifeq ($(RCCL_IR_GIN_ANVIL_SDMA),1)
RCCL_INCLUDES += -I$(SDMA_DEVICE_INC)
endif

ROCM_INCLUDES := \
	-I$(ROCM_PATH)/include

##### Preflight #####
.PHONY: check_hipify
check_hipify:
	@if [ ! -d "$(HIPIFY_INC)" ]; then \
		echo "ERROR: hipify staging directory not found: $(HIPIFY_INC)" >&2; \
		echo "Run the RCCL CMake build first to populate it, e.g.:" >&2; \
		echo "  cmake -B $(BUILDDIR) -DNCCL_EMIT_LLVM_IR=ON $(RCCL_ROOT)" >&2; \
		echo "  cmake --build $(BUILDDIR) --target hipify_all" >&2; \
		exit 1; \
	fi
	@if [ "$(RCCL_IR_GIN_ANVIL_SDMA)" = 1 ] && [ ! -f "$(SDMA_DEVICE_HDR)" ]; then \
		echo "ERROR: the Anvil SDMA GIN backend is on (RCCL_IR_GIN_ANVIL_SDMA=1;" \
			"NCCL_GIN_ANVIL_SDMA_AVAILABLE=$(or $(RCCL_GIN_ANVIL_SDMA_AVAILABLE),?) in $(GIN_CONFIG_H))," \
			"but rocSHMEM's sdma/ headers are not staged: $(SDMA_DEVICE_HDR)" >&2; \
		echo "Stage them with the RCCL CMake build, e.g.:" >&2; \
		echo "  cmake --build $(BUILDDIR) --target copy_sdma_device_headers" >&2; \
		echo "or build the proxy backend only with RCCL_IR_GIN_ANVIL_SDMA=0." >&2; \
		exit 1; \
	fi

##### Public wrapper header (shared by both artifacts) #####
$(WRAPPER_HEADER): nccl_device_wrapper.h
	@mkdir -p $(INCDIR)
	@echo "Copying nccl_device_wrapper.h -> $@"
	cp -f $< $@

##########################################################################
# llvm_ir: librccl_device.bc
##########################################################################

ifneq ($(NCCL_EMIT_LLVM_IR), 0)

##### Output files #####
UNOPTIMIZED_BC := $(OBJDIR)/librccl_device.bc.unoptimized
OPTIMIZED_BC   := $(OBJDIR)/librccl_device.bc.optimized
LLVM_IR_FILE   := $(OBJDIR)/librccl_device.ll

##### Compiler flags #####
# HIP device-only compilation. --offload-device-only is the modern
# (target-agnostic) spelling of NCCL's --cuda-device-only.
# Clang supports extended device lambdas but does not define nvcc's feature
# macro; the ReduceCopy device APIs require it.
COMMON_CLANG_FLAGS := \
	-std=$(BITCODE_CXX_STD) \
	-x hip \
	--rocm-path=$(ROCM_PATH) \
	--offload-device-only \
	$(RCCL_INCLUDES) $(ROCM_INCLUDES) \
	-D__clang_llvm_bitcode_lib__ \
	-D__CUDACC_EXTENDED_LAMBDA__ \
	$(NCCL_DEVICE_DEFINES) \
	-D__HIP_PLATFORM_AMD__=1

# -funroll-loops: without it -O1 stamps every loop llvm.loop.unroll.disable, which binds the
# consumer's (FlyDSL's) link, so constant-trip loops such as the SDMA packet writes stay rolled.
CLANG_FLAGS := -c -emit-llvm -O1 -funroll-loops $(COMMON_CLANG_FLAGS)

##### opt passes #####
# Internalize everything outside the public surface, then inline and drop
# dead globals. opt's internalize pass takes EXACT symbol names, not globs.
# NCCL_IR_EXPORT's `used, retain` already keeps every thunk exported, so this
# list records the surface (test_barrier_session_exports checks it); keep it
# in sync with RCCL_DEVICE_BC_PUBLIC_API in CMakeLists.txt and the
# NCCL_IR_EXPORT entries in nccl_device_wrapper.h.
# ReduceCopy thunks: one per op and type, matching util.h.
RCCL_IR_ALL_TYPES      := I8 U8 I32 U32 I64 U64 F16 F32 F64 BF16
RCCL_IR_MULTIMEM_TYPES := I32 U32 I64 U64 F16 F32 F64 BF16
RCCL_IR_REDUCE_COPY_API := \
	$(foreach op,ncclLsaReduceSum ncclLsaCopy ncclLsaReduceSumCopy ncclLocalReduceSumCopy,$(foreach t,$(RCCL_IR_ALL_TYPES),$(op)_$(t))) \
	$(foreach op,ncclMultimemReduceSum ncclMultimemCopy ncclMultimemReduceSumCopy,$(foreach t,$(RCCL_IR_MULTIMEM_TYPES),$(op)_$(t)))
RCCL_IR_EMPTY :=
RCCL_IR_SPACE := $(RCCL_IR_EMPTY) $(RCCL_IR_EMPTY)
RCCL_IR_COMMA := ,
# Same groups and order as RCCL_DEVICE_BC_PUBLIC_API in CMakeLists.txt;
# tests/test_flydsl_ir_export_lists.py (nccl4py) fails if the two drift.
RCCL_IR_NAMED_API :=
# [A] Session sizes and alignments, peer pointers (no ncclCoopAny)
RCCL_IR_NAMED_API += ncclLsaBarrierSession_C_size
RCCL_IR_NAMED_API += ncclGinBarrierSession_C_size
RCCL_IR_NAMED_API += ncclBarrierSession_C_size
RCCL_IR_NAMED_API += ncclLsaBarrierSession_C_alignof
RCCL_IR_NAMED_API += ncclGinBarrierSession_C_alignof
RCCL_IR_NAMED_API += ncclBarrierSession_C_alignof
RCCL_IR_NAMED_API += ncclGetPeerPointerTeam
# [B] ncclCoopAny: initialise a coop in caller storage, query, sync
RCCL_IR_NAMED_API += ncclCoopAnyInitThread
RCCL_IR_NAMED_API += ncclCoopAnyInitWarp
RCCL_IR_NAMED_API += ncclCoopAnyInitLanes
RCCL_IR_NAMED_API += ncclCoopAnyInitWarpSpan
RCCL_IR_NAMED_API += ncclCoopAnyInitCta
RCCL_IR_NAMED_API += ncclCoopThreadRank
RCCL_IR_NAMED_API += ncclCoopSize
RCCL_IR_NAMED_API += ncclCoopNumThreads
RCCL_IR_NAMED_API += ncclCoopSync
# [B] LSA barrier session, upstream by-value signatures
RCCL_IR_NAMED_API += ncclLsaBarrierSessionInit
RCCL_IR_NAMED_API += ncclLsaBarrierSessionArrive
RCCL_IR_NAMED_API += ncclLsaBarrierSessionWait
RCCL_IR_NAMED_API += ncclLsaBarrierSessionSync
RCCL_IR_NAMED_API += ncclLsaBarrierSessionDestroy
# [C] GIN and composite barrier sessions, upstream by-value signatures
RCCL_IR_NAMED_API += ncclGinBarrierSessionInit
RCCL_IR_NAMED_API += ncclGinBarrierSessionInitAllContexts
RCCL_IR_NAMED_API += ncclGinBarrierSessionSync
RCCL_IR_NAMED_API += ncclGinBarrierSessionDestroy
RCCL_IR_NAMED_API += ncclBarrierSessionInit
RCCL_IR_NAMED_API += ncclBarrierSessionSync
RCCL_IR_NAMED_API += ncclBarrierSessionDestroy
# [C] ncclDevComm field accessors (world team flattened to scalars)
RCCL_IR_NAMED_API += ncclDevComm_Rank
RCCL_IR_NAMED_API += ncclDevComm_NRanks
RCCL_IR_NAMED_API += ncclDevComm_LsaRank
RCCL_IR_NAMED_API += ncclDevComm_LsaSize
RCCL_IR_NAMED_API += ncclDevComm_sizeof
RCCL_IR_NAMED_API += ncclDevComm_WorldTeam_NRanks_P
RCCL_IR_NAMED_API += ncclDevComm_WorldTeam_Rank_P
RCCL_IR_NAMED_API += ncclDevComm_WorldTeam_Stride_P
# [C] LSA barrier session, pointer-taking shims + handle.
# Destroy (above) writes the session epoch back to the barrier resource
# buffer; without it the barrier stops synchronising from the second launch.
RCCL_IR_NAMED_API += ncclLsaBarrierHandle_sizeof
RCCL_IR_NAMED_API += ncclDevComm_LsaBarrier_P
RCCL_IR_NAMED_API += ncclLsaBarrierSessionInitH_P
RCCL_IR_NAMED_API += ncclLsaBarrierSessionArrive_P
RCCL_IR_NAMED_API += ncclLsaBarrierSessionWait_P
RCCL_IR_NAMED_API += ncclLsaBarrierSessionSync_P
# [C] Multimem
RCCL_IR_NAMED_API += ncclDevComm_LsaMultimem_P
# [C] Resource buffers
RCCL_IR_NAMED_API += ncclGetResourceBufferLocalPointer_X
RCCL_IR_NAMED_API += ncclGetResourceBufferLsaPointer_X
RCCL_IR_NAMED_API += ncclGetResourceBufferPeerPointer_X
# [C] GIN context (ncclGin_C in caller storage)
RCCL_IR_NAMED_API += ncclGin_C_sizeof
RCCL_IR_NAMED_API += ncclGin_C_alignof
RCCL_IR_NAMED_API += ncclGin_BackendMaskAll
RCCL_IR_NAMED_API += ncclGin_C_init_P
RCCL_IR_NAMED_API += ncclGin_C_initRSM_P
RCCL_IR_NAMED_API += ncclGin_C_connectionId_P
RCCL_IR_NAMED_API += ncclGin_C_contextId_P
RCCL_IR_NAMED_API += ncclGin_C_ginHandle_P
RCCL_IR_NAMED_API += ncclGin_C_signalShadows_P
# [C] GIN data path
RCCL_IR_NAMED_API += ncclGinPut_P
RCCL_IR_NAMED_API += ncclGinPutValue_P
RCCL_IR_NAMED_API += ncclGinSignal_P
RCCL_IR_NAMED_API += ncclGinFlush_P
# [C] Experimental armed puts (GIN Anvil SDMA, gfx1250)
RCCL_IR_NAMED_API += ncclGinArmedPost_P
RCCL_IR_NAMED_API += ncclGinArmedSend_P
RCCL_IR_NAMED_API += ncclGinArmedDone_P
RCCL_IR_NAMED_API += ncclGinArmedSendMany_P
RCCL_IR_NAMED_API += ncclGinArmedGroupChannel_P
RCCL_IR_NAMED_API += ncclGinArmedGroupSend_P
# [C] GIN signals and counters
RCCL_IR_NAMED_API += ncclGinReadSignal_P
RCCL_IR_NAMED_API += ncclGinReadCounter_P
RCCL_IR_NAMED_API += ncclGinResetSignal_P
RCCL_IR_NAMED_API += ncclGinResetCounter_P
RCCL_IR_NAMED_API += ncclGinWaitSignal_P
RCCL_IR_NAMED_API += ncclGinWaitCounter_P
RCCL_IR_NAMED_API += ncclGinGetSignalShadowPtr_P
# [C] GIN and composite (LSA + GIN) barrier sessions, pointer-taking shims
RCCL_IR_NAMED_API += ncclDevComm_WorldGinBarrier_P
RCCL_IR_NAMED_API += ncclDevComm_RailGinBarrier_P
RCCL_IR_NAMED_API += ncclDevComm_HybridRailGinBarrier_P
RCCL_IR_NAMED_API += ncclDevComm_HybridLsaBarrier_P
RCCL_IR_NAMED_API += ncclGinBarrierSessionInit_P
RCCL_IR_NAMED_API += ncclGinBarrierSessionSync_P
RCCL_IR_NAMED_API += ncclBarrierSessionInit_P
RCCL_IR_NAMED_API += ncclBarrierSessionInitWorld_P
RCCL_IR_NAMED_API += ncclBarrierSessionSync_P
RCCL_DEVICE_BC_PUBLIC_API := $(subst $(RCCL_IR_SPACE),$(RCCL_IR_COMMA),$(strip $(RCCL_IR_NAMED_API) $(RCCL_IR_REDUCE_COPY_API)))

OPT_PASSES := --passes=internalize,inline,globaldce \
	-internalize-public-api-list=$(RCCL_DEVICE_BC_PUBLIC_API)

##### Rules #####
# One bitcode per architecture: $(1) = arch, $(2) = object dir, $(3) = final .bc.
# The .ll round-trip keeps the inspection artifact; AMDGPU has no equivalent of
# NCCL's 'nvvm-reflect-ftz' metadata cleanup, so it is emitted verbatim.
define RCCL_IR_BITCODE_RULES
$(2)/librccl_device.bc.unoptimized: $(LLVM_SRC) $(LLVM_IMPL_HEADERS) $(WRAPPER_HEADER) check_hipify
	@mkdir -p $(2)
	@echo "Generating unoptimized LLVM bitcode for $(1)..."
	$$(CLANG) $$(CLANG_FLAGS) --offload-arch=$(1) $(LLVM_SRC) -o $$@

$(2)/librccl_device.bc.optimized: $(2)/librccl_device.bc.unoptimized
	@echo "Optimizing LLVM bitcode for $(1) (internalize/inline/globaldce)..."
	$$(OPT) $$(OPT_PASSES) $$< -o $$@

$(2)/librccl_device.ll: $(2)/librccl_device.bc.optimized
	@echo "Disassembling $(1) bitcode -> textual LLVM IR..."
	$$(LLVM_DIS) $$< -o $$@

$(3): $(2)/librccl_device.ll
	@mkdir -p $(LIBDIR)
	@echo "Assembling final bitcode -> $$@"
	$$(LLVM_AS) $$< -o $$@
endef

# BITCODE_LIB_ARCH keeps the historical paths; its per-arch name is a copy.
$(eval $(call RCCL_IR_BITCODE_RULES,$(BITCODE_LIB_ARCH),$(OBJDIR),$(FINAL_BC)))
$(foreach a,$(filter-out $(BITCODE_LIB_ARCH),$(RCCL_IR_BITCODE_ARCHS)),\
  $(eval $(call RCCL_IR_BITCODE_RULES,$(a),$(OBJDIR)/$(a),$(LIBDIR)/librccl_device.$(a).bc)))

$(LIBDIR)/librccl_device.$(BITCODE_LIB_ARCH).bc: $(FINAL_BC)
	cp -f $< $@

llvm_ir: $(FINAL_BC) $(OPTIMIZED_BC) $(FINAL_BC_PER_ARCH) $(WRAPPER_HEADER)
	@echo "RCCL LLVM IR and bitcode generated successfully:"
	@echo "  C++ Standard:      $(BITCODE_CXX_STD)"
	@echo "  GPU Architecture:  $(BITCODE_LIB_ARCH)"
	@echo "  GIN anvil_sdma:    $(RCCL_IR_GIN_ANVIL_SDMA)"
	@echo "  Unoptimized BC:    $(UNOPTIMIZED_BC)"
	@echo "  Optimized BC:      $(OPTIMIZED_BC)"
	@echo "  LLVM IR (textual): $(LLVM_IR_FILE)"
	@echo "  Final BC:          $(FINAL_BC)"
	@echo "  Per-arch BC:       $(FINAL_BC_PER_ARCH)"
	@echo "  Wrapper Header:    $(WRAPPER_HEADER)"

else  # NCCL_EMIT_LLVM_IR == 0

llvm_ir:
	@echo "RCCL LLVM IR generation disabled (NCCL_EMIT_LLVM_IR=0)"

endif

# ltoir: librccl_device.ltoir, RCCL's analogue of NCCL's deferred-inlining libnccl_device.ltoir.

ifneq ($(NCCL_EMIT_LTO_IR), 0)

# Mirror NCCL's variable names. NCCL defaults LTO_IR_ARCH to
# BITCODE_LIB_ARCH; it uses a different C++ std for the two artifacts
# (gnu++17 for the .bc, c++17 for the .ltoir), but RCCL has no reason to
# diverge the two, so this defaults to the same std as the .bc.
LTO_IR_ARCH    ?= $(BITCODE_LIB_ARCH)
LTO_IR_CXX_STD ?= $(BITCODE_CXX_STD)

LTO_IR_RAW := $(OBJDIR)/librccl_device.ltoir.raw

##### Compiler flags #####
# AMDGPU analogue of --ltoir: -disable-llvm-passes defers inlining. -O3, not -O1: -O0 stamps
# optnone and -O1 stamps llvm.loop.unroll.disable, both of which bind the consumer's link.
LTO_IR_CLANG_FLAGS := -c -emit-llvm -O3 -Xclang -disable-llvm-passes \
	-std=$(LTO_IR_CXX_STD) \
	-x hip \
	--rocm-path=$(ROCM_PATH) \
	--offload-device-only \
	--offload-arch=$(LTO_IR_ARCH) \
	$(RCCL_INCLUDES) $(ROCM_INCLUDES) \
	-D__clang_llvm_bitcode_lib__ \
	-D__NCCL_DEVICE_LTOIR_LIB__ \
	-D__CUDACC_EXTENDED_LAMBDA__ \
	$(NCCL_DEVICE_DEFINES) \
	-D__HIP_PLATFORM_AMD__=1

##### opt passes #####
# internalize only (roots = @llvm.used); inline/globaldce would turn this back into the .bc.
LTO_IR_OPT_PASSES := --passes=internalize

##### Rules #####
# Rebuild until all transitive headers and compiler configuration are tracked.
# The order-only preflight cannot invalidate LTO IR when staged headers or
# LTO_IR_ARCH change, so use the normal phony prerequisite as on llvm_ir.
$(LTO_IR_RAW): $(LLVM_SRC) $(LLVM_IMPL_HEADERS) $(WRAPPER_HEADER) check_hipify
	@mkdir -p $(OBJDIR)
	@echo "Generating LTO IR (deferred inlining) for $(LTO_IR_ARCH)..."
	$(CLANG) $(LTO_IR_CLANG_FLAGS) $(LLVM_SRC) -o $@

# No llvm-dis/llvm-as round-trip and no ftz/align scrubbing on this path:
# NCCL strips nvvm-reflect-ftz metadata and align attributes because libNVVM
# rejects them. Both are NVVM-specific; AMDGPU has no analogue and needs none.
$(FINAL_LTO_IR): $(LTO_IR_RAW)
	@mkdir -p $(LIBDIR)
	@echo "Internalizing LTO IR -> $@"
	$(OPT) $(LTO_IR_OPT_PASSES) $< -o $@

ltoir: $(FINAL_LTO_IR) $(WRAPPER_HEADER)
	@echo "RCCL LTO IR generated successfully:"
	@echo "  C++ Standard:      $(LTO_IR_CXX_STD)"
	@echo "  GPU Architecture:  $(LTO_IR_ARCH)"
	@echo "  Raw LTO IR:        $(LTO_IR_RAW)"
	@echo "  Final LTO IR:      $(FINAL_LTO_IR)"
	@echo "  Wrapper Header:    $(WRAPPER_HEADER)"

else  # NCCL_EMIT_LTO_IR == 0

ltoir:
	@echo "RCCL LTO IR generation disabled (NCCL_EMIT_LTO_IR=0)"

endif

build: llvm_ir ltoir

# llvm_ir leaves per-arch files for archs not in its list: the ir-device suite
# runs it once per ARCH against a CMake build's lib/, so such a file may be one
# another build still serves. clean removes them all.
clean:
	rm -rf $(OBJDIR) $(FINAL_BC) $(LIBDIR)/librccl_device.gfx*.bc $(FINAL_LTO_IR) $(WRAPPER_HEADER)

.PHONY: llvm_ir ltoir build clean

# Serialize the two IR compiles under -j (order-only, as in NCCL's bindings/ir/Makefile).
ifneq ($(NCCL_EMIT_LLVM_IR), 0)
ifneq ($(NCCL_EMIT_LTO_IR), 0)
$(LTO_IR_RAW): | $(FINAL_BC)
endif
endif
