#
# Copyright (c) 2015-2025, NVIDIA CORPORATION. All rights reserved.
# Modifications are Copyright (c) 2019-2025 Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE.txt for license information
#
include common.mk

ROCM_PATH ?= /opt/rocm
MPI_HOME ?= /usr/lib/x86_64-linux-gnu
PREFIX ?= /usr/local
VERBOSE ?= 0
DEBUG ?= 0
NCCL_HOME ?= ""
CUSTOM_RCCL_LIB ?= ""

HIPCC ?= $(ROCM_PATH)/llvm/bin/amdclang++
HIPIFY_PL_EXE=$(ROCM_PATH)/bin/hipify-perl
HIPIFY_PL_FLAGS = -quiet-warnings
CXX = $(HIPCC)

HIPCUFLAGS := -std=c++17
LDFLAGS    :=
HIPLDFLAGS :=

# Clang compiler fails to auto detect device lib path in some ROCK builds
DEVICE_LIB_PATH := $(if $(wildcard $(ROCM_PATH)/amdgcn/bitcode),,$(if $(wildcard $(ROCM_PATH)/llvm/amdgcn/bitcode),--rocm-device-lib-path=$(ROCM_PATH)/llvm/amdgcn/bitcode))

# Set to 1 to enable MPI support (multi-process/multi-node)
MPI ?= 0
# Set to 1 to enable device API builds (requires NCCL >= 2.28)
ENABLE_DEVICE_API ?= 0
# gfx1250 does not support gfx1251's packed 64-bit VALU ops, so 0 lets gfx1251 builds run on gfx1250 for testing.
# The CMake builds of rccl-tests and RCCL declare this option too; all three take the ops to disable from RCCL's
# cmake/Gfx1251PackedOps.cmake. Set RCCL_SOURCE_DIR outside the monorepo.
ENABLE_GFX1251_PACKED_64BIT_OPS ?= 0
# e.g. Set to _mpi when using MPI=1
NAME_SUFFIX ?=
# Set to 1 to create and use libverifiable.so to reduce binary size
DSO ?= 0

# Bare '#' inside $(shell …) is eaten as a comment by Make < 4.3.
# Indirect it through a variable so every Make version sees the literal.
_hash := \#
HIP_MAJOR = $(shell sed -n 's/$(_hash)define HIP_VERSION_MAJOR[[:space:]]*//p' $(ROCM_PATH)/include/hip/hip_version.h 2>/dev/null)
HIP_MINOR = $(shell sed -n 's/$(_hash)define HIP_VERSION_MINOR[[:space:]]*//p' $(ROCM_PATH)/include/hip/hip_version.h 2>/dev/null)

# Set to 1 to build only for the GPU arch(s) detected on this machine.
# Makefile equivalent of the CMake BUILD_LOCAL_GPU_TARGET_ONLY option.
LOCAL_GPU_ONLY ?= 0
ROCM_AGENT_ENUMERATOR ?= $(ROCM_PATH)/bin/rocm_agent_enumerator

ifeq ($(LOCAL_GPU_ONLY), 1)
  ifndef GPU_TARGETS
    LOCAL_GPU_TARGETS := $(shell $(ROCM_AGENT_ENUMERATOR) 2>/dev/null | grep -v '^gfx000$$' | sort -u)
    ifeq ($(LOCAL_GPU_TARGETS),)
      $(warning Unable to determine local GPU targets. Falling back to default GPUs.)
    else
      $(info Building only for local GPU target: $(LOCAL_GPU_TARGETS))
      GPU_TARGETS := $(LOCAL_GPU_TARGETS)
    endif
  endif
endif

# Better define GPU_TARGETS in your environment to the minimal set
# of archs to reduce compile time.
# Currently, supports gfx906,gfx908,gfx90a,gfx942,gfx950,gfx1030,gfx1100,gfx1101,gfx1102,gfx1151,gfx1170,gfx1171,gfx1200,gfx1201,gfx1250

# Expands to $(1) if $(HIPCC) can offload to that arch, else to nothing.
offload_arch_if_supported = $(shell echo | $(HIPCC) -x hip --offload-arch=$(1) -nogpulib -nogpuinc --cuda-device-only -E - -o /dev/null >/dev/null 2>&1 && echo $(1))

ifndef GPU_TARGETS
DEFAULT_GPU_TARGETS = gfx906 gfx908 gfx90a
  ifeq ($(shell test "0$(HIP_MAJOR)" -ge 7; echo $$?),0)
    DEFAULT_GPU_TARGETS += gfx942 gfx950
    # gfx1250 - HIP compatibility is not yet fixed, currently gated by HIP version >= 7.2.0
    # as ROCm 7.12.0 is based on HIP 7.2.0
    ifeq ($(shell test "0$(HIP_MINOR)" -ge 2; echo $$?),0)
      DEFAULT_GPU_TARGETS += gfx1250
    endif
  else ifeq ($(shell test "0$(HIP_MAJOR)" -eq 6; echo $$?),0)
    # Include gfx942 support if we're using ROCm 6.0 or above
    DEFAULT_GPU_TARGETS += gfx942
    ifeq ($(shell test "0$(HIP_MINOR)" -ge 5; echo $$?),0)
    # Include gfx950 support if we're using ROCm 6.5 or above
    DEFAULT_GPU_TARGETS += gfx950
    endif
  endif
DEFAULT_GPU_TARGETS += gfx1030 gfx1100 gfx1101 gfx1102 gfx1151 gfx1170 gfx1171 gfx1200 gfx1201
# Like rocm_check_target_ids in CMakeLists.txt, keep only the targets $(HIPCC) can offload to.
# If it accepts none (e.g. a wrapper that rejects the probe flags), keep the whole list.
GPU_TARGETS := $(strip $(foreach target,$(DEFAULT_GPU_TARGETS),$(call offload_arch_if_supported,$(target))))
  ifeq ($(GPU_TARGETS),)
    $(warning $(HIPCC) accepted none of the default GPU targets in the offload probe; building for all of them. Set GPU_TARGETS to override.)
    GPU_TARGETS := $(DEFAULT_GPU_TARGETS)
  endif
endif

GPU_TARGETS_FLAGS = $(foreach target,$(GPU_TARGETS),"--offload-arch=$(target)")

#CUDA_VERSION = $(strip $(shell which $(NVCC) >/dev/null && $(NVCC) --version | grep release | sed 's/.*release //' | sed 's/\,.*//'))
#CUDA_MAJOR = $(shell echo $(CUDA_VERSION) | cut -d "." -f 1)
#CUDA_MINOR = $(shell echo $(CUDA_VERSION) | cut -d "." -f 2)
#
## Better define NVCC_GENCODE in your environment to the minimal set
## of archs to reduce compile time.
#ifeq ($(shell test "0$(CUDA_MAJOR)" -eq 12 -a "0$(CUDA_MINOR)" -ge 8 -o "0$(CUDA_MAJOR)" -ge 13; echo $$?),0)
## Include Blackwell support if we're using CUDA12.8 or above
#NVCC_GENCODE ?=	-gencode=arch=compute_80,code=sm_80 \
#		-gencode=arch=compute_90,code=sm_90 \
#		-gencode=arch=compute_100,code=sm_100 \
#		-gencode=arch=compute_120,code=sm_120 \
#		-gencode=arch=compute_120,code=compute_120
#else ifeq ($(shell test "0$(CUDA_MAJOR)" -ge 12; echo $$?),0)
#NVCC_GENCODE ?= -gencode=arch=compute_60,code=sm_60 \
#                -gencode=arch=compute_61,code=sm_61 \
#                -gencode=arch=compute_70,code=sm_70 \
#		-gencode=arch=compute_80,code=sm_80 \
#		-gencode=arch=compute_90,code=sm_90 \
#		-gencode=arch=compute_90,code=compute_90
#else ifeq ($(shell test "0$(CUDA_MAJOR)" -ge 11; echo $$?),0)
#NVCC_GENCODE ?= -gencode=arch=compute_60,code=sm_60 \
#                -gencode=arch=compute_61,code=sm_61 \
#                -gencode=arch=compute_70,code=sm_70 \
#		-gencode=arch=compute_80,code=sm_80 \
#		-gencode=arch=compute_80,code=compute_80
#else
#NVCC_GENCODE ?= -gencode=arch=compute_35,code=sm_35 \
#                -gencode=arch=compute_50,code=sm_50 \
#                -gencode=arch=compute_60,code=sm_60 \
#                -gencode=arch=compute_61,code=sm_61 \
#                -gencode=arch=compute_70,code=sm_70 \
#                -gencode=arch=compute_70,code=compute_70
#endif

ifneq ($(NCCL_HOME), "")
HIPCUFLAGS += -I$(NCCL_HOME)/ -I$(NCCL_HOME)/include
HIPLDFLAGS += -Wl,-rpath,$(NCCL_HOME) -L$(NCCL_HOME) -L$(NCCL_HOME)/lib
endif

HIPCUFLAGS += -I$(ROCM_PATH)/include
HIPCUFLAGS += -x hip -D__HIP_PLATFORM_AMD__ -D__HIPCC__ $(DEVICE_LIB_PATH) $(GPU_TARGETS_FLAGS)

# install.sh passes GPU_TARGETS comma-separated.
_comma := ,
ifeq ($(ENABLE_GFX1251_PACKED_64BIT_OPS),0)
ifneq ($(filter gfx1251 gfx1251:%,$(subst $(_comma), ,$(GPU_TARGETS))),)
  # In the monorepo, projects/rccl sits beside projects/rccl-tests.
  ifeq ($(realpath $(CURDIR)/..),$(realpath $(CURDIR)/../../rccl-tests))
    RCCL_SOURCE_DIR ?= $(realpath $(CURDIR)/../../rccl)
  endif
  GFX1251_PACKED_64BIT_FEATURES := $(shell sed -n 's/^set(RCCL_GFX1251_PACKED_64BIT_FEATURES \(.*\))$$/\1/p' \
    $(RCCL_SOURCE_DIR)/cmake/Gfx1251PackedOps.cmake 2>/dev/null)
  ifeq ($(GFX1251_PACKED_64BIT_FEATURES),)
    $(warning ENABLE_GFX1251_PACKED_64BIT_OPS=0 takes its flags from RCCL's cmake/Gfx1251PackedOps.cmake, which was not found; set RCCL_SOURCE_DIR. Until then gfx1251 code may use packed 64-bit ops that gfx1250 cannot run.)
  endif
  # Clang cannot pass -Xclang to a single offload arch, so every arch gets these; other arches lack the features.
  HIPCUFLAGS += $(foreach f,$(GFX1251_PACKED_64BIT_FEATURES),-Xclang -target-feature -Xclang -$(f))
endif
endif

# HIP VMM features used by --buffer_layout; the same probes as the CMake build.
hip_probe = $(shell printf '%s\n' '$(_hash)include <hip/hip_runtime_api.h>' 'int main() { $(2) return 0; }' | \
  $(HIPCC) -x hip --cuda-host-only -nogpulib -D__HIP_PLATFORM_AMD__ -I$(ROCM_PATH)/include -fsyntax-only - \
  >/dev/null 2>&1 && echo -D$(1)=1)
HIPCUFLAGS += $(call hip_probe,RCCL_TESTS_HIP_MEM_LOCATION_HOST,hipMemLocationType t = hipMemLocationTypeHost; (void)t;)
HIPCUFLAGS += $(call hip_probe,RCCL_TESTS_HIP_VMM_UNCACHED, \
  hipMemAllocationType t = hipMemAllocationTypeUncached; (void)t;)
HIPCUFLAGS += $(call hip_probe,RCCL_TESTS_HIP_FABRIC_HANDLE,hipMemFabricHandle_t h; (void)h; \
  hipMemAllocationHandleType t = hipMemHandleTypeFabric; (void)t; (void)hipDeviceAttributeHandleTypeFabricSupported;)
LDFLAGS    += -L$(ROCM_PATH)/lib -lhsa-runtime64 -lrt
ifneq ($(CUSTOM_RCCL_LIB), "")
HIPLDFLAGS += -L$(CUSTOM_RCCL_LIB)
endif
HIPLDFLAGS += -L$(ROCM_PATH)/lib -lhsa-runtime64 -lamdhip64 -lstdc++ -lrt -pthread

ifeq ($(DEBUG), 0)
HIPCUFLAGS += -O3
else
HIPCUFLAGS += -O0 -g -ggdb3
endif

ifeq ($(VERBOSE), 0)
.SILENT:
endif

.PHONY: build clean

BUILDDIR ?= ../build
HIPIFY_DIR ?= $(BUILDDIR)/hipify

.PRECIOUS: $(HIPIFY_DIR)/%.cu.cpp $(HIPIFY_DIR)/%.h

ifeq ($(MPI), 1)
HIPCUFLAGS += -DMPI_SUPPORT -I${MPI_HOME}/include -I${MPI_HOME}/include/openmpi -I${MPI_HOME}/openmpi/include -I${MPI_HOME}/openmpi/include/openmpi
HIPLDFLAGS += -L${MPI_HOME}/lib -L${MPI_HOME}/openmpi/lib -lmpi
else ifeq ($(MPICH), 1)
HIPCUFLAGS += -DMPI_SUPPORT -I${MPI_HOME}/include -I${MPI_HOME}/mpich/include -I/usr/include/x86_64-linux-gnu/mpich
HIPLDFLAGS += -L${MPI_HOME}/lib -L${MPI_HOME}/mpich/lib -lmpich
endif

ifeq ($(ENABLE_DEVICE_API), 1)
HIPCUFLAGS += -DENABLE_DEVICE_API
endif

LIBRARIES += rccl dl
HIPLDFLAGS += $(LIBRARIES:%=-l%)

DST_DIR := $(BUILDDIR)
SRC_FILES := $(wildcard *.cu)
OBJ_FILES := $(SRC_FILES:%.cu=${DST_DIR}/%.o)
BIN_FILES_LIST := all_reduce all_gather broadcast reduce_scatter reduce alltoall scatter gather sendrecv alltoallv hypercube all_reduce_bias
BIN_FILES := $(BIN_FILES_LIST:%=${DST_DIR}/%_perf${NAME_SUFFIX})

TEST_OS_SRCDIR := ../os
TEST_OS_BUILDDIR := $(BUILDDIR)/os
TEST_OS_LIB := $(TEST_OS_BUILDDIR)/libnccl_test_os.a
HIPCUFLAGS += -I$(TEST_OS_SRCDIR) -DNCCL_OS_LINUX -DNCCL_GIN_PROXY_ENABLE=1
HIPLDFLAGS += -L$(TEST_OS_BUILDDIR) -lnccl_test_os

GIT_VERSION_FILE := ${DST_DIR}/src/git_version.cpp
GIT_REV          := $(shell git log --pretty=format:'%h' -n 1)
GIT_DIFF         := $(shell git diff --quiet --exit-code || echo +)
GIT_BRANCH       := $(shell git rev-parse --abbrev-ref HEAD)

build: os.build ${BIN_FILES}

clean:
	rm -rf ${DST_DIR}

TEST_VERIFIABLE_SRCDIR := ../verifiable
TEST_VERIFIABLE_BUILDDIR := $(BUILDDIR)/verifiable
include ../verifiable/verifiable.mk

# Rule to create git_version.cpp
$(GIT_VERSION_FILE):
	@mkdir -p ${DST_DIR}/src
	@echo 'const char* rcclTestsGitHash = "$(GIT_BRANCH):$(GIT_REV)$(GIT_DIFF)";' > $@

${HIPIFY_DIR}/%.cu.cpp: %.cu
	@printf "Hipifying  %-35s > %s\n" $< $@
	@mkdir -p ${HIPIFY_DIR}
	${HIPIFY_PL_EXE} ${HIPIFY_PL_FLAGS} $< > $@

${HIPIFY_DIR}/%.h: %.h
	@printf "Hipifying  %-35s > %s\n" $< $@
	@mkdir -p ${HIPIFY_DIR}
	${HIPIFY_PL_EXE} ${HIPIFY_PL_FLAGS} $< > $@

$(TEST_OS_LIB): os.build
	@:

os.%:
	${MAKE} -C $(TEST_OS_SRCDIR) $* BUILDDIR=$(BUILDDIR) CXX="$(CXX)"

.PRECIOUS: ${DST_DIR}/%.o

${DST_DIR}/%.o: ${HIPIFY_DIR}/%.cu.cpp ${HIPIFY_DIR}/common.h ${HIPIFY_DIR}/util.h ${HIPIFY_DIR}/collector.h ${HIPIFY_DIR}/rccl_vector_types.h ${HIPIFY_DIR}/multimem_ops.h ${HIPIFY_DIR}/rccl_float8.h ${HIPIFY_DIR}/rccl_tests_arch.h ${HIPIFY_DIR}/verifiable.h ${HIPIFY_DIR}/alltoall_hier_policy.h ${HIPIFY_DIR}/alltoall_lsa_lane.h ${HIPIFY_DIR}/alltoall_lsa_lane_policy.h ${HIPIFY_DIR}/gin_sdma_allgather_policy.h ${HIPIFY_DIR}/gin_sdma_allgather_reqs.h ${HIPIFY_DIR}/gin_sdma_broadcast_policy.h ${HIPIFY_DIR}/gin_sdma_devtime.h ${HIPIFY_DIR}/gin_sdma_devtime_host.h ${HIPIFY_DIR}/gin_resource_sharing.h ${HIPIFY_DIR}/timing_diag.h ${HIPIFY_DIR}/nccl1_compat.h ${HIPIFY_DIR}/rccl_compat.h $(TEST_VERIFIABLE_HDRS) $(GIT_VERSION_FILE)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	echo "$(HIPCC) $(HIPCUFLAGS) -I. -c -o $@ $<"
	$(HIPCC) $(HIPCUFLAGS) -I. -I${HIPIFY_DIR} -c -o $@ $<

${DST_DIR}/%$(NAME_SUFFIX).o: ${HIPIFY_DIR}/%.cu.cpp ${HIPIFY_DIR}/common.h ${HIPIFY_DIR}/util.h ${HIPIFY_DIR}/collector.h ${HIPIFY_DIR}/rccl_vector_types.h ${HIPIFY_DIR}/multimem_ops.h ${HIPIFY_DIR}/rccl_float8.h ${HIPIFY_DIR}/rccl_tests_arch.h ${HIPIFY_DIR}/verifiable.h ${HIPIFY_DIR}/alltoall_hier_policy.h ${HIPIFY_DIR}/alltoall_lsa_lane.h ${HIPIFY_DIR}/alltoall_lsa_lane_policy.h ${HIPIFY_DIR}/gin_sdma_allgather_policy.h ${HIPIFY_DIR}/gin_sdma_allgather_reqs.h ${HIPIFY_DIR}/gin_sdma_broadcast_policy.h ${HIPIFY_DIR}/gin_sdma_devtime.h ${HIPIFY_DIR}/gin_sdma_devtime_host.h ${HIPIFY_DIR}/gin_resource_sharing.h ${HIPIFY_DIR}/timing_diag.h ${HIPIFY_DIR}/nccl1_compat.h ${HIPIFY_DIR}/rccl_compat.h $(TEST_VERIFIABLE_HDRS) $(GIT_VERSION_FILE)
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	echo "$(HIPCC) $(HIPCUFLAGS) -I. -c -o $@ $<"
	$(HIPCC) $(HIPCUFLAGS) -I. -I${HIPIFY_DIR} -c -o $@ $<

${DST_DIR}/timer.o: timer.cc timer.h
	@printf "Compiling  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	$(CXX) $(CXXFLAGS) -o $@ -c $<

ifeq ($(DSO), 1)
${DST_DIR}/%_perf$(NAME_SUFFIX): ${DST_DIR}/%.o ${DST_DIR}/common$(NAME_SUFFIX).o ${DST_DIR}/util$(NAME_SUFFIX).o ${DST_DIR}/collector.o ${DST_DIR}/timer.o $(TEST_VERIFIABLE_LIBS) $(DST_DIR)/src/git_version.cpp $(TEST_OS_LIB)
	@printf "Linking  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	echo "$(HIPCC) -o $@ $^ $(HIPLDFLAGS)"
	$(HIPCC) -o $@ $^ $(HIPLDFLAGS) -L$(TEST_VERIFIABLE_BUILDDIR) -lverifiable -Wl,--enable-new-dtags -Wl,-rpath,'$$ORIGIN:$$ORIGIN/verifiable'
else
${DST_DIR}/%_perf$(NAME_SUFFIX):${DST_DIR}/%.o ${DST_DIR}/common$(NAME_SUFFIX).o ${DST_DIR}/util$(NAME_SUFFIX).o ${DST_DIR}/collector.o ${DST_DIR}/timer.o $(TEST_VERIFIABLE_OBJS) $(DST_DIR)/src/git_version.cpp $(TEST_OS_LIB)
	@printf "Linking  %-35s > %s\n" $< $@
	@mkdir -p ${DST_DIR}
	echo "$(HIPCC) -o $@ $^ $(HIPLDFLAGS)"
	$(HIPCC) -o $@ $^ $(HIPLDFLAGS)
endif

clean_intermediates:
	rm -f ${DST_DIR}/*.o $(TEST_VERIFIABLE_OBJS)
