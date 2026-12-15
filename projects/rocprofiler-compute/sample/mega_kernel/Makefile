# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# AMD GPU Mega Kernel Unit Test - Makefile
#
# Supported offload-arch values (single source for per-arch binaries):
ARCHES := gfx950 gfx942 gfx90a gfx908 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1201 gfx1200 gfx1250
ARCH_BINS := $(addprefix mega_kernel_test_,$(ARCHES))
#
#   CDNA (Compute/Datacenter):
#   - MI100 (CDNA1): gfx908
#   - MI250/MI250X (CDNA2): gfx90a
#   - MI300/MI300X (CDNA3): gfx942
#   - MI350/MI355X (CDNA4): gfx950
#
#   RDNA3 gfx110x (shared rocprof-compute configs):
#   - Navi 31 (RDNA3 dGPU): gfx1100
#   - Navi 32 (RDNA3 dGPU): gfx1101
#   - Navi 33 (RDNA3 dGPU): gfx1102
#   - Phoenix / Hawk Point (RDNA3 APU iGPU): gfx1103
#
#   RDNA 3.5+ APU iGPU (gfx115x-class today; additional APUs may use this bucket later):
#   - Strix Point (RDNA 3.5): gfx1150
#   - Strix Halo  (RDNA 3.5): gfx1151
#   - Krackan     (RDNA 3.5): gfx1152
#   - Gorgon Point (RDNA 3.5): gfx1153
#
#   RDNA4 (Consumer):
#   - RX 9070 XT/9070 (RDNA4): gfx1201
#   - RX 9060 series (RDNA4): gfx1200
#
#   gfx1250:
#   - gfx1250: FP8/BF8 OCP, WMMA, TDM, cluster ops, cooperative atomics
#
# gfx1250 metric-health profile args (do not pass -t 32; that is wave size, not block size)
GFX1250_HEALTH_BATCH ?= 655360

# Targets:
#   make          - Build for gfx1151 (default; override with GPU_ARCH=...)
#   make gfx950   - Build for MI350 (gfx950/CDNA4)
#   make gfx942   - Build for MI300 (gfx942/CDNA3)
#   make gfx90a   - Build for MI250 (gfx90a/CDNA2)
#   make gfx908   - Build for MI100 (gfx908/CDNA1)
#   make gfx1100  - Build for Navi 31 (gfx1100/RDNA3)
#   make gfx1101  - Build for Navi 32 (gfx1101/RDNA3)
#   make gfx1102  - Build for Navi 33 (gfx1102/RDNA3)
#   make gfx1103  - Build for Phoenix / Hawk Point (gfx1103/RDNA3)
#   make gfx1150  - Build for Strix Point (gfx1150/RDNA3.5)
#   make gfx1151  - Build for Strix Halo (gfx1151/RDNA3.5)
#   make gfx1152  - Build for Krackan (gfx1152/RDNA3.5)
#   make gfx1153  - Build for Gorgon Point (gfx1153/RDNA3.5)
#   make gfx1201  - Build for RX 9070 XT (gfx1201/RDNA4)
#   make gfx1200  - Build for RX 9060 (gfx1200/RDNA4)
#   make gfx1250  - Build for gfx1250
#   make all-arch - Build binaries for all ARCHES
#   make clean    - Remove build artifacts
#   make run      - Build and run the test

# Compiler
HIPCC ?= hipcc

# Default architecture: gfx1151 (Strix Halo / RDNA 3.5)
GPU_ARCH ?= gfx1151

# Common flags
HIPCC_FLAGS = -O2 -g -std=c++17
HIPCC_FLAGS += -Wall -Wextra
HIPCC_FLAGS += -fPIC

# Include paths
INCLUDES = -I.

# Source files
KERNEL_SRC = mega_kernel.hip
HOST_SRC = main.cpp

# Output
DEFAULT_TARGET = mega_kernel_test

# Cluster launch is opt-in: some HIP 7.2 installs lack its launch attribute.
CLUSTER_LAUNCH_FLAGS_gfx1250 := -DMEGA_KERNEL_ENABLE_CLUSTER_LAUNCH=1

# Build rules
.PHONY: all clean run run-gfx1250-health $(ARCHES) all-arch help

all: $(DEFAULT_TARGET)

$(DEFAULT_TARGET): $(KERNEL_SRC) $(HOST_SRC)
	@echo "Building for $(GPU_ARCH)..."
	$(HIPCC) $(HIPCC_FLAGS) $(CLUSTER_LAUNCH_FLAGS_$(GPU_ARCH)) --offload-arch=$(GPU_ARCH) $(INCLUDES) -o $@ $^
	@echo "Build complete: $@"

# One pattern rule for all per-arch binaries (stem is full token, e.g. gfx950)
$(ARCH_BINS): mega_kernel_test_%: $(KERNEL_SRC) $(HOST_SRC)
	@echo "Building for $*..."
	$(HIPCC) $(HIPCC_FLAGS) $(CLUSTER_LAUNCH_FLAGS_$*) --offload-arch=$* $(INCLUDES) -o $@ $^
	@echo "Build complete: $@"

# Symlink convenience: gfx950 -> mega_kernel_test_gfx950, etc.
$(ARCHES):
	@$(MAKE) mega_kernel_test_$@
	@ln -sf mega_kernel_test_$@ mega_kernel_test
	@echo "Linked mega_kernel_test -> mega_kernel_test_$@"

all-arch: $(ARCH_BINS)
	@echo "Built: $(ARCHES)"

# Run the test
run: $(DEFAULT_TARGET)
	@echo ""
	@echo "Running GPU Mega Kernel Test..."
	@echo ""
	./$(DEFAULT_TARGET)

# gfx1250 metric-health workload (see rocprof-compute profile -- ... -- <args>)
run-gfx1250-health: mega_kernel_test_gfx1250
	@echo "Running gfx1250 health args: -b $(GFX1250_HEALTH_BATCH) (block size default 256)"
	./mega_kernel_test_gfx1250 -b $(GFX1250_HEALTH_BATCH)

# Clean
clean:
	rm -f mega_kernel_test mega_kernel_test_* *.o *.out

# Help
help:
	@echo "AMD GPU Mega Kernel Unit Test - Build System"
	@echo ""
	@echo "Supported Architectures (ARCHES in Makefile):"
	@echo "  $(ARCHES)"
	@echo ""
	@echo "  CDNA (Compute/Datacenter):"
	@echo "    gfx908  - MI100 (CDNA1): FP32/FP64/FP16, MFMA (limited vs gfx90a+)"
	@echo "    gfx90a  - MI250/MI250X (CDNA2): FP32/FP64/FP16/BF16, HW FP64 atomics"
	@echo "    gfx942  - MI300/MI300X (CDNA3): + FP8/BF8 (FNUZ-style cvt), TF32, Sparse MFMA"
	@echo "    gfx950  - MI350/MI355X (CDNA4): + FP6/FP4, OCP FP8/BF8 paths where applicable, Async LDS, Dual-Issue"
	@echo ""
	@echo "  RDNA3 (gfx110x shared analysis configs):"
	@echo "    gfx1100 - Navi 31 dGPU"
	@echo "    gfx1101 - Navi 32 dGPU"
	@echo "    gfx1102 - Navi 33 dGPU"
	@echo "    gfx1103 - Phoenix / Hawk Point iGPU"
	@echo ""
	@echo "  RDNA 3.5+ APU iGPU (gfx115x-class):"
	@echo "    gfx1150 - Strix Point: WMMA, TEX load/store tests (no CDNA-style FP8/BF8 cvt)"
	@echo "    gfx1151 - Strix Halo: same as gfx1150"
	@echo "    gfx1152 - Krackan: same as gfx1150"
	@echo "    gfx1153 - Gorgon Point: same as gfx1150"
	@echo ""
	@echo "  RDNA4 (Consumer):"
	@echo "    gfx1201 - RX 9070 XT/9070: FP8/BF8 OCP, Async LDS, Wave32 WMMA path"
	@echo "    gfx1200 - RX 9060 series:  FP8/BF8 OCP, Async LDS, Wave32 WMMA path"
	@echo ""
	@echo "  gfx1250:"
	@echo "    gfx1250 - FP8/BF8 OCP, WMMA, TDM, cluster ops, cooperative atomics"
	@echo ""
	@echo "Usage:"
	@echo "  make             - Build for gfx1151 (default; set GPU_ARCH to override)"
	@echo "  make gfx950      - Build for MI350 (gfx950/CDNA4)"
	@echo "  make gfx942      - Build for MI300 (gfx942/CDNA3)"
	@echo "  make gfx90a      - Build for MI250 (gfx90a/CDNA2)"
	@echo "  make gfx908      - Build for MI100 (gfx908/CDNA1)"
	@echo "  make gfx1100     - Build for Navi 31 (gfx1100/RDNA3)"
	@echo "  make gfx1101     - Build for Navi 32 (gfx1101/RDNA3)"
	@echo "  make gfx1102     - Build for Navi 33 (gfx1102/RDNA3)"
	@echo "  make gfx1103     - Build for Phoenix / Hawk Point (gfx1103/RDNA3)"
	@echo "  make gfx1150     - Build for Strix Point (gfx1150)"
	@echo "  make gfx1151     - Build for Strix Halo (gfx1151)"
	@echo "  make gfx1152     - Build for Krackan (gfx1152)"
	@echo "  make gfx1153     - Build for Gorgon Point (gfx1153)"
	@echo "  make gfx1201     - Build for RX 9070 XT (gfx1201/RDNA4)"
	@echo "  make gfx1200     - Build for RX 9060 (gfx1200/RDNA4)"
	@echo "  make gfx1250     - Build for gfx1250"
	@echo "  make all-arch    - Build one binary per ARCHES"
	@echo "  make run                 - Build and run the test"
	@echo "  make run-gfx1250-health  - Run gfx1250 metric-health args (-b $(GFX1250_HEALTH_BATCH))"
	@echo "  make clean       - Remove build artifacts"
	@echo "  make help        - Show this help message"
	@echo ""
	@echo "Environment Variables:"
	@echo "  GPU_ARCH         - Target GPU architecture (default: gfx1151)"
	@echo "  HIPCC            - HIP compiler path (default: hipcc)"
	@echo ""
	@echo "Example:"
	@echo "  make gfx1201     - Build for RX 9070 XT (RDNA4)"
	@echo "  make gfx942      - Build for MI300"
	@echo "  GPU_ARCH=gfx950 make   # example: MI350 (CDNA4)"
