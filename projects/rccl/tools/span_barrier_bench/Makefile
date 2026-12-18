# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# Licensed under the MIT License.
#
# See LICENSE.txt for license information

ROCM_PATH ?= $(wildcard /opt/rocm)
HIPCC      = $(ROCM_PATH)/bin/hipcc
CXXFLAGS   = -O3 -std=c++17 -x hip --offload-arch=gfx1250

all: span_barrier_bench

span_barrier_bench: span_barrier_bench.cc span_barrier_bench.h
	$(HIPCC) $(CXXFLAGS) $< -o $@

clean:
	rm -f span_barrier_bench
