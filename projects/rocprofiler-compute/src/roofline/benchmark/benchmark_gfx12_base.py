# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Benchmark setup and kernels shared by the gfx120 and gfx125 packages."""

from utils.mi_gpu_spec import mi_gpu_specs

from . import benchmark_base


def wmma_ops(k: int) -> int:
    """Return the operations of one wave32 16x16xk WMMA instruction."""
    return 2 * 16 * 16 * k


class Bench_gfx12(benchmark_base.Bench_base):
    """Set up the benchmarks of the gfx120 and gfx125 archs."""

    def __init__(self, device_id: int, cache_sizes: dict, gpu_arch: str) -> None:
        super().__init__(device_id, cache_sizes)
        self.WAVEFRONT_SIZE = 32

        self.DEVICE_MEMORY_LABEL = next(
            level
            for level in mi_gpu_specs.get_roofline_bandwidth(gpu_arch)
            if level in ("HBM", "VRAM")
        )
        self.tests = {
            self.DEVICE_MEMORY_LABEL: self.device_memory_bw_benchmark,
            "MALL": self.mall_bw_bench,
            "L2": self.l2_bw_bench,
            "L1": self.l1_bw_bench,
            "L0": self.l0_bw_bench,
            "LDS": self.lds_bw_benchmark,
            "F16": self.fp16_benchmark,
            "F32": self.fp32_benchmark,
            "F64": self.fp64_benchmark,
            "I8": self.int8_benchmark,
            "I32": self.int32_benchmark,
            "I64": self.int64_benchmark,
            "WMMA-F4": self.matrix_f4_bench,
            "WMMA-F6": self.matrix_f6_bench,
            "WMMA-F6F4": self.matrix_f6f4_bench,
            "WMMA-MXF8": self.matrix_mxf8_bench,
            "WMMA-F8": self.matrix_f8_bench,
            "WMMA-F16": self.matrix_f16_bench,
            "WMMA-BF16": self.matrix_bf16_bench,
            "WMMA-F32": self.matrix_f32_bench,
            "WMMA-F64": self.matrix_f64_bench,
            "WMMA-I8": self.matrix_i8_bench,
        }

    def set_kernel_source(self) -> None:
        super().set_kernel_source()

        # Bench_base runs this device memory kernel by the name HBM_bw.
        self.device_memory_bw_src = """
        extern "C" __global__ void HBM_bw(__uint128_t *src, long numSteps)
        {
            unsigned long offset = (unsigned long)blockIdx.x * blockDim.x
                                   + threadIdx.x;
            const unsigned long stride = (unsigned long)gridDim.x * blockDim.x;
            __uint128_t v = 0;

            #pragma unroll 1
            for (long step = 0; step < numSteps; step++)
            {
                #pragma unroll
                for (int i = 0; i < 16; i++)
                {
                    v |= __builtin_nontemporal_load(&src[offset]);
                    offset += stride;
                }
            }
            if (v == 0) src[0] = v;
        }
        """
