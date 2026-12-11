# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Shared wave32 setup and device-memory kernel for gfx12 benchmarks."""

from utils.mi_gpu_spec import mi_gpu_specs

from . import benchmark_base


class Bench_gfx12(benchmark_base.Bench_base):
    """Configure the common benchmarks used by the gfx120 and gfx125 families."""

    def __init__(self, device_id: int, cache_sizes: dict, gpu_arch: str) -> None:
        # Set the label before parent setup so its hooks see the selected memory.
        self.DEVICE_MEMORY_LABEL = next(
            level
            for level in mi_gpu_specs.get_roofline_bandwidth(gpu_arch)
            if level in ("HBM", "VRAM")
        )

        super().__init__(device_id, cache_sizes)
        self.WAVEFRONT_SIZE = 32

        self.tests = {
            self.DEVICE_MEMORY_LABEL: super().device_memory_bw_benchmark,
            "MALL": super().mall_bw_bench,
            "L2": super().l2_bw_bench,
            "L1": super().l1_bw_bench,
            "L0": super().l0_bw_bench,
            "LDS": super().lds_bw_benchmark,
            "F16": super().fp16_benchmark,
            "F32": super().fp32_benchmark,
            "F64": super().fp64_benchmark,
            "I8": super().int8_benchmark,
            "I32": super().int32_benchmark,
            "I64": super().int64_benchmark,
            "WMMA-F4": super().matrix_f4_bench,
            "WMMA-F6": super().matrix_f6_bench,
            "WMMA-F6F4": super().matrix_f6f4_bench,
            "WMMA-MXF8": super().matrix_mxf8_bench,
            "WMMA-F8": super().matrix_f8_bench,
            "WMMA-F16": super().matrix_f16_bench,
            "WMMA-BF16": super().matrix_bf16_bench,
            "WMMA-F32": super().matrix_f32_bench,
            "WMMA-F64": super().matrix_f64_bench,
            "WMMA-I8": super().matrix_i8_bench,
        }

    def set_kernel_source(self) -> None:
        super().set_kernel_source()

        # The shared launcher looks up HBM_bw for both HBM and VRAM devices.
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
