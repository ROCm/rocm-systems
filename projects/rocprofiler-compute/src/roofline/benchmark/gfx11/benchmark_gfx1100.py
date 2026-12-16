# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_gfx1100.py
#
# Benchmarking class for gfx1100 (Navi 31 / RDNA3 dGPU).
#
# -----------------------------------------------------------------------------

import utils.hip_interface as hip

from .. import benchmark_base
from . import benchmark_gfx11_base

# 16-byte reads keep the same traffic model as gfx1201 cache-resident kernels.
CACHE_ELEMENT_BYTES = 16
CACHE_TRAFFIC_BYTES = 64 * 1024 * 1024 * 1024
CACHE_WORKGROUPS_PER_CU = 128
L0_WORKING_SET_BYTES = 32 * 1024
# Above typical GL1; small enough to stay in L2 / Infinity Cache.
L2_WORKING_SET_BYTES = 4 * 1024 * 1024


# =============================================================================
# Bench_gfx1100 Class
# =============================================================================
class Bench_gfx1100(benchmark_gfx11_base.Bench_gfx11):
    DEVICE_MEMORY_LABEL = "VRAM"
    CACHE_WORKGROUPS_PER_CU = CACHE_WORKGROUPS_PER_CU
    L0_WORKING_SET_BYTES = L0_WORKING_SET_BYTES
    L2_WORKING_SET_BYTES = L2_WORKING_SET_BYTES

    def __init__(self, device_id: int, cache_sizes: dict, gpu_arch: str) -> None:
        super().__init__(device_id, cache_sizes)

        # VRAM column name comes from mi_gpu_spec; reuse the HBM benchmark path.
        self.tests = {
            ("VRAM" if name == "HBM" else name): func
            for name, func in self.tests.items()
        }
        self.tests["L0"] = self.l0_bw_bench
        self.tests["L2"] = self.l2_bw_bench

        self.apply_roofline_spec(gpu_arch)

    def _resident_cache_bw_bench(
        self,
        device: int,
        level: str,
        working_set_bytes: int,
        kernel_src: str,
    ) -> float:
        hip.hipSetDevice(device)
        num_experiments = benchmark_base.DEFAULT_NUM_EXPERIMENTS
        workgroup_size = benchmark_base.DEFAULT_WORKGROUP_SIZE
        cus = self.launch_parallel_units(device)
        workgroups = type(self).CACHE_WORKGROUPS_PER_CU * cus
        per_pass_bytes = workgroups * working_set_bytes
        iters = max(1, CACHE_TRAFFIC_BYTES // per_pass_bytes)
        total_bytes = iters * per_pass_bytes

        src = hip.hipMalloc(working_set_bytes)
        dummy = hip.hipMalloc(CACHE_ELEMENT_BYTES)

        program = self.Program(kernel_src)
        func = program.get_kernel("cache_resident_bw")
        args = [src, working_set_bytes // CACHE_ELEMENT_BYTES, iters, dummy]
        grid = [workgroups, 1, 1]
        block = [workgroup_size, 1, 1]

        self.launch_kernel(func, grid, block, 0, None, args)
        hip.hipDeviceSynchronize()

        samples = self.run_get_samples(
            num_experiments, total_bytes, func, grid, block, 0, None, args
        )
        peak = max(samples)

        print(
            f"{level} BW, GPU ID: {device}, workgroupSize:{workgroup_size}, "
            f"workgroups:{workgroups}, experiments:{num_experiments}, "
            f"working set:{working_set_bytes} bytes, iters:{iters}, "
            f"traffic:{total_bytes} bytes, "
            f"duration:{total_bytes / peak / 1e6:.1f} ms, "
            f"peak:{peak:.1f} GB/sec"
        )
        return peak

    def l0_bw_bench(self, device: int) -> float:
        """Measure GL0 read bandwidth with a GL0-sized resident buffer."""
        return self._resident_cache_bw_bench(
            device, "L0", type(self).L0_WORKING_SET_BYTES, self.l0_bw_src
        )

    def l2_bw_bench(self, device: int) -> float:
        """Measure L2 read bandwidth with an L2-resident buffer above L1."""
        return self._resident_cache_bw_bench(
            device, "L2", type(self).L2_WORKING_SET_BYTES, self.l2_bw_src
        )

    def set_kernel_source(self) -> None:
        super().set_kernel_source()

        # Keep Bench_base packed vec4 FMA for FP16/FP32/FP64 (best FP32 on
        # Navi32 so far). Override only BF16: eight fdot2 chains over nFMA/16
        # iters match total_flops = threads * count * nFMA * 2 (4 FLOPs/dot).
        self.bf16_flops_benchmark_src = f"""
        extern "C" __global__ void bf16_dot_flops(__hip_bfloat16 *buf, int count)
        {{
            const int tid = blockDim.x * blockIdx.x + threadIdx.x;

            using v2short = short __attribute__((ext_vector_type(2)));
            v2short *sbuf = (v2short *)buf;
            v2short a = sbuf[tid * 2];
            v2short b = sbuf[tid * 2 + 1];

            float acc0 = 1.0f;
            float acc1 = 2.0f;
            float acc2 = 3.0f;
            float acc3 = 4.0f;
            float acc4 = 5.0f;
            float acc5 = 6.0f;
            float acc6 = 7.0f;
            float acc7 = 8.0f;

            for (int i = 0; i < count; i++) {{
                for (int j = 0; j < {benchmark_base.VALU_NFMA} / 16; j++) {{
                    acc0 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc0, false);
                    acc1 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc1, false);
                    acc2 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc2, false);
                    acc3 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc3, false);
                    acc4 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc4, false);
                    acc5 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc5, false);
                    acc6 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc6, false);
                    acc7 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc7, false);
                }}
            }}

            float sink = acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7;
            if (sink != 2 * sink) buf[tid * 4] = (__hip_bfloat16)sink;
        }}
        """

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

        resident_cache_src = """
            extern "C" __global__ void cache_resident_bw(
                const __uint128_t *src, int count, int iters, __uint128_t *dummy)
            {
                const int tid = (int)threadIdx.x;
                const int step = (int)blockDim.x;
                const int mask = count - 1;
                __uint128_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                __uint128_t s4 = 0, s5 = 0, s6 = 0, s7 = 0;

                #pragma unroll 1
                for (int iter = 0; iter < iters; ++iter) {
                    const int base = (iter * step) & mask;
                    #pragma unroll 1
                    for (int element = tid; element < count; element += step * 8) {
                        s0 ^= src[(base + element) & mask];
                        s1 ^= src[(base + element + step) & mask];
                        s2 ^= src[(base + element + step * 2) & mask];
                        s3 ^= src[(base + element + step * 3) & mask];
                        s4 ^= src[(base + element + step * 4) & mask];
                        s5 ^= src[(base + element + step * 5) & mask];
                        s6 ^= src[(base + element + step * 6) & mask];
                        s7 ^= src[(base + element + step * 7) & mask];
                    }
                }
                __uint128_t sink = s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7;
                if (sink == 0) dummy[0] = sink;
            }
            """

        self.l0_bw_src = resident_cache_src
        self.l2_bw_src = resident_cache_src
