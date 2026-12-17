# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

# -----------------------------------------------------------------------------
# benchmark_base_gfx11.py
#
# Benchmarking base class for all gfx11-based products.
#
# -----------------------------------------------------------------------------


from .. import benchmark_base

# Independent vec4 FMA chains per thread (4 FMAs per chain per inner step).
_VALU_I_LANES = 16


# =============================================================================
# Bench_gfx11 Class (ABSTRACT)
# =============================================================================
class Bench_gfx11(benchmark_base.Bench_base):
    def __init__(self, device_id: int, cache_sizes: dict) -> None:
        super().__init__(device_id, cache_sizes)

        # TODO: there is potential wavefront size could be set to 64,
        # but default for gfx11 is 32
        self.WAVEFRONT_SIZE = 32

        self.matrix_kernel_selector = {}
        self.matrix_ops = {}

        self.tests = {
            "HBM": super().device_memory_bw_benchmark,
            "MALL": super().mall_bw_bench,
            "L2": super().l2_bw_bench,
            "L1": super().l1_bw_bench,
            "L0": super().l0_bw_bench,
            "LDS": super().lds_bw_benchmark,
            "F16": super().fp16_benchmark,
            "BF16": super().bf16_benchmark,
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

    # -----------------------------------------------------------------------------
    # Helper Methods and Classes
    # -----------------------------------------------------------------------------

    def launch_parallel_units(self, device: int) -> int:
        """HIP reports WGP count on RDNA; size the grid for physical CUs."""
        return super().launch_parallel_units(device) * 2

    # -----------------------------------------------------------------------------
    # Benchmarking kernel source
    # -----------------------------------------------------------------------------
    def set_kernel_source(self) -> None:
        # Fill in the generic source kernels contained in the super
        super().set_kernel_source()

        n_fma = benchmark_base.VALU_NFMA
        inner_iters = n_fma // (4 * _VALU_I_LANES)
        self.flops_benchmark_src = (
            self.vector_types_src
            + f"""

        template<typename T, int nFMA>
        __global__ void flops_benchmark(T *buf, int count)
        {{
            static_assert(nFMA % ({4 * _VALU_I_LANES}) == 0,
                "nFMA must be divisible by {4 * _VALU_I_LANES} for vec4 ILP");

            const T k = (T)1.1;
            const int grid_size = gridDim.x * blockDim.x;
            const int tid = blockDim.x * blockIdx.x + threadIdx.x;

            vec4<T>* ptr = (vec4<T>*)buf;
            const vec4<T> value0 = {{k, k, k, k}};

            vec4<T> x0 = {{(T)1,(T)2,(T)3,(T)4}};
            vec4<T> x1 = {{(T)2,(T)3,(T)4,(T)5}};
            vec4<T> x2 = {{(T)3,(T)4,(T)5,(T)6}};
            vec4<T> x3 = {{(T)4,(T)5,(T)6,(T)7}};
            vec4<T> x4 = {{(T)5,(T)6,(T)7,(T)8}};
            vec4<T> x5 = {{(T)6,(T)7,(T)8,(T)9}};
            vec4<T> x6 = {{(T)7,(T)8,(T)9,(T)10}};
            vec4<T> x7 = {{(T)8,(T)9,(T)10,(T)11}};
            vec4<T> x8 = {{(T)9,(T)10,(T)11,(T)12}};
            vec4<T> x9 = {{(T)10,(T)11,(T)12,(T)13}};
            vec4<T> x10 = {{(T)11,(T)12,(T)13,(T)14}};
            vec4<T> x11 = {{(T)12,(T)13,(T)14,(T)15}};
            vec4<T> x12 = {{(T)13,(T)14,(T)15,(T)16}};
            vec4<T> x13 = {{(T)14,(T)15,(T)16,(T)17}};
            vec4<T> x14 = {{(T)15,(T)16,(T)17,(T)18}};
            vec4<T> x15 = {{(T)16,(T)17,(T)18,(T)19}};

            for (int i = 0; i < count; i++) {{
                for (int j = 0; j < {inner_iters}; j++) {{
                    x0 = x0 * value0 + k;
                    x1 = x1 * value0 + k;
                    x2 = x2 * value0 + k;
                    x3 = x3 * value0 + k;
                    x4 = x4 * value0 + k;
                    x5 = x5 * value0 + k;
                    x6 = x6 * value0 + k;
                    x7 = x7 * value0 + k;
                    x8 = x8 * value0 + k;
                    x9 = x9 * value0 + k;
                    x10 = x10 * value0 + k;
                    x11 = x11 * value0 + k;
                    x12 = x12 * value0 + k;
                    x13 = x13 * value0 + k;
                    x14 = x14 * value0 + k;
                    x15 = x15 * value0 + k;
                }}
            }}

            vec4<T> sink = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7
                + x8 + x9 + x10 + x11 + x12 + x13 + x14 + x15;
            ptr[tid] = sink;
        }}
        """
        )

        # Cache bandwidth and FLOPs benchmarking
        # ----------------------------------------
        # All other cache and FLOPs definitions are completed in the Bench_base
        # class set_kernel_source()
        # gfx115x has no device-memory roof.
        self.device_memory_bw_src = """"""

        # BF16 uses a separate dot-product kernel for VALU flops measurement because:
        # -> __hip_bfloat16 is not a valid ext_vector_type element.
        # -> dot2 and dual-issue dot2 are the only supported VOP* operations on gfx115x,
        # therefore create a custom kernel using dot2 builtin.
        # BF16 precision dot2 VALU ops kernel source should only be used for gfx115x.
        self.bf16_flops_benchmark_src = f"""
        extern "C" __global__ void bf16_dot_flops(__hip_bfloat16 *buf, int count)
        {{
            const int tid = blockDim.x * blockIdx.x + threadIdx.x;

            // Each thread owns 4 BF16 values = 2 v2short pairs for fdot2 operands.
            // Memory layout matches dataset_size = 4 * sizeof(c_short) * threads.
            using v2short = short __attribute__((ext_vector_type(2)));
            v2short *sbuf = (v2short *)buf;
            v2short a = sbuf[tid * 2];
            v2short b = sbuf[tid * 2 + 1];

            float acc0 = 1.0f;
            float acc1 = 2.0f;
            float acc2 = 3.0f;
            float acc3 = 4.0f;

            for (int i = 0; i < count; i++) {{
                for (int j = 0; j < {benchmark_base.VALU_NFMA} / 8; j++) {{

                    // 4 independent fdot2 ops (4 FLOPs each = 16 FLOPs/iteration)
                    acc0 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc0, false);
                    acc1 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc1, false);
                    acc2 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc2, false);
                    acc3 = __builtin_amdgcn_fdot2_f32_bf16(a, b, acc3, false);
                }}
            }}

            if (acc0 != 2 * acc0) buf[tid * 4] = (__hip_bfloat16)acc0;
        }}
        """

        # Matrix operations
        # ----------------------------------------
        # Kernels need arch-specific definitions or are unsupported by the hardware

        self.matrix_f64_src = """"""
        self.matrix_f32_src = """"""
        self.matrix_f16_src = """"""
        self.matrix_bf16_src = """"""
        self.matrix_i8_src = """"""
        self.matrix_f8_src = """"""
        self.matrix_f8f6f4_src = """"""
