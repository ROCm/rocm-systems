/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "device.h"

namespace RcclUnitTesting
{

namespace
{
constexpr int kRegMode0        = 0;  // not-applicable / single kernel
constexpr int kRegistered      = 1;  // UserRegMode = registered user buffer
constexpr int kNonRegistered   = 2;  // UserRegMode = non-registered user buffer

// Resolve the generated device function-table row for a single kernel key.
// Returns -1 when no such kernel was generated.
int FuncId(int coll, int devRedOp, int type, int algo, int proto, int reg)
{
    return ncclDevFuncId(coll, devRedOp, type, algo, proto,
                         /*acc=*/0, /*pipeline=*/0, reg);
}
} // namespace

class LL128RegVariantKernelTests : public ::testing::Test
{
};

TEST_F(LL128RegVariantKernelTests, OnlyNonRegisteredLL128KernelIsGenerated)
{
    struct Case
    {
        const char* name;
        int         coll;
        int         redop;
        int         type;
        int         algo;
    };

    const Case cases[] = {
        {"AllReduce/RING/Sum/f32", ncclFuncAllReduce, ncclDevSum, ncclFloat32, NCCL_ALGO_RING},
        {"AllReduce/TREE/Sum/f32", ncclFuncAllReduce, ncclDevSum, ncclFloat32, NCCL_ALGO_TREE},
        {"AllGather/RING/Sum/i8",  ncclFuncAllGather, ncclDevSum, ncclInt8,    NCCL_ALGO_RING},
        {"Broadcast/RING/Sum/i8",  ncclFuncBroadcast, ncclDevSum, ncclInt8,    NCCL_ALGO_RING},
    };

    for (const auto& c : cases)
    {
        SCOPED_TRACE(c.name);

        int idReg    = FuncId(c.coll, c.redop, c.type, c.algo, NCCL_PROTO_LL128, kRegistered);
        int idNonReg = FuncId(c.coll, c.redop, c.type, c.algo, NCCL_PROTO_LL128, kNonRegistered);

        EXPECT_EQ(idReg, -1) << "unreachable registered LL128 kernel generated";
        EXPECT_GE(idNonReg, 0) << "non-registered (UserRegMode=2) LL128 kernel not generated";
    }
}

TEST_F(LL128RegVariantKernelTests, RegistrationFlagsDoNotSelectNonRegisteredKernel)
{
    EXPECT_EQ(ncclDevFuncLL128RegMode(false, false), kNonRegistered);
    EXPECT_EQ(ncclDevFuncLL128RegMode(true, false), kRegistered);
    EXPECT_EQ(ncclDevFuncLL128RegMode(false, true), kRegistered);
    EXPECT_EQ(ncclDevFuncLL128RegMode(true, true), kRegistered);
}

// The classifier that gates the split must agree with the generated set.
TEST_F(LL128RegVariantKernelTests, ClassificationMatchesRegVariantSet)
{
    // Reg-variant collectives, only at LL128.
    EXPECT_TRUE(ncclDevFuncIsLL128RegVariant(ncclFuncAllReduce, NCCL_PROTO_LL128));
    EXPECT_TRUE(ncclDevFuncIsLL128RegVariant(ncclFuncAllGather, NCCL_PROTO_LL128));
    EXPECT_TRUE(ncclDevFuncIsLL128RegVariant(ncclFuncBroadcast, NCCL_PROTO_LL128));

    // Same collectives are NOT split at other protocols.
    EXPECT_FALSE(ncclDevFuncIsLL128RegVariant(ncclFuncAllReduce, NCCL_PROTO_SIMPLE));
    EXPECT_FALSE(ncclDevFuncIsLL128RegVariant(ncclFuncAllReduce, NCCL_PROTO_LL));

    // Non-reg-variant collectives are not split even at LL128.
    EXPECT_FALSE(ncclDevFuncIsLL128RegVariant(ncclFuncReduceScatter, NCCL_PROTO_LL128));
    EXPECT_FALSE(ncclDevFuncIsLL128RegVariant(ncclFuncReduce, NCCL_PROTO_LL128));
}

// Negative control: kernels outside the reg-variant set are a single (reg=0)
// kernel, confirming the split is scoped and did not leak into other paths.
TEST_F(LL128RegVariantKernelTests, NonRegVariantEmitsSingleKernel)
{
    // Non-reg-variant collective at LL128: single kernel keyed with reg=0.
    int rsLL128 = FuncId(ncclFuncReduceScatter, ncclDevSum, ncclFloat32,
                         NCCL_ALGO_RING, NCCL_PROTO_LL128, kRegMode0);
    EXPECT_GE(rsLL128, 0) << "ReduceScatter RING LL128 kernel not generated";

    // Reg-variant collective at SIMPLE: also a single kernel keyed with reg=0.
    int arSimple = FuncId(ncclFuncAllReduce, ncclDevSum, ncclFloat32,
                          NCCL_ALGO_RING, NCCL_PROTO_SIMPLE, kRegMode0);
    EXPECT_GE(arSimple, 0) << "AllReduce RING SIMPLE kernel not generated";
}

} // namespace RcclUnitTesting
