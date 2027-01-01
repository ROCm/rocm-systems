/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Unit tests for rcclComputeCheapPostSendFenceOff(), the host-side decision
// for comm->cheapPostSendFenceOff, and for rcclUseCheapPostSendFence(), the
// kernel-side rule that reads it. The host value is one of three: the Simple
// post-send path issues the full __threadfence_system() (return 1, cheap fence
// OFF), the cheap signal-only fence (return 0, cheap fence ON), or the kernel
// decides per block (return 2, RCCL_POST_SEND_FENCE_GPU_SENDS). LL128 honors
// it only where FIFO stores are system scope (gfx1250) and otherwise always
// uses the full fence.
//
// Behavior under test:
//   * cheap fence is only safe when cache-bypassing builtins are available
//     (uncachedMemSupported); otherwise it must always be OFF.
//   * RCCL_CHEAP_POST_SEND_FENCE_OFF param: 0 = arch-tuned auto, 1 = force off,
//     2 = force on (override auto).
//   * auto (0) enables the cheap fence on gfx942/gfx1250; gfx950 returns
//     RCCL_POST_SEND_FENCE_GPU_SENDS (the kernel decides per block); every
//     other arch defaults to the full fence.

#include "gtest/gtest.h"
#include "rccl_common.h"
#include "rccl_ptr.h"

namespace RcclUnitTesting
{

// This TU is host code, so rccl_ptr.h takes the no-builtins arm. That is the
// arm prims_simple.h compiles when DWORDX4_INTRINSICS is OFF.
static_assert(RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS == 0,
              "host test must compile the no-builtins post-send fence rule");

// Numeric device archs (comm->cudaArch = 100*major + 10*minor).
static constexpr int kGfx942 = 940;
static constexpr int kGfx950 = 950;
static constexpr int kGfx1250 = 1250;
static constexpr int kGfx90a = 900;

// Arguments of the skip_fence rule that only RCCL_POST_SEND_FENCE_GPU_SENDS reads.
static constexpr bool kNotSendRecv = false;
static constexpr bool kGpuSends = true;

// Param values.
static constexpr int64_t kAuto = 0;
static constexpr int64_t kForceOff = 1;
static constexpr int64_t kForceOn = 2;

TEST(CheapPostSendFenceTests, UncachedMemUnsupportedAlwaysOff)
{
    // Without cache-bypass builtins the cheap fence is unsafe: always OFF (1),
    // regardless of arch or param (including the force-on override).
    for (int64_t param : {kAuto, kForceOff, kForceOn, (int64_t)3}) {
        EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx942, param, /*uncached=*/false), 1);
        EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx950, param, /*uncached=*/false), 1);
        EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx1250, param, /*uncached=*/false), 1);
    }
}

TEST(CheapPostSendFenceTests, AutoModeArchTuned)
{
    // Auto: cheap fence ON (0) for gfx942/gfx1250, per block for gfx950, OFF (1) for others.
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx942, kAuto, true), 0);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx1250, kAuto, true), 0);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx950, kAuto, true), RCCL_POST_SEND_FENCE_GPU_SENDS);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx90a, kAuto, true), 1);
}

TEST(CheapPostSendFenceTests, ForceOffOverridesEveryArch)
{
    // param == 1 forces the full fence even where auto would enable the cheap one.
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx942, kForceOff, true), 1);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx950, kForceOff, true), 1);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx1250, kForceOff, true), 1);
}

TEST(CheapPostSendFenceTests, ForceOnOverridesEveryArch)
{
    // param == 2 forces the cheap fence ON regardless of arch, and on gfx950
    // regardless of the connections.
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx942, kForceOn, true), 0);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx950, kForceOn, true), 0);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx1250, kForceOn, true), 0);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx90a, kForceOn, true), 0);
}

TEST(CheapPostSendFenceTests, OtherNonZeroParamForcesOff)
{
    // Any non-zero value other than 2 behaves like force-off (1).
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx942, /*param=*/3, true), 1);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(kGfx1250, /*param=*/-1, true), 1);
}

TEST(CheapPostSendFenceTests, UnknownArchDefaultsOff)
{
    // An unrecognized arch must default to the full fence under auto/force-off,
    // while force-on still returns ON (0).
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(/*cudaArch=*/0, kAuto, true), 1);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(/*cudaArch=*/0, kForceOff, true), 1);
    EXPECT_EQ(rcclComputeCheapPostSendFenceOff(/*cudaArch=*/0, kForceOn, true), 0);
}

// Stand-in for the ncclDevWorkColl fields rcclSimplePostSendRegisteredOrP2p reads.
// The fixture TU cannot include device.h. Dropping regUsed or netRegUsed from
// the helper fails the test below.
struct SimplePostSendRegFlags {
    int regUsed;
    int netRegUsed;
};

// RCCL_USE_CHEAP_POST_SEND_FENCE is what prims_simple.h assigns to skip_fence,
// and rcclSimplePostSendRegisteredOrP2p is the predicate it passes. Host
// compilation takes the macro's no-builtins arm (the macro is 0 outside
// __HIP_DEVICE_COMPILE__). The Gfx950 tests below call
// rcclUseCheapPostSendFence() directly to cover the builtins arm too.
TEST(CheapPostSendFenceTests, NoBuiltins_CheapFenceOn_UnregisteredCollectiveSkipsFullFence)
{
    const int off = rcclComputeCheapPostSendFenceOff(kGfx942, kAuto, true);
    EXPECT_EQ(off, 0);
    const SimplePostSendRegFlags unregistered{0, 0};
    EXPECT_FALSE(rcclSimplePostSendRegisteredOrP2p(&unregistered));
    EXPECT_TRUE(RCCL_USE_CHEAP_POST_SEND_FENCE(
        off, rcclSimplePostSendRegisteredOrP2p(&unregistered), kNotSendRecv, kGpuSends));
}

TEST(CheapPostSendFenceTests, NoBuiltins_RegisteredOrP2pKeepsFullFence)
{
    const int off = rcclComputeCheapPostSendFenceOff(kGfx942, kAuto, true);
    EXPECT_EQ(off, 0);
    const SimplePostSendRegFlags regUsed{1, 0};
    const SimplePostSendRegFlags netRegUsed{0, 1};
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrP2p<SimplePostSendRegFlags>(nullptr));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrP2p(&regUsed));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrP2p(&netRegUsed));
    EXPECT_FALSE(RCCL_USE_CHEAP_POST_SEND_FENCE(
        off, rcclSimplePostSendRegisteredOrP2p<SimplePostSendRegFlags>(nullptr), kNotSendRecv, kGpuSends));
    EXPECT_FALSE(
        RCCL_USE_CHEAP_POST_SEND_FENCE(off, rcclSimplePostSendRegisteredOrP2p(&regUsed), kNotSendRecv, kGpuSends));
    EXPECT_FALSE(
        RCCL_USE_CHEAP_POST_SEND_FENCE(off, rcclSimplePostSendRegisteredOrP2p(&netRegUsed), kNotSendRecv, kGpuSends));
}

TEST(CheapPostSendFenceTests, NoBuiltins_CheapFenceDisabled_KeepsFullFence)
{
    // gfx90a auto and an explicit force-off both leave the cheap fence disabled,
    // so skip_fence stays false even for an unregistered collective.
    const int gfx90a = rcclComputeCheapPostSendFenceOff(kGfx90a, kAuto, true);
    EXPECT_EQ(gfx90a, 1);
    const SimplePostSendRegFlags unregistered{0, 0};
    EXPECT_FALSE(RCCL_USE_CHEAP_POST_SEND_FENCE(
        gfx90a, rcclSimplePostSendRegisteredOrP2p(&unregistered), kNotSendRecv, kGpuSends));
    EXPECT_FALSE(RCCL_USE_CHEAP_POST_SEND_FENCE(
        kForceOff, rcclSimplePostSendRegisteredOrP2p(&unregistered), kNotSendRecv, kGpuSends));
}

// The gfx950 auto verdict. A reader that treats the value as a bool must take the full fence.
TEST(CheapPostSendFenceTests, GpuSendsVerdictIsFullFenceToBoolReaders)
{
    EXPECT_NE(RCCL_POST_SEND_FENCE_GPU_SENDS, RCCL_POST_SEND_FENCE_CHEAP);
    EXPECT_NE(RCCL_POST_SEND_FENCE_GPU_SENDS, RCCL_POST_SEND_FENCE_FULL);
    EXPECT_FALSE(!RCCL_POST_SEND_FENCE_GPU_SENDS);
}

// What prims_simple.h passes as registeredOrSendRecv. Unlike the no-builtins
// predicate, a collective primitive built without collWork (ring
// ReduceScatter, ring Reduce, AlltoAll pivot) counts as unregistered.
TEST(CheapPostSendFenceTests, RegisteredOrSendRecv_OnlySendRecvAndRegisteredBuffers)
{
    const SimplePostSendRegFlags unregistered{0, 0};
    const SimplePostSendRegFlags regUsed{1, 0};
    const SimplePostSendRegFlags netRegUsed{0, 1};
    const bool coll = false, sendRecv = true;
    EXPECT_FALSE(rcclSimplePostSendRegisteredOrSendRecv(coll, &unregistered));
    EXPECT_FALSE(rcclSimplePostSendRegisteredOrSendRecv<SimplePostSendRegFlags>(coll, nullptr));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrSendRecv(coll, &regUsed));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrSendRecv(coll, &netRegUsed));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrSendRecv<SimplePostSendRegFlags>(sendRecv, nullptr));
    EXPECT_TRUE(rcclSimplePostSendRegisteredOrSendRecv(sendRecv, &unregistered));
}

TEST(CheapPostSendFenceTests, Gfx950Auto_CheapOnlyForUnregisteredCollectiveOnGpuSends)
{
    const int off = rcclComputeCheapPostSendFenceOff(kGfx950, kAuto, true);
    const bool builtins = true;
    // The no-builtins predicate (third argument) is not read: a primitive without collWork passes true there.
    for (bool regOrP2p : {false, true}) {
        EXPECT_TRUE(rcclUseCheapPostSendFence(builtins, off, regOrP2p, /*registeredOrSendRecv=*/false, true));
        // A proxy or copy-engine connection in the communicator or the block.
        EXPECT_FALSE(rcclUseCheapPostSendFence(builtins, off, regOrP2p, /*registeredOrSendRecv=*/false, false));
        // Registered buffers and ncclSend/ncclRecv keep the full fence even on GPU-produced sends.
        EXPECT_FALSE(rcclUseCheapPostSendFence(builtins, off, regOrP2p, /*registeredOrSendRecv=*/true, true));
    }
}

TEST(CheapPostSendFenceTests, Gfx950Auto_NoBuiltinsKeepsFullFence)
{
    const int off = rcclComputeCheapPostSendFenceOff(kGfx950, kAuto, true);
    const SimplePostSendRegFlags unregistered{0, 0};
    EXPECT_FALSE(rcclUseCheapPostSendFence(/*haveBuiltins=*/false, off, false, false, true));
    // The macro takes this TU's no-builtins arm.
    EXPECT_FALSE(RCCL_USE_CHEAP_POST_SEND_FENCE(
        off, rcclSimplePostSendRegisteredOrP2p(&unregistered),
        rcclSimplePostSendRegisteredOrSendRecv(/*p2p=*/false, &unregistered), true));
}

TEST(CheapPostSendFenceTests, Gfx950ForceOn_IgnoresConnections)
{
    const int off = rcclComputeCheapPostSendFenceOff(kGfx950, kForceOn, true);
    const bool sendRecv = true, gpuSends = true;
    EXPECT_TRUE(rcclUseCheapPostSendFence(/*haveBuiltins=*/true, off, /*registeredOrP2p=*/true, sendRecv, !gpuSends));
    EXPECT_TRUE(rcclUseCheapPostSendFence(/*haveBuiltins=*/false, off, /*registeredOrP2p=*/false, sendRecv, !gpuSends));
    EXPECT_FALSE(rcclUseCheapPostSendFence(/*haveBuiltins=*/false, off, /*registeredOrP2p=*/true, !sendRecv, gpuSends));
}

// The cheap (0) and full (1) verdicts read neither registeredOrSendRecv nor gpuSends, with or without the builtins.
TEST(CheapPostSendFenceTests, CheapAndFullVerdictsIgnoreGpuSends)
{
    for (bool gpuSends : {false, true}) {
        for (bool sendRecv : {false, true}) {
            for (bool regOrP2p : {false, true}) {
                const int cheap = RCCL_POST_SEND_FENCE_CHEAP, full = RCCL_POST_SEND_FENCE_FULL;
                EXPECT_TRUE(rcclUseCheapPostSendFence(true, cheap, regOrP2p, sendRecv, gpuSends));
                EXPECT_EQ(rcclUseCheapPostSendFence(false, cheap, regOrP2p, sendRecv, gpuSends), !regOrP2p);
                EXPECT_FALSE(rcclUseCheapPostSendFence(true, full, regOrP2p, sendRecv, gpuSends));
                EXPECT_FALSE(rcclUseCheapPostSendFence(false, full, regOrP2p, sendRecv, gpuSends));
            }
        }
    }
}

} // namespace RcclUnitTesting
