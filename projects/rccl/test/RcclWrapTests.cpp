/*************************************************************************
 * Copyright (c) 2023 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>
#include <rccl/rccl.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "algorithms/dda/dda_init_detail.h"
#include "archinfo.h"
#include "ce_coll.h"
#include "comm.h"
#include "common/ErrCode.hpp"
#include "common/MockComm.hpp"
#include "common/ProcessIsolatedTestRunner.hpp"
#include "debug.h"
#include "device.h"
#include "enqueue.h"
#include "graph.h"
#include "graph/topo.h"
#include "mem_manager.h"
#include "net.h"
#include "plugin/nccl_tuner.h"
#include "rccl_common.h"
#include "rocmwrap.h"
#include "warp_speed_plan.h"

#include <algorithm>
#include <chrono>

namespace RcclUnitTesting
{

// Helper function to determine if P2P test should be skipped due to static
// variable state
static bool ShouldSkipP2pTest(const char* requiredEnvValue = nullptr)
{
    const char* envValue = getenv("NCCL_P2P_NET_CHUNKSIZE");

    // If a specific environment value is required, check for it
    if(requiredEnvValue != nullptr)
    {
        if(!envValue || strcmp(envValue, requiredEnvValue) != 0)
        {
            return true; // Skip if env var is not set to required value
        }
        return false; // Don't skip if env var matches required value
    }

    // For architecture logic tests, skip only if environment variable is set
    // (which would override the static variable behavior)
    // Note: We cannot directly check if static variable is RCCL_VALUE_UNSET
    // from test code, so we rely on clean environment for proper testing
    if(envValue != nullptr)
    {
        return true; // Skip if env var is set (prevents testing architecture logic)
    }

    // Environment is clean - proceed with test
    // Warning: Static variable might still be initialized from previous tests
    // For guaranteed clean state, run tests individually or restart binary
    return false; // Don't skip
}

// Helper function to determine if PXN test should be skipped due to static
// variable state
static bool ShouldSkipPxnTest(const char* requiredEnvValue = nullptr)
{
    const char* envValue = getenv("NCCL_PXN_DISABLE");

    // If a specific environment value is required, check for it
    if(requiredEnvValue != nullptr)
    {
        if(!envValue || strcmp(envValue, requiredEnvValue) != 0)
        {
            return true; // Skip if env var is not set to required value
        }
        return false; // Don't skip if env var matches required value
    }

    // For architecture logic tests, skip only if environment variable is set
    // (which would override the static variable behavior)
    if(envValue != nullptr)
    {
        return true; // Skip if env var is set (prevents testing architecture logic)
    }

    // Environment is clean - proceed with test
    return false; // Don't skip
}

// Helper function to test the static expose check
ncclResult_t testStaticExposeCheck()
{
    RCCL_STATIC_EXPOSE_CHECK();
    return ncclSuccess;
}

// CreateMockComm / CleanupMockComm moved to common/MockComm.hpp so other fixtures
// can reuse them.

// Helper function to determine if rcclSetPipelining test should be skipped
static bool ShouldSkipRcclSetPipeliningTests()
{
    const char* disable = getenv("RCCL_DISABLE_REDUCE_COPY_PIPELINING");
    // Skip the test if RCCL_DISABLE_REDUCE_COPY_PIPELINING is set
    if(disable && strcmp(disable, "0") != 0)
    {
        return true;
    }
    return false;
}

// Helper function to validate protocol string against known valid protocols
static bool isProtoStrValid(const char* envStr)
{
    if(!envStr)
        return false;
    for(int i = 0; i < NCCL_NUM_PROTOCOLS; ++i)
    {
        if(strcasecmp(envStr, ncclProtoStr[i]) == 0)
        {
            return true; // Match found
        }
    }
    return false; // No match found
}

// Helper that exercises CUCHECK with a guaranteed-to-fail HIP call
static ncclResult_t triggerCucheckFailure()
{
    CUCHECK(hipPointerGetAttribute(nullptr, HIP_POINTER_ATTRIBUTE_CONTEXT,
                                   (hipDeviceptr_t)0x1));
    return ncclSuccess;
}

// Helper function to validate algorithm string against known valid algorithms
static bool isAlgoStrValid(const char* envStr)
{
    if(!envStr)
        return false;
    for(int i = 0; i < NCCL_NUM_ALGORITHMS; ++i)
    {
        if(strcasecmp(envStr, ncclAlgoStr[i]) == 0)
        {
            return true; // Match found
        }
    }
    return false; // No match found
}

// CreateMockComm on the caller's topo, which must outlive comm, then the
// protocol-test defaults nNodes = 2 and topo->ll128Enabled.
static void InitProtocolMockComm(ncclComm_t& comm, ncclTopoSystem& topo)
{
    struct ncclTopoNode gpu{};
    CreateMockComm(comm, topo, gpu, "gfx942", /*nRanks=*/1);
    comm->nNodes             = 2; // triggers inter-node logic
    comm->topo->ll128Enabled = true;
}

TEST(Rcclwrap, RcclFuncMaxSendRecvCount)
{
    ncclResult_t staticCheckResult = testStaticExposeCheck();
#ifdef RCCL_EXPOSE_STATIC
    EXPECT_EQ(staticCheckResult, ncclSuccess);
#else
    EXPECT_EQ(staticCheckResult, ncclInvalidUsage);
#endif

    size_t       maxCount = 0;
    ncclResult_t result   = rcclFuncMaxSendRecvCount(ncclFuncAllReduce, 4, 1024, maxCount);
    EXPECT_EQ(maxCount, 1024);
    EXPECT_EQ(result, ncclSuccess);
}

TEST(Rcclwrap, RcclUpdateCollectiveProtocol_UsesLL128WhenInRange)
{
    setenv("NCCL_PROTO", "", 1); // Trigger auto selection mode
    unsetenv("NCCL_PROTO");

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    InitProtocolMockComm(comm, *topo);

    int idx = rcclGetTunableIndex(ncclFuncAllReduce);
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX]       = 512;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX]       = 1024;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX]    = 256;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX]    = 2048;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_FACTOR_IDX] = 1;

    ncclTaskColl info = {};
    // Manually populate minimal fields for info
    info.func     = ncclFuncAllReduce;
    info.protocol = NCCL_PROTO_UNDEF;

    size_t nBytes = 1024;

    rcclUpdateCollectiveProtocol(comm, nBytes, &info, nullptr);
    EXPECT_TRUE(info.protocol == NCCL_PROTO_LL128 || info.protocol == NCCL_PROTO_LL);

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclUpdateCollectiveProtocol_WarnsOnGfx942Arch)
{
    setenv("NCCL_PROTO", "", 1);
    unsetenv("NCCL_PROTO");

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    InitProtocolMockComm(comm, *topo);

    int idx = rcclGetTunableIndex(ncclFuncAllReduce);
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX]       = RCCL_LL_LIMITS_UNDEFINED;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX]       = RCCL_LL_LIMITS_UNDEFINED;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_MIN_IDX]    = RCCL_LL_LIMITS_UNDEFINED;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_MAX_IDX]    = RCCL_LL_LIMITS_UNDEFINED;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL128][RCCL_PROTOCOL_FACTOR_IDX] = RCCL_LL_LIMITS_UNDEFINED;

    ncclTaskColl info = {};
    // Manually populate minimal fields for info
    info.func     = ncclFuncAllReduce;
    info.protocol = NCCL_PROTO_UNDEF;
    size_t nBytes = 1024; // 1024 per rank for 4 ranks

    rcclUpdateCollectiveProtocol(comm, nBytes, &info, nullptr);
    EXPECT_EQ(info.protocol, NCCL_PROTO_UNDEF);

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclUpdateCollectiveProtocol_HonorsUserProtocolEnv)
{                                 // Why does this pass
                                  // if it does not
                                  // enter the else if
                                  // block
    setenv("NCCL_PROTO", "1", 1); // Simulate manual override

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    InitProtocolMockComm(comm, *topo);

    ncclTaskColl info = {};
    // Manually populate minimal fields for info
    info.func     = ncclFuncAllReduce;
    info.protocol = NCCL_PROTO_UNDEF;
    size_t nBytes = 1024; // 1024 per rank for 4 ranks

    rcclUpdateCollectiveProtocol(comm, nBytes, &info, nullptr);
    EXPECT_EQ(info.protocol, NCCL_PROTO_UNDEF);

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclUpdateCollectiveProtocol_SimpleFallbackWhenNoRanges)
{
    setenv("NCCL_PROTO", "", 1); // Trigger auto selection mode
    unsetenv("NCCL_PROTO");

    ncclComm_t comm = nullptr;
    auto       topo = std::make_unique<ncclTopoSystem>();
    InitProtocolMockComm(comm, *topo);

    int idx = rcclGetTunableIndex(ncclFuncAllReduce);
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MIN_IDX] = 512;
    comm->minMaxLLRange[idx][NCCL_PROTO_LL][RCCL_PROTOCOL_MAX_IDX] = 1024;

    // Manually populate minimal fields for info
    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;
    info.protocol     = NCCL_PROTO_UNDEF;
    size_t nBytes     = 2048; // 1024 per rank for 4 ranks

    rcclUpdateCollectiveProtocol(comm, nBytes, &info, nullptr);
    EXPECT_EQ(info.protocol, NCCL_PROTO_SIMPLE);

    CleanupMockComm(comm);
}

TEST(Rcclwrap, validHsaScratchEnvSettingTest)
{
    // When HSA_NO_SCRATCH_RECLAIM is set, it is always valid
    EXPECT_TRUE(validHsaScratchEnvSetting("1", 0, 0, "gfx950"));

    EXPECT_TRUE(validHsaScratchEnvSetting("1", 0, 0, "gfx942"));

    // When HSA_NO_SCRATCH_RECLAIM is not set, looking at hip version and firmware
    // version
    EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60443484, 24, "gfx950"));

    EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443483, 24, "gfx950"));

    EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443484, 23, "gfx950"));

    EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60443484, 177, "gfx942"));

    EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443484, 176, "gfx942"));

    EXPECT_FALSE(validHsaScratchEnvSetting(nullptr, 60443483, 177, "gfx942"));

    EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60443483, 0, "gfx000"));

    EXPECT_TRUE(validHsaScratchEnvSetting(nullptr, 60300000, 0, "gfx000"));
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_UserEnvSet)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "RcclUpdateThreadThreshold_UserEnvSet",
        []()
        {
            const char* value = getenv("NCCL_THREAD_THRESHOLDS");

            if(!value)
            {
                TEST_INFO(
                    "[Rcclwrap] Test skipped. Set environment variable "
                    "NCCL_THREAD_THRESHOLD"
                );
                GTEST_SKIP() << "[Rcclwrap] Test skipped. Set environment variable "
                                "NCCL_THREAD_THRESHOLD\n";
            }
            else
            {
                auto comm = std::make_unique<ncclComm>();
                comm->nRanks = 8;
                comm->nNodes = 4;
                memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

                ncclTaskColl info;
                info.func     = ncclFuncReduceScatter;
                info.protocol = 0;

                int threadThreshold = 5; // Any number should do, we should make
                                         // sure this number does not change
                rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

                EXPECT_EQ(threadThreshold, 5);
            }
    },
        {{"NCCL_THREAD_THRESHOLDS", "1"}}
    );
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_MinNChannelsSet)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "RcclUpdateThreadThreshold_MinNChannelsSet",
        []()
        {
            const char* value = getenv("NCCL_MIN_NCHANNELS");
            if(!value)
            {
                TEST_INFO(
                    "[Rcclwrap] Test skipped. Set environment "
                    "variable NCCL_MIN_NCHANNELS"
                );
                GTEST_SKIP() << "[Rcclwrap] Test skipped. Set environment variable "
                                "NCCL_MIN_NCHANNELS\n";
            }
            else
            {
                auto comm = std::make_unique<ncclComm>();
                ncclTaskColl info{};
                int          threadThreshold = 5;

                comm->nRanks   = 4;
                comm->nNodes   = 4;
                info.func     = ncclFuncAllGather;
                info.protocol = 0;
                memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

                rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

                EXPECT_EQ(threadThreshold, 5);
            }
    },
        {{"NCCL_MIN_NCHANNELS", "1"}}
    );
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_MaxChannelsSet)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "RcclUpdateThreadThreshold_MaxChannelsSet",
        []()
        {
            const char* value = getenv("NCCL_MAX_NCHANNELS");
            if(!value)
            {
                TEST_INFO(
                    "[Rcclwrap] Test skipped. Set environment "
                    "variable NCCL_MAX_NCHANNELS"
                );
                GTEST_SKIP() << "[Rcclwrap] Test skipped. Set environment variable "
                                "NCCL_MAX_NCHANNELS\n";
            }
            else
            {
                auto comm = std::make_unique<ncclComm>();
                ncclTaskColl info{};
                int          threadThreshold = 5;

                comm->nRanks   = 4;
                comm->nNodes   = 4;
                info.func     = ncclFuncAllGather;
                info.protocol = 0;
                memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

                rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

                EXPECT_EQ(threadThreshold, 5);
            }
    },
        {{"NCCL_MAX_NCHANNELS", "1"}}
    );
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_NoEnv_nNodesLessThan2)
{
    auto comm = std::make_unique<ncclComm>();
    ncclTaskColl info{};
    int          threadThreshold = 5;

    comm->nRanks   = 4;
    comm->nNodes   = 1; // less than 2
    info.func     = ncclFuncReduceScatter;
    info.protocol = 0;
    memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

    rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

    EXPECT_EQ(threadThreshold, 5); // no change
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_NoEnv_FuncUnsupported)
{
    auto comm = std::make_unique<ncclComm>();
    ncclTaskColl info{};
    int          threadThreshold = 5;

    comm->nRanks   = 4;
    comm->nNodes   = 2;
    info.func     = ncclFuncAllReduce; // unsupported func
    info.protocol = 0;
    memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

    rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

    EXPECT_EQ(threadThreshold, 5);
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_NoEnv_UpdateOccurs)
{
    auto comm = std::make_unique<ncclComm>();
    ncclTaskColl info{};
    int          threadThreshold = 5;

    comm->nRanks   = 4;
    comm->nNodes   = 2;
    info.func     = ncclFuncReduceScatter;
    info.protocol = 0;
    memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

    int idx = rcclGetTunableIndex(info.func);
    comm->minMaxLLRange[idx][info.protocol][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX] = 10;

    rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

    EXPECT_EQ(threadThreshold, 40); // 10 * 4
}

TEST(Rcclwrap, RcclUpdateThreadThreshold_NoEnv_ThresholdUndefined)
{
    auto comm = std::make_unique<ncclComm>();
    ncclTaskColl info{};
    int          threadThreshold = 5;

    comm->nRanks   = 4;
    comm->nNodes   = 3;
    info.func     = ncclFuncAllGather;
    info.protocol = 0;
    memset(comm->minMaxLLRange, 0, sizeof(comm->minMaxLLRange));

    int idx = rcclGetTunableIndex(info.func);
    comm->minMaxLLRange[idx][info.protocol][RCCL_PROTOCOL_THREAD_THRESHOLD_IDX]
        = RCCL_LL_LIMITS_UNDEFINED;

    rcclUpdateThreadThreshold(comm.get(), 0, &info, threadThreshold);

    EXPECT_EQ(threadThreshold, 5);
}

TEST(Rcclwrap, RcclSetPipelining_Invalid_DType)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // Skip the test if pipelining has been enabled for all data types
    // (RCCL_PIPELINE_ALL_DATA_TYPES=1)
    const char* allowAllDTypes = getenv("RCCL_PIPELINE_ALL_DATA_TYPES");
    if(allowAllDTypes && strcmp(allowAllDTypes, "0") != 0)
    {
        GTEST_SKIP() << "Skipping test: RCCL_PIPELINE_ALL_DATA_TYPES environment "
                        "variable is set. Unset this variable to enable pipelining "
                        "only for bf16 data type.";
    }

    // Pipeline should not be set for non-bf16 datatypes, unless
    // rcclParamPipelineAllDTypes() returns true
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", 8);
    comm->nNodes = 2; // Multi node

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;
    info.datatype     = ncclFloat32;

    size_t nBytes = 16 * 1024 * 1024; // 16MB
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 0) << "Non-bf16 should not set pipeline by default";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclSetPipelining_GFX950_SingleNode_Disable)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // For single-node, pipeline remains 0
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", 8);
    comm->nNodes = 1; // Single node

    ncclTaskColl info = {};
    // In rcclSetPipelining(), ncclFuncAllReduce, ncclFuncReduceScatter, and
    // ncclFuncReduce share the same case body. Testing any one of them is
    // sufficient to validate that code path.
    info.func     = ncclFuncAllReduce;
    info.datatype = ncclBfloat16;

    size_t nBytes = 16 * 1024 * 1024; // 16MB
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 0) << "gfx950 single-node should not enable pipelining";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclSetPipelining_GFX942_SingleNode_AllReduce_Enable)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // For single-node, pipeline is set to 1 for AllReduce with bf16
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", 8);
    comm->nNodes = 1; // Single node

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;
    info.datatype     = ncclBfloat16;

    size_t nBytes = 16 * 1024 * 1024; // 16MB
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 1) << "gfx942 single-node AllReduce bf16 should enable pipelining";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclSetPipelining_GFX942_MultiNode_AllReduce_Enable)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // For multi-node AllReduce with bf16, pipelining is enabled if
    // nBytes <= 512MB * 2^(log2(nNodes)-1)
    // Testing with nNodes = 4  => threshold = 512MB * 2^(2-1) = 1GB
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", 8);
    comm->nNodes = 4;

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;
    info.datatype     = ncclBfloat16;

    size_t nBytes = (1ULL << 30); // 1GB, exactly at threshold
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 1) << "gfx942 4-node AllReduce at threshold should enable pipelining";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclSetPipelining_GFX942_MultiNode_AllReduce_Disable)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // When nBytes is just above the threshold, pipelining should be disabled
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", 8);
    comm->nNodes = 4;

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;
    info.datatype     = ncclBfloat16;

    size_t nBytes = (1ULL << 30) + 1024; // 1GB + 1KB, just above threshold
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 0)
        << "gfx942 4-node AllReduce above threshold should disable pipelining";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclSetPipelining_GFX942_Enable)
{
    // Skip the test if pipelining has been disabled
    // (RCCL_DISABLE_REDUCE_COPY_PIPELINING=1)
    if(ShouldSkipRcclSetPipeliningTests())
    {
        GTEST_SKIP() << "Skipping test: RCCL_DISABLE_REDUCE_COPY_PIPELINING environment "
                        "variable is set. Unset this variable to enable pipelining.";
    }

    // ReduceScatter & Reduce should enable pipelining regardless of no. of nodes
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", 8);
    comm->nNodes = 8;

    ncclTaskColl info = {};
    // In rcclSetPipelining(), ncclFuncReduceScatter, and
    // ncclFuncReduce share the same case body. Testing any one of them is
    // sufficient to validate that code path.
    info.func     = ncclFuncReduceScatter;
    info.datatype = ncclBfloat16;

    size_t nBytes = 16 * 1024 * 1024; // 16MB
    rcclSetPipelining(comm, nBytes, &info);

    EXPECT_EQ(info.pipeline, 1) << "gfx942 ReduceScatter and Reduce should enable "
                                   "pipelining with single or multi-node";

    CleanupMockComm(comm);
}

TEST(Rcclwrap, RcclOverrideProtocol_NoOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_NoOverride",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      ncclResult_t result = rcclOverrideProtocol(ncclProtoStr, table, &info);

      EXPECT_EQ(result, ncclSuccess)
        << "Expected ncclSuccess when RCCL_OVERRIDE_PROTO is unset, indicating "
           "no override should be applied.";
    },
    {}
  );
}

TEST(Rcclwrap, RcclOverrideProtocol_UnsupportedOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_UnsupportedOverride",
    []() {
      // Mark all combinations as unsupported for the purpose of this test.
      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = NCCL_ALGO_PROTO_IGNORE;

      ncclTaskColl info;
      info.func         = ncclFuncReduceScatter;
      info.datatype     = ncclBfloat16;
      info.algorithm    = NCCL_ALGO_RING;

      ncclResult_t result = rcclOverrideProtocol(ncclProtoStr, table, &info);

      EXPECT_EQ(result, ncclInternalError)
        << "Expected ncclInternalError when the override protocol is valid, but "
           "not enabled for the selected algorithm.";
    },
    {{"RCCL_OVERRIDE_PROTO", "Simple"}}
  );
}

TEST(Rcclwrap, RcclOverrideProtocol_ValidOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_ValidOverride",
    []() {
      const char* protoOverrideEnv = getenv("RCCL_OVERRIDE_PROTO");
      ASSERT_NE(protoOverrideEnv, nullptr) << "RCCL_OVERRIDE_PROTO should be set";

      // Get the index of the protocol from the string for later comparison
      int          protoIndex = NCCL_PROTO_UNDEF;
      ncclResult_t idxResult
        = rcclGetAlgoProtoIndex(protoOverrideEnv, ncclProtoStr, NCCL_NUM_PROTOCOLS, protoIndex);
      ASSERT_EQ(idxResult, ncclSuccess) << "Failed to get protocol index from string";

      // Mark all combinations as valid for the purpose of this test.
      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = 0.0;

      ncclTaskColl info;
      info.func         = ncclFuncAllReduce;
      info.datatype     = ncclBfloat16;
      info.algorithm    = NCCL_ALGO_RING;
      info.protocol     = NCCL_PROTO_UNDEF;

      ncclResult_t result = rcclOverrideProtocol(ncclProtoStr, table, &info);

      EXPECT_EQ(result, ncclSuccess) << "Expected ncclSuccess when override is applied successfully.";
      EXPECT_EQ(info.protocol, protoIndex) << "Protocol index should match the "
                                              "override value from environment.";
    },
    {{"RCCL_OVERRIDE_PROTO", "Simple"}}
  );
}

TEST(Rcclwrap, RcclOverrideProtocol_ValidOverridePersists)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_ValidOverridePersists",
    []() {
      const char* protoOverrideEnv = getenv("RCCL_OVERRIDE_PROTO");
      ASSERT_NE(protoOverrideEnv, nullptr) << "RCCL_OVERRIDE_PROTO should be set";

      // Get the index of the protocol from the string for later comparison
      int          protoIndex = NCCL_PROTO_UNDEF;
      ncclResult_t idxResult
        = rcclGetAlgoProtoIndex(protoOverrideEnv, ncclProtoStr, NCCL_NUM_PROTOCOLS, protoIndex);
      ASSERT_EQ(idxResult, ncclSuccess) << "Failed to get protocol index from string";

      // Mark all combinations as valid for the purpose of this test.
      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = 0.0;

      ncclTaskColl info;
      info.func         = ncclFuncAllReduce;
      info.datatype     = ncclFloat16;
      info.algorithm    = NCCL_ALGO_RING;
      info.protocol     = NCCL_PROTO_UNDEF;

      // First call
      ncclResult_t result1 = rcclOverrideProtocol(ncclProtoStr, table, &info);
      EXPECT_EQ(result1, ncclSuccess)
        << "Expected rcclOverrideProtocol to succeed with valid override";
      EXPECT_EQ(info.protocol, protoIndex) << "Expected protocol to match override after first call";

      // Second call
      ncclResult_t result2 = rcclOverrideProtocol(ncclProtoStr, table, &info);
      EXPECT_EQ(result2, ncclSuccess)
        << "Expected rcclOverrideProtocol to succeed again on second call";
      EXPECT_EQ(info.protocol, protoIndex) << "Expected protocol to match override after second call";
    },
    {{"RCCL_OVERRIDE_PROTO", "Simple"}}
  );
}

TEST(Rcclwrap, RcclOverrideProtocol_InvalidProtocol)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_InvalidProtocol",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      ncclResult_t result = rcclOverrideProtocol(ncclProtoStr, table, &info);

      EXPECT_EQ(result, ncclInvalidUsage) << "Expected ncclInvalidUsage when the "
                                             "override protocol is invalid.";
    },
    {{"RCCL_OVERRIDE_PROTO", "InvalidProtocol"}}
  );
}

TEST(Rcclwrap, RcclOverrideProtocol_InvalidOverridePersists)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideProtocol_InvalidOverridePersists",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      // First call should fail due to invalid proto string
      ncclResult_t result1 = rcclOverrideProtocol(ncclProtoStr, table, &info);
      EXPECT_EQ(result1, ncclInvalidUsage) << "Expected rcclOverrideProtocol to fail with invalid "
                                              "RCCL_OVERRIDE_PROTO.";

      // Second call should still fail because the static variable disables further
      // overrides
      ncclResult_t result2 = rcclOverrideProtocol(ncclProtoStr, table, &info);
      EXPECT_EQ(result2, ncclInvalidUsage)
        << "Expected rcclOverrideProtocol to continue returning failure after "
           "invalid proto was set.";
    },
    {{"RCCL_OVERRIDE_PROTO", "InvalidProtocol"}}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_NoOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_NoOverride",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      ncclResult_t result = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);

      // Since no override is set, it should return success and do nothing
      EXPECT_EQ(result, ncclSuccess)
        << "Expected ncclSuccess when RCCL_OVERRIDE_ALGO is unset, indicating no "
           "override should be applied.";
    },
    {}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_UnsupportedOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_UnsupportedOverride",
    []() {
      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = NCCL_ALGO_PROTO_IGNORE;

      ncclTaskColl info;
      info.func         = ncclFuncReduceScatter;
      info.datatype     = ncclBfloat16;
      info.protocol     = NCCL_PROTO_SIMPLE;

      ncclResult_t result = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);

      EXPECT_EQ(result, ncclInternalError)
        << "Expected ncclInternalError when the override algorithm is valid, but "
           "not enabled for the selected protocol.";
    },
    {{"RCCL_OVERRIDE_ALGO", "Ring"}}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_ValidOverride)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_ValidOverride",
    []() {
      const char* algoOverrideEnv = getenv("RCCL_OVERRIDE_ALGO");
      ASSERT_NE(algoOverrideEnv, nullptr) << "RCCL_OVERRIDE_ALGO should be set";

      // Get the index of the algorithm from the string for later comparison
      int          algoIndex = NCCL_ALGO_UNDEF;
      ncclResult_t idxResult
        = rcclGetAlgoProtoIndex(algoOverrideEnv, ncclAlgoStr, NCCL_NUM_ALGORITHMS, algoIndex);
      ASSERT_EQ(idxResult, ncclSuccess) << "Failed to get algorithm index from string";

      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      // Mark all combinations as valid for the purpose of this test.
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = 0.0;

      ncclTaskColl info;
      info.func         = ncclFuncAllReduce;
      info.datatype     = ncclBfloat16;
      info.protocol     = NCCL_PROTO_SIMPLE;
      info.algorithm    = NCCL_ALGO_UNDEF;

      ncclResult_t result = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);

      EXPECT_EQ(result, ncclSuccess) << "Expected ncclSuccess when override is applied successfully.";
      EXPECT_EQ(info.algorithm, algoIndex)
        << "Algorithm index should match the override value from environment.";
    },
    {{"RCCL_OVERRIDE_ALGO", "Ring"}}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_ValidOverridePersists)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_ValidOverridePersists",
    []() {
      const char* algoOverrideEnv = getenv("RCCL_OVERRIDE_ALGO");
      ASSERT_NE(algoOverrideEnv, nullptr) << "RCCL_OVERRIDE_ALGO should be set";

      // Get the index of the algorithm from the string for later comparison
      int          algoIndex = NCCL_ALGO_UNDEF;
      ncclResult_t idxResult
        = rcclGetAlgoProtoIndex(algoOverrideEnv, ncclAlgoStr, NCCL_NUM_ALGORITHMS, algoIndex);
      ASSERT_EQ(idxResult, ncclSuccess) << "Failed to get algorithm index from string";

      // Mark all combinations as valid for the purpose of this test.
      float table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
          table[a][p] = 0.0;

      ncclTaskColl info;
      info.func         = ncclFuncAllReduce;
      info.datatype     = ncclFloat16;
      info.protocol     = NCCL_PROTO_SIMPLE;
      info.algorithm    = NCCL_ALGO_UNDEF;

      // First call
      ncclResult_t result1 = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);
      EXPECT_EQ(result1, ncclSuccess)
        << "Expected rcclOverrideAlgorithm to succeed with valid override.";
      EXPECT_EQ(info.algorithm, algoIndex)
        << "Expected algorithm to match override after first call.";

      // Second call
      ncclResult_t result2 = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);
      EXPECT_EQ(result2, ncclSuccess)
        << "Expected rcclOverrideAlgorithm to succeed again on second call.";
      EXPECT_EQ(info.algorithm, algoIndex)
        << "Expected algorithm to match override after second call.";
    },
    {{"RCCL_OVERRIDE_ALGO", "Ring"}}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_InvalidAlgorithm)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_InvalidAlgorithm",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      ncclResult_t result = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);

      EXPECT_EQ(result, ncclInvalidUsage)
        << "Expected ncclInvalidUsage when the override algorithm is invalid.";
    },
    {{"RCCL_OVERRIDE_ALGO", "InvalidAlgorithm"}}
  );
}

TEST(Rcclwrap, RcclOverrideAlgorithm_InvalidOverridePersists)
{
  RUN_ISOLATED_TEST_WITH_ENV("RcclOverrideAlgorithm_InvalidOverridePersists",
    []() {
      float        table[NCCL_NUM_ALGORITHMS][NCCL_NUM_PROTOCOLS];
      ncclTaskColl info;

      // First call should fail due to invalid algo string (and set the static flag)
      ncclResult_t result1 = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);
      EXPECT_EQ(result1, ncclInvalidUsage) << "Expected rcclOverrideAlgorithm to fail with invalid "
                                              "RCCL_OVERRIDE_ALGO.";

      // Second call should also fail due to static validInput=false
      ncclResult_t result2 = rcclOverrideAlgorithm(ncclAlgoStr, table, &info);
      EXPECT_EQ(result2, ncclInvalidUsage)
        << "Expected rcclOverrideAlgorithm to continue returning failure after "
           "invalid algo was set.";
    },
    {{"RCCL_OVERRIDE_ALGO", "InvalidAlgorithm"}}
  );
}

TEST(Rcclwrap, AllrcclSetP2pNetChunkSizeTests)
{
    TEST_INFO(
        "=== Starting Process-Isolated rcclSetP2pNetChunkSize "
        "Tests Execution ==="
    );

    // Define test case structure
    struct P2PChunkSizeTestCase
    {
        std::string                                  name;
        std::string                                  arch;
        int                                          ranks;
        int                                          expectedChunkSize;
        std::unordered_map<std::string, std::string> extraEnv;
    };

    // Define all test cases
    std::vector<P2PChunkSizeTestCase> testCases = {
        // GFX942 tests
        {      "GFX942_LargeRanks_Isolated","gfx942",  128,1 << 19,                                                                  {}                                                            },
        {  "GFX942_BoundaryRank64_Isolated", "gfx942",   64,            1 << 19,                                                                  {}},
        {  "GFX942_BoundaryRank63_Isolated", "gfx942",   63,            1 << 17,                                                                  {}},

        // GFX950 tests
        {      "GFX950_SmallRanks_Isolated", "gfx950",    8,            1 << 17,                                                                  {}},
        {     "GFX950_MediumRanks_Isolated", "gfx950",   24,            1 << 18,                                                                  {}},
        {      "GFX950_LargeRanks_Isolated", "gfx950",   64,            1 << 19,                                                                  {}},
        {  "GFX950_BoundaryRank16_Isolated", "gfx950",   16,            1 << 18,                                                                  {}},
        {  "GFX950_BoundaryRank15_Isolated", "gfx950",   15,            1 << 17,                                                                  {}},
        {  "GFX950_BoundaryRank32_Isolated", "gfx950",   32,            1 << 19,                                                                  {}},
        {  "GFX950_BoundaryRank31_Isolated", "gfx950",   31,            1 << 18,                                                                  {}},

        // Unsupported architectures
        { "UnsupportedArch_GFX908_Isolated", "gfx908",   32, RCCL_VALUE_INVALID,                                                                  {}},
        { "UnsupportedArch_GFX90A_Isolated", "gfx90a",   32, RCCL_VALUE_INVALID,                                                                  {}},

        // Edge cases
        {        "EmptyArchString_Isolated",       "",   32, RCCL_VALUE_INVALID,                                                                  {}},
        {       "PartialArchMatch_Isolated",  "gfx94",   32, RCCL_VALUE_INVALID,                                                                  {}},
        {       "ZeroRanks_GFX942_Isolated", "gfx942",    0,            1 << 17,                                                                  {}},
        {       "ZeroRanks_GFX950_Isolated", "gfx950",    0,            1 << 17,                                                                  {}},
        { "LargeRankValues_GFX950_Isolated", "gfx950", 1000,            1 << 19,                                                                  {}},
        {    "CaseInsensitiveArch_Isolated", "GFX942",   32, RCCL_VALUE_INVALID,                                                                  {}},

        // Environment variable test
        {"WithEnvironmentVariable_Isolated",
         "gfx942",   32,
         RCCL_VALUE_UNSET, {{"NCCL_P2P_NET_CHUNKSIZE", "123456"}, {"NCCL_MAX_NCHANNELS", "1"}}                                                      }
    };

    // Base environment for all tests
    std::unordered_map<std::string, std::string> baseEnv = {
        {       "NCCL_DEBUG", "TRACE"},
        {"NCCL_DEBUG_SUBSYS",   "ALL"}
    };

    // Register all tests using a loop
    for(const auto& tc : testCases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    ncclComm_t            mockComm = nullptr;
                    auto                  mockTopo = std::make_unique<ncclTopoSystem>();
                    struct ncclTopoNode   mockGpuNode;
                    CreateMockComm(mockComm, *mockTopo, mockGpuNode, tc.arch.c_str(), tc.ranks);

                    int chunkSize = RCCL_VALUE_UNSET;
                    rcclSetP2pNetChunkSize(mockComm, chunkSize);

                    // Special handling for environment variable test
                    if(tc.name == "WithEnvironmentVariable_Isolated")
                    {
                        const char* envValue = getenv("NCCL_P2P_NET_CHUNKSIZE");
                        EXPECT_STREQ(envValue, "123456")
                            << "Environment variable should be set to 123456";
                        EXPECT_NE(chunkSize, RCCL_VALUE_UNSET)
                            << "Environment variable should override default logic";
                    }
                    else
                    {
                        EXPECT_EQ(chunkSize, tc.expectedChunkSize)
                            << "Failed for " << tc.arch << " with " << tc.ranks << " ranks";
                    }

                    CleanupMockComm(mockComm);
                }
            )
                .withEnvironment(
                    [&tc, &baseEnv]()
                    {
                        auto env = baseEnv;
                        env.insert(tc.extraEnv.begin(), tc.extraEnv.end());
                        return env;
                    }()
                )
                .withTimeout(std::chrono::seconds(60))
                .withNumGpus(0)
        );
    }

    // Configure execution options
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false; // Continue running all tests
    options.verboseLogging     = true;

    // Execute all tests
    bool allTestsPassed = ProcessIsolatedTestRunner::executeAllTests(options);

    // Verify that all tests passed
    EXPECT_TRUE(allTestsPassed) << "One or more process-isolated GFX tests failed";

    TEST_INFO(
        "=== Process-Isolated rcclSetP2pNetChunkSize Tests "
        "Execution Completed ==="
    );
}

TEST(Rcclwrap, AllPxnTests)
{
    // Define test case structure
    struct PxnTestCase
    {
        std::string                                  name;
        std::string                                  arch;
        int                                          ranks;
        int                                          expectedPxnDisable;
        std::unordered_map<std::string, std::string> extraEnv;
        bool shouldSkipCheck; // For tests with environment variable set
    };

    // Define all test cases
    std::vector<PxnTestCase> testCases = {
        // GFX942 tests
        {      "PXN_GFX942_SmallRanks_Isolated","gfx942",  32,   1,                          {},true                                                                                                                },
        {      "PXN_GFX942_LargeRanks_Isolated", "gfx942", 128,                  0,                          {}, true},
        {  "PXN_GFX942_BoundaryRank64_Isolated", "gfx942",  64,                  0,                          {}, true},
        {  "PXN_GFX942_BoundaryRank63_Isolated", "gfx942",  63,                  1,                          {}, true},

        // GFX950 tests
        {      "PXN_GFX950_SmallRanks_Isolated", "gfx950",   8,                  1,                          {}, true},
        {      "PXN_GFX950_LargeRanks_Isolated", "gfx950",  64,                  0,                          {}, true},
        {  "PXN_GFX950_BoundaryRank32_Isolated", "gfx950",  32,                  0,                          {}, true},
        {  "PXN_GFX950_BoundaryRank31_Isolated", "gfx950",  31,                  1,                          {}, true},

        // Unsupported architecture
        { "PXN_UnsupportedArch_GFX908_Isolated", "gfx908",  32, RCCL_VALUE_INVALID,                          {}, true},

        // Environment variable test (no skip check needed)
        {"PXN_WithEnvironmentVariable_Isolated",
         "gfx942",  32,
         RCCL_VALUE_INVALID, {{"NCCL_PXN_DISABLE", "1"}},
         false                                                                                                       }
    };

    // Base environment for all tests
    std::unordered_map<std::string, std::string> baseEnv = {
        {       "NCCL_DEBUG", "TRACE"},
        {"NCCL_DEBUG_SUBSYS",   "ALL"}
    };

    // Register all tests using a loop
    for(const auto& tc : testCases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    // Check if we should skip this test due to environment variable being
                    // set
                    if(tc.shouldSkipCheck && ShouldSkipPxnTest())
                    {
                        GTEST_SKIP()
                            << "Skipping " << tc.name << " due to environment variable being set";
                        return;
                    }

                    TEST_INFO(
                        "Testing rcclSetPxn for %s with %d ranks",
                        tc.arch.c_str(),
                        tc.ranks
                    );

                    ncclComm_t            mockComm = nullptr;
                    auto                  mockTopo = std::make_unique<ncclTopoSystem>();
                    struct ncclTopoNode   mockGpuNode;
                    CreateMockComm(mockComm, *mockTopo, mockGpuNode, tc.arch.c_str(), tc.ranks);

                    int pxnDisable = RCCL_VALUE_UNSET;
                    rcclSetPxn(mockComm, pxnDisable);

                    EXPECT_EQ(pxnDisable, tc.expectedPxnDisable)
                        << "Failed for " << tc.arch << " with " << tc.ranks << " ranks";

                    TEST_INFO(
                        "%s test completed - pxnDisable: %d",
                        tc.name.c_str(),
                        pxnDisable
                    );
                    CleanupMockComm(mockComm);
                }
            )
                .withEnvironment(
                    [&tc, &baseEnv]()
                    {
                        auto env = baseEnv;
                        env.insert(tc.extraEnv.begin(), tc.extraEnv.end());
                        return env;
                    }()
                )
                .withNumGpus(0)
        );
    }

    // Configure execution options for sequential execution with stop on first
    // failure
    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = true;
    options.verboseLogging     = true;

    // Execute all registered tests
    bool allTestsPassed = ProcessIsolatedTestRunner::executeAllTests(options);

    EXPECT_TRUE(allTestsPassed) << "One or more PXN process-isolated tests failed";
}

TEST(Rcclwrap, CucheckMacro_CheckStickyHipErrorOnFailure)
{
    hipError_t hipErr = hipSetDevice(0);
    if(hipErr != hipSuccess)
    {
        GTEST_SKIP() << "No GPU available";
    }

    // Clear any pre-existing sticky error so we start clean
    (void)hipGetLastError();

    // Force a HIP failure through CUCHECK using an invalid device pointer (0x1)
    ncclResult_t ret = triggerCucheckFailure();

    EXPECT_EQ(ncclUnhandledCudaError, ret)
        << "CUCHECK should return ncclUnhandledCudaError on failure";
    EXPECT_EQ(hipSuccess, hipGetLastError())
        << "CUCHECK must clear sticky HIP error after failure";
}

TEST(Rcclwrap, CucheckgotoMacro_CheckStickyHipErrorOnFailure)
{
    hipError_t hipErr = hipSetDevice(0);
    if(hipErr != hipSuccess)
    {
        GTEST_SKIP() << "No GPU available";
    }

    // Clear any pre-existing sticky error so we start clean
    (void)hipGetLastError();

    // Force a HIP failure through CUCHECKGOTO using an invalid device pointer (0x1)
    ncclResult_t ret = ncclSuccess;
    CUCHECKGOTO(hipPointerGetAttribute(nullptr, HIP_POINTER_ATTRIBUTE_CONTEXT,
                                       (hipDeviceptr_t)0x1),
                ret, check_sticky);

check_sticky:
    EXPECT_EQ(ncclUnhandledCudaError, ret)
        << "CUCHECKGOTO should set result to ncclUnhandledCudaError on failure";
    EXPECT_EQ(hipSuccess, hipGetLastError())
        << "CUCHECKGOTO must clear sticky HIP error after failure";
}

TEST(Rcclwrap, RcclUseAllGatherDirectNodeCountTests)
{
    TEST_INFO("=== Starting Process-Isolated rcclUseAllGatherDirect Node Count Tests ===");

    // Test case structure for AllGather Direct node-count gating tests
    struct AGDirectNodeCountTestCase
    {
        std::string                                  name;
        std::string                                  arch;
        int                                          nRanks;
        int                                          nNodes;
        bool                                         requiresAinic; // Skip if AINIC not present
        std::unordered_map<std::string, std::string> extraEnv;
    };

    std::vector<AGDirectNodeCountTestCase> testCases = {
        // nNodes > 32: must return false for any NIC type (hardware-independent)
        {
            "AGDirect_Disabled_nNodes33",
            "gfx942",
            128, // >= 64 ranks so PXN is enabled for gfx942
            33,  // > 32 nodes
            false,
            {}
        },
        // nNodes > 16 with AINIC: must return false (skipped when AINIC hardware absent)
        {
            "AGDirect_Disabled_AINIC_nNodes17",
            "gfx942",
            128, // >= 64 ranks so PXN is enabled for gfx942
            17,  // > 16 nodes
            true,
            {}
        },
    };

    // Base environment: clean state, no env vars that would short-circuit earlier checks
    std::unordered_map<std::string, std::string> baseEnv = {
        {       "NCCL_DEBUG", "TRACE"},
        {"NCCL_DEBUG_SUBSYS",   "ALL"}
    };

    for(const auto& tc : testCases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    // Skip AINIC tests when AINIC hardware is not present, since
                    // rcclUseAinic() relies on hardware detection and cannot be
                    // forced in a test environment without actual AINIC NICs.
                    if(tc.requiresAinic && !rcclUseAinic())
                    {
                        GTEST_SKIP() << "Skipping " << tc.name
                                     << ": AINIC hardware not present";
                        return;
                    }

                    ncclComm_t            mockComm = nullptr;
                    auto                  mockTopo = std::make_unique<ncclTopoSystem>();
                    struct ncclTopoNode   mockGpuNode;
                    CreateMockComm(mockComm, *mockTopo, mockGpuNode, tc.arch.c_str(), tc.nRanks);
                    mockComm->nNodes = tc.nNodes;

                    // Use a message size that passes the threshold check so only
                    // the node-count guards are responsible for any false return.
                    size_t msgSize = 8388608; // 8 MiB

                    bool result = rcclUseAllGatherDirect(mockComm, msgSize);

                    EXPECT_FALSE(result)
                        << "Expected rcclUseAllGatherDirect to return false for "
                        << tc.arch << " with nNodes=" << tc.nNodes;

                    CleanupMockComm(mockComm);
                }
            )
                .withEnvironment(
                    [&tc, &baseEnv]()
                    {
                        auto env = baseEnv;
                        env.insert(tc.extraEnv.begin(), tc.extraEnv.end());
                        return env;
                    }()
                )
                .withTimeout(std::chrono::seconds(60))
                .withNumGpus(0)
        );
    }

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    bool allTestsPassed = ProcessIsolatedTestRunner::executeAllTests(options);

    EXPECT_TRUE(allTestsPassed) << "One or more AllGather Direct node count tests failed";

    TEST_INFO("=== Process-Isolated rcclUseAllGatherDirect Node Count Tests Completed ===");
}

TEST(Rcclwrap, RcclUseHierarchicalAllGatherTests)
{
    TEST_INFO("=== Starting Process-Isolated rcclUseHierarchicalAllGather Tests ===");
    struct HierAGCase
    {
        std::string                                  name;
        int                                          nNodes;
        bool                                         hierCommsInit;
        size_t                                       msgSize;
        bool                                         expected;
        std::unordered_map<std::string, std::string> extraEnv;
    };

    const size_t HALF = HIERARCHICAL_TEMP_BUFFER_SIZE / 2;
    const size_t QUARTER = HIERARCHICAL_TEMP_BUFFER_SIZE / 4;
    const size_t FULL = HIERARCHICAL_TEMP_BUFFER_SIZE;

    std::vector<HierAGCase> testCases = {
        // nNodes < 8 --> disabled
        {"LessThan8Nodes",               4,  true,  1ULL << 20,  false, {}},
        // sub-comms not initialized --> disabled
        {"CommsNotInitialized",          16, false, 1ULL << 20,  false, {}},
        // 8-15 nodes --> limit is 32MB
        {"Enabled_8Nodes_AtQuarter",     8,  true,  QUARTER,     true,  {}},
        {"Disabled_8Nodes_AboveQuarter", 8,  true,  QUARTER + 1, false, {}},
        {"Enabled_15Nodes_AtQuarter",    15, true,  QUARTER,     true,  {}},
        {"Disabled_15Nodes_AtHalf",      15, true,  HALF,        false, {}},
        // 16-31 nodes --> limit is 64MB
        {"Enabled_16Nodes_AtHalf",       16, true,  HALF,        true,  {}},
        {"Disabled_16Nodes_AboveHalf",   16, true,  HALF + 1,    false, {}},
        {"Enabled_31Nodes_AtHalf",       31, true,  HALF,        true,  {}},
        {"Disabled_31Nodes_AtFull",      31, true,  FULL,        false, {}},
        // 32+ nodes --> limit is 128MB
        {"Enabled_32Nodes_AtHalf",       32, true,  HALF,        true,  {}},
        {"Enabled_32Nodes_AtFull",       32, true,  FULL,        true,  {}},
        {"Disabled_32Nodes_AboveFull",   32, true,  FULL + 1,    false, {}},
        {"Enabled_64Nodes_AtFull",       64, true,  FULL,        true,  {}},
        // env var forces off --> disabled
        {"DisabledByEnvVar",             16, true,  1ULL << 20,  false, {{"RCCL_HIERARCHICAL_ALLGATHER", "0"}}},
        // Per-rank floor, default 16 B; CreateMockComm sets nRanks = 8 * nNodes.
        // PyTorch DDP's startup AllGather of one int64 stays off at any job size.
        {"Bootstrap_8Nodes_8BPerRank",       8,  true, 8ULL * 64,        false, {}},
        {"Bootstrap_16Nodes_8BPerRank",      16, true, 8ULL * 128,       false, {}},
        {"Bootstrap_32Nodes_8BPerRank",      32, true, 8ULL * 256,       false, {}},
        {"Enabled_32Nodes_At16BPerRank",     32, true, 16ULL * 256,      true,  {}},
        {"Disabled_32Nodes_Under16BPerRank", 32, true, 16ULL * 256 - 1,  false, {}},
        {"MinBytesPerRankZeroRemovesFloor",  16, true, 8ULL * 128,       true,
         {{"RCCL_HIERARCHICAL_ALLGATHER_MIN_BYTES_PER_RANK", "0"}}},
    };

    // Base environment shared by every case
    std::unordered_map<std::string, std::string> baseEnv = {
        {       "NCCL_DEBUG", "TRACE"},
        {"NCCL_DEBUG_SUBSYS",   "ALL"}
    };

    for(const auto& tc : testCases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    ncclComm_t            mockComm = nullptr;
                    auto                  mockTopo = std::make_unique<ncclTopoSystem>();
                    struct ncclTopoNode   mockGpu;
                    CreateMockComm(mockComm,
                                   *mockTopo,
                                   mockGpu,
                                   "gfx942",
                                   /*nRanks=*/8 * tc.nNodes);
                    mockComm->nNodes                       = tc.nNodes;
                    mockComm->hierarchicalCommsInitialized = tc.hierCommsInit;

                    EXPECT_EQ(rcclUseHierarchicalAllGather(mockComm, tc.msgSize),
                              tc.expected)
                        << "Case: " << tc.name
                        << " (nNodes=" << tc.nNodes
                        << ", hierCommsInit=" << tc.hierCommsInit
                        << ", msgSize=" << tc.msgSize << ")";

                    CleanupMockComm(mockComm);
                }
            )
                .withEnvironment(
                    [&tc, &baseEnv]()
                    {
                        auto env = baseEnv;
                        env.insert(tc.extraEnv.begin(), tc.extraEnv.end());
                        return env;
                    }()
                )
                .withTimeout(std::chrono::seconds(60))
        );
    }

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    bool allTestsPassed = ProcessIsolatedTestRunner::executeAllTests(options);

    EXPECT_TRUE(allTestsPassed)
        << "One or more rcclUseHierarchicalAllGather tests failed";

    TEST_INFO("=== Process-Isolated rcclUseHierarchicalAllGather Tests Completed ===");
}

TEST(Rcclwrap, RcclUseHierarchicalReduceScatterTests)
{
    TEST_INFO("=== Starting Process-Isolated rcclUseHierarchicalReduceScatter Tests ===");
    struct HierRSCase
    {
        std::string                                  name;
        int                                          nNodes;
        bool                                         hierCommsInit;
        size_t                                       msgSize;
        bool                                         expected;
        std::unordered_map<std::string, std::string> extraEnv;
    };

    const size_t HALF = HIERARCHICAL_TEMP_BUFFER_SIZE / 2; // 8-node threshold (64MB)
    const size_t FULL = HIERARCHICAL_TEMP_BUFFER_SIZE;     // 16-node threshold (128MB)

    std::vector<HierRSCase> testCases = {
        // nNodes < 8 --> disabled
        {"LessThan8Nodes",            4,  true,  1ULL << 20, false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // sub-comms not initialized --> disabled
        {"CommsNotInitialized",       16, false, 1ULL << 20, false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 8 node size > 64MB --> disabled
        {"Disabled_8Nodes_AboveHalf", 8,  true,  HALF + 1,   false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 16 node size > 128MB --> disabled
        {"Disabled_16N_AboveFull",    16, true,  FULL + 1,   false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // disabled by default
        {"DisabledByDefault",          16, true,  1ULL << 20, false, {}},
        // env var forces off --> disabled
        {"DisabledByEnvVar",          16, true,  1ULL << 20, false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "0"}}},
        // 8 nodes, initialized, below threshold --> enabled
        {"Enabled_8Nodes_BelowHalf",  8,  true,  1ULL << 20, true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 8 nodes, exactly at threshold --> enabled
        {"Enabled_8Nodes_AtHalf",     8,  true,  HALF,       true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 16 nodes, initialized, below threshold --> enabled
        {"Enabled_16Nodes_BelowFull", 16, true,  1ULL << 20, true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 16 nodes, above the 8-node half ceiling, still under the 16-node 128MB cap
        {"Enabled_16Nodes_AboveHalf", 16, true,  HALF + 1,   true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // 16 nodes, exactly at threshold --> enabled
        {"Enabled_16Nodes_AtFull",    16, true,  FULL,       true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        // Per-rank floor, default 16 B, as for AllGather.
        {"Enabled_32Nodes_At16BPerRank",     32, true,  16ULL * 256,     true,  {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        {"Disabled_32Nodes_Under16BPerRank", 32, true,  16ULL * 256 - 1, false, {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}}},
        {"MinBytesPerRankZeroRemovesFloor",  16, true,  8,               true,
         {{"RCCL_HIERARCHICAL_REDUCE_SCATTER", "1"}, {"RCCL_HIERARCHICAL_REDUCE_SCATTER_MIN_BYTES_PER_RANK", "0"}}},
    };

    // Base environment shared by every case
    std::unordered_map<std::string, std::string> baseEnv = {
        {       "NCCL_DEBUG", "TRACE"},
        {"NCCL_DEBUG_SUBSYS",   "ALL"}
    };

    for(const auto& tc : testCases)
    {
        ProcessIsolatedTestRunner::registerTest(
            ProcessIsolatedTestRunner::TestConfig(
                tc.name,
                [tc]()
                {
                    ncclComm_t            mockComm = nullptr;
                    auto                  mockTopo = std::make_unique<ncclTopoSystem>();
                    struct ncclTopoNode   mockGpu;
                    CreateMockComm(mockComm,
                                   *mockTopo,
                                   mockGpu,
                                   "gfx942",
                                   /*nRanks=*/8 * tc.nNodes);
                    mockComm->nNodes                       = tc.nNodes;
                    mockComm->hierarchicalCommsInitialized = tc.hierCommsInit;

                    EXPECT_EQ(rcclUseHierarchicalReduceScatter(mockComm, tc.msgSize),
                              tc.expected)
                        << "Case: " << tc.name
                        << " (nNodes=" << tc.nNodes
                        << ", hierCommsInit=" << tc.hierCommsInit
                        << ", msgSize=" << tc.msgSize << ")";

                    CleanupMockComm(mockComm);
                }
            )
                .withEnvironment(
                    [&tc, &baseEnv]()
                    {
                        auto env = baseEnv;
                        env.insert(tc.extraEnv.begin(), tc.extraEnv.end());
                        return env;
                    }()
                )
                .withTimeout(std::chrono::seconds(60))
        );
    }

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    bool allTestsPassed = ProcessIsolatedTestRunner::executeAllTests(options);

    EXPECT_TRUE(allTestsPassed)
        << "One or more rcclUseHierarchicalReduceScatter tests failed";

    TEST_INFO("=== Process-Isolated rcclUseHierarchicalReduceScatter Tests Completed ===");
}

// Direct ReduceScatter reduces the gathered peer slices with PreOpSrcs=0 and
// postOp=false, an unscaled sum. ncclAvg is rewritten to PreMulSum, so selecting that
// backend for it returns the sum instead of the mean. The selector must keep avg (and
// user-defined PreMulSum) on the ring kernel even when the arch/node/size window is
// satisfied, and must still choose the direct path for the unscaled ops.
TEST(Rcclwrap, ReduceScatterSelectionKeepsDirectPathOffScaledOps)
{
    ncclComm_t          mockComm = nullptr;
    // ncclTopoSystem is ~13 MiB, so a stack local overflows the default 8 MiB stack.
    auto*               mockTopo = static_cast<ncclTopoSystem*>(std::calloc(1, sizeof(ncclTopoSystem)));
    struct ncclTopoNode mockGpu;
    CreateMockComm(mockComm, *mockTopo, mockGpu, "gfx950", /*nRanks=*/16);
    SetMockNodes(mockComm, /*nNodes=*/2, /*topoNRanks=*/16);
    // CreateMockComm leaves archName null, which the DDA gate dereferences.
    mockComm->archName = const_cast<char*>("gfx950");
    // The direct path needs PXN; seed the per-comm cache so this does not depend on
    // NCCL_PXN_DISABLE or on the rank-count auto-detect heuristic.
    mockComm->pxnDisable = 0;

    // rcclSelectReduceScatter compares nRanks * recvcount * typeSize against the
    // window, so this lands at 256 KiB, inside the 2-node 128 KiB .. 2 MiB range.
    const size_t recvcount = (256 * 1024) / (16 * sizeof(float));
    // Only inspected to look up symmetric windows, which a mock comm never has, so
    // these are never dereferenced.
    char sendbuff = 0;
    char recvbuff = 0;

    auto selectedAlgo = [&](ncclRedOp_t op) {
        struct rcclCollDecision decision = {};
        EXPECT_EQ(rcclSelectReduceScatter(mockComm, &sendbuff, &recvbuff, recvcount, ncclFloat32, op,
                                          /*query=*/false, &decision),
                  ncclSuccess);
        return decision.algo;
    };

    ASSERT_EQ(selectedAlgo(ncclSum), static_cast<int>(RCCL_DIRECT_REDUCESCATTER))
        << "mock comm must be direct-eligible for the redop expectations below to mean anything";
    EXPECT_EQ(selectedAlgo(ncclMin), static_cast<int>(RCCL_DIRECT_REDUCESCATTER));
    EXPECT_NE(selectedAlgo(ncclAvg), static_cast<int>(RCCL_DIRECT_REDUCESCATTER));
    EXPECT_NE(selectedAlgo(static_cast<ncclRedOp_t>(ncclNumOps)), static_cast<int>(RCCL_DIRECT_REDUCESCATTER));

    CleanupMockComm(mockComm);
    std::free(mockTopo);
}

TEST(Rcclwrap, RcclHierarchicalTempBufferSizeTests)
{
    const size_t QUARTER = HIERARCHICAL_TEMP_BUFFER_SIZE / 4;
    const size_t HALF    = HIERARCHICAL_TEMP_BUFFER_SIZE / 2;
    const size_t FULL    = HIERARCHICAL_TEMP_BUFFER_SIZE;

    // Below 8 nodes neither algorithm is eligible, so nothing needs to be allocated.
    EXPECT_EQ(rcclHierarchicalTempBufferSize(7, true, true), size_t{0});
    EXPECT_EQ(rcclHierarchicalTempBufferSize(64, false, false), size_t{0});

    // Per-collective thresholds
    EXPECT_EQ(rcclHierarchicalTempBufferSize(8, true, false), QUARTER);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(15, true, false), QUARTER);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(16, true, false), HALF);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(31, true, false), HALF);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(32, true, false), FULL);

    EXPECT_EQ(rcclHierarchicalTempBufferSize(8, false, true), HALF);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(15, false, true), HALF);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(16, false, true), FULL);
    EXPECT_EQ(rcclHierarchicalTempBufferSize(32, false, true), FULL);
}

TEST(Rcclwrap, RcclHierarchicalAlgoInfoTests)
{
    TEST_INFO("=== Starting Process-Isolated rcclHierarchicalAlgoInfo Tests ===");

    ProcessIsolatedTestRunner::registerTest(
        ProcessIsolatedTestRunner::TestConfig(
            "HierAlgoInfo_DirectAllGather_ReportsInterComm",
            []()
            {
                if(rcclUseAinic())
                {
                    GTEST_SKIP() << "Direct AllGather is disabled on AINIC";
                }

                ncclComm_t          parent = nullptr, inter = nullptr, intra = nullptr;
                struct ncclTopoNode parentGpu, interGpu, intraGpu;

                auto parentTopo = std::make_unique<ncclTopoSystem>();
                auto interTopo  = std::make_unique<ncclTopoSystem>();
                auto intraTopo  = std::make_unique<ncclTopoSystem>();

                // 8 nodes x 8 local ranks.
                CreateMockComm(parent, *parentTopo, parentGpu, "gfx942", 64);
                CreateMockComm(inter, *interTopo, interGpu, "gfx942", 8);
                CreateMockComm(intra, *intraTopo, intraGpu, "gfx942", 8);

                parent->p2pnChannels          = 32;
                inter->p2pnChannels           = 12;
                intra->p2pnChannels           = 5;
                parent->hierarchicalInterComm = inter;
                parent->hierarchicalIntraComm = intra;

                // 4 KiB per rank keeps both phases well under the Direct threshold.
                const uint64_t count    = 1024;
                size_t         interMsg = count * sizeof(float) * inter->nRanks;
                size_t         intraMsg = count * inter->nRanks * sizeof(float) * intra->nRanks;

                if(!rcclUseAllGatherDirect(inter, interMsg) || !rcclUseAllGatherDirect(intra, intraMsg))
                {
                    CleanupMockComm(parent);
                    CleanupMockComm(inter);
                    CleanupMockComm(intra);
                    GTEST_SKIP() << "Direct AllGather unavailable in this environment; the "
                                    "tuner fallback cannot run against a mock communicator";
                }

                int algo = -1, protocol = -1, maxChannels = -1;
                EXPECT_EQ(rcclHierarchicalAlgoInfo(parent,
                                                   ncclFuncAllGather,
                                                   count,
                                                   ncclFloat32,
                                                   &algo,
                                                   &protocol,
                                                   &maxChannels),
                          ncclSuccess);

                EXPECT_EQ(algo, RCCL_HIERARCHICAL_ALLGATHER);
                EXPECT_EQ(protocol, NCCL_PROTO_SIMPLE);
                EXPECT_EQ(maxChannels, inter->p2pnChannels);

                CleanupMockComm(parent);
                CleanupMockComm(inter);
                CleanupMockComm(intra);
            }
        )
            // Direct AllGather bails out when user buffer registration is enabled.
            .withEnvironment({{"NCCL_LOCAL_REGISTER", "0"}, {"RCCL_DIRECT_ALLGATHER_DISABLE", "0"}})
            .clearVariable("RCCL_DIRECT_ALLGATHER_THRESHOLD")
            .withTimeout(std::chrono::seconds(60))
            .withNumGpus(0)
    );

    ProcessIsolatedTestRunner::ExecutionOptions options;
    options.stopOnFirstFailure = false;
    options.verboseLogging     = true;

    EXPECT_TRUE(ProcessIsolatedTestRunner::executeAllTests(options))
        << "rcclHierarchicalAlgoInfo test failed";

    TEST_INFO("=== Process-Isolated rcclHierarchicalAlgoInfo Tests Completed ===");
}

// ===========================================================================
// Direct ReduceScatter getAlgoInfo host-side guard (AICOMRCCL-1819).
// When enableDirectReduceScatter is set, getAlgoInfo must force Ring/Simple
// even if the tuner or RCCL_OVERRIDE_* env picks LL.
// ===========================================================================

namespace
{

constexpr uint64_t kDirectRsTestCount = 65536;

ncclResult_t mockRingLlTunerGetCollInfo(void* /*context*/, ncclFunc_t /*collType*/, size_t /*nBytes*/,
                                        int /*numPipeOps*/, float** collCostTable, int numAlgo, int numProto,
                                        int /*regBuff*/, int* nChannels)
{
    float (*table)[NCCL_NUM_PROTOCOLS] = (float (*)[NCCL_NUM_PROTOCOLS])collCostTable;
    for(int a = 0; a < numAlgo; ++a)
    {
        for(int p = 0; p < numProto; ++p)
        {
            table[a][p] = NCCL_ALGO_PROTO_IGNORE;
        }
    }
    table[NCCL_ALGO_RING][NCCL_PROTO_LL] = 0.0;
    if(nChannels)
    {
        *nChannels = 0;
    }
    return ncclSuccess;
}

ncclTuner_t g_mockRingLlTuner = {
  .name         = "MockRingLlTuner",
  .init         = nullptr,
  .getCollInfo  = mockRingLlTunerGetCollInfo,
  .finalize     = nullptr,
  .getChunkSize = nullptr,
};

void InitGetAlgoInfoMockComm(ncclComm_t&           comm,
                             struct ncclTopoSystem& topo,
                             const char*            arch,
                             int                    nRanks,
                             int                    nNodes)
{
    struct ncclTopoNode gpuNode{};
    CreateMockComm(comm, topo, gpuNode, arch, nRanks);
    comm->nNodes        = nNodes;
    comm->nChannels     = 4;
    comm->collChannels  = 4;
    comm->nvlsChannels  = 4;
    comm->WarpSize      = 64;
    comm->maxLocalRanks = std::max(1, nRanks / std::max(1, nNodes));
    comm->topo->tuning  = rcclGetTuningIndexForArch(arch);
    comm->topo->type |= RCCL_TOPO_XGMI_ALL;

    for(int a = 0; a < NCCL_NUM_ALGORITHMS; ++a)
    {
        for(int p = 0; p < NCCL_NUM_PROTOCOLS; ++p)
        {
            comm->maxThreads[a][p]                      = 256;
            comm->threadThresholds[a][p]                 = 8192;
            comm->bandwidths[ncclFuncReduceScatter][a][p] = 100.0f;
            comm->latencies[ncclFuncReduceScatter][a][p]  = 1.0f;
        }
    }
}

ncclTaskColl MakeReduceScatterTask(uint64_t count = kDirectRsTestCount, ncclDataType_t dt = ncclFloat32)
{
    ncclTaskColl task{};
    task.func     = ncclFuncReduceScatter;
    task.count    = count;
    task.datatype = dt;
    return task;
}

void ExpectGetAlgoInfoSelection(ncclComm_t comm, ncclTaskColl& task, int algo, int proto)
{
    ASSERT_EQ(ncclGetAlgoInfo(comm, &task, 0, 0, 1, nullptr), ncclSuccess);
    EXPECT_EQ(task.algorithm, algo);
    EXPECT_EQ(task.protocol, proto);
}

} // namespace

// Tuner picks Ring+LL; Direct RS host guard must override to Ring/Simple.
TEST(Rcclwrap, GetAlgoInfo_DirectRsOverridesMockTunerRingLl)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "GetAlgoInfo_DirectRsOverridesMockTunerRingLl",
        []()
        {
            ncclComm_t          comm = nullptr;
            auto                topo = std::make_unique<ncclTopoSystem>();
            InitGetAlgoInfoMockComm(comm, *topo, "gfx950", 8, 2);
            comm->enableDirectReduceScatter = true;
            comm->tuner                     = &g_mockRingLlTuner;

            ncclTaskColl task = MakeReduceScatterTask();
            ExpectGetAlgoInfoSelection(comm, task, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
            CleanupMockComm(comm);
        },
        {}
    );
}

// Same tuner pick without Direct RS: selection must stay Ring+LL.
TEST(Rcclwrap, GetAlgoInfo_MockTunerRingLlPreservedWithoutDirectRs)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "GetAlgoInfo_MockTunerRingLlPreservedWithoutDirectRs",
        []()
        {
            ncclComm_t          comm = nullptr;
            auto                topo = std::make_unique<ncclTopoSystem>();
            InitGetAlgoInfoMockComm(comm, *topo, "gfx950", 8, 2);
            comm->enableDirectReduceScatter = false;
            comm->tuner                     = &g_mockRingLlTuner;

            ncclTaskColl task = MakeReduceScatterTask();
            ExpectGetAlgoInfoSelection(comm, task, NCCL_ALGO_RING, NCCL_PROTO_LL);
            CleanupMockComm(comm);
        },
        {}
    );
}

// RCCL_OVERRIDE_PROTO=LL forces LL; Direct RS host guard must still pick Ring/Simple.
TEST(Rcclwrap, GetAlgoInfo_DirectRsForcesSimpleDespiteLlOverride)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "GetAlgoInfo_DirectRsForcesSimpleDespiteLlOverride",
        []()
        {
            ncclComm_t          comm = nullptr;
            auto                topo = std::make_unique<ncclTopoSystem>();
            InitGetAlgoInfoMockComm(comm, *topo, "gfx950", 8, 2);
            comm->enableDirectReduceScatter = true;

            ncclTaskColl task = MakeReduceScatterTask();
            ExpectGetAlgoInfoSelection(comm, task, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE);
            CleanupMockComm(comm);
        },
        {{"RCCL_OVERRIDE_PROTO", "LL"}, {"RCCL_OVERRIDE_ALGO", "Ring"}}
    );
}

// Same env override without Direct RS: selection must stay Ring+LL.
TEST(Rcclwrap, GetAlgoInfo_LlOverridePreservedWithoutDirectRs)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "GetAlgoInfo_LlOverridePreservedWithoutDirectRs",
        []()
        {
            ncclComm_t          comm = nullptr;
            auto                topo = std::make_unique<ncclTopoSystem>();
            InitGetAlgoInfoMockComm(comm, *topo, "gfx950", 8, 2);
            comm->enableDirectReduceScatter = false;

            ncclTaskColl task = MakeReduceScatterTask();
            ExpectGetAlgoInfoSelection(comm, task, NCCL_ALGO_RING, NCCL_PROTO_LL);
            CleanupMockComm(comm);
        },
        {{"RCCL_OVERRIDE_PROTO", "LL"}, {"RCCL_OVERRIDE_ALGO", "Ring"}}
    );
}

// ===========================================================================
// CE AllReduce graph latch state machine (rccl_wrap.cc). Regression coverage
// for the capture-vs-eager ordering bug: the latch must stay set for the
// entire lifetime of a captured plan and must never clear mid-capture.
// ===========================================================================

TEST(RcclCeGraphLatch, SetsLatchOnFirstCapture)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = false;
    comm->localPersistentRefs  = 0;

    rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/true);

    EXPECT_TRUE(comm->ceColl.graphModeSeen);
    EXPECT_FALSE(rcclCeArGraphSafe(comm.get()));
}

TEST(RcclCeGraphLatch, StaysSetAcrossRepeatedCaptureTicks)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = false;
    comm->localPersistentRefs  = 0;

    for(int i = 0; i < 3; ++i)
    {
        rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/true);
        EXPECT_TRUE(comm->ceColl.graphModeSeen) << "iteration " << i;
    }
}

// Regression: an unrelated plan reclaiming to zero refs must not re-enable
// CE AR while still capturing -- this previously caused a cross-rank deadlock.
TEST(RcclCeGraphLatch, DoesNotClearMidCaptureEvenWithZeroRefs)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = true;
    comm->localPersistentRefs  = 0;

    rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/true);

    EXPECT_TRUE(comm->ceColl.graphModeSeen);
    EXPECT_FALSE(rcclCeArGraphSafe(comm.get()));
}

TEST(RcclCeGraphLatch, ClearsWhenCaptureEndsAndNoRefsRemain)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = true;
    comm->localPersistentRefs  = 0;

    rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/false);

    EXPECT_FALSE(comm->ceColl.graphModeSeen);
    EXPECT_TRUE(rcclCeArGraphSafe(comm.get()));
}

TEST(RcclCeGraphLatch, StaysSetWhileCapturedPlanStillReferencesComm)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = true;
    comm->localPersistentRefs  = 1;

    rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/false);

    EXPECT_TRUE(comm->ceColl.graphModeSeen)
        << "Latch must stay set until every captured plan is reclaimed";
    EXPECT_FALSE(rcclCeArGraphSafe(comm.get()));

    // Reclaim completes: the next tick clears the latch.
    comm->localPersistentRefs = 0;
    rcclCeAllReduceGraphLatchTick(comm.get(), /*ceCapturing=*/false);
    EXPECT_FALSE(comm->ceColl.graphModeSeen);
    EXPECT_TRUE(rcclCeArGraphSafe(comm.get()));
}

TEST(RcclCeGraphLatch, AllowedQueryHasNoSideEffects)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = true;

    for(int i = 0; i < 5; ++i)
    {
        EXPECT_FALSE(rcclCeArGraphSafe(comm.get()));
    }
    EXPECT_TRUE(comm->ceColl.graphModeSeen) << "Query must be a pure read, not a state transition";
}

TEST(RcclCeGraphLatch, NeverLatchedAllowsCeAllReduceByDefault)
{
    auto comm = std::make_unique<ncclComm>();
    comm->ceColl.graphModeSeen = false;

    EXPECT_TRUE(rcclCeArGraphSafe(comm.get()));
}

#ifdef ENABLE_WARP_SPEED

// ---------------------------------------------------------------------------
// WarpSpeed enablement / channel-math helpers (rccl_wrap.cc)
//
// These exercise the pure decision/tuning helpers that gate WarpSpeed:
//   - rcclWarpSpeedSupported      (plan-wide collective eligibility)
//   - rcclCanUseWarpSpeedAuto     (arch/node/env eligibility)
//   - rcclGetMaxWarpsPerBlock     (warps-per-block multiplier)
//   - rcclWarpSpeedComputeNChannels (connect.cc channel math)
//   - rcclWarpSpeedAdjustChannels   (enqueue.cc per-collective channel adj.)
// ---------------------------------------------------------------------------

TEST(Rcclwrap, WarpSpeedSupported_AllEligible)
{
    ncclComm comm{};
    auto topo = std::make_unique<ncclTopoSystem>();
    ncclKernelPlan plan{};
    comm.topo = topo.get();
    topo->warpSpeedEnabled = true;
    ncclIntruQueueConstruct(&plan.p2pTaskQueue);
    ncclIntruQueueConstruct(&plan.bcastTaskQueue);

    ncclTaskColl first{};
    ncclTaskColl second{};
    first.algorithm     = NCCL_ALGO_RING;
    first.useWarpSpeed  = true;
    first.next          = &second;
    second.algorithm    = NCCL_ALGO_RING;
    second.useWarpSpeed = true;

    EXPECT_TRUE(rcclWarpSpeedSupported(&comm, &plan, &first, /*nCollTasks=*/2));
}

TEST(Rcclwrap, WarpSpeedSupported_RejectsIneligibleTask)
{
    ncclComm comm{};
    auto topo = std::make_unique<ncclTopoSystem>();
    ncclKernelPlan plan{};
    comm.topo = topo.get();
    topo->warpSpeedEnabled = true;
    ncclIntruQueueConstruct(&plan.p2pTaskQueue);
    ncclIntruQueueConstruct(&plan.bcastTaskQueue);

    ncclTaskColl first{};
    ncclTaskColl second{};
    first.algorithm     = NCCL_ALGO_RING;
    first.useWarpSpeed  = true;
    first.next          = &second;
    second.algorithm    = NCCL_ALGO_RING;
    second.useWarpSpeed = false;

    EXPECT_FALSE(rcclWarpSpeedSupported(&comm, &plan, &first, /*nCollTasks=*/2));
}

TEST(Rcclwrap, WarpSpeedPlanCap_LeadingPrefixPreservesWarpSpeed)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    auto plan = std::make_unique<ncclKernelPlan>();
    comm->topo = topo.get();
    comm->nNodes = 2;
    topo->warpSpeedEnabled = true;
    ncclIntruQueueConstruct(&plan->p2pTaskQueue);
    ncclIntruQueueConstruct(&plan->bcastTaskQueue);

    struct
    {
        int nTasks;
        int ordinaryTask;
        int treeTask;
        bool expectPlanEligible;
        bool expectCap;
    } const cases[] = {
        {4, -1, -1, true, true},
        {4, 0, -1, false, false},
        {4, 3, -1, false, true},
        {4, -1, 1, false, false},
        {5, -1, -1, true, true},
        {5, 4, -1, false, true},
        {4, 2, -1, false, false},
        {3, 2, -1, false, false},
    };

    for(const auto& c : cases)
    {
        ncclTaskColl tasks[5]{};
        for(int i = 0; i < c.nTasks; ++i)
        {
            tasks[i].algorithm = i == c.treeTask ? NCCL_ALGO_TREE : NCCL_ALGO_RING;
            tasks[i].useWarpSpeed = i != c.ordinaryTask;
            tasks[i].next = i + 1 < c.nTasks ? &tasks[i + 1] : nullptr;
        }

        EXPECT_EQ(c.expectPlanEligible, rcclWarpSpeedSupported(comm.get(), plan.get(), &tasks[0], c.nTasks));
        EXPECT_EQ(c.expectCap, rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], c.nTasks));
        EXPECT_FALSE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/3));
    }
}

TEST(Rcclwrap, WarpSpeedPlanCap_Ordinary58LayerGraphDoesNotSplitAtThree)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    auto plan = std::make_unique<ncclKernelPlan>();
    comm->topo = topo.get();
    comm->nNodes = 2;
    topo->warpSpeedEnabled = true;
    ncclIntruQueueConstruct(&plan->p2pTaskQueue);
    ncclIntruQueueConstruct(&plan->bcastTaskQueue);

    ncclTaskColl tasks[58]{};
    for(int i = 0; i < 58; ++i)
    {
        tasks[i].algorithm = NCCL_ALGO_RING;
        tasks[i].useWarpSpeed = false;
        tasks[i].next = i + 1 < 58 ? &tasks[i + 1] : nullptr;
    }

    for(int nPlanColls = 0; nPlanColls <= 58; ++nPlanColls)
    {
        EXPECT_FALSE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], nPlanColls))
            << "nPlanColls=" << nPlanColls;
    }
}

TEST(Rcclwrap, GroupedPlanCap_SingleNodeGfx950CapsEveryPrefix)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    auto plan = std::make_unique<ncclKernelPlan>();
    char arch[] = "gfx950";
    char archWithSuffix[] = "gfx950:sramecc+:xnack-";
    char otherArch[] = "gfx942";
    comm->topo = topo.get();
    comm->archName = arch;
    comm->nNodes = 1;
    topo->warpSpeedEnabled = false;
    ncclIntruQueueConstruct(&plan->p2pTaskQueue);
    ncclIntruQueueConstruct(&plan->bcastTaskQueue);

    ncclTaskColl tasks[5]{};
    for(int i = 0; i < 5; ++i)
    {
        tasks[i].func = i == 0 ? ncclFuncReduce : ncclFuncAllReduce;
        tasks[i].datatype = i == 1 ? ncclFloat16 : ncclFloat;
        tasks[i].count = 1048575 + i;
        tasks[i].opHost = i == 2 ? ncclMax : ncclSum;
        tasks[i].algorithm = i == 3 ? NCCL_ALGO_TREE : NCCL_ALGO_RING;
        tasks[i].useWarpSpeed = false;
        tasks[i].next = i + 1 < 5 ? &tasks[i + 1] : nullptr;
    }

    for(int ranks : {2, 8})
    {
        comm->nRanks = ranks;
        for(char* gfx950Arch : {arch, archWithSuffix})
        {
            comm->archName = gfx950Arch;
            EXPECT_FALSE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/3));
            EXPECT_TRUE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/4));
            EXPECT_TRUE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/5));
        }
    }

    comm->archName = otherArch;
    EXPECT_FALSE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/4));
    comm->archName = archWithSuffix;
    comm->nNodes = 2;
    EXPECT_FALSE(rcclShouldCapGroupedPlan(comm.get(), plan.get(), &tasks[0], /*nPlanColls=*/4));
}

TEST(Rcclwrap, WarpSpeedSupported_OnlyChecksBudgetedPrefix)
{
    ncclComm comm{};
    auto topo = std::make_unique<ncclTopoSystem>();
    ncclKernelPlan plan{};
    comm.topo = topo.get();
    topo->warpSpeedEnabled = true;
    ncclIntruQueueConstruct(&plan.p2pTaskQueue);
    ncclIntruQueueConstruct(&plan.bcastTaskQueue);

    ncclTaskColl first{};
    ncclTaskColl excluded{};
    first.algorithm      = NCCL_ALGO_RING;
    first.useWarpSpeed   = true;
    first.next           = &excluded;
    excluded.algorithm   = NCCL_ALGO_RING;
    excluded.useWarpSpeed = false;

    EXPECT_TRUE(rcclWarpSpeedSupported(&comm, &plan, &first, /*nCollTasks=*/1));
    EXPECT_FALSE(rcclWarpSpeedSupported(&comm, &plan, &first, /*nCollTasks=*/-1));
}

// rcclCanUseWarpSpeedAuto: gfx950 single-node with auto mode on -> eligible.
TEST(Rcclwrap, CanUseWarpSpeedAuto_Gfx950SingleNode_True)
{
    // Auto mode defaults to 1; if the environment forces it off, the eligibility
    // result would legitimately be false, so skip to keep the test deterministic.
    if(rcclParamWarpSpeedAutoMode() == 0)
    {
        GTEST_SKIP() << "RCCL_WARP_SPEED_AUTO=0 in environment";
    }

    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->cuCount = 256; // SPX mode (256 CU on gfx950); auto mode requires cuCount > 128

    EXPECT_TRUE(rcclCanUseWarpSpeedAuto(comm, /*nNodes=*/1));

    comm->cuCount = 128; // Not SPX mode (128 CU on gfx950); auto mode requires cuCount > 128

    EXPECT_FALSE(rcclCanUseWarpSpeedAuto(comm, /*nNodes=*/1));

    CleanupMockComm(comm);
}

// rcclCanUseWarpSpeedAuto: non-gfx950 arch is never eligible.
TEST(Rcclwrap, CanUseWarpSpeedAuto_NonGfx950_False)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", /*nRanks=*/8);

    EXPECT_FALSE(rcclCanUseWarpSpeedAuto(comm, /*nNodes=*/1));

    CleanupMockComm(comm);
}

// rcclCanUseWarpSpeedAuto: multi-node is never eligible (auto mode is single-node).
TEST(Rcclwrap, CanUseWarpSpeedAuto_MultiNode_False)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/16);

    EXPECT_FALSE(rcclCanUseWarpSpeedAuto(comm, /*nNodes=*/2));

    CleanupMockComm(comm);
}

// rcclCanUseWarpSpeedAuto: RCCL_WARP_SPEED_AUTO=0 disables eligibility even on
// gfx950 single-node. Isolated so the cached RCCL_PARAM value doesn't leak.
TEST(Rcclwrap, CanUseWarpSpeedAuto_AutoModeDisabled_False)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "CanUseWarpSpeedAuto_AutoModeDisabled_False",
        []()
        {
            ncclComm_t            comm = nullptr;
            auto                  topo = std::make_unique<ncclTopoSystem>();
            struct ncclTopoNode   gpu;
            CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
            comm->cuCount = 256; // ensure only RCCL_WARP_SPEED_AUTO=0 makes this ineligible

            EXPECT_FALSE(rcclCanUseWarpSpeedAuto(comm, /*nNodes=*/1));

            CleanupMockComm(comm);
        },
        {{"RCCL_WARP_SPEED_AUTO", "0"}}
    );
}

// rcclGetMaxWarpsPerBlock: single node -> RCCL_SINGLE_NODE_MAX_NTHREADS / WarpSize.
TEST(Rcclwrap, GetMaxWarpsPerBlock_SingleNode)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->nNodes   = 1;
    comm->WarpSize = 64;

    EXPECT_EQ(rcclGetMaxWarpsPerBlock(comm), RCCL_SINGLE_NODE_MAX_NTHREADS / 64);

    CleanupMockComm(comm);
}

// rcclGetMaxWarpsPerBlock: multi-node gfx950 -> RCCL_GFX950_MAX_NTHREADS / WarpSize.
TEST(Rcclwrap, GetMaxWarpsPerBlock_MultiNodeGfx950)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/16);
    comm->nNodes   = 2;
    comm->WarpSize = 64;

    EXPECT_EQ(rcclGetMaxWarpsPerBlock(comm), RCCL_GFX950_MAX_NTHREADS / 64);

    CleanupMockComm(comm);
}

// rcclGetMaxWarpsPerBlock: multi-node non-gfx950 -> RCCL_DEFAULT_MAX_NTHREADS / WarpSize.
TEST(Rcclwrap, GetMaxWarpsPerBlock_MultiNodeOtherArch)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", /*nRanks=*/16);
    comm->nNodes   = 2;
    comm->WarpSize = 64;

    EXPECT_EQ(rcclGetMaxWarpsPerBlock(comm), RCCL_DEFAULT_MAX_NTHREADS / 64);

    CleanupMockComm(comm);
}

// Documents a latent issue: rcclGetMaxWarpsPerBlock branches on single-node vs
// multi-node (and arch), and the single-node comment claims "half the number of
// threads", but RCCL_SINGLE_NODE_MAX_NTHREADS == RCCL_GFX950_MAX_NTHREADS ==
// RCCL_DEFAULT_MAX_NTHREADS (all 256), so every branch returns the same value and
// the intended single-node halving is currently a no-op. If the constants are ever
// differentiated (as the comment intends), this test should be updated.
TEST(Rcclwrap, GetMaxWarpsPerBlock_BranchesCurrentlyEquivalent)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->WarpSize = 64;

    comm->nNodes    = 1;
    const int single = rcclGetMaxWarpsPerBlock(comm);
    comm->nNodes    = 2;
    const int multi  = rcclGetMaxWarpsPerBlock(comm);

    EXPECT_EQ(single, multi)
        << "Single-node is documented to use half the threads, but the MAX_NTHREADS "
           "constants are identical so the branch has no effect.";

    CleanupMockComm(comm);
}

// rcclWarpSpeedComputeNChannels: single-node, no user override, gfx950 8-rank ->
// nc*nChannels*mult, then halved for the gfx950 single-node 8-rank special case.
TEST(Rcclwrap, ComputeNChannels_SingleNode_Gfx950_8Ranks_Halved)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->nNodes    = 1;
    comm->nChannels = 2;

    // maxNchannels = nc(2) * nChannels(2) * mult(4) = 16; single-node keeps 16;
    // gfx950 && single-node && nRanks==8 -> nc /= 2 -> 8.
    const int nc = rcclWarpSpeedComputeNChannels(comm, /*nc=*/2, /*channelMultiplier=*/4,
                                                 /*maxChannels=*/64, /*adjustedMaxNchannels=*/64,
                                                 /*userUpdatedMaxChannels=*/false);
    EXPECT_EQ(nc, 8);

    CleanupMockComm(comm);
}

// rcclWarpSpeedComputeNChannels: single-node, non-8-rank -> no halving.
TEST(Rcclwrap, ComputeNChannels_SingleNode_4Ranks_NoHalving)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/4);
    comm->nNodes    = 1;
    comm->nChannels = 2;

    const int nc = rcclWarpSpeedComputeNChannels(comm, /*nc=*/2, /*channelMultiplier=*/4,
                                                 /*maxChannels=*/64, /*adjustedMaxNchannels=*/64,
                                                 /*userUpdatedMaxChannels=*/false);
    EXPECT_EQ(nc, 16); // 2*2*4, no halving

    CleanupMockComm(comm);
}

// rcclWarpSpeedComputeNChannels: multi-node, no user override -> capped by maxChannels,
// no halving (halving is single-node only).
TEST(Rcclwrap, ComputeNChannels_MultiNode_CappedByMaxChannels)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->nNodes    = 2;
    comm->nChannels = 2;

    // maxNchannels = 2*2*4 = 16; multi-node -> min(16, maxChannels=8) = 8; no halving.
    const int nc = rcclWarpSpeedComputeNChannels(comm, /*nc=*/2, /*channelMultiplier=*/4,
                                                 /*maxChannels=*/8, /*adjustedMaxNchannels=*/64,
                                                 /*userUpdatedMaxChannels=*/false);
    EXPECT_EQ(nc, 8);

    CleanupMockComm(comm);
}

// rcclWarpSpeedComputeNChannels: user override path uses adjustedMaxNchannels*mult
// (never halved), below the MAXCHANNELS clamp.
TEST(Rcclwrap, ComputeNChannels_UserOverride_NoClamp)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->nNodes    = 1;
    comm->nChannels = 2;

    // userUpdated -> nc = min(adjusted(10) * mult(4), MAXCHANNELS) = 40; no halving.
    const int nc = rcclWarpSpeedComputeNChannels(comm, /*nc=*/2, /*channelMultiplier=*/4,
                                                 /*maxChannels=*/64, /*adjustedMaxNchannels=*/10,
                                                 /*userUpdatedMaxChannels=*/true);
    EXPECT_EQ(nc, 40);

    CleanupMockComm(comm);
}

// rcclWarpSpeedComputeNChannels: user override clamps to MAXCHANNELS (512 with WS).
TEST(Rcclwrap, ComputeNChannels_UserOverride_ClampedToMaxChannels)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->nNodes    = 1;
    comm->nChannels = 2;

    // adjusted(200) * mult(4) = 800, clamped to MAXCHANNELS.
    const int nc = rcclWarpSpeedComputeNChannels(comm, /*nc=*/2, /*channelMultiplier=*/4,
                                                 /*maxChannels=*/64, /*adjustedMaxNchannels=*/200,
                                                 /*userUpdatedMaxChannels=*/true);
    EXPECT_EQ(nc, MAXCHANNELS);

    CleanupMockComm(comm);
}

// rcclWarpSpeedAdjustChannels: disabled -> nc unchanged.
TEST(Rcclwrap, AdjustChannels_Disabled_NoChange)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
    comm->topo->warpSpeedEnabled     = false;
    comm->warpSpeedChannelMultiplier = 4;

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;

    EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/32), 32);

    CleanupMockComm(comm);
}

// rcclWarpSpeedAdjustChannels: enabled -> nc divided by the channel multiplier.
// Non-gfx950 arch avoids the single-node 8-rank doubling special case.
TEST(Rcclwrap, AdjustChannels_Enabled_DividesByMultiplier)
{
    ncclComm_t            comm = nullptr;
    auto                  topo = std::make_unique<ncclTopoSystem>();
    struct ncclTopoNode   gpu;
    CreateMockComm(comm, *topo, gpu, "gfx942", /*nRanks=*/8);
    comm->topo->warpSpeedEnabled     = true;
    comm->warpSpeedChannelMultiplier = 4;

    ncclTaskColl info = {};
    info.func         = ncclFuncAllReduce;

    EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/32), 8); // 32/4

    CleanupMockComm(comm);
}

// rcclWarpSpeedAdjustChannels: gfx950 single-node 8-rank, non-(AR/AG/RS) collective
// -> divided then doubled (the "reduced CU usage" special case).
TEST(Rcclwrap, AdjustChannels_Gfx950SingleNode8Ranks_NonMainColl_Doubles)
{
    // Relies on NCCL_MAX_NCHANNELS, NCCL_MAX_NRINGS and NCCL_WORK_ARGS_BYTES at their
    // defaults, so ncclMaxNchannels() == MAXCHANNELS. Isolate so the cached params are
    // deterministic regardless of test ordering.
    RUN_ISOLATED_TEST_WITH_ENV(
        "AdjustChannels_Gfx950SingleNode8Ranks_NonMainColl_Doubles",
        []()
        {
            ncclComm_t            comm = nullptr;
            auto                  topo = std::make_unique<ncclTopoSystem>();
            struct ncclTopoNode   gpu;
            CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
            comm->nNodes                     = 1;
            comm->topo->warpSpeedEnabled     = true;
            comm->warpSpeedChannelMultiplier = 4;

            ncclTaskColl info = {};
            info.func         = ncclFuncBroadcast; // not AR/AG/RS

            EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/32), 16); // 32/4=8, *2=16

            CleanupMockComm(comm);
        },
        {}
    );
}

// rcclWarpSpeedAdjustChannels: gfx950 single-node 8-rank, main collective
// (AllReduce) -> divided only, not doubled.
TEST(Rcclwrap, AdjustChannels_Gfx950SingleNode8Ranks_MainColl_NoDouble)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "AdjustChannels_Gfx950SingleNode8Ranks_MainColl_NoDouble",
        []()
        {
            ncclComm_t            comm = nullptr;
            auto                  topo = std::make_unique<ncclTopoSystem>();
            struct ncclTopoNode   gpu;
            CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
            comm->nNodes                     = 1;
            comm->topo->warpSpeedEnabled     = true;
            comm->warpSpeedChannelMultiplier = 4;

            ncclTaskColl info = {};
            info.func         = ncclFuncAllReduce; // main collective, excluded from doubling

            EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/32), 8); // 32/4, no doubling

            CleanupMockComm(comm);
        },
        {}
    );
}

// NCCL_MAX_NRINGS skips the gfx950 halving, so the doubling is skipped too: 64/4 = 16.
TEST(Rcclwrap, AdjustChannels_Gfx950SingleNode8Ranks_MaxNringsSkipsDoubling)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "AdjustChannels_Gfx950SingleNode8Ranks_MaxNringsSkipsDoubling",
        []()
        {
            ncclComm_t            comm = nullptr;
            auto                  topo = std::make_unique<ncclTopoSystem>();
            struct ncclTopoNode   gpu;
            CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
            comm->nNodes                     = 1;
            comm->topo->warpSpeedEnabled     = true;
            comm->warpSpeedChannelMultiplier = 4;

            ncclTaskColl info = {};
            info.func         = ncclFuncBroadcast;

            EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/64), 16);

            CleanupMockComm(comm);
        },
        {{"NCCL_MAX_NRINGS", "16"}}
    );
}

// NCCL_MAX_NCHANNELS=MAXCHANNELS leaves ncclMaxNchannels() at its default, so the
// halving ran and the doubling must restore it: 32/4 = 8, *2 = 16.
TEST(Rcclwrap, AdjustChannels_Gfx950SingleNode8Ranks_MaxNchannelsAtDefaultKeepsDoubling)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "AdjustChannels_Gfx950SingleNode8Ranks_MaxNchannelsAtDefaultKeepsDoubling",
        []()
        {
            ncclComm_t            comm = nullptr;
            auto                  topo = std::make_unique<ncclTopoSystem>();
            struct ncclTopoNode   gpu;
            CreateMockComm(comm, *topo, gpu, "gfx950", /*nRanks=*/8);
            comm->nNodes                     = 1;
            comm->topo->warpSpeedEnabled     = true;
            comm->warpSpeedChannelMultiplier = 4;

            ncclTaskColl info = {};
            info.func         = ncclFuncBroadcast;

            EXPECT_EQ(rcclWarpSpeedAdjustChannels(comm, &info, /*nc=*/32), 16);

            CleanupMockComm(comm);
        },
        {{"NCCL_MAX_NCHANNELS", std::to_string(MAXCHANNELS)}}
    );
}

#endif // ENABLE_WARP_SPEED

// Builds a mock comm that satisfies every CE AllReduce eligibility rule except
// the one under test, so a single field or argument decides the outcome.
static void CreateCeAllReduceEligibleComm(
    ncclComm_t&            mockComm,
    struct ncclTopoSystem& mockTopo,
    struct ncclTopoNode&   mockGpuNode,
    int                    nRanks
)
{
    CreateMockComm(mockComm, mockTopo, mockGpuNode, "gfx950", nRanks);
    mockComm->nNodes             = 1;
    mockComm->symmetricSupport   = 1;
    mockComm->config.CTAPolicy   = NCCL_CTA_POLICY_ZERO;
    // Preset LSA state so ncclDevrIsOneLsaTeam does not walk the absent rankToNode.
    mockComm->devrState.bigSize  = 1;
    mockComm->devrState.lsaTeamSize  = nRanks;
}

// A count of float32 divisible by the 8 mock ranks; well within RCCL_CE_AR_2SHOT_MAX_BYTES.
static constexpr size_t kCeAllReduceCount = 4096;

// rcclUseCeAr2Shot gates the Copy Engine AllReduce path. The CE kernels never
// read the bias buffer, so an eligible-looking ncclAllReduceWithBias call must
// still be refused; taking CE there silently drops the bias from the result.
TEST(Rcclwrap, RcclUseCeAllReduce_BiasBuffer)
{
    // Without CE support rcclUseCeAr2Shot refuses every call, so the bias case
    // would pass without the bias check. Skip here, not in the children: a child
    // skip is not reported as a skip of this test.
    if(!ncclCeImplemented(ncclFuncAllReduce, ncclDevSum, ncclFloat32))
    {
        GTEST_SKIP() << "CE not supported on this runtime driver "
                        "(need ROCm >= 7.12 or 7.0.2.x backport [70051831, 70060000))";
    }

    RUN_ISOLATED_TESTS(
        ProcessIsolatedTestRunner::TestConfig(
            "RcclUseCeAllReduce_BiasBufferRejected",
            []()
            {
                ncclComm_t            comm = nullptr;
                auto                  topo = std::make_unique<ncclTopoSystem>();
                struct ncclTopoNode   gpu;
                CreateCeAllReduceEligibleComm(comm, *topo, gpu, /*nRanks=*/8);

                int biasBuffer = 0;
                EXPECT_FALSE(rcclUseCeAr2Shot(comm,
                                                kCeAllReduceCount,
                                                ncclFloat32,
                                                ncclSum,
                                                /*acc=*/&biasBuffer))
                    << "CE AllReduce must be refused when a bias buffer is present";

                CleanupMockComm(comm);
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"}}),

        // Control case: identical arguments with no bias must still select CE,
        // proving the rejection above is caused by the bias and not by an
        // unrelated ineligibility in the mock comm.
        ProcessIsolatedTestRunner::TestConfig(
            "RcclUseCeAllReduce_NoBiasAccepted",
            []()
            {
                ncclComm_t            comm = nullptr;
                auto                  topo = std::make_unique<ncclTopoSystem>();
                struct ncclTopoNode   gpu;
                CreateCeAllReduceEligibleComm(comm, *topo, gpu, /*nRanks=*/8);

                EXPECT_TRUE(rcclUseCeAr2Shot(comm,
                                               kCeAllReduceCount,
                                               ncclFloat32,
                                               ncclSum,
                                               /*acc=*/nullptr))
                    << "CE AllReduce should be selected when no bias buffer is present";

                CleanupMockComm(comm);
            })
            .withEnvironment({{"RCCL_CE_ALLREDUCE", "1"}})
    );
}

// ---------------------------------------------------------------------------
// rcclAllReduceShouldTakeDdaPath: the AllReduce DDA entry gate.
//
// Returns true when DDA should handle the call: symk not eligible and DDA is
// enabled for this arch and message size. CE vs DDA arbitration at dispatch is
// handled by rcclCandSearch (preferred-backend mask), not by this function.
//
// These tests drive the real decision (no GPU): RCCL_DDA_ENABLE defaults to 1
// and ncclGroupDepth to 0, so rcclDdaEnabled() runs its real arch/threshold logic.
namespace
{
// Fill a zero-initialized comm with just the fields the decision reads. Filled by
// reference because ncclComm is not copyable.
void InitDdaDecisionComm(ncclComm& comm, const char* arch, int nRanks, int nNodes, bool symmetricSupport)
{
    comm.archName         = const_cast<char*>(arch);
    comm.nRanks           = nRanks;
    comm.nNodes           = nNodes;
    comm.symmetricSupport = symmetricSupport ? 1 : 0;
}

// count for a target byte size and datatype.
size_t CountForBytes(size_t bytes, ncclDataType_t dt)
{
    return bytes / ncclTypeSize(dt);
}
} // namespace

// AllReduce DDA decision cases. Named Rcclwrap so fixtures-debug CI selects
// them (Rcclwrap.* is the listed prefix for this file).
//
// gfx950 with symmetricSupport off: CE cannot run, so an 8 MiB call (at/above the
// 4 MiB CE minimum) must still take DDA rather than fall to the generic kernel.
TEST(Rcclwrap, Gfx950_SymOff_LargeMsg_TakesDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx950", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(8ull * 1024 * 1024, ncclFloat32);
    EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                               /*symEligible=*/false, /*query=*/false));
}

// gfx950, small message with CE unavailable: squarely in DDA's range, takes DDA.
TEST(Rcclwrap, Gfx950_SymOff_SmallMsg_TakesDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx950", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(2ull * 1024 * 1024, ncclFloat32);
    EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                               /*symEligible=*/false, /*query=*/false));
}

// gfx942 above its 8 MiB DDA cap: rcclDdaEnabled returns false, so no DDA.
TEST(Rcclwrap, Gfx942_SymOff_AboveCap_NoDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx942", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(9ull * 1024 * 1024, ncclFloat32);
    EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                                /*symEligible=*/false, /*query=*/false));
}


// gfx942 within its 8 MiB DDA cap: DDA takes the call.
TEST(Rcclwrap, Gfx942_InRange_TakesDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx942", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(6ull * 1024 * 1024, ncclFloat32);
    EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                               /*symEligible=*/false, /*query=*/false));
}

// gfx1250 has DDA enabled at 16 MiB (within the entry threshold); DDA is chosen
// over CE. CE/DDA arbitration at dispatch is handled by rcclCandSearch, not here.
TEST(Rcclwrap, Gfx1250_CeEligible_StillTakesDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx1250", 8, 1, /*symmetricSupport=*/true);
    size_t   count = CountForBytes(16ull * 1024 * 1024, ncclFloat32); // CE-eligible (4-256 MiB window) and within the DDA entry cap, divisible by 8
    EXPECT_TRUE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                               /*symEligible=*/false, /*query=*/false));
}

// gfx1250 still requires !symEligible: mixed-registration hangs are handled
// by agreeing across ranks in the symmetric path, not by taking DDA when
// one rank's windows look eligible. 256 KiB matches CHECK_COUNT in
// SymmetricAbortCheckModeMPITests.
TEST(Rcclwrap, Gfx1250_SymEligible_RejectsDda)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx1250", 2, 1, /*symmetricSupport=*/true);
    size_t   count = CountForBytes(256ull * 1024, ncclFloat32);
    EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(&comm, count, ncclFloat32,
                                                /*symEligible=*/true, /*query=*/false));
}

// An arch DDA never runs on: rcclDdaEnabled returns false, so no DDA on any size.
TEST(Rcclwrap, UnsupportedArch_NoDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx90a", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(2ull * 1024 * 1024, ncclFloat32);
    EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                                /*symEligible=*/false, /*query=*/false));
}

// ---------------------------------------------------------------------------
// rcclAlltoAllShouldTakeDdaPath: AlltoAll has no symmetric kernel, so DDA used
// to early-return on gfx1250 even when NCCL_CTA_POLICY_ZERO would take CE.
// When ceAlltoAllAllowed is true, DDA must yield. Default (CE not allowed)
// AlltoAll DDA on gfx1250 is unchanged. The window/CTA/graph probe itself is
// CeAlltoAllEligibilityTest; these cases only lock the helper's boolean.
TEST(Rcclwrap, AlltoAllDdaDecision_Gfx1250_CeNotAllowed_TakesDda)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx1250", 4, 1, /*symmetricSupport=*/true);
    // CeMPI_AlltoAll.FourRanks: 4 ranks * 65536 float32 * 4 B = 1 MiB (< 4 MiB cap).
    size_t totalBytes = 4ull * 65536 * sizeof(float);
    EXPECT_TRUE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/false));
}

TEST(Rcclwrap, AlltoAllDdaDecision_Gfx1250_CeAllowed_YieldsToCe)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx1250", 4, 1, /*symmetricSupport=*/true);
    size_t totalBytes = 4ull * 65536 * sizeof(float);
    EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/true));
}

TEST(Rcclwrap, AlltoAllDdaDecision_Gfx1250_TwoRankLlSize_CeAllowed_YieldsToCe)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx1250", 2, 1, /*symmetricSupport=*/true);
    // CeMPI_AlltoAll.TwoRanks: 2 * 4096 * 4 B = 32 KiB, DDA LL lane.
    size_t totalBytes = 2ull * 4096 * sizeof(float);
    EXPECT_TRUE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/false));
    EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/true));
}

TEST(Rcclwrap, AlltoAllDdaDecision_Gfx1250_AboveThreshold_NoDda)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx1250", 4, 1, /*symmetricSupport=*/true);
    size_t totalBytes = rcclDdaEntryThreshold(&comm, ncclFuncAlltoAll) + 1;
    EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/false));
}

TEST(Rcclwrap, AlltoAllDdaDecision_Gfx950_TooFewRanks_NoDda)
{
    ncclComm comm{};
    InitDdaDecisionComm(comm, "gfx950", 4, 1, /*symmetricSupport=*/true);
    size_t totalBytes = 1024ull * 1024;
    EXPECT_FALSE(rcclAlltoAllShouldTakeDdaPath(&comm, totalBytes, /*ceAlltoAllAllowed=*/false));
}

// gfx942/gfx950 DDA requires the full 8-GPU node; fewer ranks disables it.
TEST(Rcclwrap, Gfx950_TooFewRanks_NoDda)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx950", 4, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(2ull * 1024 * 1024, ncclFloat32);
    EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                                /*symEligible=*/false, /*query=*/false));
}

// Symmetric-kernel eligible buffers win outright: the DDA guard yields (returns false)
// regardless of arch/size.
TEST(Rcclwrap, SymEligible_YieldsToSymmetricKernel)
{
    auto comm = std::make_unique<ncclComm>();
    InitDdaDecisionComm(*comm, "gfx950", 8, 1, /*symmetricSupport=*/false);
    size_t   count = CountForBytes(2ull * 1024 * 1024, ncclFloat32);
    EXPECT_FALSE(rcclAllReduceShouldTakeDdaPath(comm.get(), count, ncclFloat32,
                                                /*symEligible=*/true, /*query=*/false));
}

// ---------------------------------------------------------------------------
// rcclCollectiveMustUseEnqueuePath: DDA/CE/GIN early-returns skip ncclEnqueueCheck.
// NCCL_CHECK_MODE, a suspended communicator and a revoked one must divert to
// enqueue so pointer checks, the suspend guard and the revoked rejection still run. Named Rcclwrap so fixtures-debug CI
// selects them (Rcclwrap.* is the listed prefix for this file).
// ---------------------------------------------------------------------------

TEST(Rcclwrap, EnqueueGuards_DefaultCheckModeAllowsAddonEarlyReturn)
{
    ncclComm comm{};
    comm.checkMode = ncclCheckModeDefault;
    EXPECT_FALSE(rcclCollectiveMustUseEnqueuePath(&comm));
}

TEST(Rcclwrap, EnqueueGuards_DebugLocalForcesEnqueue)
{
    ncclComm comm{};
    comm.checkMode = ncclCheckModeDebugLocal;
    EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(&comm));
}

TEST(Rcclwrap, EnqueueGuards_DebugGlobalForcesEnqueue)
{
    ncclComm comm{};
    comm.checkMode = ncclCheckModeDebugGlobal;
    EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(&comm));
}

TEST(Rcclwrap, EnqueueGuards_SuspendedForcesEnqueue)
{
    ncclComm comm{};
    comm.checkMode = ncclCheckModeDefault;
    ncclMemManager mgr{};
    comm.memManager = &mgr;
    __atomic_store_n(&mgr.released, 1, __ATOMIC_RELAXED);
    EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(&comm));
}

TEST(Rcclwrap, EnqueueGuards_RevokedForcesEnqueue)
{
    ncclComm comm{};
    comm.checkMode = ncclCheckModeDefault;
    __atomic_store_n(&comm.revokedFlag, 1u, __ATOMIC_RELAXED);
    EXPECT_TRUE(rcclCollectiveMustUseEnqueuePath(&comm));
}

// Call sites: DebugLocal must divert AllReduce / AllGather / AlltoAll / ReduceScatter
// through enqueue ArgsCheck. Two ranks so gfx1250 DDA is eligible if the guard is
// skipped; a host pointer then hangs in DDA waiting for rank 1. The isolated
// runner times that out. With the guard, ArgsCheck rejects the host pointer.
TEST(Rcclwrap, EnqueueGuards_DebugLocal_CollectivesRejectHostPointers)
{
    RUN_ISOLATED_TESTS(
        ProcessIsolatedTestRunner::TestConfig(
            "EnqueueGuards_DebugLocal_CollectivesRejectHostPointers",
            []()
            {
                int numDevices = 0;
                ASSERT_EQ(hipGetDeviceCount(&numDevices), hipSuccess);
                if(numDevices < 2)
                {
                    GTEST_SKIP() << "Needs 2 devices so DDA is eligible if enqueue is skipped.";
                }
                hipDeviceProp_t prop{};
                ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
                if(strncmp(prop.gcnArchName, "gfx1250", 7) != 0)
                {
                    GTEST_SKIP() << "2-rank DDA is eligible on gfx1250 only; other archs reject it either way.";
                }

                int        devs[2]   = {0, 1};
                ncclComm_t comms[2]  = {};
                ASSERT_EQ(ncclCommInitAll(comms, 2, devs), ncclSuccess);
                comms[0]->checkMode = ncclCheckModeDebugLocal;

                int cudaDev = 0;
                ASSERT_EQ(ncclCommCuDevice(comms[0], &cudaDev), ncclSuccess);
                ASSERT_EQ(hipSetDevice(cudaDev), hipSuccess);
                hipStream_t stream = nullptr;
                ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);

                float        hostSend = 1.f;
                float        hostRecv = 0.f;
                constexpr size_t kCount = 65536; // 256 KiB f32; gfx1250 DDA LL band

                EXPECT_EQ(ncclInvalidArgument,
                          ncclAllReduce(&hostSend, &hostRecv, kCount, ncclFloat32, ncclSum,
                                        comms[0], stream));
                EXPECT_EQ(ncclInvalidArgument,
                          ncclAllGather(&hostSend, &hostRecv, kCount, ncclFloat32, comms[0],
                                        stream));
                EXPECT_EQ(ncclInvalidArgument,
                          ncclAlltoAll(&hostSend, &hostRecv, kCount, ncclFloat32, comms[0],
                                       stream));
                EXPECT_EQ(ncclInvalidArgument,
                          ncclReduceScatter(&hostSend, &hostRecv, kCount, ncclFloat32, ncclSum,
                                            comms[0], stream));

                ASSERT_EQ(hipStreamDestroy(stream), hipSuccess);
                ASSERT_EQ(ncclCommDestroy(comms[0]), ncclSuccess);
                ASSERT_EQ(ncclCommDestroy(comms[1]), ncclSuccess);
            })
            .withNumGpus(2)
            .withTimeout(std::chrono::seconds(120)));
}

// ---------------------------------------------------------------------------
// Tests for skipPresetTopoMatching: gfx1250 skips Rome model matching.
// Runs on real GPU, initializes a communicator, and checks internal state.
// ---------------------------------------------------------------------------

TEST(SkipPresetTopoMatching, Gfx1250_SkipsRomeModelMatching)
{
    RUN_ISOLATED_TEST("Gfx1250_SkipsRomeModelMatching", []()
    {
        int numDevices = 0;
        ASSERT_EQ(hipGetDeviceCount(&numDevices), hipSuccess);
        if (numDevices < 1) {
            GTEST_SKIP() << "No devices available.";
        }

        // Check if this is gfx1250
        hipDeviceProp_t prop{};
        ASSERT_EQ(hipGetDeviceProperties(&prop, 0), hipSuccess);
        bool isGfx1250 = (strncmp(prop.gcnArchName, "gfx1250", 7) == 0);
        if (!isGfx1250) {
            GTEST_SKIP() << "Test only applicable on gfx1250 hardware.";
        }

        ncclComm_t commHandle{};
        ncclUniqueId id{};
        ASSERT_EQ(ncclGetUniqueId(&id), ncclSuccess);
        ASSERT_EQ(hipSetDevice(0), hipSuccess);
        ASSERT_EQ(ncclCommInitRank(&commHandle, 1, id, 0), ncclSuccess);

        // Cast to internal struct to access topo
        ncclComm* comm = commHandle;

        // gfx1250 should skip preset topo matching
        EXPECT_TRUE(comm->topo->skipPresetTopoMatching);
        // Rome model index should be NONE (no preset matched)
        EXPECT_EQ(comm->topo->romeTopoModelIdx, RCCL_ROME_TOPO_PRESET_MODEL_IDX_NONE);

        ASSERT_EQ(ncclCommDestroy(commHandle), ncclSuccess);
    });
}

// ---------------------------------------------------------------------------
// commSetUnrollFactor: RCCL_UNROLL_FACTOR validation against the running arch.
//
// Unroll factor 32 is compiled for gfx1250 only (see unroll_arch_requirement in
// src/device/generate.py). Requesting it on any other GPU used to be accepted and
// then dispatched into a device function table whose entries are all nullptr,
// which faults on the device.
//
// These assert the return code rather than which rejection branch ran, so they
// hold for a multi-arch build (where the factor is generated but arch-locked)
// and for a local-arch build (where it is not generated at all).
//
// commSetUnrollFactor reads only archName, nNodes and cuCount, so no GPU is
// needed. RCCL_PARAM caches RCCL_UNROLL_FACTOR in a function-local static,
// which is what the process isolation is for.
//
// They belong to the Rcclwrap suite because the fixtures-debug CI selection
// enumerates suite prefixes with no catch-all (test_categories_fixtures_debug
// .yaml and the unit_tests_fixtures_debug blocks under tools/scripts/
// test_runner/configs), and Rcclwrap.* is the only listed pattern this file
// matches. A suite of their own would never be run.
// ---------------------------------------------------------------------------
// Which unroll factors are arch-pinned is a build property, not a constant.
// BUILD_ALL_UNROLLS adds unroll 8 and 16 and leaves an existing pin in place.
// Ask the table for a pinned factor rather than hardcoding 32.
constexpr char kOtherArch[] = "gfx1200";

TEST(Rcclwrap, UnrollFactor_RejectsArchRestrictedUnrollOnOtherArch)
{
    int pinned = -1;
    for(int u = NCCL_UNROLL_1; u < NCCL_NUM_UNROLLS; ++u)
    {
        const char* requiredArch = ncclDevFuncUnrollArch[u];
        if(requiredArch == nullptr || IsArchMatch(kOtherArch, requiredArch)) continue;
        pinned = u;
        break;
    }
    if(pinned < 0)
    {
        GTEST_SKIP() << "no unroll factor in this build is pinned away from " << kOtherArch;
    }

    RUN_ISOLATED_TEST_WITH_ENV("UnrollFactor_RejectsArchRestrictedUnrollOnOtherArch",
      [pinned]() {
        ncclComm comm{};
        comm.archName = const_cast<char*>(kOtherArch);
        comm.nNodes   = 1;
        comm.cuCount  = 32;

        EXPECT_EQ(ncclInvalidArgument, commSetUnrollFactor(&comm))
          << "an unroll factor pinned to another arch must be refused on " << kOtherArch
          << ": its device function table has no entries for this arch";
      },
      {{"RCCL_UNROLL_FACTOR", std::to_string(pinned)}}
    );
}

TEST(Rcclwrap, UnrollFactor_RejectsOutOfRangeUnroll)
{
    RUN_ISOLATED_TEST_WITH_ENV("UnrollFactor_RejectsOutOfRangeUnroll",
      []() {
        ncclComm comm{};
        comm.archName = const_cast<char*>("gfx942");
        comm.nNodes   = 1;
        comm.cuCount  = 304;

        EXPECT_EQ(ncclInvalidArgument, commSetUnrollFactor(&comm))
          << "RCCL_UNROLL_FACTOR=99 is outside the unroll enum and must be refused";
      },
      {{"RCCL_UNROLL_FACTOR", "99"}}
    );
}

// At file scope so the isolated lambda below can name it without a capture.
constexpr char kUsableUnrollArch[] = "gfx942";

// The counterpart to the two rejections above: a validation that refused every
// value would satisfy them both. The factor cannot be hardcoded, because which
// unrolls exist depends on the build -- a local-arch build narrows the set to
// one or two (generate.py's calc_unroll_and_pipeline_for_local_arch), and none
// of them is common to every arch. So ask the tables which factor is usable
// here and assert that commSetUnrollFactor honors exactly that one.
TEST(Rcclwrap, UnrollFactor_AcceptsUsableUnroll)
{
    int usable = -1;
    for(int u = NCCL_UNROLL_1; u < NCCL_NUM_UNROLLS; ++u)
    {
        if(!ncclDevFuncUnrollGenerated[u]) continue;
        const char* requiredArch = ncclDevFuncUnrollArch[u];
        if(requiredArch != nullptr && !IsArchMatch(kUsableUnrollArch, requiredArch)) continue;
        usable = u;
        break;
    }
    if(usable < 0)
    {
        GTEST_SKIP() << "no unroll factor in this build is usable on " << kUsableUnrollArch;
    }

    RUN_ISOLATED_TEST_WITH_ENV("UnrollFactor_AcceptsUsableUnroll",
      [usable]() {
        ncclComm comm{};
        comm.archName = const_cast<char*>(kUsableUnrollArch);
        comm.nNodes   = 1;
        comm.cuCount  = 304;

        EXPECT_EQ(ncclSuccess, commSetUnrollFactor(&comm))
          << "unroll " << usable << " is generated and carries no arch restriction "
             "conflicting with " << kUsableUnrollArch << ", so it must be accepted";
        EXPECT_EQ(usable, comm.unroll)
          << "an accepted RCCL_UNROLL_FACTOR must be the factor actually installed";
      },
      {{"RCCL_UNROLL_FACTOR", std::to_string(usable)}}
    );
}

// Per-tier DDA caps: the arch table is the default, RCCL_DDA_* is the override.
// Isolated because the env lookups behind these accessors are cached per process.
// Pins the concrete gfx1250 AllReduce thresholds so that a silent zero-out
// of the table row is caught. Values must match rcclArchThresholds_gfx1250
// in tuning.cc.
TEST(RcclDdaTierThresholds, Gfx1250_NoEnv_UsesArchTable)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx1250_NoEnv_UsesArchTable",
        []()
        {
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx1250", 8, 1, /*symmetricSupport=*/false);
            comm->archThresholds = rcclGetArchThresholds("gfx1250");
            ASSERT_NE(comm->archThresholds, nullptr);
            // On an 8-rank gfx1250 comm the AR LL ceiling is 1 MiB (LL128 above it) and
            // the LL128 ceiling is 128 MiB; VMM ceiling is 16 MiB (above this, Ring/CE
            // takes over).
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce),
                      1ULL * 1024 * 1024);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllReduce),
                      128ULL * 1024 * 1024);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce),
                      16ULL * 1024 * 1024);
        },
        {});
}

// The rank-scaled caps from the 8-64 rank H13 sweep (AICOMRCCL-1756): below 8 ranks
// the totals stay in force, from 8 ranks each tier grows with the comm and is
// clipped at 256 MiB. ReduceScatter LL keeps its 1 MiB total below 32 ranks, and from 32 ranks
// ReduceScatter LL runs to 2 MiB and LL128 to 512 MiB. 32 ranks take the ddaLargeComm* AllReduce
// caps: LL to 2 MiB and LL128 to 64 MiB.
TEST(RcclDdaTierThresholds, Gfx1250_RankScaledCaps)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx1250_RankScaledCaps",
        []()
        {
            constexpr size_t KiB = 1024, MiB = 1024 * KiB;
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx1250", 4, 1, /*symmetricSupport=*/false);
            comm->archThresholds = rcclGetArchThresholds("gfx1250");
            ASSERT_NE(comm->archThresholds, nullptr);
            // 4 ranks: totals.
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce), 1 * MiB);
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllGather), 64 * KiB);
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncReduceScatter), 1 * MiB);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllGather), 128 * MiB);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncReduceScatter), 224 * MiB);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncReduceScatter), 0ul);
            for (int nRanks : {8, 16, 32, 64}) {
                comm->nRanks = nRanks;
                const size_t n = static_cast<size_t>(nRanks);
                EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce), nRanks == 32 ? 2 * MiB : 1 * MiB)
                    << nRanks; // not scaled, apart from the 32-rank cap
                EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllGather), n * 16 * KiB) << nRanks;
                EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncReduceScatter), nRanks >= 32 ? 2 * MiB : 1 * MiB)
                    << nRanks;
                EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllGather), std::min(n * 16 * MiB, 256 * MiB))
                    << nRanks;
                EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncReduceScatter),
                          nRanks >= 32 ? 512 * MiB : std::min(n * 32 * MiB, 256 * MiB))
                    << nRanks;
                EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncReduceScatter), n * 2 * MiB) << nRanks;
                // Unscaled tiers keep their totals, apart from the 32-rank AllReduce LL128 cap.
                EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllReduce), nRanks == 32 ? 64 * MiB : 128 * MiB)
                    << nRanks;
                EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce), 16 * MiB) << nRanks;
                EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAlltoAll), 128 * KiB) << nRanks;
            }
        },
        {});
}

// Only gfx1250 scales its caps with the comm: on gfx942/gfx950 a 64-rank comm resolves
// the same caps as an 8-rank one, and the two-shot ceilings keep the env defaults.
// On gfx1250 the LL128 two-shot ceiling follows its tier cap. The SPX AllReduce LL tier
// is not rank-scaled, so the LL two-shot ceiling keeps the env default there too.
TEST(RcclDdaTierThresholds, RankScalingOnlyOnGfx1250)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "RankScalingOnlyOnGfx1250",
        []()
        {
            constexpr size_t MiB = 1024 * 1024;
            auto comm = std::make_unique<ncclComm>();
            for (const char* arch : {"gfx942", "gfx950"})
            {
                InitDdaDecisionComm(*comm, arch, 8, 1, /*symmetricSupport=*/false);
                comm->archThresholds = rcclGetArchThresholds(arch);
                const size_t vmm8 = rcclDdaVmmThreshold(comm.get(), ncclFuncReduceScatter);
                const size_t ll8 = rcclDdaLLThreshold(comm.get(), ncclFuncAllGather);
                comm->nRanks = 64;
                EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncReduceScatter), vmm8) << arch;
                EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllGather), ll8) << arch;
                EXPECT_EQ(rcclDdaLLTwoShotThreshold(comm.get()), 2 * MiB) << arch;
                EXPECT_EQ(rcclDdaLL128TwoShotThreshold(comm.get()), 64 * MiB) << arch;
            }
            InitDdaDecisionComm(*comm, "gfx1250", 16, 1, /*symmetricSupport=*/false);
            comm->archThresholds = rcclGetArchThresholds("gfx1250");
            EXPECT_EQ(rcclDdaLLTwoShotThreshold(comm.get()), 2 * MiB);
            EXPECT_EQ(rcclDdaLL128TwoShotThreshold(comm.get()), 128 * MiB);
        },
        {});
}

// CE-Scratch is forced on gfx942/gfx950 as before and left to the kernel paths on
// gfx1250 (AICOMRCCL-2876).
TEST(RcclDdaTierThresholds, ForceCeScratchPerArch)
{
    EXPECT_FALSE(rcclGetArchThresholds("gfx1250")->forceCeScratch);
    EXPECT_TRUE(rcclGetArchThresholds("gfx950")->forceCeScratch);
    EXPECT_TRUE(rcclGetArchThresholds("gfx942")->forceCeScratch);
}

// Banked DDA IPC scratch is on by default on gfx950 and gfx942; gfx1250 has no DDA IPC path.
TEST(RcclDdaTierThresholds, IpcBankedScratchPerArch)
{
    EXPECT_FALSE(rcclGetArchThresholds("gfx1250")->ddaIpcBankedScratch);
    EXPECT_TRUE(rcclGetArchThresholds("gfx950")->ddaIpcBankedScratch);
    EXPECT_TRUE(rcclGetArchThresholds("gfx942")->ddaIpcBankedScratch);
}

// The banked archs' DDA IPC caps fit the banked layout: host copies stage below the banks, an AllGather shard in a bank.
TEST(RcclDdaTierThresholds, IpcBankedScratchFitsTheArchCaps)
{
    const size_t payload = nccl_dda_detail::ddaIpcPayloadBytes(DDA_IPC_BUFFER_SIZE, /*banked=*/true);
    for (const char* arch : {"gfx950", "gfx942"})
    {
        const rcclArchThresholds* t = rcclGetArchThresholds(arch);
        ASSERT_NE(t, nullptr);
        EXPECT_TRUE(t->ddaIpcBankedScratch);
        auto cap = [t](int f) { return std::max(t->ddaVmmMax[f], t->ddaVmmMaxGraph[f]); };
        for (int f : {ncclFuncAllReduce, ncclFuncReduceScatter, ncclFuncAlltoAll})
        {
            EXPECT_LE(cap(f), payload) << arch << " func " << f;
        }
        EXPECT_LE(cap(ncclFuncAllGather) / nccl_dda_detail::kDdaNranks, nccl_dda_detail::kDdaIpcStagingBankBytes) << arch;
    }
}

// The DDA IPC AllReduce tree kernel copies its own input up to 4 MiB on gfx942 and gfx950; gfx1250 keeps the host copy.
TEST(RcclDdaTierThresholds, DdaArTreeKernelCopyMaxPerArch)
{
    constexpr size_t MiB = 1024 * 1024;
    EXPECT_EQ(rcclGetArchThresholds("gfx1250")->ddaArTreeKernelCopyMaxBytes, 0u);
    EXPECT_EQ(rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX)->ddaArTreeKernelCopyMaxBytes, 0u);
    auto comm = std::make_unique<ncclComm>();
    for (const char* arch : {"gfx942", "gfx950"})
    {
        EXPECT_EQ(rcclGetArchThresholds(arch)->ddaArTreeKernelCopyMaxBytes, 4 * MiB) << arch;
        InitDdaDecisionComm(*comm, arch, 8, 1, /*symmetricSupport=*/false);
        comm->archThresholds = rcclGetArchThresholds(arch);
        EXPECT_EQ(rcclDdaIpcArTreeKernelCopyMaxBytes(comm.get()), 4 * MiB) << arch;
    }
    EXPECT_EQ(rcclDdaIpcArTreeKernelCopyMaxBytes(nullptr), 0u);
}

// Only the gfx1250 SPX table opens the AllGather TDM window.
TEST(RcclDdaTierThresholds, SymTdmWindowPerArch)
{
    constexpr size_t MiB = 1024 * 1024;
    const rcclArchThresholds* spx = rcclGetArchThresholds("gfx1250");
    ASSERT_NE(spx, nullptr);
    EXPECT_EQ(spx->symTdmMinR2[ncclFuncAllGather], 64 * MiB);
    EXPECT_EQ(spx->symTdmMaxR2[ncclFuncAllGather], 128 * MiB);
    EXPECT_EQ(spx->symTdmMaxR2Graph[ncclFuncAllGather], 4096 * MiB);
    EXPECT_EQ(spx->symTdmCrossTrayMaxR2[ncclFuncAllGather], 1024 * MiB);
    const rcclArchThresholds* tables[] = {spx, rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX),
                                          rcclGetArchThresholds("gfx950"), rcclGetArchThresholds("gfx942")};
    for (const rcclArchThresholds* t : tables)
    {
        ASSERT_NE(t, nullptr);
        for (int f = 0; f < RCCL_DDA_FUNC_COUNT; ++f)
        {
            if (t == spx && f == ncclFuncAllGather) continue;
            EXPECT_EQ(t->symTdmMinR2[f], 0u) << f;
            EXPECT_EQ(t->symTdmMaxR2[f], 0u) << f;
            EXPECT_EQ(t->symTdmMaxR2Graph[f], 0u) << f;
            EXPECT_EQ(t->symTdmCrossTrayMaxR2[f], 0u) << f;
        }
    }
}

// RCCL_TUNING_PARTITION_MODE: gfx1250 has its own DPX table, tuned on DPX nodes apart from
// the SPX one; the other archs return one table for every mode.
TEST(RcclDdaTierThresholds, TuningPartitionTablePerArch)
{
    const rcclArchThresholds* spx = rcclGetArchThresholds("gfx1250");
    const rcclArchThresholds* dpx = rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
    ASSERT_NE(spx, nullptr);
    ASSERT_NE(dpx, nullptr);
    EXPECT_EQ(spx, rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_SPX));
    EXPECT_NE(spx, dpx);
    EXPECT_NE(0, std::memcmp(spx, dpx, sizeof(*spx))) << "the DPX table carries its own tuning";
    // A few of the DPX-only entries, so a DPX value copied back over SPX shows up here.
    EXPECT_EQ(dpx->agRingLL128MaxPerRank, (size_t)16 * 1024 * 1024);
    EXPECT_EQ(dpx->arTreeLLMaxPerRank, (size_t)256 * 1024);
    EXPECT_EQ(dpx->ddaLLMax[ncclFuncAlltoAll], (size_t)128 * 1024);
    EXPECT_EQ(dpx->ddaLLMax[ncclFuncBroadcast], (size_t)16 * 1024);
    // The LL128 Broadcast ceilings cover the two-shot kernel: 8 MiB on DPX, 32 MiB on SPX.
    EXPECT_EQ(dpx->ddaLL128Max[ncclFuncBroadcast], (size_t)8 * 1024 * 1024);
    EXPECT_EQ(dpx->ddaLL128Max[ncclFuncAllReduce], (size_t)128 * 1024 * 1024);
    EXPECT_EQ(spx->ddaLL128Max[ncclFuncAllReduce], (size_t)128 * 1024 * 1024);
    EXPECT_EQ(spx->ddaLLMax[ncclFuncBroadcast], (size_t)16 * 1024);
    EXPECT_EQ(spx->ddaLL128Max[ncclFuncBroadcast], (size_t)32 * 1024 * 1024);
    EXPECT_NE(spx->agRingLL128MaxPerRank, dpx->agRingLL128MaxPerRank);
    // DPX sets total-byte broadcast ceilings. SPX leaves them 0.
    EXPECT_EQ(dpx->bcRingLLMaxBytes, (size_t)16 * 1024);
    EXPECT_EQ(dpx->bcRingLL128MaxBytes, (size_t)512 * 1024 * 1024);
    EXPECT_EQ(spx->bcRingLLMaxBytes, (size_t)0);
    EXPECT_EQ(spx->bcRingLL128MaxBytes, (size_t)0);
    for (const char* arch : {"gfx950", "gfx942"})
    {
        EXPECT_EQ(rcclGetArchThresholds(arch), rcclGetArchThresholds(arch, RCCL_TUNING_PARTITION_DPX)) << arch;
    }
}


TEST(RcclDdaTierThresholds, Gfx1250_EnvOverridesArchTable)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx1250_EnvOverridesArchTable",
        []()
        {
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx1250", 8, 1, /*symmetricSupport=*/false);
            comm->archThresholds = rcclGetArchThresholds("gfx1250");
            ASSERT_NE(comm->archThresholds, nullptr);

            constexpr size_t llEnv    = 16384;
            constexpr size_t ll128Env = 1048576;
            constexpr size_t vmmEnv   = 4194304;
            // Values differ from the table, so equality below can only come from the env.
            ASSERT_NE(comm->archThresholds->ddaLLMax[ncclFuncAllReduce], llEnv);
            ASSERT_NE(comm->archThresholds->ddaLL128Max[ncclFuncAllReduce], ll128Env);
            ASSERT_NE(comm->archThresholds->ddaVmmMax[ncclFuncAllReduce], vmmEnv);

            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce), llEnv);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllReduce), ll128Env);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce), vmmEnv);
        },
        {{"RCCL_DDA_LL_THRESHOLD", "16384"},
         {"RCCL_DDA_LL128_THRESHOLD", "1048576"},
         {"RCCL_DDA_THRESHOLD", "4194304"}});
}

// An arch with no threshold table (e.g. gfx90a, not in the tuning table)
// still gets base defaults from the resolvers -- the null-table path in
// rcclDdaLLThresholdTab/rcclDdaLL128ThresholdTab/rcclDdaVmmThresholdTab
// returns kDdaLL*BaseDefault, not 0. rcclDdaEnabled() returns false
// because gfx90a is not in the recognised-arch list, independent of the
// threshold value.
TEST(RcclDdaTierThresholds, UntunedArch_NoEnv_NoThresholds)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "UntunedArch_NoEnv_NoThresholds",
        []()
        {
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx90a", 8, 1, /*symmetricSupport=*/false);
            ASSERT_EQ(rcclGetArchThresholds(comm->archName), nullptr);
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce), kDdaLLBaseDefault);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAllReduce), kDdaLL128BaseDefault);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce), kDdaVmmBaseDefault);
            EXPECT_FALSE(rcclDdaEnabled(comm.get(), 1024, rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce)));
        },
        {});
}

// A comm assembled without archThresholds (unit tests) still resolves through
// its arch's table, including AlltoAll which has its own table slot.
TEST(RcclDdaTierThresholds, NoAttachedTable_ResolvesViaArchName)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "NoAttachedTable_ResolvesViaArchName",
        []()
        {
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx942", 8, 1, /*symmetricSupport=*/false);
            ASSERT_EQ(comm->archThresholds, nullptr);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAllReduce), rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAllReduce]);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAlltoAll), rcclGetArchThresholds("gfx942")->ddaVmmMax[ncclFuncAlltoAll]);

            InitDdaDecisionComm(*comm, "gfx1250", 8, 1, /*symmetricSupport=*/false);
            const rcclArchThresholds* table = rcclGetArchThresholds("gfx1250");
            ASSERT_NE(table, nullptr);
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAlltoAll), table->ddaLLMax[ncclFuncAlltoAll]);
            EXPECT_EQ(rcclDdaLL128Threshold(comm.get(), ncclFuncAlltoAll), table->ddaLL128Max[ncclFuncAlltoAll]);
            EXPECT_EQ(rcclDdaVmmThreshold(comm.get(), ncclFuncAlltoAll), rcclGetArchThresholds("gfx1250")->ddaVmmMax[ncclFuncAlltoAll]);
        },
        {});
}

// A tier the env disables must stay disabled even though the table sets it.
TEST(RcclDdaTierThresholds, Gfx1250_EnvZeroDisablesLlTier)
{
    RUN_ISOLATED_TEST_WITH_ENV(
        "Gfx1250_EnvZeroDisablesLlTier",
        []()
        {
            auto comm = std::make_unique<ncclComm>();
            InitDdaDecisionComm(*comm, "gfx1250", 8, 1, /*symmetricSupport=*/false);
            comm->archThresholds = rcclGetArchThresholds("gfx1250");
            ASSERT_NE(comm->archThresholds, nullptr);
            ASSERT_GT(comm->archThresholds->ddaLLMax[ncclFuncAllReduce], 0ul);
            EXPECT_EQ(rcclDdaLLThreshold(comm.get(), ncclFuncAllReduce), 0ul);
        },
        {{"RCCL_DDA_LL_THRESHOLD", "0"}});

}


// ---------------------------------------------------------------------------
// rcclSelectAlltoAll: decision per size-band (query=true, no GPU required).
//
// Tests exercise the priority chain for gfx1250 (fabric LL/LL128/VMM tiers)
// and gfx950/gfx942 (DDA-IPC tier), then the direct p2p fallback for an arch
// that has no DDA.
//
// CE_REGISTERED is excluded: ncclCeAvailable calls ncclCeImplemented which
// calls hipDriverGetVersion() -- not available in a no-GPU unit-test process.
// That path is covered by CE integration tests.
//
// The helper extends InitDdaDecisionComm with the fabric-resource sentinels
// that the DDA eligibility predicates require.
namespace
{
void InitA2ADecisionComm(ncclComm& comm, ncclTopoSystem& topo, const char* arch, int nRanks)
{
    InitDdaDecisionComm(comm, arch, nRanks, /*nNodes=*/1, /*symmetricSupport=*/false);
    comm.archThresholds        = rcclGetArchThresholds(arch);
    // rcclSelectAlltoAll dereferences comm->topo->pivotA2AEnabled as its first
    // predicate (before any arch or DDA logic). Zero-initialised: pivotA2AEnabled=false,
    // so the pivot branch is skipped and falls through to the DDA logic under test.
    comm.topo                  = &topo;
    // Sentinel pointers satisfy the non-null checks in the fabric eligibility
    // predicates (the values are never dereferenced by query=true calls).
    comm.bootstrap             = reinterpret_cast<void*>(0x1);
    comm.ddaFabricMemHandler   = reinterpret_cast<ncclFabricMemHandler*>(0x2);
    comm.ddaScratch            = reinterpret_cast<void*>(0x3);
    comm.ddaPeerPtrsDev        = reinterpret_cast<void*>(0x4);
    comm.ddaScratchBytes       = std::numeric_limits<size_t>::max();
    comm.ddaRegionLL           = {reinterpret_cast<void*>(0xc), std::numeric_limits<size_t>::max(),
                                  reinterpret_cast<void*>(0xd), reinterpret_cast<void**>(0xe)};
    comm.ddaRegionLL128        = {reinterpret_cast<void*>(0xf), std::numeric_limits<size_t>::max(),
                                  reinterpret_cast<void*>(0x10), reinterpret_cast<void**>(0x11)};
    comm.ddaFabricMaxBlocks    = DDA_FABRIC_MAXBLOCKS;
    comm.ddaFabricBarrierState =
        reinterpret_cast<nccl_dda_detail::DdaFabricBarrierState*>(0x5);
    comm.ddaLLEpochDev         = reinterpret_cast<uint32_t*>(0x6);
    comm.ddaLLEpochLen         = DDA_FABRIC_MAXBLOCKS;
    // Non-fabric archs take the DDA IPC branch, whose eligibility check wants the IPC handles.
    comm.ddaIpcMemHandler      = reinterpret_cast<ncclIpcMemHandler*>(0x7);
    comm.ddaIpcBarrierState    = reinterpret_cast<nccl_dda_detail::DdaIpcBarrierState*>(0x8);
}

// Distinct, 256-byte aligned send and receive buffers; selection reads only their addresses.
alignas(256) char a2aSendStorage[256];
alignas(256) char a2aRecvStorage[256];

// count is per-peer bytes / type size; totalBytes = count * type size * nRanks
ncclResult_t SelectA2A(ncclComm& comm, size_t totalBytes, rcclCollDecision& out, size_t sendOffset = 0,
                       size_t recvOffset = 0, ncclDataType_t datatype = ncclFloat32)
{
    size_t count = totalBytes / ncclTypeSize(datatype) / comm.nRanks;
    return rcclSelectAlltoAll(&comm, a2aSendStorage + sendOffset, a2aRecvStorage + recvOffset,
                              count, datatype, /*stream=*/nullptr,
                              /*query=*/true, /*graphCapturingHint=*/false, &out);
}
} // namespace

// gfx1250, message at the DDA-LL ceiling (ddaLLMax[A2A] = 128 KiB total):
// rcclSelectAlltoAll must choose RCCL_DDA_FABRIC_LL.
TEST(RcclAlltoAllDecision, Gfx1250_DdaLL_Band)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx1250", 4);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx1250");
    ASSERT_NE(tbl, nullptr);
    const size_t llMax = tbl->ddaLLMax[ncclFuncAlltoAll];
    ASSERT_GT(llMax, 0ul) << "gfx1250 must have a non-zero LL cap for AlltoAll";

    // Message at the ceiling; per-rank chunk is 16-byte aligned (LL eligibility).
    rcclCollDecision dec{};
    ASSERT_EQ(SelectA2A(*comm, llMax, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DDA_FABRIC_LL);
}

// gfx1250, message just above the LL ceiling and within the LL128 band
// (ddaLL128Max[A2A] = 64 MiB total on SPX):
// rcclSelectAlltoAll must choose RCCL_DDA_FABRIC_LL128.
TEST(RcclAlltoAllDecision, Gfx1250_DdaLL128_Band)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx1250", 4);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx1250");
    ASSERT_NE(tbl, nullptr);
    const size_t llMax    = tbl->ddaLLMax[ncclFuncAlltoAll];
    const size_t ll128Max = tbl->ddaLL128Max[ncclFuncAlltoAll];
    ASSERT_GT(llMax,    0ul) << "gfx1250 must have a non-zero LL cap for AlltoAll";
    ASSERT_GT(ll128Max, 0ul) << "gfx1250 must have a non-zero LL128 cap for AlltoAll";

    // One alignment step above the LL ceiling falls into the LL128 band (llMax < msg <= ll128Max).
    const size_t align      = 16u * (size_t)comm->nRanks;
    const size_t totalBytes = ((llMax + align) / align) * align;

    rcclCollDecision dec{};
    ASSERT_EQ(SelectA2A(*comm, totalBytes, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DDA_FABRIC_LL128);
}

// gfx1250: above the 64 MiB LL128 cap AlltoAll takes DDA VMM up to its 256 MiB cap, then Direct p2p.
TEST(RcclAlltoAllDecision, Gfx1250_AboveDdaCap_DirectFallback)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx1250", 4);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx1250");
    ASSERT_NE(tbl, nullptr);
    const size_t ll128Max = tbl->ddaLL128Max[ncclFuncAlltoAll];
    const size_t vmmMax   = tbl->ddaVmmMax[ncclFuncAlltoAll];
    ASSERT_GT(ll128Max, 0ul) << "gfx1250 must have a non-zero LL128 cap for AlltoAll";
    ASSERT_GT(vmmMax, ll128Max) << "gfx1250 VMM must cover AlltoAll above the LL128 cap";

    // One alignment step above each cap, and the VMM cap itself.
    const size_t align = 16u * (size_t)comm->nRanks;
    const std::pair<size_t, int> cases[] = {{((ll128Max + align) / align) * align, RCCL_DDA_FABRIC_VMM},
                                            {vmmMax, RCCL_DDA_FABRIC_VMM},
                                            {((vmmMax + align) / align) * align, RCCL_DIRECT_ALLTOALL}};
    for (const auto& c : cases)
    {
        rcclCollDecision dec{};
        ASSERT_EQ(SelectA2A(*comm, c.first, dec), ncclSuccess) << c.first;
        EXPECT_EQ(dec.algo, c.second) << c.first;
    }
}

// Builds a gfx1250 comm on one tuning-table partition and checks the AlltoAll path taken at each total size.
static void ExpectGfx1250A2aBands(rcclTuningPartition partition, int nRanks,
                                  const std::vector<std::pair<size_t, int>>& cases)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx1250", nRanks);
    comm->archThresholds = rcclGetArchThresholds("gfx1250", partition);
    ASSERT_NE(comm->archThresholds, nullptr);
    for (const auto& c : cases)
    {
        rcclCollDecision dec{};
        ASSERT_EQ(SelectA2A(*comm, c.first, dec), ncclSuccess) << nRanks << " " << c.first;
        EXPECT_EQ(dec.algo, c.second) << nRanks << " " << c.first;
    }
}

// gfx1250 SPX table: DDA LL to 128 KiB total, DDA LL128 above it to 64 MiB, DDA VMM past that, from 2 to 64 ranks.
TEST(RcclAlltoAllDecision, Gfx1250Spx_A2aBands)
{
    for (int nRanks : {2, 4, 8, 16, 32, 64})
    {
        const size_t align = 16u * (size_t)nRanks;
        ExpectGfx1250A2aBands(RCCL_TUNING_PARTITION_SPX, nRanks,
                              {{128ul << 10, RCCL_DDA_FABRIC_LL},
                               {(128ul << 10) + align, RCCL_DDA_FABRIC_LL128},
                               {32ul << 20, RCCL_DDA_FABRIC_LL128},
                               {64ul << 20, RCCL_DDA_FABRIC_LL128},
                               {(64ul << 20) + align, RCCL_DDA_FABRIC_VMM},
                               {128ul << 20, RCCL_DDA_FABRIC_VMM}});
    }
}

// gfx1250 DPX table, 8 ranks: DDA LL to 128 KiB total, DDA LL128 above it to 16 MiB, DDA VMM past that.
TEST(RcclAlltoAllDecision, Gfx1250Dpx_A2aBands)
{
    const int nRanks   = 8;
    const size_t align = 16u * (size_t)nRanks;
    ExpectGfx1250A2aBands(RCCL_TUNING_PARTITION_DPX, nRanks,
                          {{128ul << 10, RCCL_DDA_FABRIC_LL},
                           {(128ul << 10) + align, RCCL_DDA_FABRIC_LL128},
                           {16ul << 20, RCCL_DDA_FABRIC_LL128},
                           {(16ul << 20) + align, RCCL_DDA_FABRIC_VMM},
                           {32ul << 20, RCCL_DDA_FABRIC_VMM}});
}

// gfx1250 DPX table, 8 ranks, bf16: out of place, buffer offsets of 1 and 2 bytes take the band a 256-byte aligned
// call takes, so ranks whose buffers differ in alignment pick the same kernel. In place, every band, VMM included,
// takes Direct p2p.
TEST(RcclAlltoAllDecision, Gfx1250Dpx_A2aBandsIgnoreBufferAlignment)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx1250", 8);
    comm->archThresholds = rcclGetArchThresholds("gfx1250", RCCL_TUNING_PARTITION_DPX);
    ASSERT_NE(comm->archThresholds, nullptr);
    const size_t align = 16u * (size_t)comm->nRanks;
    const std::pair<size_t, int> cases[] = {{128ul << 10, RCCL_DDA_FABRIC_LL},
                                            {(128ul << 10) + align, RCCL_DDA_FABRIC_LL128},
                                            {16ul << 20, RCCL_DDA_FABRIC_LL128},
                                            {(16ul << 20) + align, RCCL_DDA_FABRIC_VMM}};
    const std::pair<size_t, size_t> offsets[] = {{0, 0}, {2, 0}, {0, 2}, {1, 1}};
    for (const auto& c : cases)
    {
        for (const auto& o : offsets)
        {
            rcclCollDecision dec{};
            ASSERT_EQ(SelectA2A(*comm, c.first, dec, o.first, o.second, ncclBfloat16), ncclSuccess) << c.first;
            EXPECT_EQ(dec.algo, c.second) << c.first << " send+" << o.first << " recv+" << o.second;
        }
        const size_t count = c.first / ncclTypeSize(ncclBfloat16) / comm->nRanks;
        for (size_t off : {size_t(0), size_t(2)})
        {
            rcclCollDecision dec{};
            ASSERT_EQ(rcclSelectAlltoAll(comm.get(), a2aRecvStorage + off, a2aRecvStorage + off, count, ncclBfloat16,
                                         /*stream=*/nullptr, /*query=*/true, /*graphCapturingHint=*/false, &dec),
                      ncclSuccess);
            EXPECT_EQ(dec.algo, RCCL_DIRECT_ALLTOALL) << c.first << " in place +" << off;
        }
    }
}

// gfx950, message at its DDA-IPC ceiling (ddaVmmMax[A2A] = 64 MiB):
// rcclSelectAlltoAll must choose RCCL_DDA_IPC.
TEST(RcclAlltoAllDecision, Gfx950_DdaIpc_Band)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx950", 8);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx950");
    ASSERT_NE(tbl, nullptr);
    const size_t ddaMax = tbl->ddaVmmMax[ncclFuncAlltoAll];
    ASSERT_GT(ddaMax, 0ul) << "gfx950 must have a non-zero DDA-IPC cap for AlltoAll";

    for (ncclDataType_t dt : {ncclFloat32, ncclBfloat16})
    {
        rcclCollDecision dec{};
        ASSERT_EQ(SelectA2A(*comm, ddaMax, dec, 0, 0, dt), ncclSuccess);
        EXPECT_EQ(dec.algo, RCCL_DDA_IPC) << dt;
        EXPECT_EQ(dec.nMaxChannels, uint32_t{DDA_IPC_MAXBLOCKS}) << dt;
    }
}

// gfx950, message above its 64 MiB DDA-IPC cap: falls to RCCL_DIRECT_ALLTOALL.
TEST(RcclAlltoAllDecision, Gfx950_AboveDdaCap_DirectFallback)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx950", 8);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx950");
    ASSERT_NE(tbl, nullptr);
    const size_t ddaMax = tbl->ddaVmmMax[ncclFuncAlltoAll];

    const size_t align      = 16u * (size_t)comm->nRanks;
    const size_t totalBytes = ((ddaMax + align) / align) * align;

    rcclCollDecision dec{};
    ASSERT_EQ(SelectA2A(*comm, totalBytes, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DIRECT_ALLTOALL);
}

// gfx950 runs DDA IPC AlltoAll above the old 4 MiB cap on the DDA IPC block cap; a 2-node comm takes Direct.
TEST(RcclAlltoAllDecision, Gfx950_DdaIpc_Above4MiB)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx950", 8);
    const size_t align = 16u * (size_t)comm->nRanks;
    for (size_t totalBytes : {(4ul << 20) + align, 8ul << 20, 16ul << 20, 32ul << 20})
    {
        rcclCollDecision dec{};
        ASSERT_EQ(SelectA2A(*comm, totalBytes, dec), ncclSuccess) << totalBytes;
        EXPECT_EQ(dec.algo, RCCL_DDA_IPC) << totalBytes;
        EXPECT_EQ(dec.nMaxChannels, uint32_t{DDA_IPC_MAXBLOCKS}) << totalBytes;
    }
    comm->nNodes = 2;
    rcclCollDecision dec{};
    ASSERT_EQ(SelectA2A(*comm, 16ul << 20, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DIRECT_ALLTOALL);
}

// gfx942, message one line above its 4 MiB DDA-IPC cap: falls to RCCL_DIRECT_ALLTOALL.
TEST(RcclAlltoAllDecision, Gfx942_AboveDdaCap_DirectFallback)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    InitA2ADecisionComm(*comm, *topo, "gfx942", 8);
    const rcclArchThresholds* tbl = rcclGetArchThresholds("gfx942");
    ASSERT_NE(tbl, nullptr);
    const size_t ddaMax = tbl->ddaVmmMax[ncclFuncAlltoAll];
    ASSERT_EQ(ddaMax, 4ul << 20);
    const size_t align = 16u * (size_t)comm->nRanks;

    rcclCollDecision dec{};
    ASSERT_EQ(SelectA2A(*comm, ddaMax, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DDA_IPC);
    ASSERT_EQ(SelectA2A(*comm, ddaMax + align, dec), ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DIRECT_ALLTOALL);
}

// An arch with no DDA support (gfx90a): any size must fall straight to
// RCCL_DIRECT_ALLTOALL because rcclDdaEnabled returns false for unknown archs.
TEST(RcclAlltoAllDecision, UnsupportedArch_DirectFallback)
{
    auto comm = std::make_unique<ncclComm>();
    auto topo = std::make_unique<ncclTopoSystem>();
    // rcclSelectAlltoAll dereferences comm->topo->pivotA2AEnabled as its first
    // predicate, so a topo is required. InitA2ADecisionComm attaches a zero-
    // initialised ncclTopoSystem (pivotA2AEnabled=false) and the DDA sentinels;
    // gfx90a exits rcclDdaEnabled early, so the sentinels are never dereferenced.
    InitA2ADecisionComm(*comm, *topo, "gfx90a", 8);

    rcclCollDecision dec{};
    ASSERT_EQ(rcclSelectAlltoAll(comm.get(), nullptr, nullptr, /*count=*/1024,
                                 ncclFloat32, nullptr, /*query=*/true,
                                 /*graphCapturingHint=*/false, &dec),
              ncclSuccess);
    EXPECT_EQ(dec.algo, RCCL_DIRECT_ALLTOALL);
}


// ---------------------------------------------------------------------------
// rcclAllGatherCeRegisteredWindow -- four-outcome gate test.
//
// The function is a pure CE-capability gate: recv registered AND totalBytes
// within ceRegMax[AG].  symMaxR2 arbitration is a selector-level concern
// (symEligible) and is intentionally absent here, matching AllReduce and
// AlltoAll.  gfx1250 tables: ceRegMax[AG] = 32 MiB (SPX), 0 (DPX).
// ---------------------------------------------------------------------------
namespace
{
rcclArchThresholds MakeAgCeRegTable(size_t ceRegMaxAg)
{
    rcclArchThresholds t{};
    for(int i = 0; i < NCCL_NUM_FUNCTIONS; ++i)
        t.ceRegMax[i] = SIZE_MAX;
    t.ceRegMax[ncclFuncAllGather] = ceRegMaxAg;
    return t;
}
} // namespace

// Outcome 1: recv not registered -> false regardless of size.
TEST(RcclAllGatherCeRegisteredWindow, RecvNotRegistered_ReturnsFalse)
{
    constexpr size_t kRegMax = 8ull * 1024 * 1024 * 1024;
    rcclArchThresholds tbl   = MakeAgCeRegTable(kRegMax);
    ncclComm mockComm{}; mockComm.archThresholds = &tbl;
    constexpr size_t kMid    = 4ull * 1024 * 1024;

    EXPECT_FALSE(rcclAllGatherCeRegisteredWindow(&mockComm, kMid,
                 ncclSymSendRegRecvNonreg, /*graphMode=*/false));
    EXPECT_FALSE(rcclAllGatherCeRegisteredWindow(&mockComm, kMid,
                 ncclSymSendNonregRecvNonreg, /*graphMode=*/false));
}

// Outcome 2: totalBytes > ceRegMax -> false (message too large for CE hardware).
TEST(RcclAllGatherCeRegisteredWindow, AboveCeRegMax_ReturnsFalse)
{
    constexpr size_t kRegMax = 8ull * 1024 * 1024 * 1024;
    rcclArchThresholds tbl   = MakeAgCeRegTable(kRegMax);
    ncclComm mockComm{}; mockComm.archThresholds = &tbl;

    EXPECT_FALSE(rcclAllGatherCeRegisteredWindow(&mockComm, kRegMax + 1,
                 ncclSymSendNonregRecvReg, /*graphMode=*/false));
    EXPECT_FALSE(rcclAllGatherCeRegisteredWindow(&mockComm, kRegMax + 1,
                 ncclSymSendRegRecvReg, /*graphMode=*/false));
}

// Outcome 3: totalBytes <= ceRegMax, recv registered, small message -> true.
// (symMaxR2 suppression is a selector-level concern; this function does not check it.)
TEST(RcclAllGatherCeRegisteredWindow, BelowCeRegMax_RecvRegistered_ReturnsTrue)
{
    constexpr size_t kRegMax = 8ull * 1024 * 1024 * 1024;
    rcclArchThresholds tbl   = MakeAgCeRegTable(kRegMax);
    ncclComm mockComm{}; mockComm.archThresholds = &tbl;
    constexpr size_t kSmall  = 2ull * 1024 * 1024;  // 2 MiB -- below symMaxR2 crossover

    EXPECT_TRUE(rcclAllGatherCeRegisteredWindow(&mockComm, kSmall,
                ncclSymSendNonregRecvReg, /*graphMode=*/false));
    EXPECT_TRUE(rcclAllGatherCeRegisteredWindow(&mockComm, kSmall,
                ncclSymSendRegRecvReg, /*graphMode=*/false));
}

// Outcome 4: exactly at ceRegMax, recv registered -> true (boundary is inclusive).
TEST(RcclAllGatherCeRegisteredWindow, AtCeRegMax_RecvRegistered_ReturnsTrue)
{
    constexpr size_t kRegMax = 8ull * 1024 * 1024 * 1024;
    rcclArchThresholds tbl   = MakeAgCeRegTable(kRegMax);
    ncclComm mockComm{}; mockComm.archThresholds = &tbl;

    EXPECT_TRUE(rcclAllGatherCeRegisteredWindow(&mockComm, kRegMax,
                ncclSymSendNonregRecvReg, /*graphMode=*/false));
    EXPECT_TRUE(rcclAllGatherCeRegisteredWindow(&mockComm, kRegMax,
                ncclSymSendRegRecvReg, /*graphMode=*/false));
}

} // namespace RcclUnitTesting
