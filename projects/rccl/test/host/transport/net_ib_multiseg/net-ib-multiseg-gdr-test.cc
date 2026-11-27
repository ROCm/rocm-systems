/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/transport/net_ib_multiseg/gdr.cc (NET_IB_MSEG_GDR_CC_PATH): IB-MSEG's GDR
// decision, which probes device 0 even with a peer memory client loaded. The answer is latched by std::call_once,
// so each case runs in its own process.

#include <gtest/gtest.h>

#include <cstring>

#include "../../../common/ProcessIsolatedTestRunner.hpp"
#include "ScopedHook.h"
#include "fakes/gdr_peermem_fakes.h"
#include "fakes/gdr_probe_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/os_fakes.h"
#include "net_ib_multiseg/common_mseg.h"

#include NET_IB_MSEG_GDR_CC_PATH

// gdr.cc reads these net_ib params through externs (net_ib/gdr.cc and net_ib/init.cc define them), and the fork's
// common.cc defines the device tables.
int64_t rcclParamForceEnableGdrdma() { return g_loadParam("RCCL_FORCE_ENABLE_GDRDMA", -1); }
int64_t ncclParamIbPciRelaxedOrdering() { return g_loadParam("IB_PCI_RELAXED_ORDERING", 2); }
struct IbMsegMergedDev IbMsegMergedDevs[MAX_IB_VDEVS];
struct IbMsegDev IbMsegDevs[MAX_IB_DEVS];
int IbMsegRelaxedOrderingEnabled = 0;

namespace {

constexpr const char* kHyperV = "Hyper-V UEFI Release v4.1";

using ParamHook = ScopedHook<int64_t(const char*, int64_t)>;

class NetIbMsegGdrMicrotestIsolated : public ::testing::Test {};

TEST_F(NetIbMsegGdrMicrotestIsolated, GdrSupport_ForceEnable_SucceedsWithoutScanningOrProbing) {
  RUN_ISOLATED_TEST("NetIbMsegGdr_ForceEnable", []() {
    ParamHook params(g_loadParam, [](const char* name, int64_t fallback) {
      return std::strcmp(name, "RCCL_FORCE_ENABLE_GDRDMA") == 0 ? int64_t{1} : fallback;
    });
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 0; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 0; });
    EXPECT_EQ(IbMsegGdrSupport(), ncclSuccess);
    EXPECT_EQ(scan.calls, 0);
    EXPECT_EQ(probe.calls, 0);
  });
}

TEST_F(NetIbMsegGdrMicrotestIsolated, GdrSupport_HyperVBlocklisted_FailsWithoutProbing) {
  RUN_ISOLATED_TEST("NetIbMsegGdr_HyperVBlocklisted", []() {
    ParamHook params(g_loadParam, [](const char* name, int64_t fallback) {
      return std::strcmp(name, "IB_PCI_RELAXED_ORDERING") == 0 ? int64_t{0} : fallback;
    });
    ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, SysfsAnswers(kHyperV, "1"));
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 1; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 1; });
    EXPECT_EQ(IbMsegGdrSupport(), ncclSystemError);
    EXPECT_EQ(probe.calls, 0);
  });
}

// The rule net_ib and IB-CAST do not have: a loaded peer memory client that cannot register on device 0 is not
// trusted.
TEST_F(NetIbMsegGdrMicrotestIsolated, GdrSupport_PeermemLoadedButProbeFails_DisablesGdr) {
  RUN_ISOLATED_TEST("NetIbMsegGdr_PeermemProbeFails", []() {
    struct ibv_context ctx {};
    IbMsegDevs[0].context = &ctx;
    IbMsegRelaxedOrderingEnabled = 1;
    ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, SysfsAnswers("Generic BIOS", "1"));
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 1; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [&](struct ibv_context* c, int ro) {
      EXPECT_EQ(c, &ctx);
      EXPECT_EQ(ro, 1);
      return 0;
    });
    EXPECT_EQ(IbMsegGdrSupport(), ncclSystemError);
    EXPECT_EQ(IbMsegGdrSupport(), ncclSystemError);
    EXPECT_EQ(scan.calls, 1);
    EXPECT_EQ(probe.calls, 1);
  });
}

TEST_F(NetIbMsegGdrMicrotestIsolated, GdrSupport_PeermemLoadedAndProbeCouldNotRun_KeepsPeermem) {
  RUN_ISOLATED_TEST("NetIbMsegGdr_PeermemProbeCouldNotRun", []() {
    ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, SysfsAnswers("Generic BIOS", "1"));
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 1; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return -1; });
    EXPECT_EQ(IbMsegGdrSupport(), ncclSuccess);
    EXPECT_EQ(probe.calls, 1);
  });
}

TEST_F(NetIbMsegGdrMicrotestIsolated, GdrSupport_PeermemLoadedAndProbeSucceeds_Succeeds) {
  RUN_ISOLATED_TEST("NetIbMsegGdr_PeermemProbeSucceeds", []() {
    ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, SysfsAnswers("Generic BIOS", "1"));
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 1; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [](struct ibv_context*, int) { return 1; });
    EXPECT_EQ(IbMsegGdrSupport(), ncclSuccess);
    EXPECT_EQ(IbMsegGdrSupport(), ncclSuccess);
    EXPECT_EQ(probe.calls, 1);
  });
}

struct NoPeermemCase {
  const char* name;
  int probe;
  ncclResult_t expected;
};

class NetIbMsegGdrNoPeermemMicrotestIsolated : public ::testing::TestWithParam<NoPeermemCase> {};

TEST_P(NetIbMsegGdrNoPeermemMicrotestIsolated, GdrSupport_NoPeermem_OnlyASuccessfulProbeEnablesGdr) {
  const NoPeermemCase c = GetParam();
  RUN_ISOLATED_TEST((std::string("NetIbMsegGdr_NoPeermem_") + c.name).c_str(), [c]() {
    ScopedHook sysfs(g_ncclOsTopoGetStrFromSys, SysfsAnswers("Generic BIOS", "1"));
    ScopedHook scan(g_ncclIbScanDefaultPeerMemClients, [] { return 0; });
    ScopedHook probe(g_ncclIbProbeGdrSupport, [c](struct ibv_context*, int) { return c.probe; });
    EXPECT_EQ(IbMsegGdrSupport(), c.expected);
    EXPECT_EQ(IbMsegGdrSupport(), c.expected);
    EXPECT_EQ(probe.calls, 1);
  });
}

INSTANTIATE_TEST_SUITE_P(NetIbMsegGdr, NetIbMsegGdrNoPeermemMicrotestIsolated,
                         ::testing::Values(NoPeermemCase{"ProbeSucceeds", 1, ncclSuccess},
                                           NoPeermemCase{"ProbeFails", 0, ncclSystemError},
                                           NoPeermemCase{"ProbeCouldNotRun", -1, ncclSystemError}),
                         [](const ::testing::TestParamInfo<NoPeermemCase>& info) { return info.param.name; });

}  // namespace
