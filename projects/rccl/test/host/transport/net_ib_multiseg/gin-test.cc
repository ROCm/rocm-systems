/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/transport/net_ib_multiseg/gin.cc: net_ib/gin-test.cc against the fork
 * (derived_transport_tests.cmake), then the fork's multi-segment tests.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <fcntl.h>
#include <unistd.h>

#include <string>

#include "fakes/hip_fakes.h"
#include "fakes/os_fakes.h"
#include "fakes/rccl_mseg_fakes.h"

#undef NET_IB_GIN_CC_PATH
#define NET_IB_GIN_CC_PATH "transport/net_ib_multiseg/shim/gin.cc"
// gin-test.cc's seam window defines these itself.
#undef ncclIbAcceptImpl
#undef ncclIbConnectImpl
#undef ncclIbCreateFlushQp
#undef ncclIbRegMrDmaBufInternal
#undef ncclIbSetTrafficClass
#define NetIbGinMicrotest NetIbMsegGinMicrotest
#include "transport/derived_transport_tests_begin.h"
#include "transport/net_ib/gin-test.cc"
#include "transport/derived_transport_tests_end.h"

namespace {

// The develop fixtures do not know the fork's fakes; put them back after every test.
class ResetRcclMsegFakesListener : public ::testing::EmptyTestEventListener {
  void OnTestEnd(const ::testing::TestInfo&) override { ResetRcclMsegFakes(); }
};
const bool g_resetRcclMsegFakes =
    (::testing::UnitTest::GetInstance()->listeners().Append(new ResetRcclMsegFakesListener), true);

// The RMA proxy's GIN listen marks the handle and the listen comm, so its classic comms skip the multi-segment
// layout. The GDAKI listen marks them too, but it is not built on AMD.
TEST_F(NetIbMsegGinMicrotest, GinListens_MarkHandleAndListenCommAsGin) {
  ScopedHook init(g_ncclSocketInit, [](ncclSocket*, const ncclSocketAddress*, uint64_t, ncclSocketType,
                                       volatile uint32_t*, int, int) { return ncclSuccess; });
  ScopedHook socketListen(g_ncclSocketListen, [](ncclSocket*) { return ncclSuccess; });
  ScopedHook address(g_ncclSocketGetAddr, [](ncclSocket*, ncclSocketAddress* out) {
    std::memset(out, 0, sizeof(*out));
    out->sa.sa_family = AF_INET;
    return ncclSuccess;
  });
  ScopedHook close(g_ncclSocketClose, [](ncclSocket*, bool) { return ncclSuccess; });
  ScopedHook mark(g_ginMarkListen, rcclIbMarkGinListen);
  unsigned char classicHandle[NCCL_NET_HANDLE_MAXSIZE] = {};
  unsigned char ginHandle[NCCL_NET_HANDLE_MAXSIZE] = {};
  void* classic = nullptr;
  void* gin = nullptr;

  ASSERT_EQ(IbMsegListen(nullptr, 0, classicHandle, &classic), ncclSuccess);
  ASSERT_EQ(IbMsegRmaIbProxy.listen(nullptr, 0, ginHandle, &gin), ncclSuccess);
  EXPECT_FALSE(static_cast<IbMsegListenComm*>(classic)->isGin);
  EXPECT_TRUE(static_cast<IbMsegListenComm*>(gin)->isGin);
  EXPECT_NE(std::memcmp(classicHandle, ginHandle, sizeof(ginHandle)), 0);
  EXPECT_EQ(IbMsegCloseListen(classic), ncclSuccess);
  EXPECT_EQ(IbMsegCloseListen(gin), ncclSuccess);
}

TEST_F(NetIbMsegGinMicrotest, CreateContext_MarksTheRmaListenCommAsGin) {
  GinCreateContextScene scene(/*nranks=*/1, /*rank=*/0);
  ncclRmaConfig_t config{};
  config.nContexts = 1;
  IbMsegRmaIbProxyCtx* contexts = nullptr;
  std::vector<void*> marked;
  ScopedHook mark(g_ginMarkListen, [&marked](void*, void* listenComm) { marked.push_back(listenComm); });

  ASSERT_EQ(IbMsegRmaIbProxyCreateContext(&scene.coll, &config, reinterpret_cast<void**>(&contexts)), ncclSuccess);
  EXPECT_EQ(marked, std::vector<void*>{&scene.listenToken});
  ASSERT_EQ(IbMsegRmaIbProxyDestroyContext(contexts), ncclSuccess);
  g_hostAllocs.Free(contexts);
}

}  // namespace
