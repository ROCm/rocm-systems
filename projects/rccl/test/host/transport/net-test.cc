/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/transport/net.cc, driven through a fake ncclNet_t.
// This TU #includes the hipified net.cc (NET_CC_PATH) so its file-static helpers
// are reachable. No GPU, no librccl.so, no network.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

// Include immintrin.h before the macro so gdrwrap.h's wc_store_fence() reaches ObserveSfence() on x86_64.
static void ObserveSfence();
#if defined(__x86_64__)
#include <immintrin.h>
#define _mm_sfence() ObserveSfence()
#endif

#include "ScopedHook.h"
#include "fakes/env_fakes.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/net_ib_cast_common_fakes.h"
#include "fakes/net_ib_cast_connect_fakes.h"
#include "fakes/net_ib_multiseg_fakes.h"
#include "fakes/proxy_fakes.h"
#include "fakes/rccl_wrap_fakes.h"
#include "fakes/rocmwrap_fakes.h"
#include "fakes/topo_net_stubs.h"
#include "fakes/topo_stubs.h"
#include "fakes/transport_net_ib_connect_net_fakes.h"
#include "fakes/transport_net_ib_fakes.h"
#include "fakes/transport_p2p_fakes.h"

// Routes every NCCL_PARAM / RCCL_PARAM in net.cc through g_loadParam on each call.
#include "fakes/param_redirect.h"

#include NET_CC_PATH

// init.cc data symbols. allocTracker is updated by the alloc.h calloc templates; a
// non-null ncclGdrCopy selects net.cc's GDRCopy arms.
struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};
gdr_t ncclGdrCopy = nullptr;

// The send connection a fence is checked against, and whether a fence ran while its GDRCopy sync word held the
// initial credit.
static sendNetResources* g_fenceWatch = nullptr;
static bool g_creditFenced = false;

static void ObserveSfence() {
  if (g_fenceWatch && g_fenceWatch->gdcSync && *g_fenceWatch->gdcSync == (uint64_t)-NCCL_STEPS) g_creditFenced = true;
}

namespace {

// ncclNet_t has no context argument on most slots, so the trampolines reach the
// fake through the instance the fixture installs.
struct FakeNet;
FakeNet* g_activeNet = nullptr;

struct FakeNet {
  ncclNetProperties_t props = DefaultProps();
  ncclResult_t propsResult = ncclSuccess;
  int lastPropsDev = -1;

  ncclResult_t listenResult = ncclSuccess;
  int listenCalls = 0;
  int lastListenDev = -1;
  void* lastListenCtx = nullptr;
  char listenComm = 0;  // its address is the listen comm handed out

  int setNetAttrCalls = 0;
  void* lastAttrCtx = nullptr;
  ncclNetAttr_t lastAttr{};

  // connect: hands out &sendComm, or nothing while commReady is false (still connecting).
  ncclResult_t connectResult = ncclSuccess;
  bool commReady = true;
  int connectCalls = 0;
  int lastConnectDev = -1;
  void* lastConnectCtx = nullptr;
  unsigned char lastConnectHandle[NCCL_NET_HANDLE_MAXSIZE] = {};
  void* lastDevHandleArg = nullptr;
  uint32_t lastDevHandleWord = 0;  // first word behind it: the channel id when it is an ncclNet_ctxt_t
  ncclNetDeviceHandle_t* offloadHandle = nullptr;  // written to *devHandle when set
  char sendComm = 0;

  // accept: like connect, hands out &recvComm unless commReady is false.
  ncclResult_t acceptResult = ncclSuccess;
  int acceptCalls = 0;
  void* lastAcceptListen = nullptr;
  char recvComm = 0;
  std::vector<void*> closedListens;

  struct MrCall {
    void* comm;
    void* data;
    size_t size;
    int type;
    uint64_t offset;
    int fd;
  };
  std::vector<MrCall> regMrs, regMrDmaBufs;
  ncclResult_t regMrResult = ncclSuccess;
  ncclResult_t regMrDmaBufResult = ncclSuccess;  // fails only DMA-BUF registration when set
  int getDeviceMrCalls = 0;
  std::vector<std::pair<void*, void*>> deregMrs;  // (comm, mhandle)
  ncclResult_t deregMrResult = ncclSuccess;
  std::vector<void*> closedSends, closedRecvs;

  // isend / test. A request is a token address; isendReady=false models a busy plugin.
  struct SendCall {
    void* data;
    size_t size;
    int tag;
    void* mhandle;
    void* phandle;
    void* requestIn;  // what *request held on entry (the optional-completion hint)
  };
  std::vector<SendCall> isends;
  bool isendReady = true;
  ncclResult_t isendResult = ncclSuccess;
  char requestTokens[64] = {};
  int nextToken = 0;
  int testDone = 1;
  std::vector<int> testSizes;  // per grouped receive; sizes default to 0
  ncclResult_t testResult = ncclSuccess;
  std::vector<void*> tested;

  // irecv / iflush / irecvConsumed. irecvReady=false models a busy plugin.
  struct RecvCall {
    void* comm;
    std::vector<void*> data;
    std::vector<size_t> sizes;
    std::vector<int> tags;
    std::vector<void*> mhandles;
    std::vector<void*> phandles;
    void* requestIn;
  };
  std::vector<RecvCall> irecvs, iflushes;
  bool irecvReady = true;
  ncclResult_t irecvResult = ncclSuccess, iflushResult = ncclSuccess, consumedResult = ncclSuccess;
  std::vector<std::pair<int, void*>> consumed;  // (n, request)

  static ncclNetProperties_t DefaultProps() {
    ncclNetProperties_t p{};
    p.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA;
    p.maxRecvs = 1;
    p.maxP2pBytes = MAX_NET_SIZE;
    return p;
  }

  ncclResult_t getProperties(int dev, ncclNetProperties_t* out) {
    lastPropsDev = dev;
    *out = props;
    return propsResult;
  }

  ncclResult_t listen(void* ctx, int dev, void* handle, void** comm) {
    ++listenCalls;
    lastListenCtx = ctx;
    lastListenDev = dev;
    if (listenResult != ncclSuccess) return listenResult;
    memset(handle, 0x5A, NCCL_NET_HANDLE_MAXSIZE);
    *comm = &listenComm;
    return ncclSuccess;
  }

  ncclResult_t connect(void* ctx, int dev, void* handle, void** comm, ncclNetDeviceHandle_t** devHandle) {
    ++connectCalls;
    lastConnectCtx = ctx;
    lastConnectDev = dev;
    memcpy(lastConnectHandle, handle, NCCL_NET_HANDLE_MAXSIZE);
    lastDevHandleArg = devHandle;
    memcpy(&lastDevHandleWord, devHandle, sizeof(lastDevHandleWord));
    if (offloadHandle) *devHandle = offloadHandle;
    if (commReady) *comm = &sendComm;
    return connectResult;
  }

  ncclResult_t accept(void* listenComm, void** comm, ncclNetDeviceHandle_t** devHandle) {
    ++acceptCalls;
    lastAcceptListen = listenComm;
    lastDevHandleArg = devHandle;
    memcpy(&lastDevHandleWord, devHandle, sizeof(lastDevHandleWord));
    if (offloadHandle) *devHandle = offloadHandle;
    if (commReady) *comm = &recvComm;
    return acceptResult;
  }
  ncclResult_t closeListen(void* comm) {
    closedListens.push_back(comm);
    return ncclSuccess;
  }

  // An mhandle is the registered address, so tests can tell which buffer it came from.
  ncclResult_t regMr(void* comm, void* data, size_t size, int type, void** mhandle) {
    regMrs.push_back({comm, data, size, type, 0, -1});
    *mhandle = data;
    return regMrResult;
  }
  ncclResult_t regMrDmaBuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd, void** mhandle) {
    regMrDmaBufs.push_back({comm, data, size, type, offset, fd});
    *mhandle = data;
    return regMrDmaBufResult != ncclSuccess ? regMrDmaBufResult : regMrResult;
  }
  ncclResult_t getDeviceMr(void*, void* mhandle, void** dptr) {
    ++getDeviceMrCalls;
    *dptr = static_cast<char*>(mhandle) + 1;
    return ncclSuccess;
  }
  ncclResult_t isend(void*, void* data, size_t size, int tag, void* mhandle, void* phandle, void** request) {
    isends.push_back({data, size, tag, mhandle, phandle, *request});
    *request = isendReady ? &requestTokens[nextToken++ % 64] : nullptr;
    return isendResult;
  }
  ncclResult_t test(void* request, int* done, int* sizes) {
    tested.push_back(request);
    *done = testDone;
    if (sizes) {
      sizes[0] = 0;
      for (size_t i = 0; i < testSizes.size(); i++) sizes[i] = testSizes[i];
    }
    return testResult;
  }
  ncclResult_t irecv(void* comm, int n, void** data, size_t* sizes, int* tags, void** mhandles, void** phandles,
                     void** request) {
    irecvs.push_back({comm, std::vector<void*>(data, data + n), std::vector<size_t>(sizes, sizes + n),
                      std::vector<int>(tags, tags + n), std::vector<void*>(mhandles, mhandles + n),
                      std::vector<void*>(phandles, phandles + n), *request});
    *request = irecvReady ? &requestTokens[nextToken++ % 64] : nullptr;
    return irecvResult;
  }
  ncclResult_t iflush(void* comm, int n, void** data, int* sizes, void** mhandles, void** request) {
    iflushes.push_back({comm, std::vector<void*>(data, data + n), std::vector<size_t>(sizes, sizes + n), {},
                        std::vector<void*>(mhandles, mhandles + n), {}, nullptr});
    *request = &requestTokens[nextToken++ % 64];
    return iflushResult;
  }
  ncclResult_t irecvConsumed(void*, int n, void* request) {
    consumed.push_back({n, request});
    return consumedResult;
  }

  ncclResult_t deregMr(void* comm, void* mhandle) {
    deregMrs.push_back({comm, mhandle});
    return deregMrResult;
  }
  ncclResult_t closeSend(void* comm) {
    closedSends.push_back(comm);
    return ncclSuccess;
  }
  ncclResult_t closeRecv(void* comm) {
    closedRecvs.push_back(comm);
    return ncclSuccess;
  }

  ncclResult_t setNetAttr(void* ctx, ncclNetAttr_t* attr) {
    ++setNetAttrCalls;
    lastAttrCtx = ctx;
    lastAttr = *attr;
    return ncclSuccess;
  }

  ncclNet_t vtable() {
    ncclNet_t v{};
    v.name = "FakeNet";
    v.getProperties = &FakeNet::TrampGetProperties;
    v.listen = &FakeNet::TrampListen;
    v.connect = &FakeNet::TrampConnect;
    v.accept = &FakeNet::TrampAccept;
    v.closeListen = &FakeNet::TrampCloseListen;
    v.regMr = &FakeNet::TrampRegMr;
    v.regMrDmaBuf = &FakeNet::TrampRegMrDmaBuf;
    v.getDeviceMr = &FakeNet::TrampGetDeviceMr;
    v.deregMr = &FakeNet::TrampDeregMr;
    v.isend = &FakeNet::TrampIsend;
    v.irecv = &FakeNet::TrampIrecv;
    v.iflush = &FakeNet::TrampIflush;
    v.irecvConsumed = &FakeNet::TrampIrecvConsumed;
    v.test = &FakeNet::TrampTest;
    v.closeSend = &FakeNet::TrampCloseSend;
    v.closeRecv = &FakeNet::TrampCloseRecv;
    v.setNetAttr = &FakeNet::TrampSetNetAttr;
    return v;
  }

 private:
  static ncclResult_t TrampGetProperties(int dev, ncclNetProperties_t* props) {
    return g_activeNet->getProperties(dev, props);
  }
  static ncclResult_t TrampListen(void* ctx, int dev, void* handle, void** comm) {
    return g_activeNet->listen(ctx, dev, handle, comm);
  }
  static ncclResult_t TrampConnect(void* ctx, int dev, void* handle, void** comm, ncclNetDeviceHandle_t** devHandle) {
    return g_activeNet->connect(ctx, dev, handle, comm, devHandle);
  }
  static ncclResult_t TrampAccept(void* listenComm, void** comm, ncclNetDeviceHandle_t** devHandle) {
    return g_activeNet->accept(listenComm, comm, devHandle);
  }
  static ncclResult_t TrampCloseListen(void* comm) { return g_activeNet->closeListen(comm); }
  static ncclResult_t TrampRegMr(void* comm, void* data, size_t size, int type, void** mhandle) {
    return g_activeNet->regMr(comm, data, size, type, mhandle);
  }
  static ncclResult_t TrampRegMrDmaBuf(void* comm, void* data, size_t size, int type, uint64_t offset, int fd,
                                       void** mhandle) {
    return g_activeNet->regMrDmaBuf(comm, data, size, type, offset, fd, mhandle);
  }
  static ncclResult_t TrampGetDeviceMr(void* comm, void* mhandle, void** dptr) {
    return g_activeNet->getDeviceMr(comm, mhandle, dptr);
  }
  static ncclResult_t TrampDeregMr(void* comm, void* mhandle) { return g_activeNet->deregMr(comm, mhandle); }
  static ncclResult_t TrampIsend(void* comm, void* data, size_t size, int tag, void* mhandle, void* phandle,
                                 void** request) {
    return g_activeNet->isend(comm, data, size, tag, mhandle, phandle, request);
  }
  static ncclResult_t TrampTest(void* request, int* done, int* sizes) {
    return g_activeNet->test(request, done, sizes);
  }
  static ncclResult_t TrampIrecv(void* comm, int n, void** data, size_t* sizes, int* tags, void** mhandles,
                                 void** phandles, void** request) {
    return g_activeNet->irecv(comm, n, data, sizes, tags, mhandles, phandles, request);
  }
  static ncclResult_t TrampIflush(void* comm, int n, void** data, int* sizes, void** mhandles, void** request) {
    return g_activeNet->iflush(comm, n, data, sizes, mhandles, request);
  }
  static ncclResult_t TrampIrecvConsumed(void* comm, int n, void* request) {
    return g_activeNet->irecvConsumed(comm, n, request);
  }
  static ncclResult_t TrampCloseSend(void* comm) { return g_activeNet->closeSend(comm); }
  static ncclResult_t TrampCloseRecv(void* comm) { return g_activeNet->closeRecv(comm); }
  static ncclResult_t TrampSetNetAttr(void* ctx, ncclNetAttr_t* attr) { return g_activeNet->setNetAttr(ctx, attr); }
};

class NetMicrotestBase : public ::testing::Test {
 protected:
  FakeNet net_;
  ncclNet_t vtable_{};
  ncclProxyState proxyState_{};
  ncclNet_t savedNetIb_{};
  bool usingNetIb_ = false;
  ncclNet_t savedNetIbMseg_{};
  bool usingNetIbMseg_ = false;

  // Runs the proxy on ncclNetIb, wired to the fake net (a copy of vtable_ as it is now). net.cc keys
  // IB-only paths off that address.
  void UseIbPlugin() {
    if (!usingNetIb_) savedNetIb_ = ncclNetIb;
    usingNetIb_ = true;
    ncclNetIb = vtable_;
    proxyState_.ncclNet = &ncclNetIb;
  }

  // The same on ncclNetIbMseg, net_ib's IB-MSEG copy.
  void UseIbMsegPlugin() {
    if (!usingNetIbMseg_) savedNetIbMseg_ = ncclNetIbMseg;
    usingNetIbMseg_ = true;
    ncclNetIbMseg = vtable_;
    proxyState_.ncclNet = &ncclNetIbMseg;
  }

  void SetUp() override {
    g_activeNet = &net_;
    // A healthy device for alloc.h's calloc/free paths: capture-mode swaps, side streams,
    // memsets and syncs succeed, and every allocation is its own base address.
    g_hipAsyncOpsResult = hipSuccess;
    g_hipDeviceGetPCIBusIdResult = hipSuccess;
    g_hipStreamCreateResult = hipSuccess;
    g_hipStreamSynchronize = [](hipStream_t) { return hipSuccess; };
    g_hipMemGetAddressRange = [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
      *base = ptr;
      *size = 0;
      return hipSuccess;
    };
    vtable_ = net_.vtable();
    proxyState_.ncclNet = &vtable_;
    proxyState_.netContext = &net_;
    std::call_once(rcclDetectIBNicsOnce, [] {});  // rcclUseAinic() must never scan the host's sysfs
  }

  void TearDown() override {
    if (usingNetIb_) ncclNetIb = savedNetIb_;
    if (usingNetIbMseg_) ncclNetIbMseg = savedNetIbMseg_;
    g_activeNet = nullptr;
    rcclPrimaryNicInfo = {rcclIBNicTypeUnknown, 0, 0};
    ncclGdrCopy = nullptr;
    ResetRocmWrapFakes();
    ResetNcclFakes();
    ResetHipFakes();
    ResetProxyFakes();
    ResetRcclWrapFakes();
    ResetTopoStubs();
    ResetNetIbCastCommonFakes();
    ResetNetIbCastConnectFakes();
    ResetNetIbMultisegFakes();
    ResetTransportNetIbConnectNetFakes();
    ResetTransportNetIbFakes();
    ResetTransportP2pFakes();
    ResetEnvFakes();
  }
};

// ---------------------------------------------------------------------------
// IB NIC detection (rcclDetectIBNics, readIBNicRate, rcclUseAinic)
// ---------------------------------------------------------------------------

class NetIbNicDetectMicrotest : public NetMicrotestBase {
 protected:
  std::filesystem::path root_;
  const char* savedPath_ = sysfsIBPath;
  std::string rootStr_;

  void SetUp() override {
    NetMicrotestBase::SetUp();
    char tmpl[] = "/tmp/net-ib-sysfs-XXXXXX";
    ASSERT_NE(mkdtemp(tmpl), nullptr);
    root_ = tmpl;
    rootStr_ = root_.string();
    sysfsIBPath = rootStr_.c_str();
    rcclPrimaryNicInfo = {rcclIBNicTypeUnknown, 0, 0};
  }

  void TearDown() override {
    sysfsIBPath = savedPath_;
    std::filesystem::remove_all(root_);
    NetMicrotestBase::TearDown();
  }

  static void WriteFile(const std::filesystem::path& p, const std::string& text) {
    std::filesystem::create_directories(p.parent_path());
    std::ofstream(p) << text << "\n";
  }

  // One /sys/class/infiniband/<name> entry with the given PCI ids and per-port rate strings.
  void AddDevice(const std::string& name, const std::string& vendor, const std::string& device,
                 std::initializer_list<std::string> portRates = {}) {
    WriteFile(root_ / name / "device" / "vendor", vendor);
    WriteFile(root_ / name / "device" / "device", device);
    int port = 1;
    for (const auto& rate : portRates) WriteFile(root_ / name / "ports" / std::to_string(port++) / "rate", rate);
  }
};

TEST_F(NetIbNicDetectMicrotest, ReadIbNicRate_SeveralPorts_ReturnsHighestParsableRate) {
  AddDevice("mlx5_0", "0x15b3", "0x1021", {"100 Gb/sec (4X EDR)", "400 Gb/sec (4X NDR)", "garbage", "200 Gb/sec"});

  EXPECT_EQ(readIBNicRate("mlx5_0"), 400);
}

TEST_F(NetIbNicDetectMicrotest, ReadIbNicRate_NoPortsDir_ReturnsZero) {
  AddDevice("mlx5_0", "0x15b3", "0x1021");

  EXPECT_EQ(readIBNicRate("mlx5_0"), 0);
}

TEST_F(NetIbNicDetectMicrotest, Detect_NetEnvRocmIb_ForcesAinicWithoutScanning) {
  SetMicroEnv("NCCL_NET", "rocm-ib");
  sysfsIBPath = "/nonexistent/net-ib-sysfs";

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeAINIC);
}

TEST_F(NetIbNicDetectMicrotest, Detect_NoSysfsDir_ReportsDefault) {
  sysfsIBPath = "/nonexistent/net-ib-sysfs";

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeDefault);
}

TEST_F(NetIbNicDetectMicrotest, Detect_MlxMajority_ReportsMlxCountAndRate) {
  AddDevice("mlx5_0", "0x15b3", "0x1021", {"200 Gb/sec (4X HDR)"});
  AddDevice("mlx5_1", "0x15b3", "0x1021", {"200 Gb/sec (4X HDR)"});
  AddDevice("ionic_0", "0x1dd8", "0x1002", {"400 Gb/sec"});

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeMLX);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 2);
  EXPECT_EQ(rcclPrimaryNicInfo.rate, 200);
}

TEST_F(NetIbNicDetectMicrotest, Detect_AinicDeviceIdPrefix_ReportsAinic) {
  AddDevice("ionic_0", "0x1dd8", "0x1002", {"400 Gb/sec"});

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeAINIC);
  EXPECT_EQ(rcclPrimaryNicInfo.rate, 400);
}

TEST_F(NetIbNicDetectMicrotest, Detect_Bnxt2Device_ReportsBnxt2) {
  AddDevice("bnxt_re0", "0x14e4", "0x1760");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeBNXT2);
}

TEST_F(NetIbNicDetectMicrotest, Detect_UnknownVendors_ReportsDefaultWithCount) {
  AddDevice("rxe0", "0x8086", "0x1592");
  AddDevice("rxe1", "0x8086", "0x1592");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeDefault);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 2);
}

TEST_F(NetIbNicDetectMicrotest, Detect_MissingPciIds_IgnoresDevice) {
  AddDevice("mlx5_0", "0x15b3", "0x1021");
  std::filesystem::create_directories(root_ / "broken0" / "device");
  WriteFile(root_ / "broken1" / "device" / "vendor", "0x15b3");  // device id missing

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeMLX);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 1);
}

TEST_F(NetIbNicDetectMicrotest, Detect_KnownVendorUnknownDevice_CountsAsDefault) {
  AddDevice("ionic_0", "0x1dd8", "0x2001");
  AddDevice("bnxt_re0", "0x14e4", "0x1751");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeDefault);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 2);
}

TEST_F(NetIbNicDetectMicrotest, Detect_AinicRoceDisabled_CountsAinicAsDefault) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_AINIC_ROCE", 0}}));
  AddDevice("ionic_0", "0x1dd8", "0x1002");
  AddDevice("ionic_1", "0x1dd8", "0x1002");
  AddDevice("mlx5_0", "0x15b3", "0x1021");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeDefault);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 2);
}

TEST_F(NetIbNicDetectMicrotest, Detect_AinicRoceEnforced_CountsOtherVendorsAsDefault) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_AINIC_ROCE", 1}}));
  AddDevice("mlx5_0", "0x15b3", "0x1021");
  AddDevice("mlx5_1", "0x15b3", "0x1021");
  AddDevice("ionic_0", "0x1dd8", "0x1002");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeDefault);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 2);
}

TEST_F(NetIbNicDetectMicrotest, Detect_IbHcaList_CountsOnlyListedDevices) {
  SetMicroEnv("NCCL_IB_HCA", "=ionic_0");
  AddDevice("mlx5_0", "0x15b3", "0x1021");
  AddDevice("mlx5_1", "0x15b3", "0x1021");
  AddDevice("ionic_0", "0x1dd8", "0x1002");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeAINIC);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 1);
}

TEST_F(NetIbNicDetectMicrotest, Detect_IbHcaExclusion_SkipsListedDevices) {
  SetMicroEnv("NCCL_IB_HCA", "^mlx5");
  AddDevice("mlx5_0", "0x15b3", "0x1021");
  AddDevice("mlx5_1", "0x15b3", "0x1021");
  AddDevice("ionic_0", "0x1dd8", "0x1002");

  rcclDetectIBNics();

  EXPECT_EQ(rcclPrimaryNicInfo.type, rcclIBNicTypeAINIC);
  EXPECT_EQ(rcclPrimaryNicInfo.count, 1);
}

TEST_F(NetIbNicDetectMicrotest, PrimaryNicQueries_DetectionDone_ReturnCachedInfo) {
  rcclPrimaryNicInfo = {rcclIBNicTypeAINIC, 400, 2};
  EXPECT_TRUE(rcclUseAinic());
  EXPECT_EQ(rcclPrimaryNic().count, 2);

  rcclPrimaryNicInfo = {rcclIBNicTypeMLX, 200, 1};
  EXPECT_FALSE(rcclUseAinic());
}

// ---------------------------------------------------------------------------
// Network attribute hints (populateCommNetAttrs, setNetAttrs, setXferNetAttrs)
// ---------------------------------------------------------------------------

class NetAttrsMicrotest : public NetMicrotestBase {
 protected:
  ncclComm comm_{};
  ncclConnector conn_{};
  ncclProxyArgs args_{};
};

TEST_F(NetAttrsMicrotest, PopulateCommAttrs_P2pConnector_CapsPeersByP2pChannels) {
  conn_.p2pOnly = 1;
  comm_.nRanks = 64;
  comm_.p2pnChannels = 4;
  comm_.p2pnChannelsPerPeer = 2;
  ncclNetAttr_t attr;

  populateCommNetAttrs(&comm_, &conn_, &attr);

  EXPECT_EQ(attr.sendCommAttr.maxConcurrentPeers, 4 * NCCL_MAX_DEV_WORK_P2P_PER_BATCH);
  EXPECT_EQ(attr.recvCommAttr.maxConcurrentPeers, 4 * NCCL_MAX_DEV_WORK_P2P_PER_BATCH);
  EXPECT_EQ(attr.sendCommAttr.maxFlowsPerPeer, 2);
  EXPECT_EQ(attr.recvCommAttr.maxFlowsPerPeer, 2);
  EXPECT_EQ(attr.sendCommAttr.minConcurrentPeers, 1);
  EXPECT_EQ(attr.recvCommAttr.minFlowsPerPeer, 1);
  EXPECT_EQ(attr.op, BIT(ncclFuncSend) | BIT(ncclFuncRecv) | BIT(ncclFuncAlltoAll) | BIT(ncclFuncScatter) |
                       BIT(ncclFuncGather));
  EXPECT_EQ(attr.algo, (uint32_t)NCCL_NET_ATTR_UNDEF);
}

TEST_F(NetAttrsMicrotest, PopulateCommAttrs_FewRanks_CapsPeersByRankCount) {
  conn_.p2pOnly = 1;
  comm_.nRanks = 3;
  comm_.p2pnChannels = 4;
  ncclNetAttr_t attr;

  populateCommNetAttrs(&comm_, &conn_, &attr);

  EXPECT_EQ(attr.sendCommAttr.maxConcurrentPeers, 3);
}

TEST_F(NetAttrsMicrotest, PopulateCommAttrs_CollectiveConnector_UsesTreeFanoutAndChannels) {
  comm_.nRanks = 64;
  comm_.nChannels = 8;
  ncclNetAttr_t attr;

  populateCommNetAttrs(&comm_, &conn_, &attr);

  EXPECT_EQ(attr.sendCommAttr.maxConcurrentPeers, (NCCL_MAX_TREE_ARITY - 1) * 2);
  EXPECT_EQ(attr.recvCommAttr.maxConcurrentPeers, (NCCL_MAX_TREE_ARITY - 1) * 2);
  EXPECT_EQ(attr.sendCommAttr.maxFlowsPerPeer, 8);
  EXPECT_EQ(attr.recvCommAttr.maxFlowsPerPeer, 8);
  EXPECT_EQ(attr.op, (uint32_t)NCCL_NET_ATTR_UNDEF);
}

TEST_F(NetAttrsMicrotest, PopulateCommAttrs_CollectiveFewRanks_CapsPeersByRankCount) {
  comm_.nRanks = 2;
  ncclNetAttr_t attr;

  populateCommNetAttrs(&comm_, &conn_, &attr);

  EXPECT_EQ(attr.recvCommAttr.maxConcurrentPeers, 2);
}

TEST_F(NetAttrsMicrotest, SetNetAttrs_PluginSupportsHints_ForwardsAndCaches) {
  ncclNetAttr_t attr = NCCL_NET_ATTR_INIT;
  attr.op = BIT(ncclFuncAllReduce);

  setNetAttrs(&proxyState_, &attr);

  EXPECT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttrCtx, &net_);
  EXPECT_EQ(net_.lastAttr.op, BIT(ncclFuncAllReduce));
  EXPECT_EQ(proxyState_.netAttr.op, BIT(ncclFuncAllReduce));
}

TEST_F(NetAttrsMicrotest, SetNetAttrs_PluginWithoutHints_LeavesCacheUntouched) {
  vtable_.setNetAttr = nullptr;
  proxyState_.netAttr.op = 7;
  ncclNetAttr_t attr = NCCL_NET_ATTR_INIT;

  setNetAttrs(&proxyState_, &attr);

  EXPECT_EQ(proxyState_.netAttr.op, 7u);
}

TEST_F(NetAttrsMicrotest, SetXferAttrs_SendCollective_PinsSendPeersFlowsAndAlgo) {
  proxyState_.netAttr = NCCL_NET_ATTR_INIT;
  args_.nPeers = 2;
  args_.minPeers = 2;
  args_.nChannels = 4;
  args_.collAPI = ncclFuncAllReduce;
  args_.algorithm = NCCL_ALGO_RING;
  args_.protocol = NCCL_PROTO_SIMPLE;

  setXferNetAttrs(&proxyState_, &args_, /*send=*/1);

  ASSERT_EQ(net_.setNetAttrCalls, 1);
  const ncclNetAttr_t& a = net_.lastAttr;
  EXPECT_EQ(a.sendCommAttr.minConcurrentPeers, 2);
  EXPECT_EQ(a.sendCommAttr.maxConcurrentPeers, 2);
  EXPECT_EQ(a.sendCommAttr.minFlowsPerPeer, 4);
  EXPECT_EQ(a.sendCommAttr.maxFlowsPerPeer, 4);
  EXPECT_EQ(a.recvCommAttr.maxConcurrentPeers, NCCL_NET_ATTR_UNDEF);
  EXPECT_EQ(a.op, BIT(ncclFuncAllReduce));
  EXPECT_EQ(a.algo, BIT(NCCL_ALGO_RING));
  EXPECT_EQ(a.proto, BIT(NCCL_PROTO_SIMPLE));
}

TEST_F(NetAttrsMicrotest, SetXferAttrs_RecvP2p_PinsRecvPeersAndLeavesAlgoUnset) {
  proxyState_.netAttr = NCCL_NET_ATTR_INIT;
  args_.nPeers = 3;
  args_.nChannels = 1;
  args_.collAPI = ncclFuncRecv;

  setXferNetAttrs(&proxyState_, &args_, /*send=*/0);

  ASSERT_EQ(net_.setNetAttrCalls, 1);
  const ncclNetAttr_t& a = net_.lastAttr;
  EXPECT_EQ(a.recvCommAttr.maxConcurrentPeers, 3);
  EXPECT_EQ(a.recvCommAttr.minFlowsPerPeer, 1);
  EXPECT_EQ(a.sendCommAttr.maxConcurrentPeers, NCCL_NET_ATTR_UNDEF);
  EXPECT_EQ(a.op, BIT(ncclFuncRecv));
  EXPECT_EQ(a.algo, (uint32_t)NCCL_NET_ATTR_UNDEF);
}

// NCCL 2.32.6: the AlltoAll NET peer envelope reaches the plugin as distinct min and max concurrent peers.
TEST_F(NetAttrsMicrotest, SetXferAttrs_RecvAlltoAll_SplitsMinAndMaxPeers) {
  proxyState_.netAttr = NCCL_NET_ATTR_INIT;
  args_.nPeers = 6;
  args_.minPeers = 2;
  args_.nChannels = 1;
  args_.collAPI = ncclFuncAlltoAll;

  setXferNetAttrs(&proxyState_, &args_, /*send=*/0);

  ASSERT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.recvCommAttr.minConcurrentPeers, 2);
  EXPECT_EQ(net_.lastAttr.recvCommAttr.maxConcurrentPeers, 6);
}

// The send arm carries the same envelope, and only a min that differs from the max can tell
// sendCommAttr.minConcurrentPeers = args->minPeers from = args->nPeers.
TEST_F(NetAttrsMicrotest, SetXferAttrs_SendAlltoAll_SplitsMinAndMaxPeers) {
  proxyState_.netAttr = NCCL_NET_ATTR_INIT;
  args_.nPeers = 6;
  args_.minPeers = 2;
  args_.nChannels = 1;
  args_.collAPI = ncclFuncAlltoAll;

  setXferNetAttrs(&proxyState_, &args_, /*send=*/1);

  ASSERT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.sendCommAttr.minConcurrentPeers, 2);
  EXPECT_EQ(net_.lastAttr.sendCommAttr.maxConcurrentPeers, 6);
  EXPECT_EQ(net_.lastAttr.recvCommAttr.maxConcurrentPeers, NCCL_NET_ATTR_UNDEF);
}

TEST_F(NetAttrsMicrotest, SetXferAttrs_UnchangedHints_SkipsPlugin) {
  proxyState_.netAttr = NCCL_NET_ATTR_INIT;
  args_.nPeers = 2;
  args_.nChannels = 4;
  args_.collAPI = ncclFuncSend;
  setXferNetAttrs(&proxyState_, &args_, 1);
  ASSERT_EQ(net_.setNetAttrCalls, 1);

  setXferNetAttrs(&proxyState_, &args_, 1);

  EXPECT_EQ(net_.setNetAttrCalls, 1);
}

// ---------------------------------------------------------------------------
// Small helpers (canConnect, ncclTopoFlushTypeStr, ncclNetGetDeviceHandle)
// ---------------------------------------------------------------------------

TEST(NetHelpersMicrotest, CanConnect_AnyPeers_ReportsConnectable) {
  ncclPeerInfo a{}, b{};
  a.hostHash = b.hostHash = 42;
  int ret = 0;

  EXPECT_EQ(canConnect(&ret, nullptr, nullptr, &a, &b), ncclSuccess);
  EXPECT_EQ(ret, 1);
}

TEST(NetHelpersMicrotest, FlushTypeStr_NamesEachFlushType) {
  EXPECT_STREQ(ncclTopoFlushTypeStr(ncclTopoFlushNone), "None");
  EXPECT_STREQ(ncclTopoFlushTypeStr(ncclTopoFlushAlways), "Always");
  EXPECT_STREQ(ncclTopoFlushTypeStr(ncclTopoFlushC2c), "C2c");
  EXPECT_STREQ(ncclTopoFlushTypeStr((ncclTopoFlushType)99), "Unknown");
}

TEST(NetHelpersMicrotest, GetDeviceHandle_UnpackRecv_AllocatesTypedHandleOnce) {
  ncclNetDeviceHandle_t* handle = nullptr;

  ASSERT_EQ(ncclNetGetDeviceHandle(NCCL_NET_DEVICE_UNPACK, NCCL_NET_DEVICE_UNPACK_VERSION, true, &handle), ncclSuccess);
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(handle->netDeviceType, NCCL_NET_DEVICE_UNPACK);
  EXPECT_EQ(handle->netDeviceVersion, NCCL_NET_DEVICE_UNPACK_VERSION);

  ncclNetDeviceHandle_t* first = handle;
  ASSERT_EQ(ncclNetGetDeviceHandle(NCCL_NET_DEVICE_UNPACK, NCCL_NET_DEVICE_UNPACK_VERSION, true, &handle), ncclSuccess);
  EXPECT_EQ(handle, first);
  free(handle);
}

TEST(NetHelpersMicrotest, GetDeviceHandle_NoOffloadNeeded_ClearsHandle) {
  ncclNetDeviceHandle_t stale{};
  ncclNetDeviceHandle_t* handle = &stale;
  EXPECT_EQ(ncclNetGetDeviceHandle(NCCL_NET_DEVICE_UNPACK, NCCL_NET_DEVICE_UNPACK_VERSION, false, &handle),
            ncclSuccess);
  EXPECT_EQ(handle, nullptr);

  handle = &stale;
  EXPECT_EQ(ncclNetGetDeviceHandle(NCCL_NET_DEVICE_UNPACK, NCCL_NET_DEVICE_UNPACK_VERSION + 1, true, &handle),
            ncclSuccess);
  EXPECT_EQ(handle, nullptr);

  handle = &stale;
  EXPECT_EQ(ncclNetGetDeviceHandle(NCCL_NET_DEVICE_HOST, 0, true, &handle), ncclSuccess);
  EXPECT_EQ(handle, nullptr);
}

// ---------------------------------------------------------------------------
// Shared p2p buffer pool (sharedNetBuffersInit / Get / Destroy, proxySharedInit)
// ---------------------------------------------------------------------------

// Every device, host and shareable buffer goes through this ledger, so TearDown
// releases exactly what production left allocated.
class NetAllocMicrotestBase : public NetMicrotestBase {
 protected:
  std::set<void*> live_;
  int hostAllocs_ = 0, devAllocs_ = 0, shareableAllocs_ = 0;
  int hostFrees_ = 0, devFrees_ = 0;

  void* Alloc(size_t n) {
    void* p = calloc(1, n);
    live_.insert(p);
    return p;
  }
  void Release(void* p) {
    if (live_.erase(p)) free(p);
  }

  void SetUp() override {
    NetMicrotestBase::SetUp();
    g_hipHostMalloc = [this](void** p, size_t n, unsigned) {
      ++hostAllocs_;
      *p = Alloc(n);
      return hipSuccess;
    };
    g_hipExtMallocWithFlags = [this](void** p, size_t n, unsigned) {
      ++devAllocs_;
      *p = Alloc(n);
      return hipSuccess;
    };
    g_ncclP2pAllocateShareableBuffer = [this](size_t n, int, ncclIpcDesc* desc, void** p, int, ncclMemManager*,
                                              ncclMemType_t, bool) {
      ++shareableAllocs_;
      *p = Alloc(n);
      memset(desc, 0xAB, sizeof(*desc));
      return ncclSuccess;
    };
    g_hipHostFree = [this](void* p) {
      ++hostFrees_;
      Release(p);
      return hipSuccess;
    };
    g_hipFree = [this](void* p) {
      ++devFrees_;
      Release(p);
      return hipSuccess;
    };
  }

  void TearDown() override {
    ncclProxyProgressState& ps = proxyState_.progressState;
    if (ps.localPeers) {
      for (int r = 0; r < proxyState_.tpLocalnRanks; r++) free(ps.localPeers[r]);
      free(ps.localPeers);
    }
    for (auto*& comms : ps.netComms) free(comms);
    // Receive comms of connections served for another local rank: one table per local rank.
    for (auto*& perLocalRank : ps.pxnRecvComms) {
      for (int r = 0; perLocalRank && r < proxyState_.tpLocalnRanks; r++) free(perLocalRank[r]);
      free(perLocalRank);
    }
    for (void* p : live_) free(p);
    NetMicrotestBase::TearDown();
  }
};

class NetSharedBuffersMicrotest : public NetAllocMicrotestBase {
 protected:
  static constexpr int kLocalRanks = 4;
  static constexpr int kChunk = 1 << 12;

  void SetUp() override {
    NetAllocMicrotestBase::SetUp();
    proxyState_.tpLocalnRanks = kLocalRanks;
    proxyState_.p2pChunkSize = kChunk;
  }

  ncclProxySharedP2p& State(int localRank, int type) {
    ncclProxyPeer* peer = proxyState_.progressState.localPeers[localRank];
    return type == 0 ? peer->send : peer->recv;
  }

  ncclResult_t Init(int cuda, int localRank, int type, int sameProcess, int nChannels, char** gpu = nullptr,
                    char** cpu = nullptr, ssize_t* size = nullptr, ncclIpcDesc* ipc = nullptr) {
    return sharedNetBuffersInit(&proxyState_, cuda, localRank, type, sameProcess, nChannels, gpu, cpu, size, ipc);
  }

  ncclResult_t Destroy(int localRank, int type, int sameProcess = 1) {
    ncclProxyConnection conn{};
    conn.sameProcess = sameProcess;
    return sharedNetBuffersDestroy(&proxyState_, localRank, type, &conn);
  }
};

TEST_F(NetSharedBuffersMicrotest, Get_ChannelAndSlot_ReturnsChunkAlignedOffset) {
  ssize_t offset = -1;
  size_t size = 0;

  ASSERT_EQ(sharedBuffersGet(&proxyState_, /*channel=*/2, /*slot=*/5, &offset, &size), ncclSuccess);

  EXPECT_EQ(offset, (ssize_t)kChunk * (2 * NCCL_SHARED_STEPS + 5));
  EXPECT_EQ(size, (size_t)kChunk);
  EXPECT_EQ(sharedBuffersGet(&proxyState_, 0, 1, &offset, nullptr), ncclSuccess);
  EXPECT_EQ(offset, kChunk);
}

TEST_F(NetSharedBuffersMicrotest, Init_HostBufferAcrossProcesses_Rejected) {
  EXPECT_EQ(Init(/*cuda=*/0, 0, 0, /*sameProcess=*/0, 1), ncclInternalError);
}

TEST_F(NetSharedBuffersMicrotest, Init_LocalRankOutOfRange_RejectedWithoutAllocating) {
  EXPECT_EQ(Init(0, kLocalRanks, 0, 1, 1), ncclInvalidArgument);
  EXPECT_EQ(Init(0, -1, 0, 1, 1), ncclInvalidArgument);
  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
}

TEST_F(NetSharedBuffersMicrotest, Init_HostBufferSameProcess_SizesPoolAndSharesPointer) {
  char *gpu = nullptr, *cpu = nullptr;
  ssize_t size = 0;

  ASSERT_EQ(Init(0, 1, 0, 1, /*nChannels=*/2, &gpu, &cpu, &size), ncclSuccess);

  EXPECT_EQ(size, (ssize_t)2 * NCCL_SHARED_STEPS * kChunk);
  EXPECT_EQ(hostAllocs_, 1);
  ASSERT_NE(cpu, nullptr);
  EXPECT_EQ(cpu, State(1, 0).hostBuff);
  EXPECT_EQ(gpu, cpu);
  EXPECT_EQ(State(1, 0).refcount, 1);
}

TEST_F(NetSharedBuffersMicrotest, Init_SecondUser_ReusesPoolAndCountsReference) {
  char* first = nullptr;
  ASSERT_EQ(Init(0, 0, 1, 1, 2, nullptr, &first), ncclSuccess);
  char* second = nullptr;
  ssize_t size = 0;

  ASSERT_EQ(Init(0, 0, 1, 1, /*nChannels=*/8, nullptr, &second, &size), ncclSuccess);

  EXPECT_EQ(second, first);
  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(size, (ssize_t)2 * NCCL_SHARED_STEPS * kChunk);
  EXPECT_EQ(State(0, 1).refcount, 2);
  EXPECT_EQ(State(0, 0).refcount, 0);
}

TEST_F(NetSharedBuffersMicrotest, Init_DeviceBufferCrossProcess_AllocatesShareableAndExportsIpc) {
  char *gpu = reinterpret_cast<char*>(0x1), *cpu = nullptr;
  ncclIpcDesc ipc{};

  ASSERT_EQ(Init(/*cuda=*/1, 2, 0, /*sameProcess=*/0, 1, &gpu, &cpu, nullptr, &ipc), ncclSuccess);

  EXPECT_EQ(shareableAllocs_, 1);
  EXPECT_EQ(cpu, State(2, 0).cudaBuff);
  EXPECT_EQ(gpu, nullptr);
  ncclIpcDesc expected;
  memset(&expected, 0xAB, sizeof(expected));
  EXPECT_EQ(memcmp(&ipc, &expected, sizeof(ipc)), 0);
}

TEST_F(NetSharedBuffersMicrotest, Init_DeviceBufferSameProcess_AllocatesPlainDeviceMemory) {
  char* cpu = nullptr;

  ASSERT_EQ(Init(1, 0, 0, 1, 1, nullptr, &cpu), ncclSuccess);

  EXPECT_EQ(devAllocs_, 1);
  EXPECT_EQ(shareableAllocs_, 0);
  EXPECT_EQ(cpu, State(0, 0).cudaBuff);
}

TEST_F(NetSharedBuffersMicrotest, Init_DeviceBufferWithCuMem_AllocatesShareable) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });

  ASSERT_EQ(Init(1, 0, 0, 1, 1), ncclSuccess);

  EXPECT_EQ(shareableAllocs_, 1);
  EXPECT_EQ(devAllocs_, 0);
}

TEST_F(NetSharedBuffersMicrotest, Init_AllocationFails_ReturnsError) {
  ScopedHook alloc(g_ncclP2pAllocateShareableBuffer,
                   [](size_t, int, ncclIpcDesc*, void**, int, ncclMemManager*, ncclMemType_t, bool) {
                     return ncclSystemError;
                   });

  EXPECT_EQ(Init(1, 0, 0, 0, 1), ncclSystemError);
}

TEST_F(NetSharedBuffersMicrotest, Destroy_InvalidPoolState_Rejected) {
  EXPECT_EQ(Destroy(kLocalRanks, 0), ncclInvalidArgument);
  EXPECT_EQ(Destroy(-1, 0), ncclInvalidArgument);
  EXPECT_EQ(Destroy(0, 0), ncclInternalError);  // no pool yet

  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);
  EXPECT_EQ(Destroy(1, 0), ncclInternalError);  // no peer
  EXPECT_EQ(Destroy(0, 1), ncclInternalError);  // recv side never sized
}

TEST_F(NetSharedBuffersMicrotest, Destroy_OtherUsersRemain_KeepsBuffer) {
  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);
  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);

  ASSERT_EQ(Destroy(0, 0), ncclSuccess);

  EXPECT_EQ(hostFrees_, 0);
  EXPECT_EQ(State(0, 0).refcount, 1);
}

TEST_F(NetSharedBuffersMicrotest, Destroy_LastUserOfLastPeer_FreesBufferPeerAndTable) {
  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);

  ASSERT_EQ(Destroy(0, 0), ncclSuccess);

  EXPECT_EQ(hostFrees_, 1);
  EXPECT_TRUE(live_.empty());
  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
}

TEST_F(NetSharedBuffersMicrotest, Destroy_OtherDirectionStillActive_KeepsPeer) {
  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);
  ASSERT_EQ(Init(0, 0, 1, 1, 1), ncclSuccess);

  ASSERT_EQ(Destroy(0, 0), ncclSuccess);

  ASSERT_NE(proxyState_.progressState.localPeers, nullptr);
  ASSERT_NE(proxyState_.progressState.localPeers[0], nullptr);
  EXPECT_EQ(State(0, 1).refcount, 1);
}

TEST_F(NetSharedBuffersMicrotest, Destroy_OtherPeerStillActive_KeepsTable) {
  ASSERT_EQ(Init(0, 0, 0, 1, 1), ncclSuccess);
  ASSERT_EQ(Init(0, 3, 1, 1, 1), ncclSuccess);

  ASSERT_EQ(Destroy(0, 0), ncclSuccess);

  ASSERT_NE(proxyState_.progressState.localPeers, nullptr);
  EXPECT_EQ(proxyState_.progressState.localPeers[0], nullptr);
  EXPECT_NE(proxyState_.progressState.localPeers[3], nullptr);
}

TEST_F(NetSharedBuffersMicrotest, Destroy_DeviceBufferCrossProcess_ReleasesIpcAndMemory) {
  ASSERT_EQ(Init(1, 0, 0, /*sameProcess=*/0, 1), ncclSuccess);
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });

  ASSERT_EQ(Destroy(0, 0, /*sameProcess=*/0), ncclSuccess);

  EXPECT_EQ(ipcFree.calls, 1);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetSharedBuffersMicrotest, Destroy_DeviceBufferSameProcess_FreesWithoutIpcRelease) {
  ASSERT_EQ(Init(1, 0, 0, 1, 1), ncclSuccess);
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });

  ASSERT_EQ(Destroy(0, 0, /*sameProcess=*/1), ncclSuccess);

  EXPECT_EQ(ipcFree.calls, 0);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetSharedBuffersMicrotest, Destroy_DeviceBufferWithCuMem_ReleasesIpc) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ASSERT_EQ(Init(1, 0, 0, 1, 1), ncclSuccess);
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t*, void*) { return hipSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  ScopedHook addrFree(g_hipMemAddressFree, [this](void* p, size_t) {
    Release(p);
    return hipSuccess;
  });

  ASSERT_EQ(Destroy(0, 0, /*sameProcess=*/1), ncclSuccess);

  EXPECT_EQ(ipcFree.calls, 1);
  EXPECT_TRUE(live_.empty());
}

// proxySharedInit takes host memory under WSL (/dev/dxg present) and device memory otherwise.
TEST_F(NetSharedBuffersMicrotest, ProxySharedInit_ReservesSendPoolForConnectionRank) {
  ncclProxyConnection conn{};
  conn.tpLocalRank = 2;
  conn.sameProcess = 1;

  ASSERT_EQ(proxySharedInit(&conn, &proxyState_, /*nChannels=*/3), ncclSuccess);

  EXPECT_EQ(State(2, 0).refcount, 1);
  EXPECT_EQ(State(2, 0).size, (int64_t)3 * NCCL_SHARED_STEPS * kChunk);
  EXPECT_EQ(State(2, 1).refcount, 0);
  bool wsl = access("/dev/dxg", F_OK) == 0;
  EXPECT_EQ(State(2, 0).hostBuff != nullptr, wsl);
  EXPECT_EQ(State(2, 0).cudaBuff != nullptr, !wsl);
}

// ---------------------------------------------------------------------------
// Huge-page host pool (sharedHostBuffAllocHuge / sharedHostBuffFreeHuge): a 2 MiB-aligned anonymous mmap pinned with
// hipHostRegister. mmap, madvise and munmap are real; only the HIP registration calls are faked.
// ---------------------------------------------------------------------------

class NetSharedHostHugePagesMicrotest : public NetSharedBuffersMicrotest {
 protected:
  static constexpr size_t kHugePage = 2UL << 20;
  // One channel of 128 KiB chunks over NCCL_SHARED_STEPS (16) makes the pool exactly one huge page.
  static constexpr int kHugeChunk = 1 << 17;

  void* devAlias_ = reinterpret_cast<void*>(0x7f0000200000UL);
  hipError_t registerResult_ = hipSuccess;
  hipError_t devPtrResult_ = hipSuccess;
  int registers_ = 0, unregisters_ = 0;
  void* registeredPtr_ = nullptr;
  void* unregisteredPtr_ = nullptr;
  size_t registeredSize_ = 0;
  unsigned registeredFlags_ = 0;

  void SetUp() override {
    NetSharedBuffersMicrotest::SetUp();
    proxyState_.p2pChunkSize = kHugeChunk;
    g_hipHostRegister = [this](void* p, size_t n, unsigned flags) {
      ++registers_;
      registeredPtr_ = p;
      registeredSize_ = n;
      registeredFlags_ = flags;
      return registerResult_;
    };
    g_hipHostUnregister = [this](void* p) {
      ++unregisters_;
      unregisteredPtr_ = p;
      return hipSuccess;
    };
    g_hipHostGetDevicePointer = [this](void** dev, void*, unsigned) {
      *dev = devAlias_;
      return devPtrResult_;
    };
  }

  // msync fails with ENOMEM on a range that is not mapped.
  static bool IsMapped(void* p, size_t n) { return msync(p, n, MS_ASYNC) == 0; }
};

TEST_F(NetSharedHostHugePagesMicrotest, Init_PoolIsOneHugePage_RegistersAlignedMappingAndExposesDevicePointer) {
  char *gpu = nullptr, *cpu = nullptr;
  ssize_t size = 0;

  ASSERT_EQ(Init(/*cuda=*/0, 1, 0, 1, /*nChannels=*/1, &gpu, &cpu, &size), ncclSuccess);

  ASSERT_NE(cpu, nullptr);
  EXPECT_EQ(size, (ssize_t)kHugePage);
  EXPECT_EQ(hostAllocs_, 0);
  EXPECT_EQ(registers_, 1);
  EXPECT_EQ(registeredPtr_, cpu);
  EXPECT_EQ(registeredSize_, kHugePage);
  unsigned expectedFlags = hipHostRegisterPortable | hipHostRegisterMapped;
#if defined(HIP_HOST_UNCACHED_MEMORY)
  expectedFlags |= hipExtHostRegisterUncached;
#endif
  EXPECT_EQ(registeredFlags_, expectedFlags);
  EXPECT_EQ((uintptr_t)cpu % kHugePage, 0u);
  EXPECT_EQ(cpu[0], 0);
  EXPECT_EQ(cpu[kHugePage - 1], 0);
  EXPECT_EQ(State(1, 0).hostBuff, cpu);
  EXPECT_EQ(State(1, 0).hostBuffMapSize, kHugePage);
  EXPECT_EQ((void*)State(1, 0).hostBuffDev, devAlias_);
  EXPECT_EQ((void*)gpu, devAlias_);  // the GPU gets the registered alias, the NIC keeps the host pointer
  EXPECT_NE((void*)gpu, (void*)cpu);

  ASSERT_EQ(Destroy(1, 0), ncclSuccess);
}

TEST_F(NetSharedHostHugePagesMicrotest, Init_SecondUser_ReusesRegisteredPoolUntilLastRelease) {
  char *first = nullptr, *second = nullptr;
  ASSERT_EQ(Init(0, 1, 0, 1, 1, nullptr, &first), ncclSuccess);
  ASSERT_EQ(Init(0, 1, 0, 1, 1, nullptr, &second), ncclSuccess);

  EXPECT_EQ(second, first);
  EXPECT_EQ(registers_, 1);

  ASSERT_EQ(Destroy(1, 0), ncclSuccess);
  EXPECT_EQ(unregisters_, 0);
  EXPECT_TRUE(IsMapped(first, kHugePage));
  ASSERT_EQ(Destroy(1, 0), ncclSuccess);
  EXPECT_EQ(unregisters_, 1);
  EXPECT_FALSE(IsMapped(first, kHugePage));
}

TEST_F(NetSharedHostHugePagesMicrotest, Destroy_HugePool_UnregistersAndUnmapsWithoutHostFree) {
  char* cpu = nullptr;
  ASSERT_EQ(Init(0, 1, 0, 1, 1, nullptr, &cpu), ncclSuccess);
  ASSERT_EQ(registers_, 1);

  ASSERT_EQ(Destroy(1, 0), ncclSuccess);

  EXPECT_EQ(unregisters_, 1);
  EXPECT_EQ(unregisteredPtr_, cpu);
  EXPECT_EQ(hostFrees_, 0);
  EXPECT_FALSE(IsMapped(cpu, kHugePage));
}

TEST_F(NetSharedHostHugePagesMicrotest, Destroy_ProcessShutdown_LeavesMappingToOs) {
  char* cpu = nullptr;
  ASSERT_EQ(Init(0, 1, 0, 1, 1, nullptr, &cpu), ncclSuccess);
  rcclShutdownFlag().store(true, std::memory_order_release);

  ncclResult_t res = Destroy(1, 0);
  rcclShutdownFlag().store(false, std::memory_order_release);

  ASSERT_EQ(res, ncclSuccess);
  EXPECT_EQ(unregisters_, 0);
  EXPECT_TRUE(IsMapped(cpu, kHugePage));
  EXPECT_EQ(munmap(cpu, kHugePage), 0);  // production leaves this to process exit; the test must not leak it
}

TEST_F(NetSharedHostHugePagesMicrotest, Init_HugePagesDisabled_UsesHostMalloc) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_NET_SHARED_HOST_HUGEPAGES", 0}}));
  char *gpu = nullptr, *cpu = nullptr;

  ASSERT_EQ(Init(0, 1, 0, 1, 1, &gpu, &cpu), ncclSuccess);

  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(registers_, 0);
  EXPECT_EQ(State(1, 0).hostBuffMapSize, 0u);
  EXPECT_EQ(gpu, cpu);

  ASSERT_EQ(Destroy(1, 0), ncclSuccess);
  EXPECT_EQ(hostFrees_, 1);
  EXPECT_EQ(unregisters_, 0);
}

TEST_F(NetSharedHostHugePagesMicrotest, Init_PoolSmallerThanHugePage_UsesHostMalloc) {
  proxyState_.p2pChunkSize = kChunk;  // 1 channel * 16 steps * 4 KiB = 64 KiB
  char *gpu = nullptr, *cpu = nullptr;

  ASSERT_EQ(Init(0, 1, 0, 1, 1, &gpu, &cpu), ncclSuccess);

  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(registers_, 0);
  EXPECT_EQ(State(1, 0).hostBuffMapSize, 0u);
  EXPECT_EQ(gpu, cpu);
}

TEST_F(NetSharedHostHugePagesMicrotest, Init_RegisterFails_FallsBackToHostMallocAndReleasesMapping) {
  registerResult_ = hipErrorInvalidValue;
  char *gpu = nullptr, *cpu = nullptr;

  ASSERT_EQ(Init(0, 1, 0, 1, 1, &gpu, &cpu), ncclSuccess);

  ASSERT_EQ(registers_, 1);
  EXPECT_EQ(unregisters_, 0);  // nothing was registered, so nothing to unregister
  EXPECT_FALSE(IsMapped(registeredPtr_, kHugePage));
  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(State(1, 0).hostBuffMapSize, 0u);
  EXPECT_EQ(State(1, 0).hostBuffDev, State(1, 0).hostBuff);
  EXPECT_EQ(gpu, cpu);
}

TEST_F(NetSharedHostHugePagesMicrotest, Init_DevicePointerFails_UnregistersAndFallsBackToHostMalloc) {
  devPtrResult_ = hipErrorInvalidValue;
  char *gpu = nullptr, *cpu = nullptr;

  ASSERT_EQ(Init(0, 1, 0, 1, 1, &gpu, &cpu), ncclSuccess);

  ASSERT_EQ(registers_, 1);
  EXPECT_EQ(unregisters_, 1);
  EXPECT_EQ(unregisteredPtr_, registeredPtr_);
  EXPECT_FALSE(IsMapped(registeredPtr_, kHugePage));
  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(State(1, 0).hostBuffMapSize, 0u);
  EXPECT_EQ(gpu, cpu);
}

// ---------------------------------------------------------------------------
// Proxy-side setup (sendProxySetup, recvProxySetup)
// ---------------------------------------------------------------------------

class NetProxySetupMicrotest : public NetMicrotestBase {
 protected:
  ncclProxyConnection conn_{};
  setupReq req_{};
  ncclNetHandle_t handle_{};
  int done_ = 0;

  void SetUp() override {
    NetMicrotestBase::SetUp();
    proxyState_.tpLocalnRanks = 4;
    req_.tpRank = 5;
    req_.tpLocalRank = 1;
    req_.tpRemoteRank = 9;
    req_.netDev = 2;
    // What recvSetup sends for a receive that is not relayed (no receive-side PXN).
    req_.pxnDev = -1;
    req_.pxnTpLocalRank = -1;
  }

  void TearDown() override {
    free(conn_.transportResources);
    NetMicrotestBase::TearDown();
  }

  ncclResult_t SendSetup(int reqSize = sizeof(setupReq), int respSize = 0) {
    return sendProxySetup(&conn_, &proxyState_, &req_, reqSize, nullptr, respSize, &done_);
  }
  ncclResult_t RecvSetup(int reqSize = sizeof(setupReq), int respSize = sizeof(ncclNetHandle_t)) {
    return recvProxySetup(&conn_, &proxyState_, &req_, reqSize, &handle_, respSize, &done_);
  }
  sendNetResources* SendRes() { return static_cast<sendNetResources*>(conn_.transportResources); }
  recvNetResources* RecvRes() { return static_cast<recvNetResources*>(conn_.transportResources); }

  // Runs one side's setup on a fresh connection and reports the DMA-BUF choice.
  void ResetConn() {
    free(conn_.transportResources);
    conn_ = {};
  }

  int UseDmaBuf(bool send) {
    ResetConn();
    EXPECT_EQ(send ? SendSetup() : RecvSetup(), ncclSuccess);
    if (!conn_.transportResources) return -1;
    return send ? SendRes()->useDmaBuf : RecvRes()->useDmaBuf;
  }
};

TEST_F(NetProxySetupMicrotest, SendSetup_ValidRequest_RecordsRequestAndNicLimits) {
  req_.shared = 1;
  req_.useGdr = ncclTopoGdrModePci;
  req_.channelId = 3;
  req_.connIndex = 1;
  req_.isP2p = 1;
  req_.sameDevice = 1;
  uint32_t hdp = 0;
  req_.curr_hdp_reg = &hdp;
  net_.props.maxRecvs = 8;
  net_.props.netDeviceType = NCCL_NET_DEVICE_UNPACK;
  net_.props.netDeviceVersion = 7;
  net_.props.maxP2pBytes = 1 << 20;

  ASSERT_EQ(SendSetup(), ncclSuccess);

  EXPECT_EQ(done_, 1);
  EXPECT_EQ(net_.lastPropsDev, 2);
  EXPECT_EQ(conn_.shared, 1);
  sendNetResources* r = SendRes();
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->tpRank, 5);
  EXPECT_EQ(r->tpLocalRank, 1);
  EXPECT_EQ(r->tpRemoteRank, 9);
  EXPECT_EQ(r->netDev, 2);
  EXPECT_EQ(r->shared, 1);
  EXPECT_EQ(r->useGdr, ncclTopoGdrModePci);
  EXPECT_EQ(r->channelId, 3);
  EXPECT_EQ(r->connIndex, 1);
  EXPECT_EQ(r->curr_hdp_reg, &hdp);
  EXPECT_EQ(r->isP2p, 1);
  EXPECT_EQ(r->sameDevice, 1);
  EXPECT_EQ(r->maxRecvs, 8);
  EXPECT_EQ(r->netDeviceType, NCCL_NET_DEVICE_UNPACK);
  EXPECT_EQ(r->netDeviceVersion, 7);
  EXPECT_EQ(r->maxP2pBytes, (size_t)1 << 20);
}

TEST_F(NetProxySetupMicrotest, RecvSetup_ValidRequest_RecordsRequestAndListens) {
  req_.shared = 1;
  req_.useGdr = ncclTopoGdrModeDefault;
  req_.needFlush = ncclTopoFlushAlways;
  req_.channelId = 3;
  req_.connIndex = 1;
  req_.sameDevice = 1;
  uint32_t hdp = 0;
  req_.curr_hdp_reg = &hdp;
  net_.props.maxRecvs = 8;
  net_.props.netDeviceType = NCCL_NET_DEVICE_UNPACK;
  net_.props.netDeviceVersion = 7;
  net_.props.maxP2pBytes = 1 << 20;

  ASSERT_EQ(RecvSetup(), ncclSuccess);

  EXPECT_EQ(done_, 1);
  EXPECT_EQ(net_.lastPropsDev, 2);
  EXPECT_EQ(conn_.shared, 1);
  recvNetResources* r = RecvRes();
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->tpRank, 5);
  EXPECT_EQ(r->tpLocalRank, 1);
  EXPECT_EQ(r->tpRemoteRank, 9);
  EXPECT_EQ(r->netDev, 2);
  EXPECT_EQ(r->shared, 1);
  EXPECT_EQ(r->useGdr, ncclTopoGdrModeDefault);
  EXPECT_EQ(r->needFlush, ncclTopoFlushAlways);
  EXPECT_EQ(r->curr_hdp_reg, &hdp);
  EXPECT_EQ(r->maxP2pBytes, (size_t)1 << 20);
  EXPECT_EQ(r->channelId, 3);
  EXPECT_EQ(r->connIndex, 1);
  EXPECT_EQ(r->sameDevice, 1);
  EXPECT_EQ(r->maxRecvs, 8);
  EXPECT_EQ(r->netDeviceType, NCCL_NET_DEVICE_UNPACK);
  EXPECT_EQ(r->netDeviceVersion, 7);
  EXPECT_EQ(net_.listenCalls, 1);
  EXPECT_EQ(net_.lastListenCtx, &net_);
  EXPECT_EQ(net_.lastListenDev, 2);
  EXPECT_EQ(r->netListenComm, &net_.listenComm);
  EXPECT_EQ(handle_[0], 0x5A);  // the plugin's listen handle is the response
}

TEST_F(NetProxySetupMicrotest, RecvSetup_IbPlugin_PassesGdrFlushFlagToListenComm) {
  req_.isP2p = 1;
  req_.gdrFlushFlag = 1;
  ASSERT_EQ(RecvSetup(), ncclSuccess);
  EXPECT_EQ(RecvRes()->isP2p, 1);
  EXPECT_TRUE(g_ibSetListenGdrFlushFlagCalls.empty());  // only ncclNetIb has the flag

  UseIbPlugin();
  for (int flag : {1, 0}) {
    SCOPED_TRACE(flag);
    ResetConn();
    g_ibSetListenGdrFlushFlagCalls.clear();
    req_.gdrFlushFlag = flag;
    ASSERT_EQ(RecvSetup(), ncclSuccess);
    ASSERT_EQ(g_ibSetListenGdrFlushFlagCalls.size(), 1u);
    EXPECT_EQ(g_ibSetListenGdrFlushFlagCalls[0].first, &net_.listenComm);
    EXPECT_EQ(g_ibSetListenGdrFlushFlagCalls[0].second, flag);
  }
}

TEST_F(NetProxySetupMicrotest, RecvSetup_IbMsegPlugin_PassesGdrFlushFlagToTheForksListenComm) {
  UseIbMsegPlugin();
  for (int flag : {1, 0}) {
    SCOPED_TRACE(flag);
    ResetConn();
    g_ibMsegSetListenGdrFlushFlagCalls.clear();
    req_.gdrFlushFlag = flag;
    ASSERT_EQ(RecvSetup(), ncclSuccess);
    ASSERT_EQ(g_ibMsegSetListenGdrFlushFlagCalls.size(), 1u);
    EXPECT_EQ(g_ibMsegSetListenGdrFlushFlagCalls[0].first, &net_.listenComm);
    EXPECT_EQ(g_ibMsegSetListenGdrFlushFlagCalls[0].second, flag);
  }
  EXPECT_TRUE(g_ibSetListenGdrFlushFlagCalls.empty());
}

TEST_F(NetProxySetupMicrotest, Setup_WrongRequestSize_RejectedWithoutResources) {
  EXPECT_EQ(SendSetup(sizeof(setupReq) - 1), ncclInternalError);
  EXPECT_EQ(RecvSetup(sizeof(setupReq) + 1), ncclInternalError);
  EXPECT_EQ(conn_.transportResources, nullptr);
}

TEST_F(NetProxySetupMicrotest, Setup_LocalRankOutOfRange_RejectedWithoutResources) {
  for (int bad : {4, -1}) {
    req_.tpLocalRank = bad;
    EXPECT_EQ(SendSetup(), ncclInvalidArgument);
    EXPECT_EQ(RecvSetup(), ncclInvalidArgument);
  }
  EXPECT_EQ(conn_.transportResources, nullptr);
}

TEST_F(NetProxySetupMicrotest, Setup_PropertiesFail_ReturnsError) {
  net_.propsResult = ncclSystemError;
  EXPECT_EQ(SendSetup(), ncclSystemError);
  ResetConn();
  EXPECT_EQ(RecvSetup(), ncclSystemError);
  EXPECT_EQ(net_.listenCalls, 0);
}

TEST_F(NetProxySetupMicrotest, Setup_InvalidMaxP2pBytes_Rejected) {
  for (size_t bad : {(size_t)0, (size_t)NCCL_MAX_NET_SIZE_BYTES + 1}) {
    SCOPED_TRACE(bad);
    net_.props.maxP2pBytes = bad;
    ResetConn();
    EXPECT_EQ(SendSetup(), ncclInternalError);
    ResetConn();
    EXPECT_EQ(RecvSetup(), ncclInternalError);
  }
  EXPECT_EQ(net_.listenCalls, 0);
}

TEST_F(NetProxySetupMicrotest, Setup_MaxP2pBytesAtLimit_Accepted) {
  net_.props.maxP2pBytes = NCCL_MAX_NET_SIZE_BYTES;
  EXPECT_EQ(SendSetup(), ncclSuccess);
  ResetConn();
  EXPECT_EQ(RecvSetup(), ncclSuccess);
}

TEST_F(NetProxySetupMicrotest, Setup_WrongResponseSize_Rejected) {
  EXPECT_EQ(SendSetup(sizeof(setupReq), /*respSize=*/4), ncclInternalError);
  EXPECT_EQ(done_, 0);
  ResetConn();
  EXPECT_EQ(RecvSetup(sizeof(setupReq), /*respSize=*/0), ncclInternalError);
  EXPECT_EQ(net_.listenCalls, 0);
}

TEST_F(NetProxySetupMicrotest, RecvSetup_ListenFails_ReturnsError) {
  net_.listenResult = ncclSystemError;

  EXPECT_EQ(RecvSetup(), ncclSystemError);
  EXPECT_EQ(done_, 0);
}

TEST_F(NetProxySetupMicrotest, Setup_GdrWithPeermem_PrefersPeermem) {
  req_.useGdr = ncclTopoGdrModeDefault;
  proxyState_.dmaBufSupport = true;
  net_.props.ptrSupport = NCCL_PTR_CUDA | NCCL_PTR_DMABUF;

  EXPECT_EQ(UseDmaBuf(true), 0);
  EXPECT_EQ(UseDmaBuf(false), 0);
}

TEST_F(NetProxySetupMicrotest, Setup_GdrWithoutPeermem_UsesDmaBuf) {
  req_.useGdr = ncclTopoGdrModeDefault;
  proxyState_.dmaBufSupport = true;
  net_.props.ptrSupport = NCCL_PTR_DMABUF;

  EXPECT_EQ(UseDmaBuf(true), 1);
  EXPECT_EQ(UseDmaBuf(false), 1);
}

TEST_F(NetProxySetupMicrotest, Setup_ForceDmaBuf_UsesDmaBufOverPeermem) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_FORCE_ENABLE_DMABUF", 1}}));
  req_.useGdr = ncclTopoGdrModeDefault;
  proxyState_.dmaBufSupport = true;
  net_.props.ptrSupport = NCCL_PTR_CUDA | NCCL_PTR_DMABUF;

  EXPECT_EQ(UseDmaBuf(true), 1);
  EXPECT_EQ(UseDmaBuf(false), 1);
}

TEST_F(NetProxySetupMicrotest, Setup_CuMem_UsesDmaBufOverPeermem) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  req_.useGdr = ncclTopoGdrModeDefault;
  proxyState_.dmaBufSupport = true;
  net_.props.ptrSupport = NCCL_PTR_CUDA | NCCL_PTR_DMABUF;

  EXPECT_EQ(UseDmaBuf(true), 1);
  EXPECT_EQ(UseDmaBuf(false), 1);
}

TEST_F(NetProxySetupMicrotest, Setup_ProxyWithoutDmaBuf_NeverUsesDmaBuf) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_FORCE_ENABLE_DMABUF", 1}}));
  req_.useGdr = ncclTopoGdrModeDefault;
  proxyState_.dmaBufSupport = false;
  net_.props.ptrSupport = NCCL_PTR_DMABUF;

  EXPECT_EQ(UseDmaBuf(true), 0);
  EXPECT_EQ(UseDmaBuf(false), 0);
}

TEST_F(NetProxySetupMicrotest, Setup_NoGdr_NeverUsesDmaBuf) {
  req_.useGdr = ncclTopoGdrModeDisable;
  proxyState_.dmaBufSupport = true;
  net_.props.ptrSupport = NCCL_PTR_DMABUF;
  EXPECT_EQ(UseDmaBuf(true), 0);
  EXPECT_EQ(UseDmaBuf(false), 0);

  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_FORCE_ENABLE_DMABUF", 1}}));
  EXPECT_EQ(UseDmaBuf(true), 0);
  EXPECT_EQ(UseDmaBuf(false), 0);
}

// ---------------------------------------------------------------------------
// Client-side setup (sendSetup, recvSetup)
// ---------------------------------------------------------------------------

class NetClientMicrotestBase : public NetMicrotestBase {
 protected:
  static constexpr int kRanks = 4;
  static constexpr int kMyRank = 1;
  static constexpr int kPeerRank = 3;

  std::unique_ptr<ncclTopoSystem> topo_ = std::make_unique<ncclTopoSystem>();
  ncclComm comm_{};
  ncclPeerInfo peerInfo_[kRanks]{};
  int topParentRanks_[kRanks] = {10, 11, 12, 13};
  int topParentLocalRanks_[kRanks] = {20, 21, 22, 23};
  ncclConnector conn_{};
  ncclConnect connectInfo_{};

  void SetUp() override {
    NetMicrotestBase::SetUp();
    strcpy(topo_->nodes[GPU].nodes[0].gpu.gcn, "gfx942");
    comm_.topo = topo_.get();
    comm_.ncclNet = &vtable_;
    comm_.nRanks = kRanks;
    comm_.rank = kMyRank;
    comm_.localRank = 2;
    comm_.cudaDev = 0;
    comm_.useGdr = true;
    comm_.peerInfo = peerInfo_;
    comm_.topParentRanks = topParentRanks_;
    comm_.topParentLocalRanks = topParentLocalRanks_;
    for (int r = 0; r < kRanks; r++) {
      peerInfo_[r].rank = r;
      peerInfo_[r].cudaDev = r;
    }
    peerInfo_[kMyRank].cudaDev = comm_.cudaDev;
  }

  int ConnectInfoInt(size_t offset) {
    int v;
    memcpy(&v, reinterpret_cast<uint8_t*>(&connectInfo_) + offset, sizeof(v));
    return v;
  }
};

class NetSetupMicrotest : public NetClientMicrotestBase {
 protected:
  ncclTopoGraph graph_{};
  ncclTopoGdrMode gdr_ = ncclTopoGdrModeDefault;
  int netDev_ = 1;
  int proxyRank_ = kMyRank;  // what ncclTopoGetNetDev reports
  int intraNetDev_ = -1;     // what ncclTopoGetIntraNetDev reports

  int getNetDevCalls_ = 0, getNetDevPeer_ = -1;
  int intraCalls_ = 0, intraType_ = -1;
  int checkGdrRead_ = -1;
  int connectSend_ = -1, connectProxyRank_ = -1, connectTransport_ = -1;
  int connectSameProcess_ = 1;  // what ncclProxyConnect reports: the proxy thread of this process
  int callType_ = -1, callRespSize_ = -1;
  void* callResp_ = nullptr;
  setupReq req_{};

  void SetUp() override {
    NetClientMicrotestBase::SetUp();
    g_ncclTopoGetNetDev = [this](ncclComm*, int, ncclTopoGraph*, int, int peerRank, int64_t* id, int* dev,
                                 int* proxyRank) {
      ++getNetDevCalls_;
      getNetDevPeer_ = peerRank;
      *id = 0x77;
      *dev = netDev_;
      *proxyRank = proxyRank_;
      return ncclSuccess;
    };
    g_ncclTopoGetIntraNetDev = [this](ncclTopoSystem*, int, ncclTopoGraph*, int, int type, int64_t* id, int* dev) {
      ++intraCalls_;
      intraType_ = type;
      *id = 0x66;
      *dev = intraNetDev_;
      return ncclSuccess;
    };
    g_ncclTopoCheckGdr = [this](ncclTopoSystem*, int, int64_t, int read, ncclTopoGdrMode* mode) {
      checkGdrRead_ = read;
      *mode = gdr_;
      return ncclSuccess;
    };
    g_ncclTopoNeedFlush = [](ncclComm*, int64_t, int, int, bool, ncclTopoFlushType* flush) {
      *flush = ncclTopoFlushNone;
      return ncclSuccess;
    };
    g_hipDeviceGetAttributeResult = hipSuccess;
    g_proxyConnect = [this](ncclComm*, int transport, int send, int proxyRank, ncclProxyConnector* pc) {
      connectTransport_ = transport;
      connectSend_ = send;
      connectProxyRank_ = proxyRank;
      pc->rank = proxyRank;
      pc->sameProcess = connectSameProcess_;
      return ncclSuccess;
    };
    g_proxyCallBlocking = [this](ncclComm*, ncclProxyConnector*, int type, void* reqBuff, int reqSize, void* resp,
                                 int respSize) {
      callType_ = type;
      callResp_ = resp;
      callRespSize_ = respSize;
      EXPECT_EQ(reqSize, (int)sizeof(setupReq));
      memcpy(&req_, reqBuff, sizeof(req_));
      if (resp) memset(resp, 0x5A, respSize);
      return ncclSuccess;
    };
  }

  ncclResult_t SendSetup(ncclTopoGraph* graph, int connIndex, int channelId = 2) {
    return sendSetup(&comm_, graph, &peerInfo_[kMyRank], &peerInfo_[kPeerRank], &connectInfo_, &conn_, channelId,
                     connIndex);
  }
  ncclResult_t RecvSetup(ncclTopoGraph* graph, int connIndex, int channelId = 2) {
    return recvSetup(&comm_, graph, &peerInfo_[kMyRank], &peerInfo_[kPeerRank], &connectInfo_, &conn_, channelId,
                     connIndex);
  }
};

TEST_F(NetSetupMicrotest, SendSetup_RingConnection_SetsUpDedicatedBuffersOnOwnProxy) {
  ASSERT_EQ(SendSetup(&graph_, /*connIndex=*/0), ncclSuccess);

  EXPECT_EQ(connectTransport_, TRANSPORT_NET);
  EXPECT_EQ(connectSend_, 1);
  EXPECT_EQ(connectProxyRank_, kMyRank);
  EXPECT_EQ(callType_, ncclProxyMsgSetup);
  EXPECT_EQ(callResp_, nullptr);
  EXPECT_EQ(conn_.conn.shared, 0);
  EXPECT_EQ(req_.shared, 0);
  EXPECT_EQ(req_.isP2p, 0);
  EXPECT_EQ(req_.netDev, 1);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDefault);
  EXPECT_EQ(req_.channelId, 2);
  EXPECT_EQ(req_.connIndex, 0);
  EXPECT_EQ(req_.tpLocalRank, topParentLocalRanks_[comm_.localRank]);
  EXPECT_EQ(req_.tpRank, topParentRanks_[kMyRank]);
  EXPECT_EQ(req_.tpRemoteRank, topParentRanks_[kPeerRank]);
  EXPECT_EQ(req_.sameDevice, 1);
  EXPECT_EQ(checkGdrRead_, 1);
  EXPECT_EQ(intraCalls_, 0);
  EXPECT_EQ(getNetDevPeer_, kPeerRank);
  EXPECT_EQ(ConnectInfoInt(0), topParentRanks_[kMyRank]);
  EXPECT_EQ(ConnectInfoInt(sizeof(ncclNetHandle_t)), (int)ncclTopoGdrModeDefault);
}

TEST_F(NetSetupMicrotest, Setup_P2pConnection_SharesBuffersByDefault) {
  ASSERT_EQ(SendSetup(nullptr, /*connIndex=*/1), ncclSuccess);
  EXPECT_EQ(conn_.conn.shared, 1);
  EXPECT_EQ(req_.shared, 1);
  EXPECT_EQ(req_.isP2p, 1);

  conn_ = {};
  ASSERT_EQ(RecvSetup(nullptr, 1), ncclSuccess);
  EXPECT_EQ(conn_.conn.shared, 1);
  EXPECT_EQ(req_.shared, 1);
}

TEST_F(NetSetupMicrotest, Setup_GraphOrFirstConnection_KeepsDedicatedBuffers) {
  ASSERT_EQ(SendSetup(&graph_, /*connIndex=*/1), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);
  ASSERT_EQ(RecvSetup(&graph_, 1), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);

  ASSERT_EQ(SendSetup(nullptr, /*connIndex=*/0), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);
  ASSERT_EQ(RecvSetup(nullptr, 0), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);
}

TEST_F(NetSetupMicrotest, Setup_NetSharedBuffersParam_OverridesP2pDefault) {
  ScopedHook param(g_loadParam, ParamOverride({{"NET_SHARED_BUFFERS", 0}}));

  ASSERT_EQ(SendSetup(nullptr, 1), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);
  ASSERT_EQ(RecvSetup(nullptr, 1), ncclSuccess);
  EXPECT_EQ(req_.shared, 0);
}

TEST_F(NetSetupMicrotest, Setup_P2pNetConnection_PrefersIntraNodeNic) {
  intraNetDev_ = 3;

  ASSERT_EQ(SendSetup(nullptr, NCCL_CONN_IDX_P2P_NET), ncclSuccess);
  EXPECT_EQ(intraType_, 1);
  EXPECT_EQ(getNetDevCalls_, 0);
  EXPECT_EQ(req_.netDev, 3);

  ASSERT_EQ(RecvSetup(nullptr, NCCL_CONN_IDX_P2P_NET), ncclSuccess);
  EXPECT_EQ(intraType_, 0);
  EXPECT_EQ(getNetDevCalls_, 0);
  EXPECT_EQ(req_.netDev, 3);
}

TEST_F(NetSetupMicrotest, Setup_P2pNetConnectionWithoutIntraNodeNic_FallsBackToTopology) {
  ASSERT_EQ(SendSetup(nullptr, NCCL_CONN_IDX_P2P_NET), ncclSuccess);
  EXPECT_EQ(intraCalls_, 1);
  EXPECT_EQ(getNetDevCalls_, 1);
  EXPECT_EQ(req_.netDev, 1);
}

TEST_F(NetSetupMicrotest, SendSetup_PxnProxy_ConnectsThroughProxyRank) {
  proxyRank_ = 2;

  ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(connectProxyRank_, 2);
  EXPECT_TRUE(comm_.useNetPXN);
  EXPECT_EQ(req_.sameDevice, 0);  // peerInfo[2] is on another device
  EXPECT_EQ(ConnectInfoInt(0), topParentRanks_[2]);
}

TEST_F(NetSetupMicrotest, SendSetup_PxnOnNonRingConnection_LeavesCommPxnFlag) {
  proxyRank_ = 2;

  ASSERT_EQ(SendSetup(nullptr, 1), ncclSuccess);

  EXPECT_FALSE(comm_.useNetPXN);
}

TEST_F(NetSetupMicrotest, Setup_Gdr_MarksDirectNic) {
  ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_TRUE(comm_.useGdr);

  conn_ = {};
  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);
}

TEST_F(NetSetupMicrotest, Setup_NoGdrOnRing_ClearsCommGdr) {
  gdr_ = ncclTopoGdrModeDisable;

  ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_FALSE(comm_.useGdr);

  comm_.useGdr = true;
  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_FALSE(comm_.useGdr);
}

TEST_F(NetSetupMicrotest, Setup_NoGdrOnOtherConnection_LeavesCommGdr) {
  gdr_ = ncclTopoGdrModeDisable;

  ASSERT_EQ(SendSetup(nullptr, 1), ncclSuccess);
  ASSERT_EQ(RecvSetup(nullptr, 1), ncclSuccess);

  EXPECT_TRUE(comm_.useGdr);
}

TEST_F(NetSetupMicrotest, SendSetup_GdrOnArchWithoutCoherentHdp_RecordsHdpFlushRegister) {
  strcpy(topo_->nodes[GPU].nodes[0].gpu.gcn, "gfx1100");
  int queriedDev = -1;
  ScopedHook attr(g_hipDeviceGetAttribute, [&](int* v, hipDeviceAttribute_t a, int dev) {
    EXPECT_EQ(a, hipDeviceAttributeHdpMemFlushCntl);
    queriedDev = dev;
    *v = 0x1234;
    return hipSuccess;
  });
  peerInfo_[kMyRank].cudaDev = 5;

  ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(queriedDev, 5);
  EXPECT_EQ(conn_.conn.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x1234));
  EXPECT_EQ(req_.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x1234));
}

TEST_F(NetSetupMicrotest, SendSetup_GdrOnCoherentArch_SkipsHdpRegister) {
  for (const char* arch : {"gfx90a", "gfx942", "gfx950"}) {
    SCOPED_TRACE(arch);
    strcpy(topo_->nodes[GPU].nodes[0].gpu.gcn, arch);
    ScopedHook attr(g_hipDeviceGetAttribute, [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; });

    ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);

    EXPECT_EQ(attr.calls, 0);
    EXPECT_EQ(req_.curr_hdp_reg, nullptr);
  }
}

TEST_F(NetSetupMicrotest, SendSetup_NoGdr_SkipsHdpRegister) {
  strcpy(topo_->nodes[GPU].nodes[0].gpu.gcn, "gfx1100");
  gdr_ = ncclTopoGdrModeDisable;
  ScopedHook attr(g_hipDeviceGetAttribute, [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; });

  ASSERT_EQ(SendSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(attr.calls, 0);
}

TEST_F(NetSetupMicrotest, RecvSetup_RingConnection_ListensOnOwnNicAndReturnsHandle) {
  gdr_ = ncclTopoGdrModePci;

  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(connectTransport_, TRANSPORT_NET);
  EXPECT_EQ(connectSend_, 0);
  EXPECT_EQ(connectProxyRank_, kMyRank);
  EXPECT_EQ(getNetDevPeer_, kMyRank);
  EXPECT_EQ(checkGdrRead_, 0);
  EXPECT_EQ(callType_, ncclProxyMsgSetup);
  EXPECT_EQ(callResp_, &connectInfo_);
  EXPECT_EQ(callRespSize_, (int)sizeof(ncclNetHandle_t));
  EXPECT_EQ(req_.netDev, 1);
  EXPECT_EQ(req_.channelId, 2);
  EXPECT_EQ(req_.tpLocalRank, topParentLocalRanks_[comm_.localRank]);
  EXPECT_EQ(req_.tpRank, topParentRanks_[kMyRank]);
  EXPECT_EQ(req_.tpRemoteRank, topParentRanks_[kPeerRank]);
  EXPECT_EQ(req_.sameDevice, 1);
  EXPECT_EQ(ConnectInfoInt(0), 0x5A5A5A5A);  // the proxy's listen handle
  EXPECT_EQ(ConnectInfoInt(sizeof(ncclNetHandle_t)), (int)ncclTopoGdrModePci);
}

TEST_F(NetSetupMicrotest, RecvSetup_PassesP2pAndCommGdrFlushFlag) {
  comm_.ibGdrFlushFlag = true;
  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);
  EXPECT_EQ(req_.isP2p, 0);
  EXPECT_EQ(req_.gdrFlushFlag, 1);

  comm_.ibGdrFlushFlag = false;
  ASSERT_EQ(RecvSetup(nullptr, 0), ncclSuccess);
  EXPECT_EQ(req_.isP2p, 1);
  EXPECT_EQ(req_.gdrFlushFlag, 0);
}

TEST_F(NetSetupMicrotest, RecvSetup_Gdr_AsksTopologyWhetherToFlush) {
  g_hipDirectManagedMemAccess = 0;
  bool managedSeen = true;
  int flushNetDev = -1;
  ScopedHook flush(g_ncclTopoNeedFlush, [&](ncclComm*, int64_t netId, int netDev, int rank, bool managed,
                                            ncclTopoFlushType* f) {
    EXPECT_EQ(netId, 0x77);
    EXPECT_EQ(rank, kMyRank);
    flushNetDev = netDev;
    managedSeen = managed;
    *f = ncclTopoFlushAlways;
    return ncclSuccess;
  });

  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(flush.calls, 1);
  EXPECT_EQ(flushNetDev, 1);
  EXPECT_FALSE(managedSeen);
  EXPECT_EQ(req_.needFlush, ncclTopoFlushAlways);

  g_hipDirectManagedMemAccess = 1;
  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);
  EXPECT_TRUE(managedSeen);
}

TEST_F(NetSetupMicrotest, RecvSetup_Gdr_RecordsHdpFlushRegister) {
  int hdpDev = -1;
  ScopedHook attr(g_hipDeviceGetAttribute, [&](int* v, hipDeviceAttribute_t a, int dev) {
    if (a == hipDeviceAttributeHdpMemFlushCntl) {
      hdpDev = dev;
      *v = 0x4321;
    } else {
      *v = 0;
    }
    return hipSuccess;
  });
  peerInfo_[kMyRank].cudaDev = 6;

  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(hdpDev, 6);
  EXPECT_EQ(conn_.conn.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x4321));
  EXPECT_EQ(req_.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x4321));
}

TEST_F(NetSetupMicrotest, RecvSetup_NoGdr_SkipsFlushQuery) {
  gdr_ = ncclTopoGdrModeDisable;
  ScopedHook flush(g_ncclTopoNeedFlush, [](ncclComm*, int64_t, int, int, bool, ncclTopoFlushType*) {
    return ncclInternalError;
  });

  ASSERT_EQ(RecvSetup(&graph_, 0), ncclSuccess);

  EXPECT_EQ(flush.calls, 0);
  EXPECT_EQ(req_.needFlush, ncclTopoFlushNone);
}

TEST_F(NetSetupMicrotest, Setup_DependencyFails_ReturnsError) {
  auto fails = [](auto...) { return ncclInternalError; };
  {
    ScopedHook hook(g_ncclTopoGetNetDev, fails);
    EXPECT_EQ(SendSetup(&graph_, 0), ncclInternalError);
    EXPECT_EQ(RecvSetup(&graph_, 0), ncclInternalError);
  }
  {
    ScopedHook hook(g_ncclTopoGetIntraNetDev, fails);
    EXPECT_EQ(SendSetup(nullptr, NCCL_CONN_IDX_P2P_NET), ncclInternalError);
    EXPECT_EQ(RecvSetup(nullptr, NCCL_CONN_IDX_P2P_NET), ncclInternalError);
  }
  {
    ScopedHook hook(g_ncclTopoCheckGdr, fails);
    EXPECT_EQ(SendSetup(&graph_, 0), ncclInternalError);
    EXPECT_EQ(RecvSetup(&graph_, 0), ncclInternalError);
  }
  {
    ScopedHook hook(g_ncclTopoNeedFlush, fails);
    EXPECT_EQ(RecvSetup(&graph_, 0), ncclInternalError);
  }
  {
    ScopedHook hook(g_proxyConnect, fails);
    EXPECT_EQ(SendSetup(&graph_, 0), ncclInternalError);
    EXPECT_EQ(RecvSetup(&graph_, 0), ncclInternalError);
  }
  {
    ScopedHook hook(g_proxyCallBlocking, fails);
    EXPECT_EQ(SendSetup(&graph_, 0), ncclInternalError);
    EXPECT_EQ(RecvSetup(&graph_, 0), ncclInternalError);
  }
}

// ---------------------------------------------------------------------------
// Client-side connect and free (sendConnect, recvConnect, sendFree, recvFree)
// ---------------------------------------------------------------------------

class NetConnectMicrotest : public NetClientMicrotestBase {
 protected:
  static constexpr int kStepBytes = 4096;
  static constexpr size_t kSimpleBytes = (size_t)NCCL_STEPS * kStepBytes;

  ncclProxyConnection proxyConnection_{};
  connectMap map_{};  // what the proxy answers the connect request with
  std::vector<char> hostMem_, devMem_;
  ncclResult_t pollResult_ = ncclSuccess;
  int asyncCalls_ = 0, pollCalls_ = 0;
  int asyncType_ = -1, asyncReqSize_ = -1, asyncRespSize_ = -1;
  void* asyncOpId_ = nullptr;
  std::vector<char> asyncReq_;
  void* sharedDevMems_[4] = {};

  void SetUp() override {
    NetClientMicrotestBase::SetUp();
    comm_.buffSizes[NCCL_PROTO_SIMPLE] = kSimpleBytes;
    comm_.cudaDev = 4;
    g_currentDevice = 5;  // the free path asks HIP, not the comm, which device it is on
    comm_.proxyState = &proxyState_;
    proxyState_.sharedDevMems = sharedDevMems_;
    conn_.proxyConn.connection = &proxyConnection_;
    conn_.proxyConn.sameProcess = 1;
    conn_.proxyConn.rank = 2;
    conn_.proxyConn.tpLocalRank = 1;
    SetConnectInfoGdr(1);
    BuildMap(/*sameProcess=*/1, /*cudaDev=*/comm_.cudaDev, /*shared=*/0);
    g_ncclProxyCallAsync = [this](ncclComm*, ncclProxyConnector*, int type, void* req, int reqSize, int respSize,
                                  void* opId) {
      ++asyncCalls_;
      asyncType_ = type;
      asyncReqSize_ = reqSize;
      asyncRespSize_ = respSize;
      asyncOpId_ = opId;
      asyncReq_.assign(static_cast<char*>(req), static_cast<char*>(req) + reqSize);
      return ncclSuccess;
    };
    g_ncclPollProxyResponse = [this](ncclComm*, ncclProxyConnector*, void* resp, void*) {
      ++pollCalls_;
      if (pollResult_ == ncclSuccess) memcpy(resp, &map_, sizeof(map_));
      return pollResult_;
    };
  }

  void TearDown() override {
    free(conn_.transportResources);
    NetClientMicrotestBase::TearDown();
  }

  // The proxy's map: send/recv control words in host memory and the SIMPLE buffer in device
  // memory, either a dedicated bank or the per-local-rank shared one.
  void BuildMap(int sameProcess, int cudaDev, int shared, bool sharedDevBank = false) {
    map_ = {};
    map_.sameProcess = sameProcess;
    map_.cudaDev = cudaDev;
    map_.shared = shared;
    NCCL_NET_MAP_ADD_POINTER(&map_, 0, 0, sizeof(ncclSendMem), sendMem);
    NCCL_NET_MAP_ADD_POINTER(&map_, 0, 0, sizeof(ncclRecvMem), recvMem);
    NCCL_NET_MAP_ADD_POINTER(&map_, sharedDevBank ? 1 : 0, 1, kSimpleBytes, buffs[NCCL_PROTO_SIMPLE]);
    if (sharedDevBank) map_.mems[NCCL_NET_MAP_SHARED_DEVMEM].size = kSimpleBytes;
    hostMem_.assign(map_.mems[NCCL_NET_MAP_HOSTMEM].size, 0);
    devMem_.assign(map_.mems[NCCL_NET_MAP_DEVMEM].size, 0);
    map_.mems[NCCL_NET_MAP_HOSTMEM].cpuPtr = map_.mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = hostMem_.data();
    map_.mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map_.mems[NCCL_NET_MAP_DEVMEM].gpuPtr = devMem_.data();
  }

  // sendFree / recvFree release the map, so hand them a heap copy.
  connectMap* HeapMap() {
    auto* p = static_cast<connectMap*>(malloc(sizeof(connectMap)));
    *p = map_;
    return p;
  }

  void SetConnectInfoGdr(int useGdr) {
    memcpy(reinterpret_cast<uint8_t*>(&connectInfo_) + sizeof(ncclNetHandle_t), &useGdr, sizeof(useGdr));
  }

  ncclResult_t SendConnect() { return sendConnect(&comm_, &connectInfo_, kRanks, kMyRank, &conn_); }
  ncclResult_t RecvConnect() { return recvConnect(&comm_, &connectInfo_, kRanks, kMyRank, &conn_); }

  ncclSendMem* SendMem() { return reinterpret_cast<ncclSendMem*>(hostMem_.data()); }
  ncclRecvMem* RecvMem() {
    return reinterpret_cast<ncclRecvMem*>(hostMem_.data() + (map_.offsets.recvMem & NCCL_NET_MAP_MASK_OFFSET));
  }
};

TEST_F(NetConnectMicrotest, SendConnect_FirstCall_PostsConnectRequestWithHandleAndHints) {
  memset(&connectInfo_, 0x5A, sizeof(ncclNetHandle_t));
  conn_.p2pOnly = 1;
  comm_.p2pnChannels = 2;
  comm_.p2pnChannelsPerPeer = 1;
  pollResult_ = ncclInProgress;

  EXPECT_EQ(SendConnect(), ncclInProgress);

  EXPECT_EQ(asyncCalls_, 1);
  EXPECT_EQ(asyncType_, ncclProxyMsgConnect);
  EXPECT_EQ(asyncReqSize_, (int)sizeof(netSendConnectArgs));
  EXPECT_EQ(asyncRespSize_, (int)sizeof(connectMap));
  EXPECT_EQ(asyncOpId_, &conn_);
  auto* args = reinterpret_cast<netSendConnectArgs*>(asyncReq_.data());
  EXPECT_EQ(memcmp(args->handle, &connectInfo_, sizeof(ncclNetHandle_t)), 0);
  EXPECT_EQ(args->netAttr.sendCommAttr.maxFlowsPerPeer, 1);  // p2p hints from the comm
  EXPECT_NE(conn_.transportResources, nullptr);
}

TEST_F(NetConnectMicrotest, Connect_StillInProgress_PollsWithoutReposting) {
  pollResult_ = ncclInProgress;
  ASSERT_EQ(SendConnect(), ncclInProgress);
  void* map = conn_.transportResources;

  EXPECT_EQ(SendConnect(), ncclInProgress);

  EXPECT_EQ(asyncCalls_, 1);
  EXPECT_EQ(pollCalls_, 2);
  EXPECT_EQ(conn_.transportResources, map);

  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(RecvConnect(), ncclInProgress);
  EXPECT_EQ(RecvConnect(), ncclInProgress);
  EXPECT_EQ(asyncCalls_, 2);
}

TEST_F(NetConnectMicrotest, SendConnect_ProxyFails_DropsMapSoNextCallReposts) {
  pollResult_ = ncclSystemError;

  EXPECT_EQ(SendConnect(), ncclSystemError);
  EXPECT_EQ(conn_.transportResources, nullptr);

  pollResult_ = ncclSuccess;
  EXPECT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(asyncCalls_, 2);
}

TEST_F(NetConnectMicrotest, SendConnect_SameProcessSameDevice_WiresConnectorToProxyBuffers) {
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipSuccess; });

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls, 0);
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
  EXPECT_EQ(conn_.conn.tail, &RecvMem()->tail);
  EXPECT_EQ(conn_.conn.connFifo, RecvMem()->connFifo);
  EXPECT_EQ(conn_.conn.stepSize, kStepBytes);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], devMem_.data());
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_LL], nullptr);
  for (int i = 0; i < NCCL_STEPS; i++) {
    EXPECT_EQ(RecvMem()->connFifo[i].offset, -1);
    EXPECT_EQ(RecvMem()->connFifo[i].mode, NCCL_MODE_NORMAL);
  }
}

TEST_F(NetConnectMicrotest, SendConnect_SharedBuffers_UsesOffsetFifoMode) {
  BuildMap(1, comm_.cudaDev, /*shared=*/1);

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(RecvMem()->connFifo[0].mode, NCCL_MODE_OFFSET);
}

TEST_F(NetConnectMicrotest, SendConnect_GdcSyncWord_UsedAsHead) {
  uint64_t gdc = 0;
  map_.mems[NCCL_NET_MAP_GDCMEM].gpuPtr = reinterpret_cast<char*>(&gdc);

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(conn_.conn.head, &gdc);
}

TEST_F(NetConnectMicrotest, SendConnect_SameProcessOtherDevice_EnablesPeerAccess) {
  BuildMap(1, /*cudaDev=*/3, 0);
  int peerDev = -1;
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [&](int dev, unsigned) {
    peerDev = dev;
    return hipSuccess;
  });

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(peerDev, 3);
}

TEST_F(NetConnectMicrotest, SendConnect_PeerAccessAlreadyEnabled_Accepted) {
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorPeerAccessAlreadyEnabled; });
  ScopedHook lastError(g_hipGetLastError, [] { return hipSuccess; });

  EXPECT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(lastError.calls, 1);  // clears the sticky error
}

TEST_F(NetConnectMicrotest, SendConnect_PeerAccessFails_ReturnsInternalError) {
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorInvalidDevice; });

  EXPECT_EQ(SendConnect(), ncclInternalError);
}

TEST_F(NetConnectMicrotest, SendConnect_OtherProcess_ImportsHostAndDeviceMemory) {
  BuildMap(/*sameProcess=*/0, comm_.cudaDev, 0);
  std::vector<char> proxyHost = hostMem_;  // the proxy's pointers mean nothing in this process
  map_.mems[NCCL_NET_MAP_HOSTMEM].cpuPtr = map_.mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = proxyHost.data();
  int shmRank = -1;
  ScopedHook shm(g_shmImportShareableBuffer, [&](ncclComm*, int rank, shmIpcDesc*, void** hptr, void** dptr,
                                                 shmIpcDesc*) {
    shmRank = rank;
    *hptr = *dptr = hostMem_.data();
    return ncclSuccess;
  });
  std::vector<char> imported(kSimpleBytes);
  int importRank = -1;
  size_t importSize = 0;
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [&](ncclComm*, int rank, size_t size, ncclIpcDesc*, void** ptr,
                                                     void* ownerPtr, ncclMemType_t) {
    importRank = rank;
    importSize = size;
    EXPECT_EQ(ownerPtr, nullptr);
    *ptr = imported.data();
    return ncclSuccess;
  });

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(shmRank, 2);
  EXPECT_EQ(importRank, 2);
  EXPECT_EQ(importSize, kSimpleBytes);
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], imported.data());
}

TEST_F(NetConnectMicrotest, SendConnect_CuMemSameDevice_UsesProxyBuffersDirectly) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipSuccess; });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls + shm.calls + dev.calls, 0);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], devMem_.data());
}

TEST_F(NetConnectMicrotest, SendConnect_CuMemOtherDevice_ImportsInsteadOfPeerAccess) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipSuccess; });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  std::vector<char> imported(kSimpleBytes);
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [&](ncclComm*, int, size_t, ncclIpcDesc*, void** ptr, void*,
                                                     ncclMemType_t) {
    *ptr = imported.data();
    return ncclSuccess;
  });

  ASSERT_EQ(SendConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls, 0);
  EXPECT_EQ(shm.calls, 0);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], imported.data());
}

TEST_F(NetConnectMicrotest, SendConnect_SharedDeviceMemory_ImportedOncePerLocalRank) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  BuildMap(1, /*cudaDev=*/3, /*shared=*/1, /*sharedDevBank=*/true);
  std::vector<char> pool(kSimpleBytes);
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [&](ncclComm*, int, size_t, ncclIpcDesc*, void** ptr, void*,
                                                     ncclMemType_t) {
    *ptr = pool.data();
    return ncclSuccess;
  });

  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(sharedDevMems_[1], pool.data());
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool.data());

  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(dev.calls, 1);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool.data());
}

TEST_F(NetConnectMicrotest, SendConnect_ImportFails_ReturnsError) {
  BuildMap(0, comm_.cudaDev, 0);
  {
    ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclSystemError; });
    EXPECT_EQ(SendConnect(), ncclSystemError);
  }

  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ScopedHook shm(g_shmImportShareableBuffer, [&](ncclComm*, int, shmIpcDesc*, void** hptr, void** dptr, shmIpcDesc*) {
    *hptr = *dptr = hostMem_.data();
    return ncclSuccess;
  });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });
  EXPECT_EQ(SendConnect(), ncclInternalError);
}

TEST_F(NetConnectMicrotest, Connect_ProxyNeedsProgress_InstallsProgressFunction) {
  proxyConnection_.needsProxyProgress = 1;
  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, sendProxyProgress);

  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, recvProxyProgress);
}

TEST_F(NetConnectMicrotest, Connect_DeviceOffloadedProxy_CopiesHandleAndSkipsProgress) {
  ncclNetDeviceHandle_t handle{};
  handle.netDeviceType = NCCL_NET_DEVICE_UNPACK;
  proxyConnection_.netDeviceHandle = &handle;
  proxyConnection_.mhandles[NCCL_PROTO_SIMPLE] = reinterpret_cast<void*>(0xAB);
  proxyConnection_.needsProxyProgress = 0;
  conn_.proxyConn.proxyProgress = reinterpret_cast<decltype(conn_.proxyConn.proxyProgress)>(0x1);

  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, nullptr);
  EXPECT_EQ(conn_.conn.netDeviceHandle.netDeviceType, NCCL_NET_DEVICE_UNPACK);
  EXPECT_EQ(conn_.conn.mhandles[NCCL_PROTO_SIMPLE], reinterpret_cast<void*>(0xAB));

  free(conn_.transportResources);
  conn_ = {};
  conn_.proxyConn.connection = &proxyConnection_;
  conn_.proxyConn.sameProcess = 1;
  conn_.proxyConn.proxyProgress = reinterpret_cast<decltype(conn_.proxyConn.proxyProgress)>(0x1);
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, nullptr);
  EXPECT_EQ(conn_.conn.netDeviceHandle.netDeviceType, NCCL_NET_DEVICE_UNPACK);
  EXPECT_EQ(conn_.conn.mhandles[NCCL_PROTO_SIMPLE], reinterpret_cast<void*>(0xAB));
}

TEST_F(NetConnectMicrotest, Connect_RemoteProxy_AlwaysUsesHostProgress) {
  BuildMap(0, comm_.cudaDev, 0);
  conn_.proxyConn.sameProcess = 0;
  ScopedHook shm(g_shmImportShareableBuffer, [&](ncclComm*, int, shmIpcDesc*, void** hptr, void** dptr, shmIpcDesc*) {
    *hptr = *dptr = hostMem_.data();
    return ncclSuccess;
  });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [&](ncclComm*, int, size_t, ncclIpcDesc*, void** ptr, void*,
                                                     ncclMemType_t) {
    *ptr = devMem_.data();
    return ncclSuccess;
  });

  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, sendProxyProgress);

  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(conn_.proxyConn.proxyProgress, recvProxyProgress);
}

TEST_F(NetConnectMicrotest, Connect_PeerWithoutGdr_ClearsDirectNic) {
  conn_.conn.flags = NCCL_DIRECT_NIC;
  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);

  SetConnectInfoGdr(0);
  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(SendConnect(), ncclSuccess);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);

  conn_.conn.flags = NCCL_DIRECT_NIC;
  free(conn_.transportResources);
  conn_.transportResources = nullptr;
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);
}

TEST_F(NetConnectMicrotest, RecvConnect_FirstCall_PostsConnectRequestWithProxyRank) {
  int proxyRank = 7;
  memcpy(&connectInfo_, &proxyRank, sizeof(proxyRank));
  comm_.nChannels = 4;
  pollResult_ = ncclInProgress;

  EXPECT_EQ(RecvConnect(), ncclInProgress);

  EXPECT_EQ(asyncType_, ncclProxyMsgConnect);
  EXPECT_EQ(asyncReqSize_, (int)sizeof(netRecvConnectArgs));
  EXPECT_EQ(asyncRespSize_, (int)sizeof(connectMap));
  EXPECT_EQ(asyncOpId_, &conn_);
  auto* args = reinterpret_cast<netRecvConnectArgs*>(asyncReq_.data());
  EXPECT_EQ(args->proxyRank, 7);
  EXPECT_EQ(args->netAttr.recvCommAttr.maxFlowsPerPeer, 4);  // collective hints from the comm
}

TEST_F(NetConnectMicrotest, RecvConnect_ProxyFails_ReturnsError) {
  pollResult_ = ncclSystemError;

  EXPECT_EQ(RecvConnect(), ncclSystemError);
}

TEST_F(NetConnectMicrotest, RecvConnect_SharedMap_WiresConnectorWithOffsetFifo) {
  BuildMap(1, comm_.cudaDev, /*shared=*/1);

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
  EXPECT_EQ(conn_.conn.tail, &RecvMem()->tail);
  EXPECT_EQ(conn_.conn.connFifo, RecvMem()->connFifo);
  EXPECT_EQ(conn_.conn.stepSize, kStepBytes);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], devMem_.data());
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_LL128], nullptr);
  EXPECT_EQ(RecvMem()->connFifo[NCCL_STEPS - 1].mode, NCCL_MODE_OFFSET);
}

TEST_F(NetConnectMicrotest, RecvConnect_GdcSyncWord_UsedAsTail) {
  uint64_t gdc = 0;
  map_.mems[NCCL_NET_MAP_GDCMEM].gpuPtr = reinterpret_cast<char*>(&gdc);

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(conn_.conn.tail, &gdc);
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
}

TEST_F(NetConnectMicrotest, RecvConnect_GdrFlushFlag_WiredToConnector) {
  uint64_t flags[8] = {}, seq[NCCL_STEPS] = {};
  map_.gdrFlushFlag = flags;
  map_.gdrFlushSeq = seq;

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(conn_.conn.gdrFlushFlag, flags);
  EXPECT_EQ(conn_.conn.gdrFlushSeq, seq);
}

TEST_F(NetConnectMicrotest, Free_NoMap_ReturnsSuccess) {
  EXPECT_EQ(sendFree(&comm_, &conn_), ncclSuccess);
  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
}

TEST_F(NetConnectMicrotest, SendFree_SameProcessSameDevice_ReleasesOnlyTheMap) {
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  map_.cudaDev = g_currentDevice;
  conn_.transportResources = HeapMap();

  EXPECT_EQ(sendFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(ipcClose.calls, 0);
  EXPECT_EQ(shmClose.calls, 0);
}

TEST_F(NetConnectMicrotest, SendFree_OtherDeviceLegacyIpc_ClosesImportedHandle) {
  map_.cudaDev = 3;
  void* closed = nullptr;
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [&](void* p) {
    closed = p;
    return hipSuccess;
  });
  conn_.transportResources = HeapMap();

  EXPECT_EQ(sendFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(closed, devMem_.data());
}

TEST_F(NetConnectMicrotest, SendFree_OtherDeviceCuMem_ReleasesShareableBuffer) {
  map_.cudaDev = 3;
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });
  ScopedHook retain(g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t*, void*) { return hipSuccess; });
  ScopedHook release(g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
  ScopedHook range(g_hipMemGetAddressRange, [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t p) {
    *base = p;
    *size = kSimpleBytes;
    return hipSuccess;
  });
  ScopedHook unmap(g_hipMemUnmap, [](void*, size_t) { return hipSuccess; });
  void* freed = nullptr;
  ScopedHook addrFree(g_hipMemAddressFree, [&](void* p, size_t) {
    freed = p;
    return hipSuccess;
  });
  conn_.transportResources = HeapMap();

  EXPECT_EQ(sendFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(ipcFree.calls, 1);
  EXPECT_EQ(freed, devMem_.data());
}

TEST_F(NetConnectMicrotest, SendFree_OtherProcess_ClosesHostShm) {
  map_.sameProcess = 0;
  map_.cudaDev = g_currentDevice;
  shmIpcDesc* closed = nullptr;
  ScopedHook shmClose(g_shmIpcClose, [&](shmIpcDesc* desc) {
    closed = desc;
    return ncclSuccess;
  });
  connectMap* map = HeapMap();
  shmIpcDesc* attached = &map->mems[NCCL_NET_MAP_HOSTMEM].attachDesc;  // compared by address only
  conn_.transportResources = map;

  EXPECT_EQ(sendFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(shmClose.calls, 1);
  EXPECT_EQ(closed, attached);
}

TEST_F(NetConnectMicrotest, RecvFree_ReleasesMap) {
  conn_.transportResources = HeapMap();

  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;
}

// ---------------------------------------------------------------------------
// Proxy-side send connect (sendProxyConnect)
// ---------------------------------------------------------------------------

// Shared by the send and recv proxy-connect suites; Res is that side's resources type.
template <typename Res>
class NetProxyConnectMicrotest : public NetAllocMicrotestBase {
 protected:
  static constexpr int kSizes[NCCL_NUM_PROTOCOLS] = {1 << 12, 1 << 13, 1 << 14};  // LL, LL128, SIMPLE
  static constexpr int kP2pLl128Size = 1 << 15;  // send/recv connections' own LL128 size
  std::deque<ncclProxyConnection> conns_;
  connectMap resp_{};
  int done_ = -1;
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  CuMemExportRecorder exports_;
#endif

  void SetUp() override {
    NetAllocMicrotestBase::SetUp();
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
    exports_.Install();
#endif
    proxyState_.tpLocalnRanks = 4;
    proxyState_.tpnRanks = 8;
    proxyState_.p2pnChannels = 2;
    proxyState_.p2pChunkSize = 1 << 10;
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) proxyState_.buffSizes[p] = kSizes[p];
    proxyState_.p2pLl128BuffSize = kP2pLl128Size;
    rcclPrimaryNicInfo = {rcclIBNicTypeDefault, 0, 0};
  }

  void TearDown() override {
    for (auto& c : conns_) {
      auto* r = static_cast<Res*>(c.transportResources);
      if (r) {
        free(r->gdrDesc);
        if (r->netDeviceHandle != net_.offloadHandle) free(r->netDeviceHandle);
      }
      free(r);
    }
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
    exports_.CloseOpen();
#endif
    NetAllocMicrotestBase::TearDown();
  }

  // A connection whose proxy setup already ran: the resources the proxy connect reads.
  Res* AddConn(int shared = 0, int useGdr = 0, int tpLocalRank = 1) {
    conns_.emplace_back();
    conns_.back().sameProcess = 1;
    auto* r = static_cast<Res*>(calloc(1, sizeof(Res)));
    r->tpLocalRank = tpLocalRank;
    r->tpRemoteRank = 5;
    r->netDev = 2;
    r->channelId = 3;
    r->maxRecvs = 1;
    r->sameDevice = 1;
    r->shared = shared;
    r->useGdr = static_cast<ncclTopoGdrMode>(useGdr);
    conns_.back().transportResources = r;
    return r;
  }

  // Marks connection i connected, frees it, and drops the resources pointer the free released.
  template <typename FreeFn>
  ncclResult_t FreeConn(size_t i, FreeFn freeFn) {
    conns_[i].state = connConnected;
    ncclResult_t ret = freeFn(&conns_[i], &proxyState_);
    if (ret == ncclSuccess) conns_[i].transportResources = nullptr;
    return ret;
  }

  // Lets the free path release a cuMem device bank; freeing the VA returns it to the allocator.
  struct CuMemReleaseHooks {
    explicit CuMemReleaseHooks(NetProxyConnectMicrotest* t)
        : addrFree(g_hipMemAddressFree, [t](void* p, size_t) {
            t->Release(p);
            return hipSuccess;
          }) {}
    ScopedHook<ncclResult_t(ncclIpcDesc*)> ipcFree{g_ncclP2pFreeShareableBuffer,
                                                   [](ncclIpcDesc*) { return ncclSuccess; }};
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain{
        g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t*, void*) { return hipSuccess; }};
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release{
        g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; }};
    ScopedHook<hipError_t(void*, size_t)> unmap{g_hipMemUnmap, [](void*, size_t) { return hipSuccess; }};
    ScopedHook<hipError_t(void*, size_t)> addrFree;
  };

  static char* Buffer(Res* r, int p) { return NCCL_NET_MAP_GET_POINTER(&r->map, cpu, buffs[p]); }
  static bool InDeviceMemory(Res* r, int p) { return NCCL_NET_MAP_DEV_MEM(&r->map, buffs[p]); }
  int RegMrType(void* data) {
    for (const auto& m : net_.regMrs) {
      if (m.data == data) return m.type;
    }
    return 0;
  }
};

class NetSendProxyConnectMicrotest : public NetProxyConnectMicrotest<sendNetResources> {
 protected:
  netSendConnectArgs args_{};

  void SetUp() override {
    NetProxyConnectMicrotest::SetUp();
    memset(args_.handle, 0x5A, sizeof(args_.handle));
    args_.netAttr = NCCL_NET_ATTR_INIT;
    args_.netAttr.op = BIT(ncclFuncSend);
  }

  ncclResult_t Connect(size_t i = 0, int respSize = sizeof(connectMap)) {
    done_ = -1;
    return sendProxyConnect(&conns_[i], &proxyState_, &args_, sizeof(args_), &resp_, respSize, &done_);
  }
};

TEST_F(NetSendProxyConnectMicrotest, WrongRequestSize_Rejected) {
  AddConn();

  EXPECT_EQ(sendProxyConnect(&conns_[0], &proxyState_, &args_, sizeof(args_) - 1, &resp_, sizeof(resp_), &done_),
            ncclInternalError);
  EXPECT_EQ(net_.connectCalls, 0);
}

TEST_F(NetSendProxyConnectMicrotest, Dedicated_ConnectsToPeerHandleWithHints) {
  sendNetResources* r = AddConn();

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(done_, 1);
  EXPECT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.op, BIT(ncclFuncSend));
  EXPECT_EQ(net_.connectCalls, 1);
  EXPECT_EQ(net_.lastConnectCtx, &net_);
  EXPECT_EQ(net_.lastConnectDev, 2);
  EXPECT_EQ(memcmp(net_.lastConnectHandle, args_.handle, sizeof(args_.handle)), 0);
  EXPECT_EQ(net_.lastDevHandleArg, &r->netDeviceHandle);
  EXPECT_EQ(r->netSendComm, &net_.sendComm);
  EXPECT_EQ(conns_[0].proxyAppendPtr, &conns_[0].proxyAppend);
  EXPECT_EQ(conns_[0].needsProxyProgress, 1);
  EXPECT_EQ(net_.getDeviceMrCalls, 0);
}

TEST_F(NetSendProxyConnectMicrotest, StillConnecting_ReportsInProgressWithoutBuffers) {
  AddConn();
  net_.commReady = false;

  EXPECT_EQ(Connect(), ncclInProgress);
  EXPECT_EQ(done_, 0);
  EXPECT_EQ(hostAllocs_, 0);

  net_.commReady = true;
  EXPECT_EQ(Connect(), ncclSuccess);
  EXPECT_EQ(done_, 1);
}

TEST_F(NetSendProxyConnectMicrotest, ConnectFails_ClosesPartialComm) {
  AddConn();
  net_.connectResult = ncclRemoteError;

  EXPECT_EQ(Connect(), ncclRemoteError);
  ASSERT_EQ(net_.closedSends.size(), 1u);
  EXPECT_EQ(net_.closedSends[0], &net_.sendComm);

  AddConn();
  net_.commReady = false;
  EXPECT_EQ(Connect(1), ncclRemoteError);
  EXPECT_EQ(net_.closedSends.size(), 1u);
}

TEST_F(NetSendProxyConnectMicrotest, Ainic_PassesChannelToPlugin) {
  rcclPrimaryNicInfo.type = rcclIBNicTypeAINIC;
  sendNetResources* dedicated = AddConn(/*shared=*/0);
  sendNetResources* shared = AddConn(/*shared=*/1);
  sendNetResources* sharedComms = AddConn(/*shared=*/1, 0, /*tpLocalRank=*/2);
  sharedComms->maxRecvs = 2;
  sendNetResources* res[] = {dedicated, shared, sharedComms};

  for (size_t i = 0; i < 3; i++) {
    SCOPED_TRACE(i);
    ASSERT_EQ(Connect(i), ncclSuccess);
    EXPECT_NE(net_.lastDevHandleArg, &res[i]->netDeviceHandle);
    EXPECT_EQ(net_.lastDevHandleWord, 3u);
  }
}

TEST_F(NetSendProxyConnectMicrotest, IbPlugins_ApplyP2pPolicy) {
  sendNetResources* r = AddConn();
  r->isP2p = 1;
  struct RestoreIbPlugins {
    ncclNet_t ib = ncclNetIb, cast = netIbCast, mseg = ncclNetIbMseg;
    ~RestoreIbPlugins() {
      ncclNetIb = ib;
      netIbCast = cast;
      ncclNetIbMseg = mseg;
    }
  } restore;
  ncclNetIb = netIbCast = ncclNetIbMseg = vtable_;
  void* policyHandle = nullptr;
  int policyP2p = -1;
  ScopedHook ib(g_rcclNetP2pPolicy, [&](void* h, int p2p) {
    policyHandle = h;
    policyP2p = p2p;
    return ncclSuccess;
  });
  void* castHandle = nullptr;
  int castP2p = -1;
  ScopedHook cast(g_rcclCastNetP2pPolicy, [&](void* h, int p2p) {
    castHandle = h;
    castP2p = p2p;
    return ncclSuccess;
  });

  proxyState_.ncclNet = &ncclNetIb;
  EXPECT_EQ(Connect(), ncclSuccess);
  EXPECT_EQ(policyHandle, args_.handle);
  EXPECT_EQ(policyP2p, 1);
  EXPECT_EQ(cast.calls, 0);

  AddConn()->isP2p = 1;
  proxyState_.ncclNet = &netIbCast;
  EXPECT_EQ(Connect(1), ncclSuccess);
  EXPECT_EQ(cast.calls, 1);
  EXPECT_EQ(castHandle, args_.handle);
  EXPECT_EQ(castP2p, 1);
  EXPECT_EQ(ib.calls, 1);

  void* msegHandle = nullptr;
  int msegP2p = -1;
  ScopedHook mseg(g_ibMsegNetP2pPolicy, [&](void* h, int p2p) {
    msegHandle = h;
    msegP2p = p2p;
    return ncclSuccess;
  });
  AddConn()->isP2p = 1;
  proxyState_.ncclNet = &ncclNetIbMseg;
  EXPECT_EQ(Connect(2), ncclSuccess);
  EXPECT_EQ(mseg.calls, 1);
  EXPECT_EQ(msegHandle, args_.handle);
  EXPECT_EQ(msegP2p, 1);
  EXPECT_EQ(ib.calls, 1);
  EXPECT_EQ(cast.calls, 1);
}

TEST_F(NetSendProxyConnectMicrotest, DedicatedHostBuffers_RegistersEveryProtocol) {
  sendNetResources* r = AddConn();
  ScopedHook dev(g_hipGetDevice, [](int* d) {
    *d = 2;
    return hipSuccess;
  });

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    SCOPED_TRACE(p);
    ASSERT_NE(Buffer(r, p), nullptr);
    EXPECT_FALSE(InDeviceMemory(r, p));
    EXPECT_EQ(r->buffSizes[p], kSizes[p]);
    EXPECT_EQ(RegMrType(Buffer(r, p)), NCCL_PTR_HOST);
    EXPECT_EQ(r->mhandles[p], Buffer(r, p));
  }
  EXPECT_EQ(net_.regMrs[0].comm, &net_.sendComm);
  EXPECT_EQ(net_.regMrs[0].size, (size_t)kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(devAllocs_, 0);
  EXPECT_EQ(r->sendMem->head, 0u);
  EXPECT_EQ(r->recvMem->connFifo[NCCL_STEPS - 1].size, -1);
  EXPECT_EQ(resp_.cudaDev, 2);
  EXPECT_EQ(resp_.sameProcess, 1);
  EXPECT_EQ(memcmp(&resp_, &r->map, sizeof(resp_)), 0);
}

TEST_F(NetSendProxyConnectMicrotest, DedicatedP2p_UsesP2pLl128Size) {
  sendNetResources* r = AddConn();
  r->isP2p = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL], kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL128], kP2pLl128Size);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_SIMPLE], kSizes[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE) - Buffer(r, NCCL_PROTO_LL128), kP2pLl128Size);  // what the map reserved
}

TEST_F(NetSendProxyConnectMicrotest, DedicatedGdr_KeepsOnlyLlInHostMemory) {
  sendNetResources* r = AddConn(0, /*useGdr=*/1);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_FALSE(InDeviceMemory(r, NCCL_PROTO_LL));
  EXPECT_TRUE(InDeviceMemory(r, NCCL_PROTO_LL128));
  EXPECT_TRUE(InDeviceMemory(r, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_LL)), NCCL_PTR_HOST);
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_LL128)), NCCL_PTR_CUDA);
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_SIMPLE)), NCCL_PTR_CUDA);
  EXPECT_EQ(devAllocs_, 1);
  EXPECT_EQ(shareableAllocs_, 0);
}

TEST_F(NetSendProxyConnectMicrotest, DedicatedGdrShareable_AllocatesIpcAlignedBank) {
  sendNetResources* r = AddConn(0, 1);
  conns_[0].sameProcess = 0;
  ScopedHook shm(g_shmAllocateShareableBuffer, [this](size_t n, bool, void*, void** h, void** d) {
    EXPECT_EQ(d, nullptr);  // the proxy maps its SHM bank for the CPU only
    *h = Alloc(n);
    return ncclSuccess;
  });
  size_t allocated = 0;
  ScopedHook alloc(g_ncclP2pAllocateShareableBuffer, [&](size_t n, int, ncclIpcDesc*, void** p, int,
                                                         ncclMemManager*, ncclMemType_t, bool) {
    allocated = n;
    *p = Alloc(n);
    return ncclSuccess;
  });

  ASSERT_EQ(Connect(), ncclSuccess);
  EXPECT_EQ(allocated % CUDA_IPC_MIN, 0u);
  EXPECT_GE(allocated, (size_t)kSizes[NCCL_PROTO_LL128] + kSizes[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(devAllocs_, 0);

  sendNetResources* cuMemConn = AddConn(0, 1);
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ASSERT_EQ(Connect(1), ncclSuccess);
  EXPECT_EQ(alloc.calls, 2);
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  ASSERT_EQ(exports_.size(), 1u);  // cuMem banks are always exported for DMA-BUF registration
  EXPECT_EQ(cuMemConn->map.mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, exports_[0].fd);
#else
  (void)cuMemConn;
#endif
}

TEST_F(NetSendProxyConnectMicrotest, RemoteProxy_ZeroesShmControlWords) {
  sendNetResources* r = AddConn();
  conns_[0].sameProcess = 0;
  ScopedHook shm(g_shmAllocateShareableBuffer, [this](size_t n, bool, void*, void** h, void** d) {
    EXPECT_EQ(d, nullptr);  // the proxy maps its SHM bank for the CPU only
    *h = Alloc(n);
    memset(*h, 0xFF, n);
    return ncclSuccess;
  });

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(shm.calls, 1);
  EXPECT_EQ(hostAllocs_, 0);
  EXPECT_EQ(resp_.sameProcess, 0);
  EXPECT_EQ(r->sendMem->head, 0u);
  EXPECT_EQ(r->sendMem->ptrExchange, nullptr);
  EXPECT_EQ(r->recvMem->tail, 0u);
}

// NCCL 2.32.6: a PXN proxy touches its legacy SHM bank from the CPU only, so it must not hipHostRegister it.
TEST_F(NetSendProxyConnectMicrotest, RemoteProxy_ShmBankNotRegisteredWithGpu) {
  AddConn();
  conns_[0].sameProcess = 0;
  int devPtrRequests = 0;
  ScopedHook shm(g_shmAllocateShareableBuffer, [&](size_t n, bool, void*, void** h, void** d) {
    *h = Alloc(n);
    if (d) {
      devPtrRequests++;
      *d = *h;  // keep the unfixed path running so it fails only on the oracle below
    }
    return ncclSuccess;
  });

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(shm.calls, 1);
  EXPECT_EQ(devPtrRequests, 0) << "the proxy requested a GPU mapping (hipHostRegister) of its legacy SHM bank";
}

TEST_F(NetSendProxyConnectMicrotest, SharedBuffers_UsesPoolAndWithholdsCredits) {
  sendNetResources* r = AddConn(/*shared=*/1);

  ASSERT_EQ(Connect(), ncclSuccess);

  ncclProxyPeer* peer = proxyState_.progressState.localPeers[1];
  ASSERT_NE(peer, nullptr);
  EXPECT_EQ(conns_[0].proxyAppendPtr, peer->send.proxyAppend + 3);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE), peer->send.hostBuff);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_SIMPLE], peer->send.size);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_LL), nullptr);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_LL128), nullptr);
  EXPECT_EQ(net_.regMrs.size(), 1u);
  EXPECT_EQ(r->sendMem->head, (uint64_t)-NCCL_STEPS);
  EXPECT_EQ(proxyState_.progressState.netComms[2], nullptr);  // one grouped recv: no shared comm
}

TEST_F(NetSendProxyConnectMicrotest, SharedGdrWithLlBuffers_StagesLlAndLl128) {
  sendNetResources* r = AddConn(1, /*useGdr=*/1);
  proxyState_.allocP2pNetLLBuffers = true;

  ASSERT_EQ(Connect(), ncclSuccess);

  ncclProxyPeer* peer = proxyState_.progressState.localPeers[1];
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE), peer->send.cudaBuff);
  EXPECT_FALSE(InDeviceMemory(r, NCCL_PROTO_LL));
  EXPECT_TRUE(InDeviceMemory(r, NCCL_PROTO_LL128));
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL], kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL128], kP2pLl128Size);
  EXPECT_EQ(devAllocs_, 2);  // the pool and the LL128 staging bank
  EXPECT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
}

TEST_F(NetSendProxyConnectMicrotest, SharedComms_OneLocalRankConnectsOthersReuse) {
  AddConn(1, 0, /*tpLocalRank=*/1)->maxRecvs = 2;
  AddConn(1, 0, /*tpLocalRank=*/2)->maxRecvs = 2;
  AddConn(1, 0, /*tpLocalRank=*/1)->maxRecvs = 2;

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);
  ASSERT_EQ(Connect(2), ncclSuccess);

  EXPECT_EQ(net_.connectCalls, 1);
  ncclSharedNetComms* comms = proxyState_.progressState.netComms[2] + 5;
  EXPECT_EQ(comms->sendComm[3], &net_.sendComm);
  EXPECT_EQ(comms->sendRefCount[3], 3);
  EXPECT_EQ(static_cast<sendNetResources*>(conns_[1].transportResources)->netSendComm, &net_.sendComm);
}

TEST_F(NetSendProxyConnectMicrotest, SharedCommsPeerStillConnecting_Waits) {
  AddConn(1, 0, 1)->maxRecvs = 2;
  AddConn(1, 0, 2)->maxRecvs = 2;
  net_.commReady = false;

  EXPECT_EQ(Connect(0), ncclInProgress);
  EXPECT_EQ(Connect(1), ncclInProgress);
  EXPECT_EQ(net_.connectCalls, 1);

  net_.commReady = true;
  EXPECT_EQ(Connect(0), ncclSuccess);
  EXPECT_EQ(Connect(1), ncclSuccess);
  EXPECT_EQ(net_.connectCalls, 2);
}

TEST_F(NetSendProxyConnectMicrotest, SharedCommsDisabled_ConnectsPerConnection) {
  ScopedHook param(g_loadParam, ParamOverride({{"NET_SHARED_COMMS", 0}}));
  AddConn(1, 0, 1)->maxRecvs = 2;
  AddConn(1, 0, 2)->maxRecvs = 2;

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_EQ(net_.connectCalls, 2);
  EXPECT_EQ(proxyState_.progressState.netComms[2], nullptr);
}

TEST_F(NetSendProxyConnectMicrotest, GdrCopy_HeadLivesInGdcMemory) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  sendNetResources* r = AddConn(/*shared=*/1);

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_NE(r->gdcSync, nullptr);
  EXPECT_EQ(*r->gdcSync, (uint64_t)-NCCL_STEPS);
  EXPECT_EQ(r->sendMem->head, 0u);
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_GDCMEM].cpuPtr, reinterpret_cast<char*>(r->gdcSync));
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_GDCMEM].size, (ssize_t)sizeof(uint64_t));
}

// The initial credit is written through the GDRCopy WC mapping, so wc_store_fence() must follow it.
TEST_F(NetSendProxyConnectMicrotest, GdrCopy_InitialCreditIsFencedOut) {
#if !defined(__x86_64__)
  GTEST_SKIP() << "wc_store_fence() is observed through _mm_sfence(), x86_64 only";
#endif
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  sendNetResources* r = AddConn(/*shared=*/1);
  g_fenceWatch = r;
  g_creditFenced = false;

  ncclResult_t res = Connect();
  g_fenceWatch = nullptr;

  ASSERT_EQ(res, ncclSuccess);
  ASSERT_NE(r->gdcSync, nullptr);
  EXPECT_TRUE(g_creditFenced) << "initial credit written to the GDRCopy sync word without wc_store_fence()";
}

TEST_F(NetSendProxyConnectMicrotest, GdrCopyNotApplicable_HeadStaysInHostMemory) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  AddConn()->sameDevice = 0;
  {
    ScopedHook param(g_loadParam, ParamOverride({{"GDRCOPY_SYNC_ENABLE", 0}}));
    AddConn();
    ASSERT_EQ(Connect(1), ncclSuccess);
  }
  ASSERT_EQ(Connect(0), ncclSuccess);

  for (size_t i = 0; i < 2; i++) {
    EXPECT_EQ(static_cast<sendNetResources*>(conns_[i].transportResources)->gdcSync, nullptr);
  }
}

TEST_F(NetSendProxyConnectMicrotest, DeviceOffload_ExportsDeviceMhandles) {
  ncclNetDeviceHandle_t handle{};
  handle.needsProxyProgress = 0;
  net_.offloadHandle = &handle;
  sendNetResources* r = AddConn();
  conns_[0].needsProxyProgress = 1;  // must come from the handle

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(conns_[0].netDeviceHandle, &handle);
  EXPECT_EQ(conns_[0].needsProxyProgress, 0);
  EXPECT_EQ(net_.getDeviceMrCalls, NCCL_NUM_PROTOCOLS);
  EXPECT_EQ(conns_[0].mhandles[NCCL_PROTO_SIMPLE], Buffer(r, NCCL_PROTO_SIMPLE) + 1);

  vtable_.getDeviceMr = nullptr;
  AddConn();
  ASSERT_EQ(Connect(1), ncclSuccess);
  EXPECT_EQ(net_.getDeviceMrCalls, NCCL_NUM_PROTOCOLS);
}

TEST_F(NetSendProxyConnectMicrotest, HsaDmaBuf_RegistersDeviceBuffersByFd) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = true;
  sendNetResources* r = AddConn(0, 1);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(net_.regMrDmaBufs.size(), 2u);  // LL128 and SIMPLE; LL stays in host memory
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_LL)), NCCL_PTR_HOST);
  for (const auto& m : net_.regMrDmaBufs) {
    EXPECT_EQ(m.type, NCCL_PTR_CUDA);
    EXPECT_EQ(m.offset, 0x40u);
  }
  EXPECT_EQ(net_.regMrDmaBufs[1].data, Buffer(r, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(net_.regMrDmaBufs[1].fd, g_exportedFds[1]);
  for (int fd : g_exportedFds) EXPECT_EQ(fcntl(fd, F_GETFD), -1) << "fd " << fd << " left open";
}

TEST_F(NetSendProxyConnectMicrotest, DmaBufNotSelected_UsesRegMr) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = true;
  AddConn(0, 1);  // useDmaBuf stays 0

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
}

TEST_F(NetSendProxyConnectMicrotest, DmaBufUnavailable_FallsBackToRegMr) {
  proxyState_.dmaBufSupport = true;
  AddConn(0, 1)->useDmaBuf = 1;  // no HSA export entry point
  ASSERT_EQ(Connect(0), ncclSuccess);

  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = false;
  AddConn(0, 1)->useDmaBuf = 1;
  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), 2u * NCCL_NUM_PROTOCOLS);
}

TEST_F(NetSendProxyConnectMicrotest, DmaBufExportFails_ReturnsError) {
  pfn_hsa_amd_portable_export_dmabuf = [](const void*, size_t, int*, uint64_t*) { return HSA_STATUS_ERROR; };
  proxyState_.dmaBufSupport = true;
  AddConn(0, 1)->useDmaBuf = 1;

  EXPECT_EQ(Connect(), ncclUnhandledCudaError);
}

#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
TEST_F(NetSendProxyConnectMicrotest, CuMemDmaBuf_RegistersDeviceBuffersAgainstBankFd) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  sendNetResources* r = AddConn(0, ncclTopoGdrModePci);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  connectMapMem& bank = r->map.mems[NCCL_NET_MAP_DEVMEM];
  ASSERT_EQ(exports_.size(), 1u);
  EXPECT_EQ(exports_[0].ptr, bank.gpuPtr);
  EXPECT_EQ(exports_[0].size, (size_t)bank.size);
  EXPECT_EQ(exports_[0].flags, (unsigned long long)hipMemRangeFlagDmaBufMappingTypePcie);
  ASSERT_EQ(net_.regMrDmaBufs.size(), 2u);  // LL128 and SIMPLE
  for (const auto& m : net_.regMrDmaBufs) {
    EXPECT_EQ(m.fd, bank.dmaBufFd);
    EXPECT_EQ(m.offset, (uint64_t)(static_cast<char*>(m.data) - bank.gpuPtr));
  }
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_LL)), NCCL_PTR_HOST);
}

TEST_F(NetSendProxyConnectMicrotest, CuMemDmaBufPoolBuffer_ExportedAndClosedOnItsOwn) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  sendNetResources* r = AddConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(exports_.size(), 1u);  // no dedicated bank, so only the pool buffer
  EXPECT_EQ(exports_[0].ptr, Buffer(r, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(exports_[0].flags, 0u);
  ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_EQ(net_.regMrDmaBufs[0].offset, 0u);
  EXPECT_EQ(fcntl(exports_[0].fd, F_GETFD), -1);
}

TEST_F(NetSendProxyConnectMicrotest, CuMemDmaBufRegistrationFails_ClosesExportedFd) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  sendNetResources* r = AddConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;
  net_.regMrDmaBufResult = ncclSystemError;

  EXPECT_EQ(Connect(), ncclSystemError);

  ASSERT_EQ(exports_.size(), 1u);
  ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_FALSE(FdOpen(exports_[0].fd));
}

TEST_F(NetSendProxyConnectMicrotest, CuMemDmaBufPoolBesideStagingBank_ExportedSeparately) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  proxyState_.allocP2pNetLLBuffers = true;
  sendNetResources* r = AddConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(exports_.size(), 2u);  // the LL128 staging bank, then the pool buffer
  ASSERT_EQ(net_.regMrDmaBufs.size(), 2u);
  EXPECT_EQ(net_.regMrDmaBufs[0].data, Buffer(r, NCCL_PROTO_LL128));
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_EQ(net_.regMrDmaBufs[1].data, Buffer(r, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(net_.regMrDmaBufs[1].fd, exports_[1].fd);
  EXPECT_EQ(net_.regMrDmaBufs[1].offset, 0u);
}

TEST_F(NetSendProxyConnectMicrotest, CuMemBankExportFails_ReturnsError) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  exports_.result = hipErrorNotSupported;
  AddConn(0, 1);

  EXPECT_EQ(Connect(), ncclUnhandledCudaError);
}
#endif

TEST_F(NetSendProxyConnectMicrotest, RegistrationFails_ReturnsError) {
  AddConn();
  net_.regMrResult = ncclSystemError;

  EXPECT_EQ(Connect(), ncclSystemError);
}

TEST_F(NetSendProxyConnectMicrotest, WrongResponseSize_Rejected) {
  AddConn();

  EXPECT_EQ(Connect(0, sizeof(connectMap) - 1), ncclInternalError);
}

// ---------------------------------------------------------------------------
// Proxy-side recv connect (recvProxyConnect)
// ---------------------------------------------------------------------------

class NetRecvProxyConnectMicrotest : public NetProxyConnectMicrotest<recvNetResources> {
 protected:
  netRecvConnectArgs args_{};
  char listenComm_ = 0;

  void SetUp() override {
    NetProxyConnectMicrotest::SetUp();
    args_.proxyRank = 6;
    args_.netAttr = NCCL_NET_ATTR_INIT;
    args_.netAttr.op = BIT(ncclFuncRecv);
  }

  recvNetResources* AddRecvConn(int shared = 0, int useGdr = 0, int tpLocalRank = 1) {
    recvNetResources* r = AddConn(shared, useGdr, tpLocalRank);
    r->netListenComm = &listenComm_;
    // What recvProxySetup leaves for a receive that is not relayed (no receive-side PXN).
    r->pxnDev = -1;
    r->sharedPoolRank = tpLocalRank;
    return r;
  }

  ncclResult_t Connect(size_t i = 0, int respSize = sizeof(connectMap)) {
    done_ = -1;
    return recvProxyConnect(&conns_[i], &proxyState_, &args_, sizeof(args_), &resp_, respSize, &done_);
  }
};

TEST_F(NetRecvProxyConnectMicrotest, WrongRequestSize_Rejected) {
  AddRecvConn();

  EXPECT_EQ(recvProxyConnect(&conns_[0], &proxyState_, &args_, sizeof(args_) + 1, &resp_, sizeof(resp_), &done_),
            ncclInternalError);
  EXPECT_EQ(net_.acceptCalls, 0);
}

TEST_F(NetRecvProxyConnectMicrotest, Dedicated_AcceptsOnListenCommAndClosesIt) {
  recvNetResources* r = AddRecvConn();

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(done_, 1);
  EXPECT_EQ(r->tpRemoteProxyRank, 6);
  EXPECT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.op, BIT(ncclFuncRecv));
  EXPECT_EQ(net_.lastAcceptListen, &listenComm_);
  EXPECT_EQ(net_.lastDevHandleArg, &r->netDeviceHandle);
  EXPECT_EQ(r->netRecvComm, &net_.recvComm);
  ASSERT_EQ(net_.closedListens.size(), 1u);
  EXPECT_EQ(net_.closedListens[0], &listenComm_);
  EXPECT_EQ(conns_[0].proxyAppendPtr, &conns_[0].proxyAppend);
  EXPECT_EQ(conns_[0].needsProxyProgress, 1);
  EXPECT_EQ(net_.getDeviceMrCalls, 0);
}

TEST_F(NetRecvProxyConnectMicrotest, StillAccepting_ReportsInProgressAndKeepsListening) {
  AddRecvConn();
  net_.commReady = false;

  EXPECT_EQ(Connect(), ncclInProgress);

  EXPECT_EQ(done_, 0);
  EXPECT_TRUE(net_.closedListens.empty());
  EXPECT_EQ(hostAllocs_, 0);
}

TEST_F(NetRecvProxyConnectMicrotest, AcceptFails_ReturnsError) {
  AddRecvConn();
  net_.acceptResult = ncclRemoteError;

  EXPECT_EQ(Connect(), ncclRemoteError);
  EXPECT_TRUE(net_.closedListens.empty());
}

TEST_F(NetRecvProxyConnectMicrotest, Ainic_PassesChannelToPlugin) {
  rcclPrimaryNicInfo.type = rcclIBNicTypeAINIC;
  recvNetResources* dedicated = AddRecvConn(0);
  recvNetResources* shared = AddRecvConn(1);
  recvNetResources* sharedComms = AddRecvConn(1, 0, 2);
  sharedComms->maxRecvs = 2;
  recvNetResources* res[] = {dedicated, shared, sharedComms};

  for (size_t i = 0; i < 3; i++) {
    SCOPED_TRACE(i);
    ASSERT_EQ(Connect(i), ncclSuccess);
    EXPECT_NE(net_.lastDevHandleArg, &res[i]->netDeviceHandle);
    EXPECT_EQ(net_.lastDevHandleWord, 3u);
  }
}

// A proxy that serves another process (receive-side PXN, RCCL_PXN_RECV=2) can only hand out device
// memory, so a connection without GDR is still refused.
TEST_F(NetRecvProxyConnectMicrotest, RemoteProxyWithoutGdr_Rejected) {
  for (int shared : {0, 1}) {
    SCOPED_TRACE(shared);
    AddRecvConn(shared);
    conns_.back().sameProcess = 0;

    EXPECT_EQ(Connect(conns_.size() - 1), ncclInternalError);
  }
  EXPECT_EQ(hostAllocs_ + devAllocs_ + shareableAllocs_, 0);
}

TEST_F(NetRecvProxyConnectMicrotest, DedicatedHostBuffers_RegistersEveryProtocol) {
  recvNetResources* r = AddRecvConn();

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    SCOPED_TRACE(p);
    ASSERT_NE(Buffer(r, p), nullptr);
    EXPECT_FALSE(InDeviceMemory(r, p));
    EXPECT_EQ(r->buffSizes[p], kSizes[p]);
    EXPECT_EQ(RegMrType(Buffer(r, p)), NCCL_PTR_HOST);
    EXPECT_EQ(r->mhandles[p], Buffer(r, p));
  }
  EXPECT_EQ(net_.regMrs[0].comm, &net_.recvComm);
  EXPECT_EQ(net_.regMrs[0].size, (size_t)kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(hostAllocs_, 1);
  EXPECT_EQ(r->recvMem->connFifo[NCCL_STEPS - 1].size, -1);
  EXPECT_EQ(resp_.sameProcess, 1);
  EXPECT_EQ(memcmp(&resp_, &r->map, sizeof(resp_)), 0);
}

TEST_F(NetRecvProxyConnectMicrotest, DedicatedP2p_UsesP2pLl128Size) {
  recvNetResources* r = AddRecvConn();
  r->isP2p = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL], kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL128], kP2pLl128Size);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_SIMPLE], kSizes[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE) - Buffer(r, NCCL_PROTO_LL128), kP2pLl128Size);
}

// GDR buffers that need a flush on the IB plugin, whose recv comm has flush flags: the GPU can wait on those
// flags instead of the proxy flushing.
TEST_F(NetRecvProxyConnectMicrotest, IbGdrFlushFlag_AllocatesZeroedSeqAndReturnsFlag) {
  UseIbPlugin();
  uint64_t flags[8] = {};
  void* flagComm = nullptr;
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void* comm) {
    flagComm = comm;
    return flags;
  });
  size_t lastSize = 0;
  unsigned lastFlags = 0;
  ScopedHook alloc(g_hipExtMallocWithFlags, [&](void** p, size_t n, unsigned f) {
    ++devAllocs_;
    *p = Alloc(n);
    memset(*p, 0xFF, n);  // so the proxy has to zero the sequence itself
    lastSize = n;
    lastFlags = f;
    return hipSuccess;
  });
  recvNetResources* r = AddRecvConn(0, 1);
  r->needFlush = ncclTopoFlushAlways;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(flagComm, &net_.recvComm);
  EXPECT_EQ(r->gdrFlushFlag, flags);
  EXPECT_EQ(r->gdrFlushOps, rcclIbGdrFlushOpsFor(&ncclNetIb));
  ASSERT_NE(r->gdrFlushSeq, nullptr);
  EXPECT_EQ(devAllocs_, 2);  // the buffer bank, then the sequence
  EXPECT_EQ(lastSize, NCCL_STEPS * sizeof(uint64_t));
#if defined(HIP_UNCACHED_MEMORY)
  EXPECT_EQ(lastFlags, (unsigned)hipDeviceMallocUncached);
#else
  EXPECT_EQ(lastFlags, (unsigned)hipDeviceMallocFinegrained);
#endif
  for (int i = 0; i < NCCL_STEPS; i++) EXPECT_EQ(r->gdrFlushSeq[i], 0u) << "slot " << i;
  EXPECT_EQ(resp_.gdrFlushFlag, flags);
  EXPECT_EQ(resp_.gdrFlushSeq, r->gdrFlushSeq);
}

TEST_F(NetRecvProxyConnectMicrotest, IbMsegGdrFlushFlag_ReturnsTheForksFlag) {
  UseIbMsegPlugin();
  uint64_t flags[8] = {};
  void* flagComm = nullptr;
  ScopedHook msegFlag(g_ibMsegGetGpuFlushFlag, [&](void* comm) {
    flagComm = comm;
    return flags;
  });
  ScopedHook ibFlag(g_ibGetGpuFlushFlag, [](void*) -> uint64_t* { return nullptr; });
  ScopedHook alloc(g_hipExtMallocWithFlags, [&](void** p, size_t n, unsigned) {
    ++devAllocs_;
    *p = Alloc(n);
    return hipSuccess;
  });
  recvNetResources* r = AddRecvConn(0, 1);
  r->needFlush = ncclTopoFlushAlways;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(flagComm, &net_.recvComm);
  EXPECT_EQ(ibFlag.calls, 0);
  EXPECT_EQ(r->gdrFlushFlag, flags);
  EXPECT_EQ(r->gdrFlushOps, rcclIbGdrFlushOpsFor(&ncclNetIbMseg));
  ASSERT_NE(r->gdrFlushSeq, nullptr);
  EXPECT_EQ(resp_.gdrFlushFlag, flags);
  EXPECT_EQ(resp_.gdrFlushSeq, r->gdrFlushSeq);
}

TEST_F(NetRecvProxyConnectMicrotest, IbGdrFlushFlag_EachMissingPreconditionKeepsRdmaReadFlush) {
  uint64_t flags[8] = {};
  bool haveFlags = true;
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void*) { return haveFlags ? flags : nullptr; });
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);  // only the GDRCOPY_FLUSH_ENABLE row gets a flush word
  struct Case {
    const char* name;
    bool ib;
    int useGdr;
    ncclTopoFlushType needFlush;
    int gdcFlush;
    bool haveFlags;
  };
  const Case cases[] = {
      {"another plugin", false, 1, ncclTopoFlushAlways, 0, true},
      {"host buffers", true, 0, ncclTopoFlushAlways, 0, true},
      {"no flush needed", true, 1, ncclTopoFlushNone, 0, true},
      {"GDRCOPY flush word", true, 1, ncclTopoFlushAlways, 1, true},
      {"comm has no flags", true, 1, ncclTopoFlushAlways, 0, false},
  };
  UseIbPlugin();
  ncclNet_t* ib = proxyState_.ncclNet;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const Case& c = cases[i];
    SCOPED_TRACE(c.name);
    proxyState_.ncclNet = c.ib ? ib : &vtable_;
    haveFlags = c.haveFlags;
    ScopedHook param(g_loadParam, ParamOverride({{"GDRCOPY_FLUSH_ENABLE", c.gdcFlush}}));
    recvNetResources* r = AddRecvConn(0, c.useGdr);
    r->needFlush = c.needFlush;

    ASSERT_EQ(Connect(i), ncclSuccess);

    EXPECT_EQ(r->gdrFlushFlag, nullptr);
    EXPECT_EQ(r->gdrFlushSeq, nullptr);
    EXPECT_EQ(resp_.gdrFlushFlag, nullptr);
    EXPECT_EQ(resp_.gdrFlushSeq, nullptr);
  }
}

TEST_F(NetRecvProxyConnectMicrotest, IbGdrFlushFlag_SeqAllocFails_KeepsRdmaReadFlush) {
  UseIbPlugin();
  uint64_t flags[8] = {};
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void*) { return flags; });
  ScopedHook alloc(g_hipExtMallocWithFlags, [this](void** p, size_t n, unsigned) {
    if (n == NCCL_STEPS * sizeof(uint64_t)) {
      *p = reinterpret_cast<void*>(0x1);  // the proxy must not keep what a failed allocation left
      return hipErrorOutOfMemory;
    }
    ++devAllocs_;
    *p = Alloc(n);
    return hipSuccess;
  });
  recvNetResources* r = AddRecvConn(0, 1);
  r->needFlush = ncclTopoFlushAlways;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(alloc.calls, 2);
  EXPECT_EQ(r->gdrFlushFlag, nullptr);
  EXPECT_EQ(r->gdrFlushSeq, nullptr);
  EXPECT_EQ(resp_.gdrFlushFlag, nullptr);
  EXPECT_EQ(resp_.gdrFlushSeq, nullptr);
}

TEST_F(NetRecvProxyConnectMicrotest, DedicatedGdr_PutsEveryProtocolInDeviceMemory) {
  recvNetResources* r = AddRecvConn(0, 1);

  ASSERT_EQ(Connect(), ncclSuccess);

  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    SCOPED_TRACE(p);
    EXPECT_TRUE(InDeviceMemory(r, p));
    EXPECT_EQ(RegMrType(Buffer(r, p)), NCCL_PTR_CUDA);
  }
  EXPECT_EQ(devAllocs_, 1);
  EXPECT_EQ(shareableAllocs_, 0);
}

TEST_F(NetRecvProxyConnectMicrotest, DedicatedGdrCuMem_AllocatesShareableBank) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  size_t allocated = 0;
  ScopedHook alloc(g_ncclP2pAllocateShareableBuffer, [&](size_t n, int, ncclIpcDesc*, void** p, int,
                                                         ncclMemManager*, ncclMemType_t, bool) {
    allocated = n;
    *p = Alloc(n);
    return ncclSuccess;
  });
  recvNetResources* r = AddRecvConn(0, 1);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(allocated, (size_t)kSizes[0] + kSizes[1] + kSizes[2]);
  EXPECT_EQ(devAllocs_, 0);
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  ASSERT_EQ(exports_.size(), 1u);  // cuMem banks are always exported for DMA-BUF registration
  EXPECT_EQ(r->map.mems[NCCL_NET_MAP_DEVMEM].dmaBufFd, exports_[0].fd);
#else
  (void)r;
#endif
}

TEST_F(NetRecvProxyConnectMicrotest, SharedBuffers_UsesRecvPool) {
  recvNetResources* r = AddRecvConn(1);

  ASSERT_EQ(Connect(), ncclSuccess);

  ncclProxyPeer* peer = proxyState_.progressState.localPeers[1];
  ASSERT_NE(peer, nullptr);
  EXPECT_EQ(conns_[0].proxyAppendPtr, peer->recv.proxyAppend + 3);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE), peer->recv.hostBuff);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_SIMPLE], peer->recv.size);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_LL), nullptr);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_LL128), nullptr);
  EXPECT_EQ(net_.regMrs.size(), 1u);
  EXPECT_EQ(proxyState_.progressState.netComms[2], nullptr);
}

TEST_F(NetRecvProxyConnectMicrotest, SharedGdrWithLlBuffers_StagesLlAndLl128) {
  recvNetResources* r = AddRecvConn(1, 1);
  proxyState_.allocP2pNetLLBuffers = true;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE), proxyState_.progressState.localPeers[1]->recv.cudaBuff);
  EXPECT_FALSE(InDeviceMemory(r, NCCL_PROTO_LL));
  EXPECT_TRUE(InDeviceMemory(r, NCCL_PROTO_LL128));
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL], kSizes[NCCL_PROTO_LL]);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_LL128], kP2pLl128Size);
  EXPECT_EQ(devAllocs_, 2);
  EXPECT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
}

TEST_F(NetRecvProxyConnectMicrotest, DedicatedWithLlBuffersFlag_AddsNoStaging) {
  recvNetResources* r = AddRecvConn(0, 1);
  proxyState_.allocP2pNetLLBuffers = true;

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(r->map.mems[NCCL_NET_MAP_DEVMEM].size, (ssize_t)(kSizes[0] + kSizes[1] + kSizes[2]));
}

TEST_F(NetRecvProxyConnectMicrotest, SharedComms_KeyedByProxyRankAndReused) {
  AddRecvConn(1, 0, 1)->maxRecvs = 2;
  AddRecvConn(1, 0, 2)->maxRecvs = 2;
  AddRecvConn(1, 0, 1)->maxRecvs = 2;

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);
  ASSERT_EQ(Connect(2), ncclSuccess);

  EXPECT_EQ(net_.acceptCalls, 1);
  ncclSharedNetComms* comms = proxyState_.progressState.netComms[2] + 6;
  EXPECT_EQ(comms->recvComm[3], &net_.recvComm);
  EXPECT_EQ(comms->recvRefCount[3], 3);
  EXPECT_EQ(static_cast<recvNetResources*>(conns_[1].transportResources)->netRecvComm, &net_.recvComm);
}

TEST_F(NetRecvProxyConnectMicrotest, SharedCommsPeerStillAccepting_Waits) {
  AddRecvConn(1, 0, 1)->maxRecvs = 2;
  AddRecvConn(1, 0, 2)->maxRecvs = 2;
  net_.commReady = false;

  EXPECT_EQ(Connect(0), ncclInProgress);
  EXPECT_EQ(Connect(1), ncclInProgress);
  EXPECT_EQ(net_.acceptCalls, 1);
}

TEST_F(NetRecvProxyConnectMicrotest, SharedCommsDisabled_AcceptsPerConnection) {
  ScopedHook param(g_loadParam, ParamOverride({{"NET_SHARED_COMMS", 0}}));
  AddRecvConn(1, 0, 1)->maxRecvs = 2;
  AddRecvConn(1, 0, 2)->maxRecvs = 2;

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_EQ(net_.acceptCalls, 2);
  EXPECT_EQ(proxyState_.progressState.netComms[2], nullptr);
}

TEST_F(NetRecvProxyConnectMicrotest, GdrCopy_TailAndFlushWordsLiveInGdcMemory) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  ScopedHook param(g_loadParam, ParamOverride({{"GDRCOPY_FLUSH_ENABLE", 1}}));
  recvNetResources* r = AddRecvConn();

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_NE(r->gdcSync, nullptr);
  EXPECT_EQ(r->gdcFlush, r->gdcSync + 1);
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_GDCMEM].cpuPtr, reinterpret_cast<char*>(r->gdcSync));
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_GDCMEM].size, (ssize_t)sizeof(uint64_t));
}

TEST_F(NetRecvProxyConnectMicrotest, GdrCopyKnobs_SelectSyncAndFlushIndependently) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  {
    ScopedHook param(g_loadParam, ParamOverride({{"GDRCOPY_SYNC_ENABLE", 0}, {"GDRCOPY_FLUSH_ENABLE", 1}}));
    AddRecvConn();
    ASSERT_EQ(Connect(0), ncclSuccess);
  }
  AddRecvConn()->sameDevice = 0;
  ASSERT_EQ(Connect(1), ncclSuccess);
  AddRecvConn();
  ASSERT_EQ(Connect(2), ncclSuccess);

  auto* noSync = static_cast<recvNetResources*>(conns_[0].transportResources);
  EXPECT_EQ(noSync->gdcSync, nullptr);
  EXPECT_NE(noSync->gdcFlush, nullptr);
  EXPECT_EQ(static_cast<recvNetResources*>(conns_[1].transportResources)->gdcSync, nullptr);
  auto* defaults = static_cast<recvNetResources*>(conns_[2].transportResources);
  EXPECT_NE(defaults->gdcSync, nullptr);
  EXPECT_EQ(defaults->gdcFlush, nullptr);
}

TEST_F(NetRecvProxyConnectMicrotest, UnpackDevice_AllocatesHandleForPluginAndExportsMhandles) {
  recvNetResources* r = AddRecvConn();
  r->netDeviceType = NCCL_NET_DEVICE_UNPACK;
  r->netDeviceVersion = NCCL_NET_DEVICE_UNPACK_VERSION;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_NE(r->netDeviceHandle, nullptr);
  EXPECT_EQ(net_.lastDevHandleArg, &r->netDeviceHandle);
  EXPECT_EQ(conns_[0].netDeviceHandle, r->netDeviceHandle);
  EXPECT_EQ(conns_[0].needsProxyProgress, r->netDeviceHandle->needsProxyProgress);
  EXPECT_EQ(net_.getDeviceMrCalls, NCCL_NUM_PROTOCOLS);
  EXPECT_EQ(conns_[0].mhandles[NCCL_PROTO_LL], Buffer(r, NCCL_PROTO_LL) + 1);

  vtable_.getDeviceMr = nullptr;
  AddRecvConn()->netDeviceType = NCCL_NET_DEVICE_UNPACK;
  ASSERT_EQ(Connect(1), ncclSuccess);
  EXPECT_EQ(net_.getDeviceMrCalls, NCCL_NUM_PROTOCOLS);
}

TEST_F(NetRecvProxyConnectMicrotest, HsaDmaBuf_RegistersDeviceBuffersByFd) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = true;
  recvNetResources* r = AddRecvConn(0, 1);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(net_.regMrDmaBufs.size(), (size_t)NCCL_NUM_PROTOCOLS);
  EXPECT_TRUE(net_.regMrs.empty());
  EXPECT_EQ(net_.regMrDmaBufs[0].data, Buffer(r, NCCL_PROTO_LL));
  EXPECT_EQ(net_.regMrDmaBufs[0].comm, &net_.recvComm);
  EXPECT_EQ(net_.regMrDmaBufs[0].offset, 0x40u);
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, g_exportedFds[0]);
  for (int fd : g_exportedFds) EXPECT_EQ(fcntl(fd, F_GETFD), -1) << "fd " << fd << " left open";
}

TEST_F(NetRecvProxyConnectMicrotest, HsaDmaBufWithHostStaging_KeepsHostBufferOnRegMr) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = true;
  proxyState_.allocP2pNetLLBuffers = true;
  recvNetResources* r = AddRecvConn(/*shared=*/1, /*useGdr=*/1);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(net_.regMrs.size(), 1u);
  EXPECT_EQ(net_.regMrs[0].data, Buffer(r, NCCL_PROTO_LL));
  EXPECT_EQ(net_.regMrDmaBufs.size(), 2u);
}

TEST_F(NetRecvProxyConnectMicrotest, DmaBufNotSelected_UsesRegMr) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = true;
  AddRecvConn(0, 1);  // useDmaBuf stays 0

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
}

TEST_F(NetRecvProxyConnectMicrotest, DmaBufUnavailable_FallsBackToRegMr) {
  proxyState_.dmaBufSupport = true;
  AddRecvConn(0, 1)->useDmaBuf = 1;
  ASSERT_EQ(Connect(0), ncclSuccess);

  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  proxyState_.dmaBufSupport = false;
  AddRecvConn(0, 1)->useDmaBuf = 1;
  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), 2u * NCCL_NUM_PROTOCOLS);
}

TEST_F(NetRecvProxyConnectMicrotest, DmaBufExportFails_ReturnsError) {
  pfn_hsa_amd_portable_export_dmabuf = [](const void*, size_t, int*, uint64_t*) { return HSA_STATUS_ERROR; };
  proxyState_.dmaBufSupport = true;
  AddRecvConn(0, 1)->useDmaBuf = 1;

  EXPECT_EQ(Connect(), ncclUnhandledCudaError);
}

#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
TEST_F(NetRecvProxyConnectMicrotest, CuMemDmaBuf_RegistersDeviceBuffersAgainstBankFd) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  recvNetResources* r = AddRecvConn(0, ncclTopoGdrModePci);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  connectMapMem& bank = r->map.mems[NCCL_NET_MAP_DEVMEM];
  ASSERT_EQ(exports_.size(), 1u);
  EXPECT_EQ(exports_[0].ptr, bank.gpuPtr);
  EXPECT_EQ(exports_[0].size, (size_t)bank.size);
  EXPECT_EQ(exports_[0].flags, (unsigned long long)hipMemRangeFlagDmaBufMappingTypePcie);
  ASSERT_EQ(net_.regMrDmaBufs.size(), (size_t)NCCL_NUM_PROTOCOLS);
  for (const auto& m : net_.regMrDmaBufs) {
    EXPECT_EQ(m.comm, &net_.recvComm);
    EXPECT_EQ(m.fd, bank.dmaBufFd);
    EXPECT_EQ(m.offset, (uint64_t)(static_cast<char*>(m.data) - bank.gpuPtr));
  }
}

TEST_F(NetRecvProxyConnectMicrotest, CuMemDmaBufPoolBuffer_ExportedAndClosedOnItsOwn) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  recvNetResources* r = AddRecvConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(exports_.size(), 1u);
  EXPECT_EQ(exports_[0].ptr, Buffer(r, NCCL_PROTO_SIMPLE));
  ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_EQ(net_.regMrDmaBufs[0].offset, 0u);
  EXPECT_EQ(fcntl(exports_[0].fd, F_GETFD), -1);
}

TEST_F(NetRecvProxyConnectMicrotest, CuMemDmaBufRegistrationFails_ClosesExportedFd) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  recvNetResources* r = AddRecvConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;
  net_.regMrDmaBufResult = ncclSystemError;

  EXPECT_EQ(Connect(), ncclSystemError);

  ASSERT_EQ(exports_.size(), 1u);
  ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_FALSE(FdOpen(exports_[0].fd));
}

TEST_F(NetRecvProxyConnectMicrotest, CuMemDmaBufPoolBesideStagingBank_ExportedSeparately) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  proxyState_.allocP2pNetLLBuffers = true;
  recvNetResources* r = AddRecvConn(/*shared=*/1, ncclTopoGdrModeDefault);
  r->useDmaBuf = 1;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(exports_.size(), 2u);  // the LL128 staging bank, then the pool buffer
  EXPECT_EQ(RegMrType(Buffer(r, NCCL_PROTO_LL)), NCCL_PTR_HOST);
  ASSERT_EQ(net_.regMrDmaBufs.size(), 2u);
  EXPECT_EQ(net_.regMrDmaBufs[0].data, Buffer(r, NCCL_PROTO_LL128));
  EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_[0].fd);
  EXPECT_EQ(net_.regMrDmaBufs[1].data, Buffer(r, NCCL_PROTO_SIMPLE));
  EXPECT_EQ(net_.regMrDmaBufs[1].fd, exports_[1].fd);
}

TEST_F(NetRecvProxyConnectMicrotest, CuMemBankExportFails_ReturnsError) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  exports_.result = hipErrorNotSupported;
  AddRecvConn(0, 1);

  EXPECT_EQ(Connect(), ncclUnhandledCudaError);
}
#endif

TEST_F(NetRecvProxyConnectMicrotest, RegistrationFails_ReturnsError) {
  AddRecvConn();
  net_.regMrResult = ncclSystemError;

  EXPECT_EQ(Connect(), ncclSystemError);
}

TEST_F(NetRecvProxyConnectMicrotest, WrongResponseSize_Rejected) {
  AddRecvConn();

  EXPECT_EQ(Connect(0, sizeof(connectMap) + 1), ncclInternalError);
}

// ---------------------------------------------------------------------------
// Proxy-side free (sendProxyFree, recvProxyFree)
// ---------------------------------------------------------------------------

class NetSendProxyFreeMicrotest : public NetSendProxyConnectMicrotest {
 protected:
  ncclResult_t Free(size_t i = 0) { return FreeConn(i, sendProxyFree); }
};

TEST_F(NetSendProxyFreeMicrotest, Connected_DeregistersClosesAndReleasesEverything) {
  AddConn(0, /*useGdr=*/1);
  ASSERT_EQ(Connect(), ncclSuccess);
  sendNetResources* r = static_cast<sendNetResources*>(conns_[0].transportResources);
  std::vector<void*> mhandles(r->mhandles, r->mhandles + NCCL_NUM_PROTOCOLS);

  ASSERT_EQ(Free(), ncclSuccess);

  ASSERT_EQ(net_.deregMrs.size(), (size_t)NCCL_NUM_PROTOCOLS);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    EXPECT_EQ(net_.deregMrs[p].first, &net_.sendComm);
    EXPECT_EQ(net_.deregMrs[p].second, mhandles[p]);
  }
  ASSERT_EQ(net_.closedSends.size(), 1u);
  EXPECT_EQ(net_.closedSends[0], &net_.sendComm);
  EXPECT_EQ(hostFrees_, 1);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetSendProxyFreeMicrotest, RegisteredUserBuffers_DeregisteredAndFreed) {
  AddConn();
  ASSERT_EQ(Connect(), ncclSuccess);
  for (uintptr_t h : {0x100, 0x200}) {
    auto* mh = static_cast<proxyMemHandle*>(calloc(1, sizeof(proxyMemHandle)));
    mh->handle = reinterpret_cast<void*>(h);
    ncclIntruQueueEnqueue(&conns_[0].proxyMemHandleQueue, mh);
  }

  ASSERT_EQ(Free(), ncclSuccess);

  ASSERT_EQ(net_.deregMrs.size(), 2u + NCCL_NUM_PROTOCOLS);
  EXPECT_EQ(net_.deregMrs[0].second, reinterpret_cast<void*>(0x100));
  EXPECT_EQ(net_.deregMrs[1].second, reinterpret_cast<void*>(0x200));
  EXPECT_TRUE(ncclIntruQueueEmpty(&conns_[0].proxyMemHandleQueue));
}

TEST_F(NetSendProxyFreeMicrotest, RemoteProxy_ClosesShmAndReleasesShareableBank) {
  AddConn(0, 1);
  conns_[0].sameProcess = 0;
  ScopedHook shm(g_shmAllocateShareableBuffer, [this](size_t n, bool, void*, void** h, void** d) {
    EXPECT_EQ(d, nullptr);  // the proxy maps its SHM bank for the CPU only
    *h = Alloc(n);
    return ncclSuccess;
  });
  ASSERT_EQ(Connect(), ncclSuccess);
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(shmClose.calls, 1);
  EXPECT_EQ(ipcFree.calls, 1);
  EXPECT_EQ(hostFrees_, 0);
  EXPECT_EQ(devFrees_, 1);
}

TEST_F(NetSendProxyFreeMicrotest, CuMemDeviceBank_ReleasesShareableBuffer) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  AddConn(0, 1);
  ASSERT_EQ(Connect(), ncclSuccess);
  CuMemReleaseHooks hooks(this);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(hooks.ipcFree.calls, 1);
  EXPECT_TRUE(live_.empty());
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  ASSERT_EQ(exports_.size(), 1u);
  EXPECT_EQ(fcntl(exports_[0].fd, F_GETFD), -1);
#endif
}

TEST_F(NetSendProxyFreeMicrotest, DmaBufFd_Closed) {
  AddConn(0, 1);
  ASSERT_EQ(Connect(), ncclSuccess);
  int fd = open("/dev/null", O_RDONLY);
  static_cast<sendNetResources*>(conns_[0].transportResources)->map.mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = fd;

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(fcntl(fd, F_GETFD), -1);
}

TEST_F(NetSendProxyFreeMicrotest, GdrCopy_ReleasesGdcMemory) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  AddConn();
  ASSERT_EQ(Connect(), ncclSuccess);
  ASSERT_EQ(devAllocs_, 1);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetSendProxyFreeMicrotest, SharedBuffers_ReturnPoolAndCloseComm) {
  AddConn(/*shared=*/1);
  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(net_.closedSends.size(), 1u);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetSendProxyFreeMicrotest, SharedComms_LastUserClosesComm) {
  AddConn(1, 0, 1)->maxRecvs = 2;
  AddConn(1, 0, 2)->maxRecvs = 2;
  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);
  ncclSharedNetComms* comms = proxyState_.progressState.netComms[2] + 5;

  ASSERT_EQ(Free(0), ncclSuccess);
  EXPECT_EQ(comms->sendRefCount[3], 1);
  EXPECT_TRUE(net_.closedSends.empty());

  ASSERT_EQ(Free(1), ncclSuccess);
  ASSERT_EQ(net_.closedSends.size(), 1u);
  EXPECT_EQ(net_.closedSends[0], &net_.sendComm);
}

TEST_F(NetSendProxyFreeMicrotest, SharedInitOnly_ReturnsPool) {
  conns_.emplace_back();
  conns_[0].tpLocalRank = 2;
  conns_[0].sameProcess = 1;
  ASSERT_EQ(sharedNetBuffersInit(&proxyState_, 0, 2, 0, 1, 1, nullptr, nullptr, nullptr, nullptr), ncclSuccess);
  conns_[0].state = connSharedInitialized;

  ASSERT_EQ(sendProxyFree(&conns_[0], &proxyState_), ncclSuccess);

  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
  EXPECT_TRUE(net_.closedSends.empty());
}

TEST_F(NetSendProxyFreeMicrotest, NeverConnected_FreesOnlyResources) {
  for (proxyConnectState state : {connInitialized, connSetupDone}) {
    AddConn();
    conns_.back().state = state;
    ASSERT_EQ(sendProxyFree(&conns_.back(), &proxyState_), ncclSuccess);
    conns_.back().transportResources = nullptr;
  }

  EXPECT_TRUE(net_.deregMrs.empty());
  EXPECT_TRUE(net_.closedSends.empty());
}

TEST_F(NetSendProxyFreeMicrotest, CuMemWithoutDeviceBank_ReleasesNoShareableBuffer) {
  AddConn(/*shared=*/1);
  ASSERT_EQ(Connect(), ncclSuccess);
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(ipcFree.calls, 0);
}

TEST_F(NetSendProxyFreeMicrotest, BrokenSharedPool_ReturnsError) {
  AddConn(1);
  ASSERT_EQ(Connect(), ncclSuccess);
  proxyState_.progressState.localPeers[1]->send.size = 0;

  EXPECT_EQ(Free(), ncclInternalError);
}

TEST_F(NetSendProxyFreeMicrotest, DeregistrationFails_ReturnsError) {
  AddConn();
  ASSERT_EQ(Connect(), ncclSuccess);
  net_.deregMrResult = ncclSystemError;

  EXPECT_EQ(Free(), ncclSystemError);
}

class NetRecvProxyFreeMicrotest : public NetRecvProxyConnectMicrotest {
 protected:
  ncclResult_t Free(size_t i = 0) { return FreeConn(i, recvProxyFree); }
};

TEST_F(NetRecvProxyFreeMicrotest, Connected_DeregistersClosesAndReleasesEverything) {
  recvNetResources* r = AddRecvConn(0, 1);
  ASSERT_EQ(Connect(), ncclSuccess);
  std::vector<void*> mhandles(r->mhandles, r->mhandles + NCCL_NUM_PROTOCOLS);
  auto* mh = static_cast<proxyMemHandle*>(calloc(1, sizeof(proxyMemHandle)));
  mh->handle = reinterpret_cast<void*>(0x100);
  ncclIntruQueueEnqueue(&conns_[0].proxyMemHandleQueue, mh);

  ASSERT_EQ(Free(), ncclSuccess);

  ASSERT_EQ(net_.deregMrs.size(), 1u + NCCL_NUM_PROTOCOLS);
  EXPECT_EQ(net_.deregMrs[0].second, reinterpret_cast<void*>(0x100));
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) EXPECT_EQ(net_.deregMrs[1 + p].second, mhandles[p]);
  for (const auto& d : net_.deregMrs) EXPECT_EQ(d.first, &net_.recvComm);
  ASSERT_EQ(net_.closedRecvs.size(), 1u);
  EXPECT_EQ(net_.closedRecvs[0], &net_.recvComm);
  EXPECT_EQ(hostFrees_, 1);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, GdrFlushSeq_Freed) {
  UseIbPlugin();
  uint64_t flags[8] = {};
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void*) { return flags; });
  recvNetResources* r = AddRecvConn(0, 1);
  r->needFlush = ncclTopoFlushAlways;
  ASSERT_EQ(Connect(), ncclSuccess);
  ASSERT_NE(r->gdrFlushSeq, nullptr);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(devFrees_, 2);  // the buffer bank and the sequence
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, CuMemDeviceBankAndDmaBufFd_Released) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  AddRecvConn(0, 1);
  ASSERT_EQ(Connect(), ncclSuccess);
#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
  ASSERT_EQ(exports_.size(), 1u);
  int fd = exports_[0].fd;
#else
  int fd = open("/dev/null", O_RDONLY);
  static_cast<recvNetResources*>(conns_[0].transportResources)->map.mems[NCCL_NET_MAP_DEVMEM].dmaBufFd = fd;
#endif
  CuMemReleaseHooks hooks(this);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(hooks.ipcFree.calls, 1);
  EXPECT_EQ(fcntl(fd, F_GETFD), -1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, GdrCopy_ReleasesGdcMemory) {
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  AddRecvConn();
  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(devFrees_, 1);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, SharedBuffers_ReturnPoolAndCloseComm) {
  AddRecvConn(1);
  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(net_.closedRecvs.size(), 1u);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, SharedComms_LastUserClosesComm) {
  AddRecvConn(1, 0, 1)->maxRecvs = 2;
  AddRecvConn(1, 0, 2)->maxRecvs = 2;
  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);
  ncclSharedNetComms* comms = proxyState_.progressState.netComms[2] + 6;

  ASSERT_EQ(Free(0), ncclSuccess);
  EXPECT_EQ(comms->recvRefCount[3], 1);
  EXPECT_TRUE(net_.closedRecvs.empty());

  ASSERT_EQ(Free(1), ncclSuccess);
  ASSERT_EQ(net_.closedRecvs.size(), 1u);
  EXPECT_EQ(net_.closedRecvs[0], &net_.recvComm);
}

TEST_F(NetRecvProxyFreeMicrotest, SharedInitOnly_ReturnsPool) {
  conns_.emplace_back();
  conns_[0].tpLocalRank = 2;
  conns_[0].sameProcess = 1;
  ASSERT_EQ(sharedNetBuffersInit(&proxyState_, 0, 2, 1, 1, 1, nullptr, nullptr, nullptr, nullptr), ncclSuccess);
  conns_[0].state = connSharedInitialized;

  ASSERT_EQ(recvProxyFree(&conns_[0], &proxyState_), ncclSuccess);

  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
}

TEST_F(NetRecvProxyFreeMicrotest, NeverConnected_FreesOnlyResources) {
  for (proxyConnectState state : {connInitialized, connSetupDone}) {
    AddRecvConn();
    conns_.back().state = state;
    ASSERT_EQ(recvProxyFree(&conns_.back(), &proxyState_), ncclSuccess);
    conns_.back().transportResources = nullptr;
  }

  EXPECT_TRUE(net_.deregMrs.empty());
  EXPECT_TRUE(net_.closedRecvs.empty());
}

TEST_F(NetRecvProxyFreeMicrotest, CuMemWithoutDeviceBank_ReleasesNoShareableBuffer) {
  AddRecvConn(1);
  ASSERT_EQ(Connect(), ncclSuccess);
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(ipcFree.calls, 0);
}

TEST_F(NetRecvProxyFreeMicrotest, BrokenSharedPool_ReturnsError) {
  AddRecvConn(1);
  ASSERT_EQ(Connect(), ncclSuccess);
  proxyState_.progressState.localPeers[1]->recv.size = 0;

  EXPECT_EQ(Free(), ncclInternalError);
}

TEST_F(NetRecvProxyFreeMicrotest, DeregistrationFails_ReturnsError) {
  AddRecvConn();
  ASSERT_EQ(Connect(), ncclSuccess);
  net_.deregMrResult = ncclSystemError;

  EXPECT_EQ(Free(), ncclSystemError);
}

// ---------------------------------------------------------------------------
// Client-side buffer registration (netRegisterBuffer, ncclNetLocalRegisterBuffer,
// ncclNetGraphRegisterBuffer, cleanupNet, ncclNetDeregBuffer)
// ---------------------------------------------------------------------------

class NetRegisterMicrotest : public NetMicrotestBase {
 protected:
  static constexpr size_t kSegment = 1 << 16;
  static constexpr int kPeers = 2;

  ncclComm comm_{};
  std::vector<char> mem_ = std::vector<char>(4 * kSegment);
  ncclReg reg_{};
  ncclReg* slots_[1] = {&reg_};
  ncclConnector peers_[kPeers]{};
  ncclConnector* peerConns_[kPeers] = {&peers_[0], &peers_[1]};
  void* handles_[kPeers] = {};
  int flag_ = -1;
  std::vector<netRegInfo> registered_;
  std::vector<ncclProxyConnector*> registeredOn_;
  std::deque<ncclRegNetHandles> preexisting_;
  ncclIntruQueue<ncclCommCallback, &ncclCommCallback::next> cleanup_ = {};

  void SetUp() override {
    NetMicrotestBase::SetUp();
    reg_.begAddr = reinterpret_cast<uintptr_t>(mem_.data());
    reg_.endAddr = reg_.begAddr + mem_.size();
    comm_.regCache.slots = slots_;
    comm_.regCache.population = 1;
    for (auto& p : peers_) p.conn.flags = NCCL_DIRECT_NIC;
    // Each kSegment-aligned slice of mem_ is its own physical segment.
    g_hipMemGetAddressRange = [this](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
      size_t off = static_cast<char*>(ptr) - mem_.data();
      *base = mem_.data() + off / kSegment * kSegment;
      *size = kSegment;
      return hipSuccess;
    };
    g_regLocalIsValid = [](ncclReg*, bool* valid) {
      *valid = true;
      return ncclSuccess;
    };
    g_proxyCallBlocking = [this](ncclComm*, ncclProxyConnector* conn, int type, void* req, int reqSize, void* resp,
                                 int respSize) {
      EXPECT_EQ(type, ncclProxyMsgRegister);
      EXPECT_EQ(reqSize, (int)sizeof(netRegInfo));
      EXPECT_EQ(respSize, (int)sizeof(void*));
      registered_.push_back(*static_cast<netRegInfo*>(req));
      registeredOn_.push_back(conn);
      *static_cast<void**>(resp) = reinterpret_cast<void*>(0x1000 + registered_.size());
      return ncclSuccess;
    };
  }

  void TearDown() override {
    for (ncclRegNetHandles* h = reg_.netHandleHead; h;) {
      ncclRegNetHandles* next = h->next;
      bool owned = true;
      for (auto& p : preexisting_) owned &= (&p != h);
      if (owned) free(h);
      h = next;
    }
    while (!ncclIntruQueueEmpty(&cleanup_)) free(ncclIntruQueueDequeue(&cleanup_));
    NetMicrotestBase::TearDown();
  }

  ncclResult_t LocalRegister(const void* buff, size_t size, int nPeers = kPeers) {
    return ncclNetLocalRegisterBuffer(&comm_, buff, size, peerConns_, nPeers, &flag_, handles_);
  }
  ncclResult_t GraphRegister(const void* buff, size_t size, int* nElts = nullptr) {
    return ncclNetGraphRegisterBuffer(&comm_, buff, size, peerConns_, kPeers, &flag_, handles_, &cleanup_, nElts);
  }
};

TEST_F(NetRegisterMicrotest, LocalRegister_NothingToRegister_LeavesBufferUnregistered) {
  EXPECT_EQ(ncclNetLocalRegisterBuffer(nullptr, mem_.data(), 64, peerConns_, kPeers, &flag_, handles_), ncclSuccess);
  EXPECT_EQ(flag_, 0);
  EXPECT_EQ(LocalRegister(nullptr, 64), ncclSuccess);
  EXPECT_EQ(LocalRegister(mem_.data(), 0), ncclSuccess);
  EXPECT_EQ(LocalRegister(mem_.data(), 64, /*nPeers=*/0), ncclSuccess);
  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, LocalRegister_NotLocallyRegistered_LeavesBufferUnregistered) {
  ScopedHook valid(g_regLocalIsValid, [](ncclReg*, bool* v) {
    *v = false;
    return ncclSuccess;
  });

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, LocalRegister_ValidRecord_RegistersWholeRecordWithEachPeer) {
  ASSERT_EQ(LocalRegister(mem_.data() + 100, 64), ncclSuccess);

  EXPECT_EQ(flag_, 1);
  ASSERT_EQ(registered_.size(), 2u);
  EXPECT_EQ(registeredOn_[0], &peers_[0].proxyConn);
  EXPECT_EQ(registeredOn_[1], &peers_[1].proxyConn);
  EXPECT_EQ(registered_[0].buffer, reg_.begAddr);
  EXPECT_EQ(registered_[0].size, mem_.size());
  EXPECT_EQ(registered_[0].numSegments, 1);
  EXPECT_EQ(handles_[0], reinterpret_cast<void*>(0x1001));
  EXPECT_EQ(handles_[1], reinterpret_cast<void*>(0x1002));
  EXPECT_TRUE(reg_.state & NET_REG_COMPLETE);
  EXPECT_EQ(g_rcclNetRegCommitCalls, 1);
  EXPECT_EQ(g_rcclNetRegCommitLastSegments, 1);
  std::set<std::pair<ncclProxyConnector*, void*>> remembered;
  for (ncclRegNetHandles* h = reg_.netHandleHead; h; h = h->next) remembered.insert({h->proxyConn, h->handle});
  EXPECT_EQ(remembered, (std::set<std::pair<ncclProxyConnector*, void*>>{
                            {&peers_[0].proxyConn, reinterpret_cast<void*>(0x1001)},
                            {&peers_[1].proxyConn, reinterpret_cast<void*>(0x1002)}}));
}

TEST_F(NetRegisterMicrotest, LocalRegister_PeerAlreadyRegistered_ReusesHandle) {
  preexisting_.push_back({reinterpret_cast<void*>(0xAB), &peers_[0].proxyConn, nullptr});
  reg_.netHandleHead = &preexisting_.back();

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 1);
  EXPECT_EQ(handles_[0], reinterpret_cast<void*>(0xAB));
  ASSERT_EQ(registered_.size(), 1u);
  EXPECT_EQ(registeredOn_[0], &peers_[1].proxyConn);
}

TEST_F(NetRegisterMicrotest, LocalRegister_EveryPeerAlreadyRegistered_RegisteredWithoutProxyCalls) {
  preexisting_.push_back({reinterpret_cast<void*>(0xAB), &peers_[0].proxyConn, nullptr});
  preexisting_.push_back({reinterpret_cast<void*>(0xCD), &peers_[1].proxyConn, &preexisting_[0]});
  reg_.netHandleHead = &preexisting_.back();

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 1);
  EXPECT_EQ(handles_[1], reinterpret_cast<void*>(0xCD));
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, LocalRegister_MissingPeer_Skipped) {
  peerConns_[0] = nullptr;

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 1);
  ASSERT_EQ(registered_.size(), 1u);
  EXPECT_EQ(registeredOn_[0], &peers_[1].proxyConn);
}

TEST_F(NetRegisterMicrotest, LocalRegister_PeerWithoutGdr_LeavesBufferUnregistered) {
  peers_[0].conn.flags = 0;

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, LocalRegister_ProxyDeclines_LeavesBufferUnregistered) {
  ScopedHook call(g_proxyCallBlocking, [](ncclComm*, ncclProxyConnector*, int, void*, int, void* resp, int) {
    *static_cast<void**>(resp) = nullptr;
    return ncclSuccess;
  });

  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_EQ(reg_.netHandleHead, nullptr);
  EXPECT_EQ(g_rcclNetRegCommitCalls, 0);
}

TEST_F(NetRegisterMicrotest, LocalRegister_DependencyFails_ReturnsErrorUnregistered) {
  {
    ScopedHook call(g_proxyCallBlocking, [](auto...) { return ncclSystemError; });
    EXPECT_EQ(LocalRegister(mem_.data(), 64), ncclSystemError);
    EXPECT_EQ(flag_, 0);
  }
  {
    ScopedHook valid(g_regLocalIsValid, [](auto...) { return ncclInternalError; });
    EXPECT_EQ(LocalRegister(mem_.data(), 64), ncclInternalError);
    EXPECT_EQ(flag_, 0);
  }
  {
    ScopedHook range(g_hipMemGetAddressRange, [](auto...) { return hipErrorInvalidValue; });
    EXPECT_EQ(LocalRegister(mem_.data(), 64), ncclUnhandledCudaError);
    EXPECT_EQ(flag_, 0);
  }
}

TEST_F(NetRegisterMicrotest, LocalRegister_MultiSegmentBuffer_RegisteredOnlyWhenEnabled) {
  ASSERT_EQ(LocalRegister(mem_.data(), 2 * kSegment), ncclSuccess);
  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());

  ScopedHook param(g_loadParam, ParamOverride({{"MULTI_SEGMENT_REGISTER", 1}}));
  ASSERT_EQ(LocalRegister(mem_.data(), 2 * kSegment), ncclSuccess);
  EXPECT_EQ(flag_, 1);
  ASSERT_FALSE(registered_.empty());
  EXPECT_EQ(registered_[0].numSegments, 2);
}

// The whole record's segment count, not the buffer's, decides and is what gets registered.
TEST_F(NetRegisterMicrotest, LocalRegister_RecordSegmentCount_DecidesAndIsRegistered) {
  ncclReg* counted = nullptr;
  ScopedHook count(g_rcclNetRegSegmentCount, [&](ncclComm*, ncclReg* r, int* n) {
    counted = r;
    *n = 2;
    return ncclSuccess;
  });
  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);
  EXPECT_EQ(counted, &reg_);
  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());

  ScopedHook param(g_loadParam, ParamOverride({{"MULTI_SEGMENT_REGISTER", 1}}));
  ASSERT_EQ(LocalRegister(mem_.data(), 64), ncclSuccess);
  EXPECT_EQ(flag_, 1);
  ASSERT_FALSE(registered_.empty());
  EXPECT_EQ(registered_[0].numSegments, 2);
  EXPECT_EQ(g_rcclNetRegCommitCalls, 1);
  EXPECT_EQ(g_rcclNetRegCommitLastSegments, 2);
}

TEST_F(NetRegisterMicrotest, LocalRegister_SegmentCountFails_ReturnsErrorUnregistered) {
  ScopedHook count(g_rcclNetRegSegmentCount, [](auto...) { return ncclInternalError; });

  EXPECT_EQ(LocalRegister(mem_.data(), 64), ncclInternalError);

  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, GraphRegister_Registered_QueuesCleanupThatDeregisters) {
  void* graphBase = nullptr;
  size_t graphSize = 0;
  ScopedHook graphReg(g_commGraphRegister, [&](ncclComm*, void* buff, size_t size, void** handle) {
    graphBase = buff;
    graphSize = size;
    *handle = &reg_;
    return ncclSuccess;
  });
  ncclComm* deregComm = nullptr;
  ncclReg* deregistered = nullptr;
  ScopedHook graphDereg(g_commGraphDeregister, [&](ncclComm* c, ncclReg* r) {
    deregComm = c;
    deregistered = r;
    return ncclSuccess;
  });
  int nElts = 0;

  ASSERT_EQ(GraphRegister(mem_.data() + kSegment + 8, 64, &nElts), ncclSuccess);

  EXPECT_EQ(flag_, 1);
  EXPECT_EQ(graphBase, mem_.data() + kSegment);
  EXPECT_EQ(graphSize, kSegment);
  EXPECT_EQ(nElts, 1);
  EXPECT_EQ(graphDereg.calls, 0);
  EXPECT_EQ(g_rcclNetRegCommitCalls, 1);
  ncclCommCallback* cb = ncclIntruQueueDequeue(&cleanup_);
  ASSERT_NE(cb, nullptr);
  // The callback must use the comm it recorded, not the one it is handed.
  EXPECT_EQ(cb->fn(reinterpret_cast<ncclComm*>(&flag_), cb), ncclSuccess);  // frees cb
  EXPECT_EQ(deregComm, &comm_);
  EXPECT_EQ(deregistered, &reg_);
}

TEST_F(NetRegisterMicrotest, GraphRegister_NotRegistered_ReleasesGraphRecord) {
  peers_[1].conn.flags = 0;
  ScopedHook graphReg(g_commGraphRegister, [this](ncclComm*, void*, size_t, void** handle) {
    *handle = &reg_;
    return ncclSuccess;
  });
  ScopedHook graphDereg(g_commGraphDeregister, [](ncclComm*, ncclReg*) { return ncclSuccess; });

  ASSERT_EQ(GraphRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_EQ(graphDereg.calls, 1);
  EXPECT_TRUE(ncclIntruQueueEmpty(&cleanup_));
}

TEST_F(NetRegisterMicrotest, GraphRegister_NothingToRegisterOrMultiSegment_Skipped) {
  ScopedHook graphReg(g_commGraphRegister, [](auto...) { return ncclInternalError; });

  EXPECT_EQ(GraphRegister(nullptr, 64), ncclSuccess);
  EXPECT_EQ(ncclNetGraphRegisterBuffer(&comm_, mem_.data(), 64, peerConns_, 0, &flag_, handles_, &cleanup_, nullptr),
            ncclSuccess);
  EXPECT_EQ(GraphRegister(mem_.data(), 2 * kSegment), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_EQ(graphReg.calls, 0);
}

TEST_F(NetRegisterMicrotest, GraphRegister_NoGraphRecord_LeavesBufferUnregistered) {
  ScopedHook graphReg(g_commGraphRegister, [](ncclComm*, void*, size_t, void** handle) {
    *handle = nullptr;
    return ncclSuccess;
  });
  ScopedHook graphDereg(g_commGraphDeregister, [](ncclComm*, ncclReg*) { return ncclSuccess; });

  ASSERT_EQ(GraphRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

// ncclRegister may hand back a wider record; its segment count decides.
TEST_F(NetRegisterMicrotest, GraphRegister_MultiSegmentRecord_Skipped) {
  ScopedHook graphReg(g_commGraphRegister, [this](ncclComm*, void*, size_t, void** handle) {
    *handle = &reg_;
    return ncclSuccess;
  });
  ncclReg* counted = nullptr;
  ScopedHook count(g_rcclNetGraphRegSegmentCount, [&](ncclComm*, ncclReg* r, int* n) {
    counted = r;
    *n = 2;
    return ncclSuccess;
  });

  ASSERT_EQ(GraphRegister(mem_.data(), 64), ncclSuccess);

  EXPECT_EQ(counted, &reg_);
  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
  EXPECT_EQ(g_rcclNetRegCommitCalls, 0);
  EXPECT_TRUE(ncclIntruQueueEmpty(&cleanup_));
}

TEST_F(NetRegisterMicrotest, GraphRegister_SegmentCountFails_ReturnsErrorUnregistered) {
  ScopedHook graphReg(g_commGraphRegister, [this](ncclComm*, void*, size_t, void** handle) {
    *handle = &reg_;
    return ncclSuccess;
  });
  ScopedHook count(g_rcclNetGraphRegSegmentCount, [](auto...) { return ncclInternalError; });

  EXPECT_EQ(GraphRegister(mem_.data(), 64), ncclInternalError);

  EXPECT_EQ(flag_, 0);
  EXPECT_TRUE(registered_.empty());
}

TEST_F(NetRegisterMicrotest, GraphRegister_GraphRecordFails_ReturnsError) {
  ScopedHook graphReg(g_commGraphRegister, [](auto...) { return ncclInternalError; });

  EXPECT_EQ(GraphRegister(mem_.data(), 64), ncclInternalError);
  EXPECT_EQ(flag_, 0);
}

TEST_F(NetRegisterMicrotest, DeregBuffer_SendsHandleToProxy) {
  void* sent = nullptr;
  ScopedHook call(g_proxyCallBlocking, [&](ncclComm*, ncclProxyConnector*, int type, void* req, int reqSize, void*,
                                           int respSize) {
    EXPECT_EQ(type, ncclProxyMsgDeregister);
    EXPECT_EQ(reqSize, (int)sizeof(void*));
    EXPECT_EQ(respSize, 0);
    sent = *static_cast<void**>(req);
    return ncclSuccess;
  });

  EXPECT_EQ(ncclNetDeregBuffer(&comm_, &peers_[0].proxyConn, reinterpret_cast<void*>(0x77)), ncclSuccess);
  EXPECT_EQ(sent, reinterpret_cast<void*>(0x77));

  ScopedHook fail(g_proxyCallBlocking, [](auto...) { return ncclSystemError; });
  EXPECT_EQ(ncclNetDeregBuffer(&comm_, &peers_[0].proxyConn, nullptr), ncclSystemError);
}

// ---------------------------------------------------------------------------
// Proxy-side buffer registration (send/recvProxyRegBuffer, send/recvProxyDeregBuffer)
// ---------------------------------------------------------------------------

class NetProxyRegBufferMicrotest : public NetMicrotestBase {
 protected:
  ncclProxyConnection sendConn_{}, recvConn_{};
  sendNetResources sendRes_{};
  recvNetResources recvRes_{};
  netRegInfo info_{0x10000, 4096, 1};
  void* resp_ = reinterpret_cast<void*>(0x1);
  int done_ = 0;

  void SetUp() override {
    NetMicrotestBase::SetUp();
    sendRes_.netSendComm = &net_.sendComm;
    recvRes_.netRecvComm = &net_.recvComm;
    recvRes_.pxnDev = -1;  // not relayed: recvProxySetup's value without receive-side PXN
    sendConn_.transportResources = &sendRes_;
    recvConn_.transportResources = &recvRes_;
  }

  void TearDown() override {
    for (auto* q : {&sendConn_.proxyMemHandleQueue, &recvConn_.proxyMemHandleQueue}) {
      while (!ncclIntruQueueEmpty(q)) free(ncclIntruQueueDequeue(q));
    }
    NetMicrotestBase::TearDown();
  }

  ncclResult_t Reg(bool send, int reqSize = sizeof(netRegInfo), int respSize = sizeof(void*)) {
    done_ = 0;
    resp_ = reinterpret_cast<void*>(0x1);
    return send ? sendProxyRegBuffer(&sendConn_, &proxyState_, &info_, reqSize, &resp_, respSize, &done_)
                : recvProxyRegBuffer(&recvConn_, &proxyState_, &info_, reqSize, &resp_, respSize, &done_);
  }
  ncclResult_t Dereg(bool send, void* handle, int reqSize = sizeof(void*)) {
    done_ = 0;
    return send ? sendProxyDeregBuffer(&sendConn_, &proxyState_, &handle, reqSize, &done_)
                : recvProxyDeregBuffer(&recvConn_, &proxyState_, &handle, reqSize, &done_);
  }
  ncclProxyConnection& Conn(bool send) { return send ? sendConn_ : recvConn_; }
  void* Comm(bool send) { return send ? (void*)&net_.sendComm : (void*)&net_.recvComm; }
};

TEST_F(NetProxyRegBufferMicrotest, Reg_WrongMessageSizes_Rejected) {
  for (bool send : {true, false}) {
    EXPECT_EQ(Reg(send, sizeof(netRegInfo) - 1), ncclInternalError);
    EXPECT_EQ(Reg(send, sizeof(netRegInfo), 4), ncclInternalError);
  }
  EXPECT_TRUE(net_.regMrs.empty());
}

TEST_F(NetProxyRegBufferMicrotest, Reg_SingleSegment_RegistersAndRemembersHandle) {
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrs.clear();

    ASSERT_EQ(Reg(send), ncclSuccess);

    EXPECT_EQ(done_, 1);
    ASSERT_EQ(net_.regMrs.size(), 1u);
    EXPECT_EQ(net_.regMrs[0].comm, Comm(send));
    EXPECT_EQ(net_.regMrs[0].data, reinterpret_cast<void*>(0x10000));
    EXPECT_EQ(net_.regMrs[0].size, 4096u);
    EXPECT_EQ(net_.regMrs[0].type, NCCL_PTR_CUDA);
    EXPECT_EQ(resp_, reinterpret_cast<void*>(0x10000));
    ASSERT_FALSE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
    EXPECT_EQ(ncclIntruQueueHead(&Conn(send).proxyMemHandleQueue)->handle, resp_);
  }
}

TEST_F(NetProxyRegBufferMicrotest, Reg_MultiSegmentWithoutDmaBuf_Declines) {
  info_.numSegments = 2;
  for (bool send : {true, false}) {
    ASSERT_EQ(Reg(send), ncclSuccess);
    EXPECT_EQ(done_, 1);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
  EXPECT_TRUE(net_.regMrs.empty());
}

TEST_F(NetProxyRegBufferMicrotest, Reg_PluginFails_DeclinesWithoutError) {
  net_.regMrResult = ncclSystemError;
  for (bool send : {true, false}) {
    ASSERT_EQ(Reg(send), ncclSuccess);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
}

TEST_F(NetProxyRegBufferMicrotest, Reg_HsaDmaBuf_RegistersByFd) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  sendRes_.useDmaBuf = recvRes_.useDmaBuf = 1;
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrDmaBufs.clear();

    ASSERT_EQ(Reg(send), ncclSuccess);

    ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
    EXPECT_EQ(net_.regMrDmaBufs[0].comm, Comm(send));
    EXPECT_EQ(net_.regMrDmaBufs[0].fd, g_exportedFds.back());
    EXPECT_EQ(fcntl(g_exportedFds.back(), F_GETFD), -1);
    EXPECT_EQ(resp_, reinterpret_cast<void*>(0x10000));
  }
  EXPECT_TRUE(net_.regMrs.empty());
}

// RCCL: the HSA export covers only the first VMM segment, so a multi-segment buffer declines.
TEST_F(NetProxyRegBufferMicrotest, Reg_HsaDmaBuf_MultiSegment_Declines) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  sendRes_.useDmaBuf = recvRes_.useDmaBuf = 1;
  info_.numSegments = 2;
  const size_t exported = g_exportedFds.size();
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    ASSERT_EQ(Reg(send), ncclSuccess);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
  EXPECT_EQ(g_exportedFds.size(), exported);
  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_TRUE(net_.regMrs.empty());
}

TEST_F(NetProxyRegBufferMicrotest, Reg_HsaDmaBufFails_FallsBackToRegMr) {
  pfn_hsa_amd_portable_export_dmabuf = [](const void*, size_t, int*, uint64_t*) { return HSA_STATUS_ERROR; };
  sendRes_.useDmaBuf = recvRes_.useDmaBuf = 1;
  for (bool send : {true, false}) ASSERT_EQ(Reg(send), ncclSuccess);

  EXPECT_EQ(net_.regMrs.size(), 2u);
}

TEST_F(NetProxyRegBufferMicrotest, Reg_DmaBufNotSelected_UsesRegMr) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  for (bool send : {true, false}) ASSERT_EQ(Reg(send), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), 2u);
}

#if CUDA_VERSION >= 11070 || NCCL_CUMEM_DMABUF_EXPORT_GATE
class NetProxyRegBufferCuMemMicrotest : public NetProxyRegBufferMicrotest {
 protected:
  CuMemExportRecorder exports_;

  void SetUp() override {
    NetProxyRegBufferMicrotest::SetUp();
    g_cuMemEnable = [] { return 1; };
    sendRes_.useDmaBuf = recvRes_.useDmaBuf = 1;
    proxyState_.rcclMultiSegNet = true;
    exports_.Install();
  }
  void TearDown() override {
    exports_.CloseOpen();
    NetProxyRegBufferMicrotest::TearDown();
  }
};

TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_RegistersByExportedFdAndClosesIt) {
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrDmaBufs.clear();

    ASSERT_EQ(Reg(send), ncclSuccess);

    ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
    EXPECT_EQ(net_.regMrDmaBufs[0].comm, Comm(send));
    EXPECT_EQ(net_.regMrDmaBufs[0].fd, exports_.back().fd);
    EXPECT_EQ(net_.regMrDmaBufs[0].offset, 0u);
    EXPECT_EQ(resp_, reinterpret_cast<void*>(0x10000));
    EXPECT_EQ(fcntl(exports_.back().fd, F_GETFD), -1);
  }
  EXPECT_TRUE(net_.regMrs.empty());
}

// RCCL: a multi-segment buffer exports nothing here; fd -1 asks the plugin for one MR per segment.
TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_MultiSegment_AsksThePluginForPerSegmentMrs) {
  info_.numSegments = 2;
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrDmaBufs.clear();

    ASSERT_EQ(Reg(send), ncclSuccess);

    ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
    const uint64_t flags = (uint32_t)getHandleForAddressRangeFlags(send ? sendRes_.useGdr : recvRes_.useGdr);
    EXPECT_EQ(net_.regMrDmaBufs[0].comm, Comm(send));
    EXPECT_EQ(net_.regMrDmaBufs[0].fd, -1);
    EXPECT_EQ(net_.regMrDmaBufs[0].offset, flags);
    EXPECT_EQ(resp_, reinterpret_cast<void*>(0x10000));
  }
  EXPECT_TRUE(exports_.empty());
  EXPECT_TRUE(net_.regMrs.empty());
}

// RCCL: without the comm's multi-segment flag the plugin never receives fd -1.
TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_MultiSegment_WithoutCommFlag_Declines) {
  proxyState_.rcclMultiSegNet = false;
  info_.numSegments = 2;
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrDmaBufs.clear();
    ASSERT_EQ(Reg(send), ncclSuccess);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(net_.regMrDmaBufs.empty());
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
  EXPECT_TRUE(exports_.empty());
}

// RCCL: with the comm flag set, a plugin without regMrDmaBuf still declines a multi-segment buffer.
TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_MultiSegment_PluginWithoutRegMrDmaBuf_Declines) {
  vtable_.regMrDmaBuf = nullptr;
  info_.numSegments = 2;
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    ASSERT_EQ(Reg(send), ncclSuccess);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_TRUE(net_.regMrs.empty());
  EXPECT_TRUE(exports_.empty());
}

// RCCL: with the comm flag set, a multi-segment buffer still declines without DMA-BUF or with cuMem off.
TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_MultiSegment_WithoutDmaBufOrCuMem_Declines) {
  info_.numSegments = 2;
  for (bool cuMemOn : {true, false}) {
    g_cuMemEnable = [cuMemOn] { return cuMemOn ? 1 : 0; };
    sendRes_.useDmaBuf = recvRes_.useDmaBuf = cuMemOn ? 0 : 1;
    for (bool send : {true, false}) {
      SCOPED_TRACE(std::string(cuMemOn ? "useDmaBuf=0" : "cuMem off") + (send ? " send" : " recv"));
      ASSERT_EQ(Reg(send), ncclSuccess);
      EXPECT_EQ(resp_, nullptr);
      EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
    }
  }
  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_TRUE(net_.regMrs.empty());
  EXPECT_TRUE(exports_.empty());
}

// RCCL: a failed per-segment registration declines; no whole-range export, HSA or regMr fallback.
TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_MultiSegment_PluginFails_Declines) {
  pfn_hsa_amd_portable_export_dmabuf = FakeExportDmaBuf;
  net_.regMrDmaBufResult = ncclSystemError;
  info_.numSegments = 2;
  const size_t hsaExported = g_exportedFds.size();
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.regMrDmaBufs.clear();

    ASSERT_EQ(Reg(send), ncclSuccess);

    EXPECT_EQ(done_, 1);
    ASSERT_EQ(net_.regMrDmaBufs.size(), 1u);
    EXPECT_EQ(net_.regMrDmaBufs[0].fd, -1);
    EXPECT_EQ(resp_, nullptr);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
  }
  EXPECT_TRUE(exports_.empty());
  EXPECT_EQ(g_exportedFds.size(), hsaExported);
  EXPECT_TRUE(net_.regMrs.empty());
}

TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_ExportFails_FallsBackToRegMr) {
  exports_.result = hipErrorNotSupported;
  for (bool send : {true, false}) ASSERT_EQ(Reg(send), ncclSuccess);

  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_EQ(net_.regMrs.size(), 2u);
}

TEST_F(NetProxyRegBufferCuMemMicrotest, Reg_DmaBufRegistrationFails_ClosesFdAndFallsBackToRegMr) {
  net_.regMrDmaBufResult = ncclSystemError;
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);

    ASSERT_EQ(Reg(send), ncclSuccess);

    ASSERT_FALSE(exports_.empty());
    ASSERT_FALSE(net_.regMrDmaBufs.empty());
    EXPECT_EQ(net_.regMrDmaBufs.back().fd, exports_.back().fd);
    EXPECT_EQ(fcntl(exports_.back().fd, F_GETFD), -1);
    EXPECT_EQ(resp_, reinterpret_cast<void*>(0x10000));
  }
  EXPECT_EQ(net_.regMrs.size(), 2u);
}
#endif

TEST_F(NetProxyRegBufferMicrotest, Dereg_WrongRequestSize_Rejected) {
  for (bool send : {true, false}) EXPECT_EQ(Dereg(send, nullptr, 4), ncclInternalError);
  EXPECT_TRUE(net_.deregMrs.empty());
}

TEST_F(NetProxyRegBufferMicrotest, Dereg_RegisteredHandle_ForgottenAndDeregistered) {
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    net_.deregMrs.clear();
    ASSERT_EQ(Reg(send), ncclSuccess);
    void* handle = resp_;

    ASSERT_EQ(Dereg(send, handle), ncclSuccess);

    EXPECT_EQ(done_, 1);
    EXPECT_TRUE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
    ASSERT_EQ(net_.deregMrs.size(), 1u);
    EXPECT_EQ(net_.deregMrs[0].first, Comm(send));
    EXPECT_EQ(net_.deregMrs[0].second, handle);
  }
}

TEST_F(NetProxyRegBufferMicrotest, Dereg_OneOfSeveralHandles_ForgetsOnlyThatOne) {
  for (bool send : {true, false}) {
    SCOPED_TRACE(send);
    info_.buffer = 0x10000;
    ASSERT_EQ(Reg(send), ncclSuccess);
    void* first = resp_;
    info_.buffer = 0x20000;
    ASSERT_EQ(Reg(send), ncclSuccess);

    ASSERT_EQ(Dereg(send, resp_), ncclSuccess);

    ASSERT_FALSE(ncclIntruQueueEmpty(&Conn(send).proxyMemHandleQueue));
    EXPECT_EQ(ncclIntruQueueHead(&Conn(send).proxyMemHandleQueue)->handle, first);
    EXPECT_EQ(ncclIntruQueueHead(&Conn(send).proxyMemHandleQueue)->next, nullptr);
  }
}

TEST_F(NetProxyRegBufferMicrotest, Dereg_PluginFails_ReturnsError) {
  net_.deregMrResult = ncclSystemError;
  for (bool send : {true, false}) EXPECT_EQ(Dereg(send, reinterpret_cast<void*>(0x5)), ncclSystemError);
}

// ---------------------------------------------------------------------------
// Proxy send progress (sendProxyProgress)
// ---------------------------------------------------------------------------

// Hands out one fixed user-buffer slice per step and records its own destruction.
class FakeRingAlgo : public RingAlgorithm {
 public:
  uint8_t* buff = nullptr;
  size_t size = 0;
  void* mhandle = nullptr;
  bool* deleted = nullptr;
  int lastStep = -1;
  explicit FakeRingAlgo(int refs) {
    for (int i = 0; i < refs; i++) incRefCount();
  }
  ~FakeRingAlgo() override {
    if (deleted) *deleted = true;
  }
  void getNextSendAddr(int step, uint8_t** out, size_t* sizeOut, void** mh) override { Next(step, out, sizeOut, mh); }
  void getNextRecvAddr(int step, uint8_t** out, size_t* sizeOut, void** mh) override { Next(step, out, sizeOut, mh); }

 private:
  void Next(int step, uint8_t** out, size_t* sizeOut, void** mh) {
    lastStep = step;
    *out = buff;
    if (sizeOut) *sizeOut = size;
    *mh = mhandle;
  }
};

// A connected net connection plus one proxy op over it. The GPU side is played by
// writing connFifo sizes, the tail and the LL/LL128 flags into the host buffers.
template <typename Res>
class NetProgressMicrotestBase : public NetMicrotestBase {
 protected:
  static constexpr int kStepBytes = 1 << 10;

  Res res_{};
  ncclProxyConnection conn_{};
  std::unique_ptr<ncclProxyArgs> args_ = std::make_unique<ncclProxyArgs>();
  std::vector<char> host_;
  void* mhandles_[NCCL_NUM_PROTOCOLS] = {(void*)0xA0, (void*)0xA1, (void*)0xA2};

  void SetUp() override {
    NetMicrotestBase::SetUp();
    proxyState_.p2pChunkSize = kStepBytes;
    proxyState_.ll128LineElems = NCCL_LL128_LINEELEMS;
    proxyState_.ll128DataElems = NCCL_LL128_DATAELEMS;
    for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
      NCCL_NET_MAP_ADD_POINTER(&res_.map, 0, 0, NCCL_STEPS * kStepBytes, buffs[p]);
      res_.buffSizes[p] = NCCL_STEPS * kStepBytes;
      res_.mhandles[p] = mhandles_[p];
    }
    // The shared pool, addressed by connFifo offsets; MakeShared() points SIMPLE at it.
    res_.map.mems[NCCL_NET_MAP_SHARED_HOSTMEM].size = 16 * NCCL_SHARED_STEPS * kStepBytes;
    NCCL_NET_MAP_ADD_POINTER(&res_.map, 0, 0, sizeof(ncclSendMem), sendMem);
    NCCL_NET_MAP_ADD_POINTER(&res_.map, 0, 0, sizeof(ncclRecvMem), recvMem);
    host_.assign(res_.map.mems[NCCL_NET_MAP_HOSTMEM].size + res_.map.mems[NCCL_NET_MAP_SHARED_HOSTMEM].size, 0);
    res_.map.mems[NCCL_NET_MAP_HOSTMEM].cpuPtr = host_.data();
    res_.map.mems[NCCL_NET_MAP_SHARED_HOSTMEM].cpuPtr = host_.data() + res_.map.mems[NCCL_NET_MAP_HOSTMEM].size;
    res_.sendMem = reinterpret_cast<ncclSendMem*>(NCCL_NET_MAP_GET_POINTER(&res_.map, cpu, sendMem));
    res_.recvMem = reinterpret_cast<ncclRecvMem*>(NCCL_NET_MAP_GET_POINTER(&res_.map, cpu, recvMem));
    for (auto& f : res_.recvMem->connFifo) f.size = -1;
    conn_.transportResources = &res_;
    res_.step = 3;  // a non-zero base, so step arithmetic can't pass by coincidence
    args_->state = ncclProxyOpReady;
    args_->protocol = NCCL_PROTO_SIMPLE;
    args_->sliceSteps = args_->chunkSteps = 1;
    args_->collAPI = ncclFuncSend;
    args_->nPeers = args_->nChannels = 1;
  }

  void MakeShared() {
    res_.shared = 1;
    NCCL_NET_MAP_ADD_POINTER(&res_.map, 1, 0, 0, buffs[NCCL_PROTO_SIMPLE]);
  }

  ncclProxySubArgs& AddSub(int nsteps) {
    ncclProxySubArgs& sub = args_->subs[args_->nsubs++];
    sub.connection = &conn_;
    sub.nsteps = nsteps;
    sub.channelId = 1;
    return sub;
  }

  char* Local(int p = NCCL_PROTO_SIMPLE) { return NCCL_NET_MAP_GET_POINTER(&res_.map, cpu, buffs[p]); }
  // The dedicated buffer slot that holds step `step` of `sub`.
  char* Slot(const ncclProxySubArgs& sub, int p = NCCL_PROTO_SIMPLE, uint64_t step = 0) {
    return Local(p) + ((sub.base + step) % NCCL_STEPS) * kStepBytes;
  }
  volatile ncclConnFifo& Fifo(int slot) { return res_.recvMem->connFifo[slot % NCCL_STEPS]; }
};

class NetSendProgressMicrotest : public NetProgressMicrotestBase<sendNetResources> {
 protected:
  void SetUp() override {
    NetProgressMicrotestBase::SetUp();
    res_.netSendComm = &net_.sendComm;
    res_.tpRank = 7;
  }

  ncclResult_t Progress() { return sendProxyProgress(&proxyState_, args_.get()); }

  // The GPU finished writing step `step` (relative to the sub's base) of `bytes`.
  void GpuWrote(const ncclProxySubArgs& sub, uint64_t step, int bytes) {
    Fifo(sub.base + step).size = bytes;
    res_.recvMem->tail = sub.base + step + 1;
  }
};

TEST_F(NetSendProgressMicrotest, Ready_AlignsBaseToChunkAndReservesSteps) {
  res_.step = 5;
  args_->chunkSteps = 4;
  ncclProxySubArgs& sub = AddSub(8);
  ncclProxySubArgs& regSub = AddSub(8);
  regSub.reg = 1;
  regSub.sendMhandle = reinterpret_cast<void*>(0xBEEF);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.base, 8u);
  EXPECT_EQ(regSub.base, 16u);
  EXPECT_EQ(res_.step, 24u);
  EXPECT_EQ(args_->state, ncclProxyOpProgress);
  EXPECT_EQ(sub.sendMhandle, mhandles_[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(regSub.sendMhandle, reinterpret_cast<void*>(0xBEEF));
}

TEST_F(NetSendProgressMicrotest, Dedicated_PostsUpToPipelineDepthWithoutCredits) {
  ncclProxySubArgs& sub = AddSub(20);

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(args_->idle, 0);
  for (int i = 0; i < 11; i++) ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.posted, (uint64_t)NCCL_STEPS);
  EXPECT_EQ(args_->idle, 1);  // pipeline full and nothing from the GPU
  EXPECT_EQ(res_.sendMem->head, 0u);
  EXPECT_TRUE(net_.isends.empty());
}

TEST_F(NetSendProgressMicrotest, Shared_PostsPoolOffsetsAndCredits) {
  MakeShared();
  ncclProxySubArgs& sub = AddSub(4);

  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.posted, 2u);
  EXPECT_EQ(Fifo(sub.base).offset, (int64_t)kStepBytes * (1 * NCCL_SHARED_STEPS + 0));
  EXPECT_EQ(Fifo(sub.base + 1).offset, (int64_t)kStepBytes * (1 * NCCL_SHARED_STEPS + 1));
  EXPECT_EQ(res_.sendMem->head, sub.base + 2 - NCCL_STEPS);
}

TEST_F(NetSendProgressMicrotest, SharedSeveralSubs_ShrinkPipelineDepth) {
  MakeShared();
  for (int s = 0; s < 4; s++) AddSub(8);

  for (int i = 0; i < 8; i++) ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(args_->subs[0].posted, (uint64_t)NCCL_SHARED_STEPS / 4);  // depth min(NCCL_STEPS, 16 / nsubs)
}

TEST_F(NetSendProgressMicrotest, SharedSeveralSubs_InterleavePoolSlots) {
  MakeShared();
  AddSub(3);
  ncclProxySubArgs& second = AddSub(3);  // base 3: its FIFO slots don't overlap the first sub's

  for (int i = 0; i < 3; i++) ASSERT_EQ(Progress(), ncclSuccess);

  // Pool slot = posted * nsubs + sub index.
  EXPECT_EQ(Fifo(second.base + 1).offset, (int64_t)kStepBytes * (NCCL_SHARED_STEPS + 1 * 2 + 1));
  EXPECT_EQ(Fifo(second.base + 2).offset, (int64_t)kStepBytes * (NCCL_SHARED_STEPS + 2 * 2 + 1));
}

TEST_F(NetSendProgressMicrotest, SharedGdrCopy_PostsCreditsToGdcWord) {
  MakeShared();
  uint64_t gdc = 0;
  res_.gdcSync = &gdc;
  ncclProxySubArgs& sub = AddSub(4);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(gdc, sub.base + 1 - NCCL_STEPS);
  EXPECT_EQ(res_.sendMem->head, 0u);
}

TEST_F(NetSendProgressMicrotest, SharedRegistered_LeavesFifoOffsetAlone) {
  MakeShared();
  ncclProxySubArgs& sub = AddSub(4);
  sub.reg = 1;
  Fifo(res_.step).offset = -7;  // the slot of the op's first step

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(Fifo(sub.base).offset, -7);
  EXPECT_EQ(sub.posted, 1u);
}

TEST_F(NetSendProgressMicrotest, Simple_WaitsForGpuThenSendsStepFromDedicatedSlot) {
  ncclProxySubArgs& sub = AddSub(4);
  ASSERT_EQ(Progress(), ncclSuccess);  // post step 0
  ASSERT_EQ(Progress(), ncclSuccess);  // post step 1
  Fifo(sub.base).size = 512;           // sized but tail not yet advanced
  ASSERT_EQ(Progress(), ncclSuccess);  // post step 2
  ASSERT_EQ(Progress(), ncclSuccess);  // post step 3
  ASSERT_EQ(Progress(), ncclSuccess);
  Fifo(sub.base).size = -1;            // tail advanced but the step is not sized yet
  res_.recvMem->tail = sub.base + 1;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.isends.empty());

  GpuWrote(sub, 0, 512);
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].data, Slot(sub));
  EXPECT_EQ(net_.isends[0].size, 512u);
  EXPECT_EQ(net_.isends[0].tag, 7);
  EXPECT_EQ(net_.isends[0].mhandle, mhandles_[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(net_.isends[0].phandle, &sub.pHandles[0]);
  EXPECT_EQ(net_.isends[0].requestIn, nullptr);
  EXPECT_EQ(sub.transmitted, 1u);
  EXPECT_EQ(sub.transSize, 512u);
}

TEST_F(NetSendProgressMicrotest, PluginBusy_RetriesSameStep) {
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  net_.isendReady = false;

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.transmitted, 0u);
  EXPECT_EQ(args_->idle, 1);

  net_.isendReady = true;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.transmitted, 1u);
  EXPECT_EQ(net_.isends.size(), 2u);
}

TEST_F(NetSendProgressMicrotest, Ll_SendsWithCompletionHintOnceEveryLineIsFlagged) {
  args_->protocol = NCCL_PROTO_LL;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  Fifo(sub.base).size = 2 * sizeof(ncclLLFifoLine);  // no tail needed for LL
  auto* lines = reinterpret_cast<ncclLLFifoLine*>(Slot(sub, NCCL_PROTO_LL));
  uint32_t flag = NCCL_LL_FLAG(sub.base + 1);
  lines[0].flag1 = lines[0].flag2 = flag;
  lines[1].flag1 = flag;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.isends.empty());

  lines[1].flag1 = 0;
  lines[1].flag2 = flag;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.isends.empty());

  lines[1].flag1 = flag;
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].requestIn, reinterpret_cast<void*>(NCCL_NET_OPTIONAL_RECV_COMPLETION));
}

TEST_F(NetSendProgressMicrotest, Ll_CompletionHintDisabled_NotOffered) {
  ScopedHook param(g_loadParam, ParamOverride({{"NET_OPTIONAL_RECV_COMPLETION", 0}}));
  args_->protocol = NCCL_PROTO_LL;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  Fifo(sub.base).size = sizeof(ncclLLFifoLine);
  auto* line = reinterpret_cast<ncclLLFifoLine*>(Slot(sub, NCCL_PROTO_LL));
  line->flag1 = line->flag2 = NCCL_LL_FLAG(sub.base + 1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].requestIn, nullptr);
}

TEST_F(NetSendProgressMicrotest, Ll128InHostMemory_WaitsForLineFlags) {
  args_->protocol = NCCL_PROTO_LL128;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  int lineBytes = sizeof(uint64_t) * NCCL_LL128_LINEELEMS;
  GpuWrote(sub, 0, 2 * lineBytes);
  auto* words = reinterpret_cast<uint64_t*>(Slot(sub, NCCL_PROTO_LL128));
  words[NCCL_LL128_DATAELEMS] = sub.base + 1;
  words[NCCL_LL128_LINEELEMS + NCCL_LL128_DATAELEMS] = sub.base;  // previous step's flag

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.isends.empty());

  words[NCCL_LL128_LINEELEMS + NCCL_LL128_DATAELEMS] = sub.base + 1;
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].requestIn, reinterpret_cast<void*>(NCCL_NET_OPTIONAL_RECV_COMPLETION));
}

TEST_F(NetSendProgressMicrotest, Ll128InDeviceMemory_SendsWithoutFlagScan) {
  args_->protocol = NCCL_PROTO_LL128;
  res_.useGdr = ncclTopoGdrModeDefault;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 256);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(net_.isends.size(), 1u);
}

TEST_F(NetSendProgressMicrotest, SharedLl_SendsFromDedicatedLlSlot) {
  MakeShared();
  args_->protocol = NCCL_PROTO_LL;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);  // posts a pool offset into the FIFO
  Fifo(sub.base).size = sizeof(ncclLLFifoLine);
  auto* line = reinterpret_cast<ncclLLFifoLine*>(Slot(sub, NCCL_PROTO_LL));
  line->flag1 = line->flag2 = NCCL_LL_FLAG(sub.base + 1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].data, line);
}

TEST_F(NetSendProgressMicrotest, SharedSimple_SendsFromPoolOffset) {
  MakeShared();
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 128);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].data, Local() + Fifo(sub.base).offset);
}

TEST_F(NetSendProgressMicrotest, SharedRegistered_SendsStraightFromUserBuffer) {
  MakeShared();
  uint8_t* user = reinterpret_cast<uint8_t*>(0x10000000);  // never dereferenced
  ncclProxySubArgs& sub = AddSub(2);
  sub.reg = 1;
  sub.sendbuff = user;
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 1, 64);
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.isends.size(), 2u);
  EXPECT_EQ(net_.isends[0].data, user);
  EXPECT_EQ(net_.isends[1].data, user + NCCL_MAX_NET_SIZE);
}

TEST_F(NetSendProgressMicrotest, RingRegistered_SendsRingSliceAndChecksSize) {
  std::vector<uint8_t> user(256);
  FakeRingAlgo ring(2);  // the op's own reference plus ours
  ring.buff = user.data();
  ring.size = 256;
  ring.mhandle = reinterpret_cast<void*>(0xCAFE);
  ncclProxySubArgs& sub = AddSub(2);
  sub.reg = 1;
  sub.ringAlgo = &ring;
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 256);

  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(net_.isends.size(), 1u);
  EXPECT_EQ(net_.isends[0].data, user.data());
  EXPECT_EQ(net_.isends[0].mhandle, reinterpret_cast<void*>(0xCAFE));
  EXPECT_EQ(ring.lastStep, 0);

  GpuWrote(sub, 1, 100);  // the GPU disagrees with the ring about the slice size
  EXPECT_EQ(Progress(), ncclInternalError);
  EXPECT_EQ(ring.lastStep, 1);
}

TEST_F(NetSendProgressMicrotest, HdpRegister_FlushedOncePerNewTail) {
  uint32_t hdp = 0;
  res_.curr_hdp_reg = &hdp;
  ncclProxySubArgs& sub = AddSub(3);
  for (int i = 0; i < 3; i++) ASSERT_EQ(Progress(), ncclSuccess);
  Fifo(sub.base).size = Fifo(sub.base + 1).size = 64;
  res_.recvMem->tail = sub.base + 2;

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(hdp, 1u);

  hdp = 0;
  ASSERT_EQ(Progress(), ncclSuccess);  // second step, same tail
  EXPECT_EQ(net_.isends.size(), 2u);
  EXPECT_EQ(hdp, 0u);

  GpuWrote(sub, 2, 64);
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(net_.isends.size(), 3u);
  EXPECT_EQ(hdp, 1u);
}

TEST_F(NetSendProgressMicrotest, Send_PinsTransferHints) {
  args_->nPeers = 3;
  args_->nChannels = 2;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.sendCommAttr.maxConcurrentPeers, 3);
  EXPECT_EQ(net_.lastAttr.sendCommAttr.maxFlowsPerPeer, 2);
}

TEST_F(NetSendProgressMicrotest, Completion_ReleasesSlotAndReturnsCredit) {
  ncclProxySubArgs& sub = AddSub(2);
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);
  net_.testDone = 0;

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.done, 0u);
  ASSERT_EQ(net_.tested.size(), 1u);
  EXPECT_EQ(net_.tested[0], sub.requests[sub.base % NCCL_STEPS]);

  net_.testDone = 1;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.done, 1u);
  EXPECT_EQ(Fifo(sub.base).size, -1);
  EXPECT_EQ(res_.sendMem->head, sub.base + 1);
}

TEST_F(NetSendProgressMicrotest, CompletionWithGdrCopy_ReturnsCreditToGdcWord) {
  uint64_t gdc = 0;
  res_.gdcSync = &gdc;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(gdc, sub.base + 1);
}

TEST_F(NetSendProgressMicrotest, SharedCompletion_LeavesCreditsToPosting) {
  MakeShared();
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  uint64_t postedHead = res_.sendMem->head;
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.done, 1u);
  EXPECT_EQ(res_.sendMem->head, postedHead);
}

TEST_F(NetSendProgressMicrotest, AllSubsDone_EndsOpAndDropsRingReference) {
  bool deleted = false;
  auto* ring = new FakeRingAlgo(1);
  ring->deleted = &deleted;
  ncclProxySubArgs& sub = AddSub(1);
  sub.ringAlgo = ring;
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(args_->done, 1);
  EXPECT_EQ(args_->state, ncclProxyOpNone);
  EXPECT_TRUE(deleted);
  EXPECT_EQ(sub.ringAlgo, nullptr);
}

TEST_F(NetSendProgressMicrotest, SharedRingStillReferenced_NotDeleted) {
  bool deleted = false;
  FakeRingAlgo ring(2);
  ring.deleted = &deleted;
  ncclProxySubArgs& sub = AddSub(1);
  sub.ringAlgo = &ring;
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_FALSE(deleted);
  EXPECT_EQ(sub.ringAlgo, nullptr);
}

TEST_F(NetSendProgressMicrotest, PluginErrors_Propagate) {
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  GpuWrote(sub, 0, 64);
  net_.isendResult = ncclSystemError;
  EXPECT_EQ(Progress(), ncclSystemError);

  net_.isendResult = ncclSuccess;
  ASSERT_EQ(Progress(), ncclSuccess);
  net_.testResult = ncclRemoteError;
  EXPECT_EQ(Progress(), ncclRemoteError);
}

// ---------------------------------------------------------------------------
// Proxy recv progress (recvProxyProgress)
// ---------------------------------------------------------------------------

class NetRecvProgressMicrotest : public NetProgressMicrotestBase<recvNetResources> {
 protected:
  std::deque<ncclProxyConnection> otherConns_;
  std::deque<recvNetResources> otherRes_;
  char otherComm_ = 0;

  void SetUp() override {
    NetProgressMicrotestBase::SetUp();
    res_.netRecvComm = &net_.recvComm;
    res_.tpRemoteRank = 9;
    res_.maxRecvs = 1;
    res_.pxnDev = -1;  // not relayed
    args_->collAPI = ncclFuncRecv;
  }

  ncclResult_t Progress() { return recvProxyProgress(&proxyState_, args_.get()); }

  // A sub on another connection, receiving through a different comm (same buffers as res_).
  ncclProxySubArgs& AddOtherSub(int nsteps) {
    otherRes_.push_back(res_);
    otherRes_.back().netRecvComm = &otherComm_;
    otherConns_.emplace_back();
    otherConns_.back().transportResources = &otherRes_.back();
    ncclProxySubArgs& sub = AddSub(nsteps);
    sub.connection = &otherConns_.back();
    return sub;
  }

  // GDR receive buffers that need a flush after every receive.
  void NeedGdrFlush() {
    res_.useGdr = ncclTopoGdrModeDefault;
    res_.needFlush = ncclTopoFlushAlways;
  }

  // Runs passes until the op has posted its first receive and the network has completed it.
  void PostAndReceive(int bytes) {
    net_.testSizes = {bytes};
    ASSERT_EQ(Progress(), ncclSuccess);  // post
    ASSERT_EQ(Progress(), ncclSuccess);  // receive
  }
};

TEST_F(NetRecvProgressMicrotest, Ready_AlignsBaseAndSelectsMhandle) {
  res_.step = 5;
  args_->chunkSteps = 4;
  ncclProxySubArgs& sub = AddSub(8);
  ncclProxySubArgs& regSub = AddSub(8);
  regSub.reg = 1;
  regSub.recvMhandle = reinterpret_cast<void*>(0xBEEF);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.base, 8u);
  EXPECT_EQ(regSub.base, 16u);
  EXPECT_EQ(res_.step, 24u);
  EXPECT_EQ(args_->state, ncclProxyOpProgress);
  EXPECT_EQ(sub.recvMhandle, mhandles_[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(regSub.recvMhandle, reinterpret_cast<void*>(0xBEEF));
  EXPECT_EQ(sub.groupSize, 1);
}

TEST_F(NetRecvProgressMicrotest, Ready_GroupsSubsSharingARecvComm) {
  res_.maxRecvs = 2;
  AddSub(1);
  AddOtherSub(2);
  AddSub(3);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(args_->subs[0].nsteps, 1);
  EXPECT_EQ(args_->subs[1].nsteps, 3);  // moved next to the other sub on the same comm
  EXPECT_EQ(args_->subs[2].nsteps, 2);
  EXPECT_EQ(args_->subs[0].groupSize, 2);
  EXPECT_EQ(args_->subs[1].groupSize, 2);
  EXPECT_EQ(args_->subs[2].groupSize, 1);
  ASSERT_EQ(net_.irecvs.size(), 2u);
  EXPECT_EQ(net_.irecvs[0].comm, &net_.recvComm);
  EXPECT_EQ(net_.irecvs[0].data.size(), 2u);
  EXPECT_EQ(net_.irecvs[1].comm, &otherComm_);
}

TEST_F(NetRecvProgressMicrotest, Ready_NoOtherSubOnSameComm_KeepsSubAlone) {
  res_.maxRecvs = 2;
  AddSub(1);
  AddOtherSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(args_->subs[0].groupSize, 1);
  EXPECT_EQ(args_->subs[1].groupSize, 1);
  EXPECT_EQ(net_.irecvs.size(), 2u);
}

TEST_F(NetRecvProgressMicrotest, Ready_SingleRecvNic_PostsEachSubAlone) {
  AddSub(1);
  AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(args_->subs[0].groupSize, 1);
  ASSERT_EQ(net_.irecvs.size(), 2u);
  EXPECT_EQ(net_.irecvs[0].data.size(), 1u);
}

TEST_F(NetRecvProgressMicrotest, Post_Dedicated_PostsSliceSizedSlot) {
  args_->sliceSteps = args_->chunkSteps = 2;
  ncclProxySubArgs& sub = AddSub(4);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  const auto& r = net_.irecvs[0];
  EXPECT_EQ(r.comm, &net_.recvComm);
  EXPECT_EQ(r.data[0], Slot(sub));
  EXPECT_EQ(r.sizes[0], 2u * kStepBytes);
  EXPECT_EQ(r.tags[0], 9);
  EXPECT_EQ(r.mhandles[0], mhandles_[NCCL_PROTO_SIMPLE]);
  EXPECT_EQ(r.phandles[0], &sub.pHandles[0]);
  EXPECT_EQ(r.requestIn, nullptr);
  EXPECT_EQ(sub.posted, 2u);
  EXPECT_NE(sub.recvRequestsCache[0], nullptr);
  EXPECT_EQ(sub.recvRequestsSubCount, 1);
  EXPECT_EQ(args_->idle, 0);
}

TEST_F(NetRecvProgressMicrotest, Post_GdrFlushFlag_HintsWhetherTheReceiveIsSimple) {
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIb);
  uint64_t flags[8] = {};
  auto post = [&](int protocol, uint64_t* flag) {
    args_ = std::make_unique<ncclProxyArgs>();
    args_->state = ncclProxyOpReady;
    args_->protocol = protocol;
    args_->sliceSteps = args_->chunkSteps = 1;
    args_->collAPI = ncclFuncRecv;
    args_->nPeers = args_->nChannels = 1;
    res_.gdrFlushFlag = flag;
    AddSub(1);
    return Progress();
  };
  for (int p : {NCCL_PROTO_SIMPLE, NCCL_PROTO_LL}) {
    SCOPED_TRACE(p);
    g_ibSetGpuFlushFlagHintCalls.clear();
    ASSERT_EQ(post(p, nullptr), ncclSuccess);
    EXPECT_TRUE(g_ibSetGpuFlushFlagHintCalls.empty());  // no flags, no hint

    ASSERT_EQ(post(p, flags), ncclSuccess);
    ASSERT_EQ(g_ibSetGpuFlushFlagHintCalls.size(), 1u);
    EXPECT_EQ(g_ibSetGpuFlushFlagHintCalls[0].first, &net_.recvComm);
    EXPECT_EQ(g_ibSetGpuFlushFlagHintCalls[0].second, p == NCCL_PROTO_SIMPLE ? 1 : 0);
  }
}

TEST_F(NetRecvProgressMicrotest, Post_GdrFlushFlag_IbMsegHintsThroughTheFork) {
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIbMseg);
  uint64_t flags[8] = {};
  for (int p : {NCCL_PROTO_SIMPLE, NCCL_PROTO_LL}) {
    SCOPED_TRACE(p);
    g_ibMsegSetGpuFlushFlagHintCalls.clear();
    args_ = std::make_unique<ncclProxyArgs>();
    args_->state = ncclProxyOpReady;
    args_->protocol = p;
    args_->sliceSteps = args_->chunkSteps = 1;
    args_->collAPI = ncclFuncRecv;
    args_->nPeers = args_->nChannels = 1;
    res_.gdrFlushFlag = flags;
    AddSub(1);
    ASSERT_EQ(Progress(), ncclSuccess);
    ASSERT_EQ(g_ibMsegSetGpuFlushFlagHintCalls.size(), 1u);
    EXPECT_EQ(g_ibMsegSetGpuFlushFlagHintCalls[0].first, &net_.recvComm);
    EXPECT_EQ(g_ibMsegSetGpuFlushFlagHintCalls[0].second, p == NCCL_PROTO_SIMPLE ? 1 : 0);
  }
  EXPECT_TRUE(g_ibSetGpuFlushFlagHintCalls.empty());
}

TEST_F(NetRecvProgressMicrotest, Post_PipelineFull_Waits) {
  net_.testDone = 0;
  ncclProxySubArgs& sub = AddSub(20);

  for (int i = 0; i < 12; i++) ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.posted, (uint64_t)NCCL_STEPS);
  EXPECT_EQ(net_.irecvs.size(), (size_t)NCCL_STEPS);
}

TEST_F(NetRecvProgressMicrotest, Post_Shared_PostsPoolOffsets) {
  MakeShared();
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  int64_t offset = (int64_t)kStepBytes * NCCL_SHARED_STEPS;  // channel 1, slot 0
  EXPECT_EQ(Fifo(sub.base).offset, offset);
  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].data[0], Local() + offset);
  EXPECT_EQ(net_.irecvs[0].sizes[0], (size_t)kStepBytes);
}

TEST_F(NetRecvProgressMicrotest, Post_SharedSeveralSubs_InterleavePoolSlots) {
  MakeShared();
  AddSub(3);
  ncclProxySubArgs& second = AddSub(3);  // base 3: its FIFO slots don't overlap the first sub's

  ASSERT_EQ(Progress(), ncclSuccess);
  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(Fifo(second.base + 1).offset, (int64_t)kStepBytes * (NCCL_SHARED_STEPS + 1 * 2 + 1));
}

TEST_F(NetRecvProgressMicrotest, Post_SharedRegistered_WaitsForKernelThenPostsUserBuffer) {
  MakeShared();
  std::vector<uint8_t> user(64);
  ncclProxySubArgs& sub = AddSub(2);
  sub.reg = 1;
  sub.recvbuff = user.data();
  sub.nbytes = NCCL_MAX_NET_SIZE + 100;
  sub.regBufferReady = 1;  // left over from a previous op: must not carry over

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.irecvs.empty());

  Fifo(sub.base).size = 0;  // the kernel has started
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(Fifo(sub.base).size, -1);  // the gate consumes the kernel's flag
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 2u);
  EXPECT_EQ(net_.irecvs[0].data[0], user.data());
  EXPECT_EQ(net_.irecvs[0].sizes[0], (size_t)NCCL_MAX_NET_SIZE);
  EXPECT_EQ(net_.irecvs[1].data[0], user.data() + NCCL_MAX_NET_SIZE);
  EXPECT_EQ(net_.irecvs[1].sizes[0], 100u);
}

TEST_F(NetRecvProgressMicrotest, Post_RingRegistered_WaitsForKernelThenPostsRingSlice) {
  std::vector<uint8_t> user(256);
  FakeRingAlgo ring(2);  // the op's own reference plus ours
  ring.buff = user.data();
  ring.size = 256;
  ring.mhandle = reinterpret_cast<void*>(0xCAFE);
  ncclProxySubArgs& sub = AddSub(1);
  sub.reg = 1;
  sub.ringAlgo = &ring;

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_TRUE(net_.irecvs.empty());

  Fifo(sub.base).size = 0;
  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].data[0], user.data());
  EXPECT_EQ(net_.irecvs[0].sizes[0], 256u);
  EXPECT_EQ(net_.irecvs[0].mhandles[0], reinterpret_cast<void*>(0xCAFE));
}

TEST_F(NetRecvProgressMicrotest, Post_SharedLl_UsesDedicatedSlotWithCompletionHint) {
  MakeShared();
  args_->protocol = NCCL_PROTO_LL;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].data[0], Slot(sub, NCCL_PROTO_LL));
  EXPECT_EQ(net_.irecvs[0].requestIn, reinterpret_cast<void*>(NCCL_NET_OPTIONAL_RECV_COMPLETION));
}

TEST_F(NetRecvProgressMicrotest, Post_Ll128_OffersCompletionHint) {
  args_->protocol = NCCL_PROTO_LL128;
  AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].requestIn, reinterpret_cast<void*>(NCCL_NET_OPTIONAL_RECV_COMPLETION));
}

TEST_F(NetRecvProgressMicrotest, Post_GroupedLl_NoCompletionHint) {
  args_->protocol = NCCL_PROTO_LL;
  res_.maxRecvs = 2;
  AddSub(1);
  AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].requestIn, nullptr);
}

TEST_F(NetRecvProgressMicrotest, Post_HintDisabled_NoCompletionHint) {
  ScopedHook param(g_loadParam, ParamOverride({{"NET_OPTIONAL_RECV_COMPLETION", 0}}));
  args_->protocol = NCCL_PROTO_LL;
  AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(net_.irecvs.size(), 1u);
  EXPECT_EQ(net_.irecvs[0].requestIn, nullptr);
}

TEST_F(NetRecvProgressMicrotest, Post_PluginBusyOrFails_RetriesOrReturnsError) {
  ncclProxySubArgs& sub = AddSub(1);
  net_.irecvReady = false;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.posted, 0u);

  net_.irecvResult = ncclSystemError;
  EXPECT_EQ(Progress(), ncclSystemError);
}

TEST_F(NetRecvProgressMicrotest, PostFirstPass_PinsTransferHints) {
  args_->nPeers = 2;
  args_->nChannels = 3;
  AddSub(1);

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(net_.setNetAttrCalls, 1);
  EXPECT_EQ(net_.lastAttr.recvCommAttr.maxConcurrentPeers, 2);
  EXPECT_EQ(net_.lastAttr.recvCommAttr.maxFlowsPerPeer, 3);
}

TEST_F(NetRecvProgressMicrotest, Receive_Completed_KeepsFifoSlotAndRecordsSize) {
  ncclProxySubArgs& sub = AddSub(1);
  Fifo(res_.step).size = 99;  // the slot of the op's first step

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(net_.tested.size(), 1u);
  EXPECT_EQ(net_.tested[0], sub.recvRequestsCache[0]);  // requests are indexed by the op-relative step
  EXPECT_EQ(sub.received, 1u);
  EXPECT_EQ(sub.transSize, 64u);
  EXPECT_EQ(Fifo(sub.base).size, 99);  // only the registered-buffer gate resets the slot
  EXPECT_EQ(sub.requests[0], nullptr);
  EXPECT_TRUE(net_.iflushes.empty());
}

TEST_F(NetRecvProgressMicrotest, Receive_NotYetComplete_Waits) {
  ncclProxySubArgs& sub = AddSub(1);
  net_.testDone = 0;

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(sub.received, 0u);
  EXPECT_EQ(args_->idle, 1);
}

TEST_F(NetRecvProgressMicrotest, Receive_GdrDataNeedingFlush_FlushesReceivedSlot) {
  NeedGdrFlush();
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(net_.iflushes.size(), 1u);
  EXPECT_EQ(net_.iflushes[0].comm, &net_.recvComm);
  EXPECT_EQ(net_.iflushes[0].data[0], Slot(sub));
  EXPECT_EQ(net_.iflushes[0].sizes[0], 64u);
  EXPECT_EQ(net_.iflushes[0].mhandles[0], mhandles_[NCCL_PROTO_SIMPLE]);
  EXPECT_NE(sub.requests[0], nullptr);
}

TEST_F(NetRecvProgressMicrotest, Receive_GpuFlagWait_PublishesFlagSeqInsteadOfFlushing) {
  NeedGdrFlush();
  uint64_t flags[8] = {}, seq[NCCL_STEPS] = {};
  res_.gdrFlushFlag = flags;
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIb);
  res_.gdrFlushSeq = seq;
  void* seqComm = nullptr;
  ScopedHook flagSeq(g_ibGetGpuFlushFlagSeq, [&](void* comm) {
    seqComm = comm;
    return uint64_t{0x123456};
  });
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_TRUE(net_.iflushes.empty());
  EXPECT_EQ(seqComm, &net_.recvComm);
  EXPECT_EQ(sub.received, 1u);
  EXPECT_EQ(sub.requests[0], nullptr);  // nothing left for the proxy to wait on
  for (int i = 0; i < NCCL_STEPS; i++) {
    EXPECT_EQ(seq[i], i == (int)(sub.base % NCCL_STEPS) ? 0x123456u : 0u) << "slot " << i;
  }
}

TEST_F(NetRecvProgressMicrotest, Receive_GpuFlagWait_IbMsegPublishesTheForksFlagSeq) {
  NeedGdrFlush();
  uint64_t flags[8] = {}, seq[NCCL_STEPS] = {};
  res_.gdrFlushFlag = flags;
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIbMseg);
  res_.gdrFlushSeq = seq;
  ScopedHook msegSeq(g_ibMsegGetGpuFlushFlagSeq, [](void*) { return uint64_t{0xabcdef}; });
  ScopedHook ibSeq(g_ibGetGpuFlushFlagSeq, [](void*) { return uint64_t{1}; });
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_TRUE(net_.iflushes.empty());
  EXPECT_EQ(ibSeq.calls, 0);
  EXPECT_EQ(seq[sub.base % NCCL_STEPS], 0xabcdefu);
}

TEST_F(NetRecvProgressMicrotest, Receive_GpuFlagWait_SkipsGroupedSubPastItsLastStep) {
  NeedGdrFlush();
  res_.maxRecvs = 2;
  uint64_t flags[8] = {}, seqA[NCCL_STEPS] = {}, seqB[NCCL_STEPS] = {};
  res_.gdrFlushFlag = flags;
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIb);
  res_.gdrFlushSeq = seqA;
  ncclProxySubArgs& a = AddSub(1);
  // Another connection on the same recv comm, with one more step than `a`.
  otherRes_.push_back(res_);
  otherRes_.back().gdrFlushSeq = seqB;
  otherConns_.emplace_back();
  otherConns_.back().transportResources = &otherRes_.back();
  ncclProxySubArgs& b = AddSub(2);
  b.connection = &otherConns_.back();
  uint64_t next = 0;
  ScopedHook flagSeq(g_ibGetGpuFlushFlagSeq, [&](void*) { return ++next; });
  net_.testSizes = {64, 64};

  for (int i = 0; i < 8 && b.received < 2; i++) ASSERT_EQ(Progress(), ncclSuccess);

  ASSERT_EQ(b.received, 2u);
  EXPECT_EQ(next, 2u);
  for (int i = 0; i < NCCL_STEPS; i++) {
    SCOPED_TRACE(i);
    EXPECT_EQ(seqA[i], i == (int)(a.base % NCCL_STEPS) ? 1u : 0u);  // nothing for the step `a` does not have
    uint64_t wantB = i == (int)(b.base % NCCL_STEPS) ? 1 : i == (int)((b.base + 1) % NCCL_STEPS) ? 2 : 0;
    EXPECT_EQ(seqB[i], wantB);
  }
}

TEST_F(NetRecvProgressMicrotest, Receive_GpuFlagWait_NothingToFlush_PublishesNothing) {
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIb);
  uint64_t flags[8] = {}, seq[NCCL_STEPS] = {};
  ScopedHook flagSeq(g_ibGetGpuFlushFlagSeq, [](void*) { return uint64_t{0x123456}; });
  for (bool emptyStep : {true, false}) {
    SCOPED_TRACE(emptyStep ? "empty step" : "no flush needed");
    args_ = std::make_unique<ncclProxyArgs>();
    args_->state = ncclProxyOpReady;
    args_->protocol = NCCL_PROTO_SIMPLE;
    args_->sliceSteps = args_->chunkSteps = 1;
    args_->collAPI = ncclFuncRecv;
    args_->nPeers = args_->nChannels = 1;
    res_.useGdr = ncclTopoGdrModeDefault;
    res_.needFlush = emptyStep ? ncclTopoFlushAlways : ncclTopoFlushNone;
    res_.gdrFlushFlag = flags;
    res_.gdrFlushSeq = seq;
    ncclProxySubArgs& sub = AddSub(1);

    ASSERT_NO_FATAL_FAILURE(PostAndReceive(emptyStep ? 0 : 64));

    EXPECT_EQ(sub.received, 1u);
  }
  EXPECT_EQ(flagSeq.calls, 0);
  for (uint64_t v : seq) EXPECT_EQ(v, 0u);
}

TEST_F(NetRecvProgressMicrotest, Receive_GroupedSubWithoutFlagSeq_FlushesInstead) {
  NeedGdrFlush();
  res_.maxRecvs = 2;
  uint64_t flags[8] = {}, seq[NCCL_STEPS] = {};
  res_.gdrFlushFlag = flags;
  res_.gdrFlushOps = rcclIbGdrFlushOpsFor(&ncclNetIb);
  res_.gdrFlushSeq = seq;
  AddSub(1);
  // Another connection on the same recv comm whose sequence was never allocated.
  otherRes_.push_back(res_);
  otherRes_.back().gdrFlushSeq = nullptr;
  otherConns_.emplace_back();
  otherConns_.back().transportResources = &otherRes_.back();
  AddSub(1).connection = &otherConns_.back();

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(args_->subs[0].groupSize, 2);
  EXPECT_EQ(net_.iflushes.size(), 1u);
  for (uint64_t v : seq) EXPECT_EQ(v, 0u);
}

TEST_F(NetRecvProgressMicrotest, Receive_ZeroBytes_SkipsFlush) {
  NeedGdrFlush();
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(0));

  EXPECT_EQ(sub.received, 1u);
  EXPECT_TRUE(net_.iflushes.empty());
}

TEST_F(NetRecvProgressMicrotest, Receive_FlushNotRequired_SkipsFlush) {
  res_.useGdr = ncclTopoGdrModeDefault;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(sub.received, 1u);
  EXPECT_TRUE(net_.iflushes.empty());
}

TEST_F(NetRecvProgressMicrotest, Receive_HostMemoryBuffers_SkipFlush) {
  res_.needFlush = ncclTopoFlushAlways;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(sub.received, 1u);
  EXPECT_TRUE(net_.iflushes.empty());
}

TEST_F(NetRecvProgressMicrotest, Receive_Ll128_SkipsFlush) {
  NeedGdrFlush();
  args_->protocol = NCCL_PROTO_LL128;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(sub.received, 1u);
  EXPECT_TRUE(net_.iflushes.empty());
}

TEST_F(NetRecvProgressMicrotest, Receive_SharedPool_FlushesPoolSlot) {
  NeedGdrFlush();
  MakeShared();
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(net_.iflushes.size(), 1u);
  EXPECT_EQ(net_.iflushes[0].data[0], Local() + Fifo(sub.base).offset);
}

TEST_F(NetRecvProgressMicrotest, Receive_SharedRegistered_FlushesUserBuffer) {
  NeedGdrFlush();
  MakeShared();
  std::vector<uint8_t> user(64);
  ncclProxySubArgs& sub = AddSub(1);
  sub.reg = 1;
  sub.recvbuff = user.data();
  sub.nbytes = 64;
  Fifo(res_.step).size = 0;  // the kernel started the op's first step

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(net_.iflushes.size(), 1u);
  EXPECT_EQ(net_.iflushes[0].data[0], user.data());
}

TEST_F(NetRecvProgressMicrotest, Receive_RingRegistered_FlushesRingSlice) {
  NeedGdrFlush();
  std::vector<uint8_t> user(64);
  FakeRingAlgo ring(2);  // the op's own reference plus ours
  ring.buff = user.data() + 8;
  ring.size = 32;
  ncclProxySubArgs& sub = AddSub(1);
  sub.reg = 1;
  sub.ringAlgo = &ring;
  Fifo(res_.step).size = 0;  // the kernel started the op's first step

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(32));

  ASSERT_EQ(net_.iflushes.size(), 1u);
  EXPECT_EQ(net_.iflushes[0].data[0], user.data() + 8);
}

TEST_F(NetRecvProgressMicrotest, Receive_GdcFlushWord_ReplacesPluginFlush) {
  NeedGdrFlush();
  uint64_t flushWord = 0;
  res_.gdcFlush = &flushWord;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_TRUE(net_.iflushes.empty());
  EXPECT_EQ(sub.requests[0], nullptr);
}

TEST_F(NetRecvProgressMicrotest, Receive_HdpFlushEnabled_KicksHdpRegisterAlongsideFlush) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_NET_HDP_FLUSH", 1}}));
  NeedGdrFlush();
  uint32_t hdp = 0;
  res_.curr_hdp_reg = &hdp;
  AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(hdp, 1u);
  EXPECT_EQ(net_.iflushes.size(), 1u);
}

TEST_F(NetRecvProgressMicrotest, Receive_HdpFlushEnabledButNoFlushNeeded_LeavesRegister) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_NET_HDP_FLUSH", 1}}));
  res_.useGdr = ncclTopoGdrModeDefault;
  uint32_t hdp = 0;
  res_.curr_hdp_reg = &hdp;
  ncclProxySubArgs& sub = AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(sub.received, 1u);
  EXPECT_EQ(hdp, 0u);
}

TEST_F(NetRecvProgressMicrotest, Receive_HdpFlushDisabled_LeavesRegister) {
  NeedGdrFlush();
  uint32_t hdp = 0;
  res_.curr_hdp_reg = &hdp;
  AddSub(1);

  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  EXPECT_EQ(hdp, 0u);
}

TEST_F(NetRecvProgressMicrotest, Tail_PublishedOnceFlushCompletes) {
  NeedGdrFlush();
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));
  void* flushRequest = sub.requests[0];
  net_.testDone = 0;

  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(net_.tested.back(), flushRequest);
  EXPECT_EQ(res_.recvMem->tail, 0u);

  net_.testDone = 1;
  ASSERT_EQ(Progress(), ncclSuccess);
  EXPECT_EQ(sub.transmitted, 1u);
  EXPECT_EQ(res_.recvMem->tail, sub.base + 1);
}

TEST_F(NetRecvProgressMicrotest, Tail_GdrCopy_PublishedToGdcWord) {
  uint64_t gdc = 0;
  res_.gdcSync = &gdc;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(gdc, sub.base + 1);
  EXPECT_EQ(res_.recvMem->tail, 0u);
}

TEST_F(NetRecvProgressMicrotest, Done_GpuConsumedStep_ReleasesMultiRecvAndEndsOp) {
  bool deleted = false;
  auto* ring = new FakeRingAlgo(1);
  ring->deleted = &deleted;
  ncclProxySubArgs& sub = AddSub(1);
  sub.ringAlgo = ring;
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));
  void* request = sub.recvRequestsCache[0];
  res_.sendMem->head = sub.base + 1;  // the GPU is done with the step

  for (int i = 0; i < 4 && args_->state != ncclProxyOpNone; i++) ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.done, 1u);
  ASSERT_EQ(net_.consumed.size(), 1u);
  EXPECT_EQ(net_.consumed[0].first, 1);
  EXPECT_EQ(net_.consumed[0].second, request);
  EXPECT_EQ(sub.recvRequestsCache[0], nullptr);
  EXPECT_EQ(args_->done, 1);
  EXPECT_EQ(args_->state, ncclProxyOpNone);
  EXPECT_TRUE(deleted);
  EXPECT_EQ(sub.ringAlgo, nullptr);
}

TEST_F(NetRecvProgressMicrotest, Done_GpuNotDoneWithStep_KeepsIt) {
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));
  res_.sendMem->head = sub.base;  // the GPU has not consumed the step

  for (int i = 0; i < 4; i++) ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.done, 0u);
  EXPECT_NE(args_->state, ncclProxyOpNone);
  EXPECT_TRUE(net_.consumed.empty());
}

TEST_F(NetRecvProgressMicrotest, Done_PluginWithoutConsumedHook_StillCompletes) {
  vtable_.irecvConsumed = nullptr;
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));
  ASSERT_EQ(Progress(), ncclSuccess);
  res_.sendMem->head = sub.base + 1;

  ASSERT_EQ(Progress(), ncclSuccess);

  EXPECT_EQ(sub.done, 1u);
  EXPECT_EQ(sub.recvRequestsCache[0], nullptr);
}

// NCCL #2389: an LL op whose receive completes late must not erase the rendezvous flag
// that the next registered op, landing on the same FIFO slot, has already published.
TEST_F(NetRecvProgressMicrotest, Receive_LateLlCompletion_KeepsNextRegisteredOpsFlag) {
  args_->protocol = NCCL_PROTO_LL;
  ncclProxySubArgs& ll = AddSub(1);
  net_.testDone = 0;
  ASSERT_EQ(Progress(), ncclSuccess);  // the LL op posts; its completion stays unpolled
  ASSERT_EQ(net_.irecvs.size(), 1u);

  // A registered op NCCL_STEPS steps later shares the LL op's slot.
  res_.step = ll.base + NCCL_STEPS;
  std::vector<uint8_t> user(256);
  FakeRingAlgo ring(2);
  ring.buff = user.data();
  ring.size = 256;
  auto reg = std::make_unique<ncclProxyArgs>();
  reg->state = ncclProxyOpReady;
  reg->protocol = NCCL_PROTO_SIMPLE;
  reg->sliceSteps = reg->chunkSteps = 1;
  reg->collAPI = ncclFuncRecv;
  reg->nPeers = reg->nChannels = 1;
  ncclProxySubArgs& regSub = reg->subs[reg->nsubs++];
  regSub.connection = &conn_;
  regSub.nsteps = 1;
  regSub.channelId = 1;
  regSub.reg = 1;
  regSub.ringAlgo = &ring;
  ASSERT_EQ(recvProxyProgress(&proxyState_, reg.get()), ncclSuccess);
  ASSERT_EQ(regSub.base % NCCL_STEPS, ll.base % NCCL_STEPS);
  EXPECT_EQ(net_.irecvs.size(), 1u);  // gated: the kernel has not started

  Fifo(regSub.base).size = 0;  // the kernel enters the registered op and publishes its flag
  net_.testDone = 1;
  ASSERT_EQ(Progress(), ncclSuccess);  // the proxy now polls the LL op's completion
  ASSERT_EQ(ll.received, 1u);
  EXPECT_EQ(Fifo(regSub.base).size, 0) << "the LL receive erased the registered op's flag";

  ASSERT_EQ(recvProxyProgress(&proxyState_, reg.get()), ncclSuccess);
  ASSERT_EQ(net_.irecvs.size(), 2u) << "the registered op never posts its receive: the ring hangs";
  EXPECT_EQ(net_.irecvs[1].data[0], user.data());
  EXPECT_EQ(Fifo(regSub.base).size, -1) << "the reg gate left the kernel's flag set after posting";
}

TEST_F(NetRecvProgressMicrotest, TestFails_ReturnsError) {
  AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  net_.testResult = ncclRemoteError;

  EXPECT_EQ(Progress(), ncclRemoteError);
}

TEST_F(NetRecvProgressMicrotest, FlushFails_ReturnsError) {
  NeedGdrFlush();
  net_.testSizes = {64};
  AddSub(1);
  ASSERT_EQ(Progress(), ncclSuccess);
  net_.iflushResult = ncclSystemError;

  EXPECT_EQ(Progress(), ncclSystemError);
}

TEST_F(NetRecvProgressMicrotest, ConsumedNotificationFails_ReturnsError) {
  ncclProxySubArgs& sub = AddSub(1);
  ASSERT_NO_FATAL_FAILURE(PostAndReceive(64));
  ASSERT_EQ(Progress(), ncclSuccess);
  res_.sendMem->head = sub.base + 1;
  net_.consumedResult = ncclInternalError;

  EXPECT_EQ(Progress(), ncclInternalError);
}

// ---------------------------------------------------------------------------
// Receive-side PXN (RCCL_PXN_RECV): what an alltoall over the network asks of the NET transport
// ---------------------------------------------------------------------------
//
// An alltoall is a set of P2P receives (no graph, shared buffers). A rank whose GPU is not next to the NIC
// of a channel stages those receives on the GPU that is: from its own proxy (RCCL_PXN_RECV=1) or through
// the proxy of the rank that owns that GPU (RCCL_PXN_RECV=2). The suites below follow one such receive
// connection: the decision (recvSetup), the proxy side (recvProxySetup, recvProxyConnect, recvProxyFree,
// recvProxyRegBuffer) and the client side (recvConnect, recvFree).

// --- The decision: recvSetup

// Ranks 0, 1, 2 share this host and see every GPU of it (device index = rank); rank 3 is the peer on
// another host. This rank is 1; rank 0 owns the GPU next to the NIC.
class NetRecvPxnSetupMicrotest : public NetSetupMicrotest {
 protected:
  static constexpr int kRelayRank = 0;
  static constexpr uint64_t kThisHost = 0x11, kOtherHost = 0x22;

  int relayRank_ = kRelayRank;  // what rcclTopoGetRecvPxnRank reports
  int relayCalls_ = 0;
  ncclTopoGdrMode gdrOf_[kRanks];  // what ncclTopoCheckGdr reports per rank
  std::vector<int> gdrAsked_;
  int usable_ = 1, usableCalls_ = 0;  // rcclTopoRecvGdrUsable
  int localRankToRank_[3] = {0, 2, 1};  // local rank 2 is this rank, as NetClientMicrotestBase has it
  std::vector<ncclProxyOps> proxyOps_ = std::vector<ncclProxyOps>(16);  // by top-parent rank
  ncclProxyOpsPool* attachedPool_ = reinterpret_cast<ncclProxyOpsPool*>(0x1000);
  std::vector<std::string> devBus_ = {"0001:04:00.0", "0001:04:00.1", "0002:04:00.0", "0002:04:00.1"};
  std::vector<std::string> devName_ = {"AMD Instinct", "AMD Instinct", "AMD Instinct", "AMD Instinct"};
  int deviceCountCalls_ = 0;
  int hdpDev_ = -1, hdpCalls_ = 0;
  std::vector<std::string> log_;
  std::vector<std::string> warnings_;  // the lines of log_ that are warnings: they report a failed call
  std::vector<std::string> notices_;   // the lines of log_ that are notices (ATTN): no call failed
  uint32_t savedLevelMask_ = 0;

  static int64_t BusId(const std::string& text) {
    int64_t id = 0;
    EXPECT_EQ(busIdToInt64(text.c_str(), &id), ncclSuccess);
    return id;
  }

  void SetUp() override {
    NetSetupMicrotest::SetUp();
    comm_.cudaDev = kMyRank;
    comm_.localRanks = 3;
    comm_.localRankToRank = localRankToRank_;
    comm_.proxyState = &proxyState_;
    comm_.ncclNetVer = 11;
    comm_.pxnRecvUsed = true;  // a rank reported during init that it may relay P2P receives
    proxyState_.proxyOps = proxyOps_.data();
    for (int r = 0; r < kRanks; r++) {
      peerInfo_[r].cudaDev = r;
      peerInfo_[r].hostHash = r == kPeerRank ? kOtherHost : kThisHost;
      peerInfo_[r].busId = BusId(devBus_[r]);
      gdrOf_[r] = ncclTopoGdrModeDefault;
    }
    g_deviceCount = 4;
    g_hipGetDeviceCount = [this](int* count) {
      ++deviceCountCalls_;
      *count = g_deviceCount;
      return hipSuccess;
    };
    g_hipDeviceGetPCIBusId = [this](char* out, int len, int dev) {
      snprintf(out, len, "%s", devBus_[dev].c_str());
      return hipSuccess;
    };
    g_hipGetDeviceProperties = [this](hipDeviceProp_t* prop, int dev) {
      *prop = hipDeviceProp_t{};
      snprintf(prop->name, sizeof(prop->name), "%s", devName_[dev].c_str());
      return hipSuccess;
    };
    g_hipDeviceGetAttribute = [this](int* v, hipDeviceAttribute_t attr, int dev) {
      *v = 0;
      if (attr == hipDeviceAttributeHdpMemFlushCntl) {
        ++hdpCalls_;
        hdpDev_ = dev;
        *v = 0x4000 + dev;
      }
      return hipSuccess;
    };
    g_rcclTopoGetRecvPxnRank = [this](ncclComm* comm, int rank, int64_t netId, int* relay) {
      ++relayCalls_;
      EXPECT_EQ(comm, &comm_);
      EXPECT_EQ(rank, kMyRank);
      EXPECT_EQ(netId, 0x77);
      *relay = relayRank_;
      return ncclSuccess;
    };
    g_ncclTopoCheckGdr = [this](ncclTopoSystem*, int rank, int64_t netId, int read, ncclTopoGdrMode* mode) {
      EXPECT_EQ(netId, 0x77);
      EXPECT_EQ(read, 0);
      gdrAsked_.push_back(rank);
      *mode = gdrOf_[rank];
      return ncclSuccess;
    };
    g_rcclTopoRecvGdrUsable = [this](ncclTopoSystem* topo, int rank, int64_t netId, int* usable) {
      ++usableCalls_;
      EXPECT_EQ(topo, topo_.get());
      EXPECT_EQ(rank, kMyRank);
      EXPECT_EQ(netId, 0x77);
      *usable = usable_;
      return ncclSuccess;
    };
    g_ncclDebugLog = [this](ncclDebugLogLevel level, unsigned long, const char*, int, const char* msg) {
      log_.push_back(msg);
      if (level == NCCL_LOG_WARN) warnings_.push_back(msg);
      if (level == NCCL_LOG_ATTN) notices_.push_back(msg);
    };
    savedLevelMask_ = ncclDebugLevelMask;
    ncclDebugLevelMask = NCCL_DEBUG_LEVEL_MASK_UNINITIALIZED;  // every INFO reaches the hook
  }

  void TearDown() override {
    ncclDebugLevelMask = savedLevelMask_;
    NetSetupMicrotest::TearDown();
  }

  void AttachRelayProxy(int rank = kRelayRank) { proxyOps_[topParentRanks_[rank]].pool = attachedPool_; }

  // One P2P receive connection of an alltoall (connection index 1) or one ring receive.
  ncclResult_t Recv(bool p2p = true, int connIndex = 1) {
    conn_ = {};
    req_ = {};
    connectProxyRank_ = -1;
    log_.clear();
    warnings_.clear();
    notices_.clear();
    gdrAsked_.clear();
    return RecvSetup(p2p ? nullptr : &graph_, connIndex);
  }

  bool Logged(const char* needle) {
    for (const auto& line : log_) {
      if (line.find(needle) != std::string::npos) return true;
    }
    return false;
  }

  // The request and the connection of a receive that is not relayed.
  void ExpectNotRelayed() {
    EXPECT_EQ(req_.pxnDev, -1);
    EXPECT_EQ(req_.pxnTpLocalRank, -1);
    EXPECT_EQ(req_.pxnRemote, 0);
    EXPECT_EQ(connectProxyRank_, kMyRank);
    EXPECT_EQ(connectSend_, 0);
    EXPECT_FALSE(Logged("PXNRECV"));
  }
};

TEST_F(NetRecvPxnSetupMicrotest, Off_NothingAsksForARelay) {
  for (bool p2p : {true, false}) {
    SCOPED_TRACE(p2p);
    ASSERT_EQ(Recv(p2p), ncclSuccess);

    ExpectNotRelayed();
    EXPECT_EQ(relayCalls_, 0);
    EXPECT_EQ(deviceCountCalls_, 0);
    EXPECT_EQ(gdrAsked_, std::vector<int>{kMyRank});
    EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDefault);
    EXPECT_EQ(hdpDev_, kMyRank);
    EXPECT_EQ(req_.sameDevice, 1);
    EXPECT_TRUE(Logged("[receive] via NET/FakeNet/1/GDRDMA"));
  }
}

// Send-side PXN makes the topology name the GPU next to the NIC. With the switch off, the receive still
// goes to the own proxy and the own GPU, as it always did.
TEST_F(NetRecvPxnSetupMicrotest, Off_RelayNamedByTheTopologyIsNotUsed) {
  proxyRank_ = kRelayRank;
  AttachRelayProxy();

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(relayCalls_, 0);
  EXPECT_EQ(deviceCountCalls_, 0);
  EXPECT_EQ(hdpDev_, kMyRank);
}

// --- Ring and tree receives: the relay is the one send-side PXN names for the NIC of the graph

TEST_F(NetRecvPxnSetupMicrotest, RingAndTreeReceives_NeverPickARelayThemselves) {
  for (int value : {1, 2}) {
    SCOPED_TRACE(value);
    ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));
    AttachRelayProxy();

    ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);

    ExpectNotRelayed();
    EXPECT_EQ(relayCalls_, 0);
    EXPECT_EQ(req_.isP2p, 0);
  }
}

TEST_F(NetRecvPxnSetupMicrotest, RingReceive_RelayNamedByTheTopology_StagesOnItsGpu) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  proxyRank_ = kRelayRank;  // send-side PXN routes the ring through the GPU next to the NIC

  ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);

  EXPECT_EQ(relayCalls_, 0);  // the graph decides, not the receive side
  EXPECT_EQ(req_.pxnDev, 0);
  EXPECT_EQ(req_.pxnTpLocalRank, topParentLocalRanks_[0]);
  EXPECT_EQ(req_.pxnRemote, 0);
  EXPECT_EQ(connectProxyRank_, kMyRank);
  EXPECT_EQ(req_.isP2p, 0);
  EXPECT_EQ(req_.shared, 0);
  EXPECT_EQ(req_.sameDevice, 0);
  EXPECT_EQ(hdpDev_, 0);
  EXPECT_EQ(usableCalls_, 0);
  EXPECT_TRUE(Logged("Channel 02/0 : 3[0] -> 1[0] [receive] via NET/FakeNet/1(0)/PXNRECV/GDRDMA"));
  EXPECT_FALSE(Logged("PXNRECV/proxy"));
}

TEST_F(NetRecvPxnSetupMicrotest, RingReceive_RelayNamedByTheTopology_GoesThroughItsProxy) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  AttachRelayProxy();
  proxyRank_ = kRelayRank;
  connectSameProcess_ = 0;

  ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);

  EXPECT_EQ(relayCalls_, 0);
  EXPECT_EQ(req_.pxnRemote, 1);
  EXPECT_EQ(req_.pxnDev, -1);
  EXPECT_EQ(connectProxyRank_, kRelayRank);
  EXPECT_EQ(connectSend_, 0);
  EXPECT_EQ(req_.isP2p, 0);
  EXPECT_EQ(req_.shared, 0);
  EXPECT_EQ(hdpCalls_, 0);
  EXPECT_EQ(usableCalls_, 0);
  EXPECT_EQ(comm_.pxnRecvFallbacks, 0);
  EXPECT_TRUE(Logged("Channel 02/0 : 3[0] -> 1[0] [receive] via NET/FakeNet/1(0)/PXNRECV/proxy/GDRDMA"));
}

// The agreement of the ranks (comm->pxnRecvUsed) is about the user buffers of P2P transfers; a ring or
// tree receive is relayed without it.
TEST_F(NetRecvPxnSetupMicrotest, RingReceive_RelayedWhateverTheRanksAgreedOnForP2p) {
  comm_.pxnRecvUsed = false;
  proxyRank_ = kRelayRank;
  AttachRelayProxy();
  {
    ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
    ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);
    EXPECT_EQ(req_.pxnDev, 0);
  }
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);
  EXPECT_EQ(req_.pxnRemote, 1);
}

// --- P2P receives: only relayed when the ranks agreed on it during init

// No rank reported a receive it may relay, so the senders register their user buffers. A receive that
// was relayed all the same would not match them: it stays on the own proxy and the own GPU.
TEST_F(NetRecvPxnSetupMicrotest, P2pReceive_NoRankAgreedToRelay_ReceivesItself) {
  comm_.pxnRecvUsed = false;
  AttachRelayProxy();
  for (int value : {1, 2}) {
    for (int named : {kMyRank, kRelayRank}) {  // the relay the topology names (send-side PXN), if any
      SCOPED_TRACE(testing::Message() << "RCCL_PXN_RECV=" << value << " topology names " << named);
      ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));
      proxyRank_ = named;
      usableCalls_ = 0;

      ASSERT_EQ(Recv(), ncclSuccess);

      ExpectNotRelayed();
      EXPECT_EQ(relayCalls_, 0);
      EXPECT_EQ(deviceCountCalls_, 0);
      EXPECT_EQ(gdrAsked_, std::vector<int>{kMyRank});
      EXPECT_EQ(hdpDev_, kMyRank);
      EXPECT_EQ(usableCalls_, 1);  // the own GPU takes the write: the guard still follows the switch
      EXPECT_EQ(comm_.pxnRecvFallbacks, 0);
      EXPECT_TRUE(warnings_.empty());
      EXPECT_TRUE(notices_.empty());
    }
  }
}

TEST_F(NetRecvPxnSetupMicrotest, RankNextToItsNic_ReceivesItself) {
  relayRank_ = kMyRank;
  for (int value : {1, 2}) {
    SCOPED_TRACE(value);
    ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));
    relayCalls_ = 0;

    ASSERT_EQ(Recv(), ncclSuccess);

    ExpectNotRelayed();
    EXPECT_EQ(relayCalls_, 1);
    EXPECT_EQ(gdrAsked_, std::vector<int>{kMyRank});  // no second answer needed
    EXPECT_EQ(deviceCountCalls_, 0);
    EXPECT_EQ(usableCalls_, value);  // the own GPU takes the write, so the guard is asked
  }
}

// --- RCCL_IB_GDR_FLUSH_FLAG: only a receive that is not relayed waits on the flag

// The flag page sits on the GPU the NIC writes into. A relayed receive would poll it from another GPU,
// also when the proxy that serves it runs in this process, so it keeps the RDMA read flush of the proxy.
TEST_F(NetRecvPxnSetupMicrotest, GdrFlushFlag_RelayedReceiveDoesNotWaitOnTheFlag) {
  comm_.ibGdrFlushFlag = true;
  AttachRelayProxy();
  for (int value : {1, 2}) {
    for (bool p2p : {true, false}) {
      for (int sameProcess : {1, 0}) {  // value 2: the relay rank runs in this process or in another one
        if (value == 1 && !sameProcess) continue;  // value 1 is always served by the own proxy
        SCOPED_TRACE(testing::Message() << "RCCL_PXN_RECV=" << value << " p2p " << p2p << " same process "
                                        << sameProcess);
        ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));
        proxyRank_ = p2p ? kMyRank : kRelayRank;  // a ring receive is relayed where the topology names a relay
        connectSameProcess_ = sameProcess;

        ASSERT_EQ(Recv(p2p, p2p ? 1 : 0), ncclSuccess);

        EXPECT_EQ(req_.pxnDev, value == 1 ? 0 : -1);
        EXPECT_EQ(req_.pxnRemote, value == 2 ? 1 : 0);
        EXPECT_EQ(req_.gdrFlushFlag, 0);
      }
    }
  }
}

TEST_F(NetRecvPxnSetupMicrotest, GdrFlushFlag_ReceiveThatIsNotRelayedKeepsTheFlag) {
  comm_.ibGdrFlushFlag = true;
  for (int value : {0, 1, 2}) {
    SCOPED_TRACE(value);
    ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));

    relayRank_ = kMyRank;  // this rank is next to its NIC
    ASSERT_EQ(Recv(), ncclSuccess);
    ExpectNotRelayed();
    EXPECT_EQ(req_.gdrFlushFlag, 1);

    relayRank_ = kRelayRank;  // value 2 names a relay whose proxy was not attached: the own proxy receives
    if (value == 2) {
      ASSERT_EQ(Recv(), ncclSuccess);
      EXPECT_EQ(req_.pxnRemote, 0);
      EXPECT_EQ(req_.pxnDev, -1);
      EXPECT_EQ(req_.gdrFlushFlag, 1);
    }
  }

  comm_.ibGdrFlushFlag = false;  // the communicator does not use the flag
  relayRank_ = kMyRank;
  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.gdrFlushFlag, 0);
}

// --- RCCL_PXN_RECV=1: the own proxy stages on the GPU next to the NIC

TEST_F(NetRecvPxnSetupMicrotest, Local_P2pReceiveStagesOnTheGpuNextToTheNic) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  gdrOf_[kMyRank] = ncclTopoGdrModeDisable;  // this GPU reaches the NIC through the CPU
  gdrOf_[kRelayRank] = ncclTopoGdrModePci;
  comm_.ibGdrFlushFlag = true;

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(relayCalls_, 1);
  EXPECT_EQ(gdrAsked_, (std::vector<int>{kMyRank, kRelayRank}));
  EXPECT_EQ(req_.pxnDev, 0);
  EXPECT_EQ(req_.pxnTpLocalRank, topParentLocalRanks_[0]);  // rank 0 is local rank 0
  EXPECT_EQ(req_.pxnRemote, 0);
  EXPECT_EQ(connectProxyRank_, kMyRank);  // still the proxy of this process
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModePci);  // the answer of the GPU the NIC writes into
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_EQ(ConnectInfoInt(sizeof(ncclNetHandle_t)), (int)ncclTopoGdrModePci);
  EXPECT_EQ(req_.sameDevice, 0);
  EXPECT_EQ(req_.shared, 1);
  EXPECT_EQ(req_.isP2p, 1);
  EXPECT_EQ(req_.gdrFlushFlag, 0);  // the flag would live on the staging GPU: the proxy flushes instead
  EXPECT_EQ(req_.tpLocalRank, topParentLocalRanks_[comm_.localRank]);
  EXPECT_EQ(usableCalls_, 0);  // the relay GPU takes the write
  EXPECT_TRUE(Logged("3[0] -> 1[0] [receive] via NET/FakeNet/1(0)/PXNRECV/GDRDMA(PCI)/Shared"));
  EXPECT_FALSE(Logged("PXNRECV/proxy"));
}

TEST_F(NetRecvPxnSetupMicrotest, Local_FlushConcernsTheStagingGpu) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  int flushRank = -1;
  ScopedHook flush(g_ncclTopoNeedFlush, [&](ncclComm*, int64_t, int, int rank, bool, ncclTopoFlushType* f) {
    flushRank = rank;
    *f = ncclTopoFlushAlways;
    return ncclSuccess;
  });

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(hdpCalls_, 1);
  EXPECT_EQ(hdpDev_, 0);  // the register of the GPU the NIC writes into
  EXPECT_EQ(req_.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x4000));
  EXPECT_EQ(conn_.conn.curr_hdp_reg, reinterpret_cast<uint32_t*>(0x4000));
  EXPECT_EQ(flushRank, kMyRank);
  EXPECT_EQ(req_.needFlush, ncclTopoFlushAlways);
}

TEST_F(NetRecvPxnSetupMicrotest, Local_RelayNamedByTheTopologyIsUsed) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  proxyRank_ = kRelayRank;  // send-side PXN is on

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(relayCalls_, 0);
  EXPECT_EQ(gdrAsked_, std::vector<int>{kMyRank});  // through PXN the topology answers for the relay
  EXPECT_EQ(req_.pxnDev, 0);
  EXPECT_EQ(req_.pxnTpLocalRank, topParentLocalRanks_[0]);
  EXPECT_EQ(connectProxyRank_, kMyRank);
  EXPECT_EQ(usableCalls_, 0);
  EXPECT_TRUE(Logged("(0)/PXNRECV/GDRDMA"));
}

TEST_F(NetRecvPxnSetupMicrotest, Local_EachChannelFollowsItsOwnRelay) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));

  relayRank_ = 0;
  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.pxnDev, 0);
  EXPECT_EQ(req_.pxnTpLocalRank, topParentLocalRanks_[0]);

  relayRank_ = 2;  // rank 2 is local rank 1
  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.pxnDev, 2);
  EXPECT_EQ(req_.pxnTpLocalRank, topParentLocalRanks_[1]);
  EXPECT_TRUE(Logged("(2)/PXNRECV"));
}

TEST_F(NetRecvPxnSetupMicrotest, Local_RelayWithoutGdr_NotUsed) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  gdrOf_[kRelayRank] = ncclTopoGdrModeDisable;

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(deviceCountCalls_, 0);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDefault);  // the answer of the own GPU stands
  EXPECT_EQ(hdpDev_, kMyRank);
}

TEST_F(NetRecvPxnSetupMicrotest, Local_RelayGpuNotVisible_ReceivesItselfAndSaysSo) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  gdrOf_[kMyRank] = ncclTopoGdrModeDisable;
  devBus_[0] = "0009:04:00.0";  // the process was not given the GPU of rank 0

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDisable);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_TRUE(Logged("Channel 02/1 : receive-side PXN through rank 0 not used, its GPU is not visible"));
}

TEST_F(NetRecvPxnSetupMicrotest, Local_RelayOnAnotherHostOrNotALocalRank_NotUsed) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));

  peerInfo_[kRelayRank].hostHash = kOtherHost;
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  EXPECT_EQ(deviceCountCalls_, 0);
  EXPECT_TRUE(Logged("not visible in this process"));

  peerInfo_[kRelayRank].hostHash = kThisHost;
  localRankToRank_[0] = 3;  // the local rank table does not know the relay
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  EXPECT_EQ(deviceCountCalls_, 0);
}

// Two ranks on one GPU: the relay is the device this rank already runs on.
TEST_F(NetRecvPxnSetupMicrotest, Local_RelayOnTheGpuOfThisRank_NothingToRelay) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  peerInfo_[kRelayRank].busId = peerInfo_[kMyRank].busId;

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_FALSE(Logged("not visible"));
  EXPECT_EQ(usableCalls_, 1);
}

// Device names that carry a partition index: the partitions of one GPU share the bus id.
TEST_F(NetRecvPxnSetupMicrotest, Local_PartitionIndexInTheDeviceNameSelectsTheDevice) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  devBus_ = {"0001:04:00.0", "0001:04:00.0", "0001:04:00.0", "0002:04:00.0"};
  devName_ = {"AMD Instinct MLOPart2", "AMD Instinct MLOPart1", "AMD Instinct MLOPart0", "AMD Instinct"};
  peerInfo_[kRelayRank].busId = BusId(devBus_[0]);
  peerInfo_[kRelayRank].mloPart = 0;

  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.pxnDev, 2);

  peerInfo_[kRelayRank].mloPart = 2;
  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.pxnDev, 0);

  peerInfo_[kRelayRank].mloPart = 1;  // the device of this rank
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();

  peerInfo_[kRelayRank].mloPart = 3;  // no such partition here
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  EXPECT_TRUE(Logged("not visible"));
}

// --- RCCL_PXN_RECV=2: the proxy of the rank next to the NIC receives

TEST_F(NetRecvPxnSetupMicrotest, Remote_P2pReceiveGoesThroughTheProxyOfTheRelayRank) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  AttachRelayProxy();
  gdrOf_[kMyRank] = ncclTopoGdrModeDisable;
  comm_.ibGdrFlushFlag = true;
  connectSameProcess_ = 0;
  ScopedHook flush(g_ncclTopoNeedFlush, [](ncclComm*, int64_t, int, int, bool, ncclTopoFlushType* f) {
    *f = ncclTopoFlushAlways;
    return ncclSuccess;
  });

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(relayCalls_, 1);
  EXPECT_EQ(gdrAsked_, (std::vector<int>{kMyRank, kRelayRank}));
  EXPECT_EQ(req_.pxnRemote, 1);
  EXPECT_EQ(req_.pxnDev, -1);
  EXPECT_EQ(req_.pxnTpLocalRank, -1);
  EXPECT_EQ(deviceCountCalls_, 0);  // the relay GPU need not be visible here
  EXPECT_EQ(connectProxyRank_, kRelayRank);
  EXPECT_EQ(connectSend_, 0);
  EXPECT_EQ(connectTransport_, TRANSPORT_NET);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDefault);
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_EQ(req_.needFlush, ncclTopoFlushAlways);
  EXPECT_EQ(hdpCalls_, 0);  // the register address only means something in the proxy
  EXPECT_EQ(req_.curr_hdp_reg, nullptr);
  EXPECT_EQ(conn_.conn.curr_hdp_reg, nullptr);
  EXPECT_EQ(req_.gdrFlushFlag, 0);  // no flag to wait on across processes
  EXPECT_EQ(req_.sameDevice, 0);
  EXPECT_EQ(req_.tpLocalRank, topParentLocalRanks_[comm_.localRank]);  // the proxy keys this client by it
  EXPECT_EQ(req_.tpRank, topParentRanks_[kMyRank]);
  EXPECT_EQ(usableCalls_, 0);
  EXPECT_EQ(callResp_, &connectInfo_);  // the listen handle of the relay proxy goes to the sender
  EXPECT_TRUE(Logged("3[0] -> 1[0] [receive] via NET/FakeNet/1(0)/PXNRECV/proxy/GDRDMA/Shared"));
}

TEST_F(NetRecvPxnSetupMicrotest, Remote_RelayNamedByTheTopologyIsUsed) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  AttachRelayProxy();
  proxyRank_ = kRelayRank;

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(relayCalls_, 0);
  EXPECT_EQ(req_.pxnRemote, 1);
  EXPECT_EQ(connectProxyRank_, kRelayRank);
}

TEST_F(NetRecvPxnSetupMicrotest, Remote_ProxyNotAttachedDuringInit_ReceivesItselfAndSaysSo) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  AttachRelayProxy(2);  // another rank's proxy is of no use

  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  EXPECT_TRUE(Logged("Channel 02/1 : receive-side PXN through rank 0 not used, its proxy was not attached"));
  EXPECT_EQ(hdpDev_, kMyRank);
  EXPECT_EQ(usableCalls_, 1);
  // A notice, once per communicator: the receive succeeds, so nothing is recorded as the last error.
  ASSERT_EQ(notices_.size(), 1u);
  EXPECT_NE(notices_[0].find("RCCL_PXN_RECV=2: rank 1 receives without the relay of rank 0"), std::string::npos);
  EXPECT_TRUE(warnings_.empty());
  EXPECT_EQ(comm_.pxnRecvFallbacks, 1);

  proxyState_.proxyOps = nullptr;  // no proxy connection was ever made
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  EXPECT_TRUE(Logged("its proxy was not attached"));
  EXPECT_TRUE(notices_.empty());
  EXPECT_TRUE(warnings_.empty());
  EXPECT_EQ(comm_.pxnRecvFallbacks, 2);
}

// A ring receive whose relay was not attached falls back the same way.
TEST_F(NetRecvPxnSetupMicrotest, Remote_RingRelayNotAttachedDuringInit_ReceivesItselfAndSaysSo) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  proxyRank_ = kRelayRank;

  ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_TRUE(Logged("Channel 02/0 : receive-side PXN through rank 0 not used, its proxy was not attached"));
  EXPECT_EQ(notices_.size(), 1u);
  EXPECT_TRUE(warnings_.empty());
  EXPECT_EQ(comm_.pxnRecvFallbacks, 1);
}

TEST_F(NetRecvPxnSetupMicrotest, Remote_EachMissingPreconditionKeepsTheOwnProxy) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 2}}));
  AttachRelayProxy();
  ASSERT_EQ(Recv(), ncclSuccess);
  ASSERT_EQ(req_.pxnRemote, 1);

  gdrOf_[kRelayRank] = ncclTopoGdrModeDisable;  // a remote proxy only hands out device memory
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  gdrOf_[kRelayRank] = ncclTopoGdrModeDefault;

  peerInfo_[kRelayRank].hostHash = kOtherHost;
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  peerInfo_[kRelayRank].hostHash = kThisHost;

  comm_.ncclNetVer = 4;  // no non-blocking accept
  ASSERT_EQ(Recv(), ncclSuccess);
  ExpectNotRelayed();
  comm_.ncclNetVer = 11;

  ASSERT_EQ(Recv(), ncclSuccess);
  EXPECT_EQ(req_.pxnRemote, 1);
}

// --- A receive that is not relayed writes into the own GPU

// Library defaults: the guard is not asked, the GDR answer of the topology stands as it always did.
TEST_F(NetRecvPxnSetupMicrotest, NotRelayed_Defaults_GuardIsNotAsked) {
  usable_ = 0;

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(usableCalls_, 0);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDefault);
  EXPECT_TRUE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_FALSE(Logged("receive without GPU Direct RDMA"));
}

// Unset, the guard follows RCCL_PXN_RECV. Set, it is on or off whatever RCCL_PXN_RECV says.
TEST_F(NetRecvPxnSetupMicrotest, NotRelayed_GuardFollowsTheSwitchUnlessItIsSet) {
  relayRank_ = kMyRank;  // nothing to relay, whatever the switch says
  usable_ = 0;
  constexpr int kUnset = -2;
  for (int value : {0, 1, 2}) {
    for (int guard : {kUnset, 0, 1}) {
      SCOPED_TRACE(testing::Message() << "RCCL_PXN_RECV=" << value << " guard " << guard);
      ScopedHook param(g_loadParam, [value, guard](const char* env, int64_t deft) -> int64_t {
        if (std::string(env) == "RCCL_PXN_RECV") return value;
        if (std::string(env) == "RCCL_PXN_RECV_GDR_GUARD" && guard != kUnset) return guard;
        return deft;
      });
      usableCalls_ = 0;

      ASSERT_EQ(Recv(), ncclSuccess);

      bool on = guard == kUnset ? value != 0 : guard == 1;
      ExpectNotRelayed();
      EXPECT_EQ(usableCalls_, on ? 1 : 0);
      EXPECT_EQ(req_.useGdr, on ? ncclTopoGdrModeDisable : ncclTopoGdrModeDefault);
    }
  }
}

// One GPU and one NIC per PCI domain, send-side PXN on: the topology answers "GDR" for the relay GPU, but the NIC of
// another PCI domain cannot address this GPU.
TEST_F(NetRecvPxnSetupMicrotest, NotRelayed_NicCannotAddressTheOwnGpu_DropsGdrAndSaysSo) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV_GDR_GUARD", 1}}));
  usable_ = 0;
  ScopedHook flush(g_ncclTopoNeedFlush, [](ncclComm*, int64_t, int, int, bool, ncclTopoFlushType*) {
    return ncclInternalError;
  });

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(usableCalls_, 1);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDisable);
  EXPECT_FALSE(conn_.conn.flags & NCCL_DIRECT_NIC);
  EXPECT_EQ(ConnectInfoInt(sizeof(ncclNetHandle_t)), (int)ncclTopoGdrModeDisable);
  EXPECT_EQ(flush.calls, 0);
  EXPECT_EQ(hdpCalls_, 0);
  EXPECT_TRUE(comm_.useGdr);  // only the first connection of a channel decides for the communicator
  EXPECT_TRUE(Logged("Channel 02/1 : receive without GPU Direct RDMA, the NIC is in another PCI domain"));
  EXPECT_TRUE(Logged("[receive] via NET/FakeNet/1/Shared"));

  ASSERT_EQ(Recv(/*p2p=*/false, /*connIndex=*/0), ncclSuccess);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDisable);
  EXPECT_FALSE(comm_.useGdr);
}

TEST_F(NetRecvPxnSetupMicrotest, NotRelayed_WithoutGdr_GuardIsNotAsked) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV_GDR_GUARD", 1}}));
  gdrOf_[kMyRank] = ncclTopoGdrModeDisable;

  ASSERT_EQ(Recv(), ncclSuccess);

  EXPECT_EQ(usableCalls_, 0);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDisable);
}

// The relay could not be used (its GPU is not visible), so the own GPU takes the write after all.
TEST_F(NetRecvPxnSetupMicrotest, FallBackFromARelay_GuardJudgesTheOwnGpu) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  proxyRank_ = kRelayRank;
  devBus_[0] = "0009:04:00.0";
  usable_ = 0;

  ASSERT_EQ(Recv(), ncclSuccess);

  ExpectNotRelayed();
  EXPECT_EQ(usableCalls_, 1);
  EXPECT_EQ(req_.useGdr, ncclTopoGdrModeDisable);
}

TEST_F(NetRecvPxnSetupMicrotest, DependencyFails_ReturnsError) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  auto fails = [](auto...) { return ncclInternalError; };
  {
    ScopedHook hook(g_rcclTopoGetRecvPxnRank, fails);
    EXPECT_EQ(Recv(), ncclInternalError);
  }
  {
    ScopedHook hook(g_ncclTopoCheckGdr, [&](ncclTopoSystem*, int rank, int64_t, int, ncclTopoGdrMode* mode) {
      *mode = ncclTopoGdrModeDefault;
      return rank == kRelayRank ? ncclInternalError : ncclSuccess;
    });
    EXPECT_EQ(Recv(), ncclInternalError);
  }
  {
    ScopedHook hook(g_hipGetDeviceCount, [](int*) { return hipErrorInvalidValue; });
    EXPECT_EQ(Recv(), ncclUnhandledCudaError);
  }
  {
    ScopedHook hook(g_hipDeviceGetPCIBusId, [](char*, int, int) { return hipErrorInvalidDevice; });
    EXPECT_EQ(Recv(), ncclUnhandledCudaError);
  }
  {
    ScopedHook hook(g_hipGetDeviceProperties, [](hipDeviceProp_t*, int) { return hipErrorInvalidDevice; });
    EXPECT_EQ(Recv(), ncclUnhandledCudaError);
  }
  {
    relayRank_ = kMyRank;
    ScopedHook hook(g_rcclTopoRecvGdrUsable, fails);
    EXPECT_EQ(Recv(), ncclInternalError);
  }
  EXPECT_EQ(callType_, -1);  // no request ever reached a proxy
}

// --- rcclScopedDevice: the proxy thread borrows the staging GPU

class NetRecvPxnScopedDeviceMicrotest : public NetMicrotestBase {
 protected:
  std::vector<int> sets_;

  void SetUp() override {
    NetMicrotestBase::SetUp();
    g_currentDevice = 1;
    g_hipSetDevice = [this](int dev) {
      sets_.push_back(dev);
      g_currentDevice = dev;
      return hipSuccess;
    };
  }
};

TEST_F(NetRecvPxnScopedDeviceMicrotest, NoStagingDevice_TouchesNothing) {
  ScopedHook get(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
  {
    rcclScopedDevice scope;
    EXPECT_EQ(scope.enter(-1), ncclSuccess);
    scope.leave();
  }
  EXPECT_EQ(get.calls, 0);
  EXPECT_TRUE(sets_.empty());
}

TEST_F(NetRecvPxnScopedDeviceMicrotest, AlreadyOnTheDevice_NothingToRestore) {
  {
    rcclScopedDevice scope;
    EXPECT_EQ(scope.enter(1), ncclSuccess);
  }
  EXPECT_TRUE(sets_.empty());
  EXPECT_EQ(g_currentDevice, 1);
}

TEST_F(NetRecvPxnScopedDeviceMicrotest, OtherDevice_SwitchedAndRestoredOnce) {
  {
    rcclScopedDevice scope;
    ASSERT_EQ(scope.enter(3), ncclSuccess);
    EXPECT_EQ(g_currentDevice, 3);

    scope.leave();
    EXPECT_EQ(g_currentDevice, 1);
    scope.leave();
  }
  EXPECT_EQ(sets_, (std::vector<int>{3, 1}));
}

TEST_F(NetRecvPxnScopedDeviceMicrotest, LeavingTheScope_RestoresTheDevice) {
  {
    rcclScopedDevice scope;
    ASSERT_EQ(scope.enter(3), ncclSuccess);
  }
  EXPECT_EQ(g_currentDevice, 1);
  EXPECT_EQ(sets_, (std::vector<int>{3, 1}));
}

TEST_F(NetRecvPxnScopedDeviceMicrotest, DeviceCallFails_ReturnsErrorAndRestoresNothing) {
  {
    ScopedHook get(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
    rcclScopedDevice scope;
    EXPECT_EQ(scope.enter(3), ncclUnhandledCudaError);
  }
  EXPECT_TRUE(sets_.empty());
  {
    ScopedHook set(g_hipSetDevice, [](int) { return hipErrorInvalidDevice; });
    rcclScopedDevice scope;
    EXPECT_EQ(scope.enter(3), ncclUnhandledCudaError);
    EXPECT_EQ(set.calls, 1);
  }
  EXPECT_TRUE(sets_.empty());  // nothing was switched, so nothing is switched back
  EXPECT_EQ(g_currentDevice, 1);
}

// --- recvSharedComms: which table a shared receive comm lives in

class NetRecvPxnSharedCommsMicrotest : public NetAllocMicrotestBase {
 protected:
  void SetUp() override {
    NetAllocMicrotestBase::SetUp();
    proxyState_.tpLocalnRanks = 4;
    proxyState_.tpnRanks = 8;
  }

  ncclSharedNetComms* Comms(int netDev, int tpLocalRank, int remoteProxyRank, int pxnRemote) {
    recvNetResources r{};
    r.netDev = netDev;
    r.tpLocalRank = tpLocalRank;
    r.tpRemoteProxyRank = remoteProxyRank;
    r.pxnRemote = pxnRemote;
    ncclSharedNetComms* comms = nullptr;
    EXPECT_EQ(recvSharedComms(&proxyState_, &r, &comms), ncclSuccess);
    return comms;
  }
};

TEST_F(NetRecvPxnSharedCommsMicrotest, OwnReceives_OneTablePerNicKeyedByTheRemoteProxyRank) {
  ncclProxyProgressState& ps = proxyState_.progressState;

  ncclSharedNetComms* comms = Comms(/*netDev=*/2, /*tpLocalRank=*/1, /*remoteProxyRank=*/6, /*pxnRemote=*/0);

  ASSERT_NE(ps.netComms[2], nullptr);
  EXPECT_EQ(comms, ps.netComms[2] + 6);
  EXPECT_EQ(Comms(2, 3, 6, 0), comms);  // whatever the local rank says
  EXPECT_EQ(Comms(2, 1, 7, 0), ps.netComms[2] + 7);
  EXPECT_EQ(Comms(5, 1, 6, 0), ps.netComms[5] + 6);
  EXPECT_EQ(ps.pxnRecvComms[2], nullptr);
  EXPECT_EQ(ps.pxnRecvComms[5], nullptr);
}

// The senders open one connection per receiving rank, so receives served for other local ranks cannot
// share a comm with each other or with the receives of the proxy's own rank.
TEST_F(NetRecvPxnSharedCommsMicrotest, ReceivesServedForOtherRanks_OneTablePerClientRank) {
  ncclProxyProgressState& ps = proxyState_.progressState;

  ncclSharedNetComms* forRank2 = Comms(2, /*tpLocalRank=*/2, 6, /*pxnRemote=*/1);
  ncclSharedNetComms* forRank3 = Comms(2, 3, 6, 1);
  ncclSharedNetComms* own = Comms(2, 1, 6, 0);

  ASSERT_NE(ps.pxnRecvComms[2], nullptr);
  EXPECT_EQ(forRank2, ps.pxnRecvComms[2][2] + 6);
  EXPECT_EQ(forRank3, ps.pxnRecvComms[2][3] + 6);
  EXPECT_EQ(own, ps.netComms[2] + 6);
  EXPECT_NE(forRank2, forRank3);
  EXPECT_NE(forRank2, own);
  EXPECT_EQ(Comms(2, 2, 6, 1), forRank2);  // stable
  EXPECT_EQ(Comms(2, 2, 7, 1), forRank2 + 1);
  EXPECT_EQ(ps.pxnRecvComms[2][0], nullptr);  // tables appear on demand
  EXPECT_EQ(ps.pxnRecvComms[2][1], nullptr);
  EXPECT_EQ(ps.pxnRecvComms[5], nullptr);
}

// --- The proxy side: recvProxySetup

TEST_F(NetProxySetupMicrotest, RecvSetup_NotRelayed_PoolOfTheRequestingRank) {
  req_.pxnTpLocalRank = 99;  // means nothing without a staging device

  ASSERT_EQ(RecvSetup(), ncclSuccess);

  EXPECT_EQ(RecvRes()->pxnDev, -1);
  EXPECT_EQ(RecvRes()->pxnRemote, 0);
  EXPECT_EQ(RecvRes()->sharedPoolRank, 1);
}

TEST_F(NetProxySetupMicrotest, RecvSetup_LocalRelay_PoolOfTheRankThatOwnsTheStagingGpu) {
  ScopedHook attr(g_hipDeviceGetAttribute, [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; });
  uint32_t hdp = 0;
  req_.useGdr = ncclTopoGdrModeDefault;
  req_.curr_hdp_reg = &hdp;  // resolved by the client, which shares the address space
  req_.pxnDev = 3;
  req_.pxnTpLocalRank = 2;

  ASSERT_EQ(RecvSetup(), ncclSuccess);

  EXPECT_EQ(RecvRes()->pxnDev, 3);
  EXPECT_EQ(RecvRes()->pxnRemote, 0);
  EXPECT_EQ(RecvRes()->tpLocalRank, 1);
  EXPECT_EQ(RecvRes()->sharedPoolRank, 2);
  EXPECT_EQ(RecvRes()->curr_hdp_reg, &hdp);
  EXPECT_EQ(attr.calls, 0);
}

TEST_F(NetProxySetupMicrotest, RecvSetup_LocalRelayOwnerOutOfRange_Rejected) {
  req_.pxnDev = 3;
  for (int owner : {-1, 4, 1000}) {
    SCOPED_TRACE(owner);
    ResetConn();
    req_.pxnTpLocalRank = owner;
    EXPECT_EQ(RecvSetup(), ncclInvalidArgument);
    EXPECT_EQ(net_.listenCalls, 0);
  }
}

TEST_F(NetProxySetupMicrotest, RecvSetup_RemoteRelayWithGdr_ResolvesTheFlushRegisterOfItsOwnGpu) {
  proxyState_.cudaDev = 6;
  int hdpDev = -1;
  ScopedHook attr(g_hipDeviceGetAttribute, [&](int* v, hipDeviceAttribute_t a, int dev) {
    EXPECT_EQ(a, hipDeviceAttributeHdpMemFlushCntl);
    hdpDev = dev;
    *v = 0x6000;
    return hipSuccess;
  });
  req_.useGdr = ncclTopoGdrModeDefault;
  req_.pxnRemote = 1;
  req_.tpLocalRank = 2;  // the local rank of the client

  ASSERT_EQ(RecvSetup(), ncclSuccess);

  EXPECT_EQ(attr.calls, 1);
  EXPECT_EQ(hdpDev, 6);
  EXPECT_EQ(RecvRes()->curr_hdp_reg, reinterpret_cast<uint32_t*>(0x6000));
  EXPECT_EQ(RecvRes()->pxnRemote, 1);
  EXPECT_EQ(RecvRes()->pxnDev, -1);
  EXPECT_EQ(RecvRes()->sharedPoolRank, 2);  // one pool per client, on the GPU of this proxy
}

TEST_F(NetProxySetupMicrotest, RecvSetup_RemoteRelayWithoutGdr_LeavesTheFlushRegisterAlone) {
  ScopedHook attr(g_hipDeviceGetAttribute, [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; });
  req_.pxnRemote = 1;

  ASSERT_EQ(RecvSetup(), ncclSuccess);

  EXPECT_EQ(attr.calls, 0);
  EXPECT_EQ(RecvRes()->curr_hdp_reg, nullptr);
}

TEST_F(NetProxySetupMicrotest, RecvSetup_RemoteRelayFlushRegisterQueryFails_ReturnsError) {
  ScopedHook attr(g_hipDeviceGetAttribute, [](int*, hipDeviceAttribute_t, int) { return hipErrorInvalidValue; });
  req_.useGdr = ncclTopoGdrModeDefault;
  req_.pxnRemote = 1;

  EXPECT_EQ(RecvSetup(), ncclUnhandledCudaError);
  EXPECT_EQ(net_.listenCalls, 0);
}

// --- The proxy side: recvProxyConnect

// The proxy thread runs on device 1. Every allocation and every accept records the device it ran on.
class NetRecvPxnProxyConnectMicrotest : public NetRecvProxyConnectMicrotest {
 protected:
  static constexpr int kProxyDev = 1;
  static inline std::vector<int> acceptDevs_;
  std::vector<int> devAllocDevs_, hostAllocDevs_, shareableDevs_, sets_;
  std::vector<size_t> shareableSizes_;
  int shmAllocs_ = 0, shmCloses_ = 0, ipcFrees_ = 0;
  // The pooled side streams, one per device: streams created (and on which device) and destroyed, the references
  // on the pool of the allocating device at every device allocation, and what the rest of the process does
  // during such an allocation.
  static inline const hipStream_t kPooledStream = reinterpret_cast<hipStream_t>(0x51DE);
  int streamCreates_ = 0, streamDestroys_ = 0;
  std::vector<int> streamCreateDevs_;
  std::vector<uint64_t> streamRefsAtShareableAlloc_, streamRefsAtDevAlloc_;
  std::function<void()> duringShareableAlloc_, duringDevAlloc_;
  // The streams an allocation creates for itself when it finds no pooled one, the stream every device
  // allocation zeroes its buffer on, and what the rest of the process does when the next device allocation
  // starts, before it looks for a stream.
  static inline const hipStream_t kOwnStream = reinterpret_cast<hipStream_t>(0x0A11);
  int ownStreamCreates_ = 0, ownStreamDestroys_ = 0;
  std::vector<hipStream_t> zeroStreams_;
  std::function<void()> beforeDevAlloc_;

  // Every device has a bus id of its own (0000:<dev + 1>:00.0), so every device has a pool entry of its own.
  static int64_t BusIdOf(int dev) { return static_cast<int64_t>(dev + 1) << 12; }
  static uint64_t SideStreamRefs(int dev = kProxyDev) {
    auto it = sideStream.find(ncclSideStreamKey{BusIdOf(dev), /*priority=*/0});
    return it == sideStream.end() ? 0 : it->second.refCount;
  }

  static inline ncclResult_t (*fakeAccept_)(void*, void**, ncclNetDeviceHandle_t**) = nullptr;

  static ncclResult_t RecordingAccept(void* listenComm, void** comm, ncclNetDeviceHandle_t** devHandle) {
    acceptDevs_.push_back(g_currentDevice);
    return fakeAccept_(listenComm, comm, devHandle);
  }

  void SetUp() override {
    NetRecvProxyConnectMicrotest::SetUp();
    proxyState_.cudaDev = kProxyDev;
    g_currentDevice = kProxyDev;
    acceptDevs_.clear();
    fakeAccept_ = vtable_.accept;
    vtable_.accept = &RecordingAccept;
    g_hipSetDevice = [this](int dev) {
      sets_.push_back(dev);
      g_currentDevice = dev;
      return hipSuccess;
    };
    g_hipHostMalloc = [this](void** p, size_t n, unsigned) {
      ++hostAllocs_;
      hostAllocDevs_.push_back(g_currentDevice);
      *p = Alloc(n);
      return hipSuccess;
    };
    g_hipDeviceGetPCIBusId = [](char* busId, int len, int dev) {
      snprintf(busId, len, "0000:%02x:00.0", dev + 1);
      return hipSuccess;
    };
    g_hipExtMallocWithFlags = [this](void** p, size_t n, unsigned) {
      ++devAllocs_;
      devAllocDevs_.push_back(g_currentDevice);
      streamRefsAtDevAlloc_.push_back(SideStreamRefs(g_currentDevice));
      if (duringDevAlloc_) duringDevAlloc_();
      *p = Alloc(n);
      return hipSuccess;
    };
    g_ncclP2pAllocateShareableBuffer = [this](size_t n, int, ncclIpcDesc* desc, void** p, int, ncclMemManager*,
                                              ncclMemType_t, bool) {
      ++shareableAllocs_;
      shareableDevs_.push_back(g_currentDevice);
      shareableSizes_.push_back(n);
      streamRefsAtShareableAlloc_.push_back(SideStreamRefs(g_currentDevice));
      if (duringShareableAlloc_) duringShareableAlloc_();
      *p = Alloc(n);
      memset(desc, 0xAB, sizeof(*desc));
      return ncclSuccess;
    };
    // Only the pooled stream is created with a priority; an allocation without a pool uses a stream of its own.
    g_hipStreamCreateWithPriority = [this](hipStream_t* stream, unsigned, int) {
      ++streamCreates_;
      streamCreateDevs_.push_back(g_currentDevice);
      *stream = kPooledStream;
      return hipSuccess;
    };
    g_hipStreamDestroy = [this](hipStream_t stream) {
      if (stream == kPooledStream) ++streamDestroys_;
      if (stream == kOwnStream) ++ownStreamDestroys_;
      return hipSuccess;
    };
    g_hipStreamCreateWithFlags = [this](hipStream_t* stream, unsigned) {
      if (g_hipStreamCreateResult != hipSuccess) return g_hipStreamCreateResult;
      ++ownStreamCreates_;
      *stream = kOwnStream;
      return hipSuccess;
    };
    g_hipMemsetAsync = [this](void*, int, size_t, hipStream_t stream) {
      zeroStreams_.push_back(stream);
      return g_hipAsyncOpsResult;
    };
    // A device allocation swaps the capture mode first, then looks for the pooled stream.
    g_hipThreadExchangeStreamCaptureMode = [this](hipStreamCaptureMode*) {
      if (beforeDevAlloc_) std::exchange(beforeDevAlloc_, nullptr)();
      return g_hipAsyncOpsResult;
    };
    // The control block a proxy shares with a client in another process.
    g_shmAllocateShareableBuffer = [this](size_t n, bool, void*, void** h, void** d) {
      ++shmAllocs_;
      EXPECT_EQ(d, nullptr);
      *h = Alloc(n);
      memset(*h, 0xFF, n);
      return ncclSuccess;
    };
    g_shmIpcClose = [this](shmIpcDesc*) {
      ++shmCloses_;
      return ncclSuccess;
    };
    g_ncclP2pFreeShareableBuffer = [this](ncclIpcDesc*) {
      ++ipcFrees_;
      return ncclSuccess;
    };
  }

  // No connect may leave a reference on a side stream behind, on any device, nor keep the thread off the pool.
  void TearDown() override {
    EXPECT_TRUE(sideStream.empty());
    sideStream.clear();
    EXPECT_FALSE(sideStreamKeepOff);
    sideStreamKeepOff = false;
    NetRecvProxyConnectMicrotest::TearDown();
  }

  // RCCL_PXN_RECV=1: a receive of the proxy's own rank, staged on `pxnDev`, the GPU of local rank `owner`.
  recvNetResources* AddLocalRelay(int shared, int pxnDev = 3, int owner = 2) {
    recvNetResources* r = AddRecvConn(shared, /*useGdr=*/1, /*tpLocalRank=*/1);
    r->pxnDev = pxnDev;
    r->sharedPoolRank = owner;
    r->sameDevice = 0;
    return r;
  }

  // RCCL_PXN_RECV=2: a receive served for local rank `client`, which lives in another process, or in this one
  // on another GPU (`sameProcess`).
  recvNetResources* AddRemoteClient(int shared, int client = 2, int sameProcess = 0) {
    recvNetResources* r = AddRecvConn(shared, /*useGdr=*/1, client);
    conns_.back().sameProcess = sameProcess;
    r->pxnRemote = 1;
    r->sameDevice = 0;
    return r;
  }

  ncclProxyPeer* Peer(int localRank) {
    ncclProxyPeer** peers = proxyState_.progressState.localPeers;
    return peers ? peers[localRank] : nullptr;
  }
  static bool AllBytes(const void* p, size_t n, unsigned char value) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; i++) {
      if (b[i] != value) return false;
    }
    return true;
  }
};

TEST_F(NetRecvPxnProxyConnectMicrotest, NotRelayed_NeverLeavesTheDeviceOfTheProxy) {
  AddRecvConn(/*shared=*/1, /*useGdr=*/1);
  AddRecvConn(0, 1);

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_TRUE(sets_.empty());
  EXPECT_EQ(devAllocDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(acceptDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(resp_.cudaDev, kProxyDev);
  ASSERT_NE(Peer(1), nullptr);
  EXPECT_EQ(conns_[0].proxyAppendPtr, Peer(1)->recv.proxyAppend + 3);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_DedicatedBankOnTheStagingGpu_ControlBlockOnTheOwnGpu) {
  recvNetResources* r = AddLocalRelay(/*shared=*/0);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(acceptDevs_, std::vector<int>{3});  // what accept() allocates for the flush goes there too
  EXPECT_EQ(devAllocDevs_, std::vector<int>{3});
  EXPECT_EQ(hostAllocDevs_, std::vector<int>{kProxyDev});
  EXPECT_EQ(sets_, (std::vector<int>{3, kProxyDev}));
  EXPECT_EQ(g_currentDevice, kProxyDev);
  EXPECT_EQ(r->map.cudaDev, 3);
  EXPECT_EQ(resp_.cudaDev, 3);  // the client peers with this device
  EXPECT_EQ(resp_.sameProcess, 1);
  EXPECT_EQ(shareableAllocs_ + shmAllocs_, 0);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
    EXPECT_TRUE(InDeviceMemory(r, p)) << p;
    EXPECT_EQ(RegMrType(Buffer(r, p)), NCCL_PTR_CUDA) << p;
  }
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_SharedPoolBelongsToTheOwnerOfTheStagingGpu) {
  recvNetResources* r = AddLocalRelay(/*shared=*/1, /*pxnDev=*/3, /*owner=*/2);

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_NE(Peer(2), nullptr);
  EXPECT_EQ(Peer(2)->recv.refcount, 1);
  EXPECT_NE(Peer(2)->recv.cudaBuff, nullptr);
  EXPECT_EQ(Buffer(r, NCCL_PROTO_SIMPLE), Peer(2)->recv.cudaBuff);
  EXPECT_EQ(r->buffSizes[NCCL_PROTO_SIMPLE], Peer(2)->recv.size);
  EXPECT_EQ(devAllocDevs_, std::vector<int>{3});
  EXPECT_EQ(hostAllocDevs_, std::vector<int>{kProxyDev});
  EXPECT_EQ(g_currentDevice, kProxyDev);
  // The connection queues its operations where it holds a reference: on the entry of the pool.
  EXPECT_EQ(conns_[0].proxyAppendPtr, Peer(2)->recv.proxyAppend + 3);
  EXPECT_EQ(Peer(1), nullptr);
  EXPECT_EQ(resp_.cudaDev, 3);
  EXPECT_EQ(resp_.sharedPoolRank, 2);
  EXPECT_EQ(resp_.shared, 1);
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr, Peer(2)->recv.cudaBuff);
}

// A rank without a NIC of its own alternates between two NICs, hence between two staging GPUs, while a
// receive that is not relayed keeps the pool of the rank itself.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_OnePoolPerStagingGpu) {
  recvNetResources* viaGpu3 = AddLocalRelay(1, /*pxnDev=*/3, /*owner=*/2);
  recvNetResources* viaGpu0 = AddLocalRelay(1, /*pxnDev=*/0, /*owner=*/0);
  recvNetResources* own = AddRecvConn(1, 1, 1);

  for (size_t i = 0; i < 3; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocDevs_, (std::vector<int>{3, 0, kProxyDev}));
  ASSERT_NE(Peer(0), nullptr);
  ASSERT_NE(Peer(1), nullptr);
  ASSERT_NE(Peer(2), nullptr);
  EXPECT_EQ(Buffer(viaGpu3, NCCL_PROTO_SIMPLE), Peer(2)->recv.cudaBuff);
  EXPECT_EQ(Buffer(viaGpu0, NCCL_PROTO_SIMPLE), Peer(0)->recv.cudaBuff);
  EXPECT_EQ(Buffer(own, NCCL_PROTO_SIMPLE), Peer(1)->recv.cudaBuff);
  EXPECT_NE(Peer(0)->recv.cudaBuff, Peer(2)->recv.cudaBuff);
  EXPECT_NE(Peer(1)->recv.cudaBuff, Peer(2)->recv.cudaBuff);
  EXPECT_EQ(g_currentDevice, kProxyDev);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_ConnectionsOfOneStagingGpuShareItsPoolAndQueue) {
  recvNetResources* a = AddLocalRelay(1);
  recvNetResources* b = AddLocalRelay(1);
  recvNetResources* otherChannel = AddLocalRelay(1);
  otherChannel->channelId = 1;

  for (size_t i = 0; i < 3; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocs_, 1);
  ASSERT_NE(Peer(2), nullptr);
  EXPECT_EQ(Peer(2)->recv.refcount, 3);
  EXPECT_EQ(Buffer(a, NCCL_PROTO_SIMPLE), Buffer(b, NCCL_PROTO_SIMPLE));
  // The slots of the pool are handed out per channel to one operation at a time, so the connections that
  // share the pool queue on the same list of that channel.
  EXPECT_EQ(conns_[0].proxyAppendPtr, conns_[1].proxyAppendPtr);
  EXPECT_EQ(conns_[2].proxyAppendPtr, Peer(2)->recv.proxyAppend + 1);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_FlushSequenceStaysOnTheOwnGpu) {
  UseIbPlugin();
  ncclNetIb.accept = &RecordingAccept;
  uint64_t flags[8] = {};
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void*) { return flags; });
  recvNetResources* r = AddLocalRelay(/*shared=*/0);
  r->needFlush = ncclTopoFlushAlways;

  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_NE(r->gdrFlushSeq, nullptr);
  EXPECT_EQ(devAllocDevs_, (std::vector<int>{3, kProxyDev}));  // the bank, then the sequence the kernel waits on
  EXPECT_EQ(resp_.gdrFlushFlag, flags);
  EXPECT_EQ(resp_.gdrFlushSeq, r->gdrFlushSeq);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelayCuMem_ShareableBankOnTheStagingGpu) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  recvNetResources* r = AddLocalRelay(/*shared=*/0);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(shareableDevs_, std::vector<int>{3});
  ASSERT_EQ(shareableSizes_.size(), 1u);
  EXPECT_EQ(shareableSizes_[0], (size_t)kSizes[0] + kSizes[1] + kSizes[2]);  // same process: no IPC rounding
  EXPECT_EQ(devAllocs_, 0);
  EXPECT_EQ(hostAllocDevs_, std::vector<int>{kProxyDev});
  EXPECT_TRUE(AllBytes(&resp_.mems[NCCL_NET_MAP_DEVMEM].ipcDesc, sizeof(ncclIpcDesc), 0xAB));
  EXPECT_EQ(r->map.cudaDev, 3);
  EXPECT_EQ(g_currentDevice, kProxyDev);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelayCuMem_ShareablePoolOnTheStagingGpu) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  AddLocalRelay(/*shared=*/1);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(shareableDevs_, std::vector<int>{3});
  ASSERT_NE(Peer(2), nullptr);
  EXPECT_EQ(shareableSizes_[0], (size_t)Peer(2)->recv.size);
  EXPECT_TRUE(AllBytes(&resp_.mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc, sizeof(ncclIpcDesc), 0xAB));
  EXPECT_EQ(resp_.sharedPoolRank, 2);
  EXPECT_EQ(g_currentDevice, kProxyDev);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_EveryEarlyReturnGivesTheDeviceBack) {
  AddLocalRelay(0);
  net_.commReady = false;
  EXPECT_EQ(Connect(), ncclInProgress);
  EXPECT_EQ(g_currentDevice, kProxyDev);
  EXPECT_EQ(sets_, (std::vector<int>{3, kProxyDev}));
  EXPECT_EQ(devAllocs_ + hostAllocs_, 0);

  net_.commReady = true;
  net_.acceptResult = ncclRemoteError;
  EXPECT_EQ(Connect(), ncclRemoteError);
  EXPECT_EQ(g_currentDevice, kProxyDev);

  net_.acceptResult = ncclSuccess;
  {
    ScopedHook alloc(g_hipExtMallocWithFlags, [](void**, size_t, unsigned) { return hipErrorOutOfMemory; });
    EXPECT_NE(Connect(), ncclSuccess);
    EXPECT_EQ(g_currentDevice, kProxyDev);
  }
  {
    AddLocalRelay(0);
    net_.regMrResult = ncclSystemError;
    EXPECT_EQ(Connect(1), ncclSystemError);
    EXPECT_EQ(g_currentDevice, kProxyDev);
  }
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_StagingGpuCannotBeSelected_NothingIsAccepted) {
  AddLocalRelay(0);
  ScopedHook set(g_hipSetDevice, [](int) { return hipErrorInvalidDevice; });

  EXPECT_EQ(Connect(), ncclUnhandledCudaError);

  EXPECT_TRUE(acceptDevs_.empty());
  EXPECT_EQ(net_.setNetAttrCalls, 0);
  EXPECT_EQ(devAllocs_ + hostAllocs_, 0);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_SharedCommsStayInTheTableOfTheOwnReceives) {
  AddLocalRelay(1)->maxRecvs = 2;
  AddRecvConn(1, 1, 1)->maxRecvs = 2;

  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);

  ncclProxyProgressState& ps = proxyState_.progressState;
  ASSERT_NE(ps.netComms[2], nullptr);
  EXPECT_EQ(ps.netComms[2][6].recvRefCount[3], 2);  // same NIC, peer proxy and channel: one comm
  EXPECT_EQ(acceptDevs_, std::vector<int>{3});
  EXPECT_EQ(ps.pxnRecvComms[2], nullptr);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_DedicatedBankIsShareable_ControlBlockInSharedMemory) {
  recvNetResources* r = AddRemoteClient(/*shared=*/0);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_TRUE(sets_.empty());  // the GPU of this proxy is the staging GPU
  EXPECT_EQ(shareableDevs_, std::vector<int>{kProxyDev});
  ASSERT_EQ(shareableSizes_.size(), 1u);
  EXPECT_GE(shareableSizes_[0], (size_t)kSizes[0] + kSizes[1] + kSizes[2]);
  EXPECT_EQ(shareableSizes_[0] % CUDA_IPC_MIN, 0u);  // what an IPC handle can describe
  EXPECT_EQ((size_t)resp_.mems[NCCL_NET_MAP_DEVMEM].size, shareableSizes_[0]);
  EXPECT_TRUE(AllBytes(&resp_.mems[NCCL_NET_MAP_DEVMEM].ipcDesc, sizeof(ncclIpcDesc), 0xAB));
  EXPECT_EQ(devAllocs_, 0);
  EXPECT_EQ(shmAllocs_, 1);
  EXPECT_EQ(hostAllocs_, 0);
  EXPECT_EQ(resp_.sameProcess, 0);
  EXPECT_EQ(resp_.cudaDev, kProxyDev);
  // The shared memory comes back with whatever it held: the proxy zeroes the control words itself.
  EXPECT_EQ(r->sendMem->head, 0u);
  EXPECT_EQ(r->recvMem->tail, 0u);
  EXPECT_EQ(r->recvMem->connFifo[0].size, -1);
  EXPECT_EQ(r->recvMem->connFifo[NCCL_STEPS - 1].size, -1);
  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) EXPECT_EQ(RegMrType(Buffer(r, p)), NCCL_PTR_CUDA) << p;
}

TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_SharedPoolIsKeyedByTheClientAndHandedOutByIpc) {
  recvNetResources* forRank2 = AddRemoteClient(/*shared=*/1, /*client=*/2);
  recvNetResources* forRank3 = AddRemoteClient(1, 3);
  recvNetResources* again = AddRemoteClient(1, 2);

  for (size_t i = 0; i < 3; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(shareableDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(devAllocs_, 0);
  ASSERT_NE(Peer(2), nullptr);
  ASSERT_NE(Peer(3), nullptr);
  EXPECT_EQ(Peer(1), nullptr);  // the proxy's own rank receives nothing here
  EXPECT_EQ(Peer(2)->recv.refcount, 2);
  EXPECT_EQ(Peer(3)->recv.refcount, 1);
  EXPECT_EQ(Buffer(forRank2, NCCL_PROTO_SIMPLE), Peer(2)->recv.cudaBuff);
  EXPECT_EQ(Buffer(again, NCCL_PROTO_SIMPLE), Peer(2)->recv.cudaBuff);
  EXPECT_EQ(Buffer(forRank3, NCCL_PROTO_SIMPLE), Peer(3)->recv.cudaBuff);
  EXPECT_EQ(conns_[0].proxyAppendPtr, Peer(2)->recv.proxyAppend + 3);
  EXPECT_EQ(conns_[1].proxyAppendPtr, Peer(3)->recv.proxyAppend + 3);
  // The last answer: no pointer of this process, the handle to import instead.
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr, nullptr);
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_SHARED_DEVMEM].size, Peer(2)->recv.size);
  EXPECT_TRUE(AllBytes(&resp_.mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc, sizeof(ncclIpcDesc), 0xAB));
  EXPECT_EQ(shmAllocs_, 3);
  EXPECT_EQ(hostAllocs_, 0);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_SharedCommsAreAcceptedPerClient) {
  AddRemoteClient(1, 2)->maxRecvs = 2;
  AddRemoteClient(1, 3)->maxRecvs = 2;
  AddRecvConn(1, 1, 1)->maxRecvs = 2;  // a receive of the proxy's own rank from the same peer proxy
  AddRemoteClient(1, 2)->maxRecvs = 2;

  for (size_t i = 0; i < 4; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  ncclProxyProgressState& ps = proxyState_.progressState;
  EXPECT_EQ(acceptDevs_.size(), 3u);  // the second connection of client 2 reuses its comm
  ASSERT_NE(ps.pxnRecvComms[2], nullptr);
  ASSERT_NE(ps.pxnRecvComms[2][2], nullptr);
  ASSERT_NE(ps.pxnRecvComms[2][3], nullptr);
  ASSERT_NE(ps.netComms[2], nullptr);
  EXPECT_EQ(ps.pxnRecvComms[2][2][6].recvRefCount[3], 2);
  EXPECT_EQ(ps.pxnRecvComms[2][3][6].recvRefCount[3], 1);
  EXPECT_EQ(ps.netComms[2][6].recvRefCount[3], 1);
  EXPECT_EQ(ps.pxnRecvComms[2][2][6].activeAccept[3], 2 + 1);
  EXPECT_EQ(ps.pxnRecvComms[2][3][6].activeAccept[3], 3 + 1);
}

// Neither the flush flag nor the GDRCopy words can be waited on from another process: the proxy flushes.
TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_FlushStaysWithTheProxy) {
  UseIbPlugin();
  uint64_t flags[8] = {};
  ScopedHook flag(g_ibGetGpuFlushFlag, [&](void*) { return flags; });
  ncclGdrCopy = reinterpret_cast<gdr_t>(0x1);
  recvNetResources* r = AddRemoteClient(/*shared=*/0);
  r->needFlush = ncclTopoFlushAlways;
  r->sameDevice = 1;  // device indices of two processes may coincide

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(r->gdrFlushSeq, nullptr);
  EXPECT_EQ(r->gdrFlushFlag, nullptr);
  EXPECT_EQ(resp_.gdrFlushFlag, nullptr);
  EXPECT_EQ(resp_.gdrFlushSeq, nullptr);
  EXPECT_EQ(r->gdcSync, nullptr);
  EXPECT_EQ(r->gdcFlush, nullptr);
  EXPECT_EQ(resp_.mems[NCCL_NET_MAP_GDCMEM].gpuPtr, nullptr);
  EXPECT_EQ(r->needFlush, ncclTopoFlushAlways);
  EXPECT_EQ(devAllocs_, 0);
}

// The client connects when it wants to, not when the process of the relay does: the relay keeps the pooled
// side stream of its device for as long as it allocates, and creates it when the process holds none.
TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_HoldsTheSideStreamWhileItAllocates) {
  AddRemoteClient(/*shared=*/1);
  AddRemoteClient(/*shared=*/0);

  for (size_t i = 0; i < 2; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(streamRefsAtShareableAlloc_, (std::vector<uint64_t>{1, 1}));
  EXPECT_EQ(streamCreates_, 2);
  EXPECT_EQ(streamDestroys_, 2);  // no stream outlives its connect
  EXPECT_EQ(SideStreamRefs(), 0u);
}

// The process of the relay ends a burst of its own connects, which releases the stream, in the middle of an
// allocation of the relay: the stream has to survive until the relay is done with it.
TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_StreamReleasedByTheProcessMeanwhileIsDestroyedAfterTheAllocations) {
  AddRemoteClient(/*shared=*/1);
  ASSERT_EQ(ncclSideStreamAcquire(kProxyDev), ncclSuccess);
  int destroysDuringAlloc = -1;
  duringShareableAlloc_ = [&] {
    ASSERT_EQ(ncclSideStreamRelease(kProxyDev), ncclSuccess);
    destroysDuringAlloc = streamDestroys_;
  };

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(streamRefsAtShareableAlloc_, std::vector<uint64_t>{2});
  EXPECT_EQ(destroysDuringAlloc, 0);
  EXPECT_EQ(streamCreates_, 1);  // the one the process created
  EXPECT_EQ(streamDestroys_, 1);
  EXPECT_EQ(SideStreamRefs(), 0u);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_StreamOfTheProcessIsLeftToTheProcess) {
  AddRemoteClient(/*shared=*/0);
  ASSERT_EQ(ncclSideStreamAcquire(kProxyDev), ncclSuccess);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(streamRefsAtShareableAlloc_, std::vector<uint64_t>{2});
  EXPECT_EQ(SideStreamRefs(), 1u);
  EXPECT_EQ(streamDestroys_, 0);
  ASSERT_EQ(ncclSideStreamRelease(kProxyDev), ncclSuccess);
  EXPECT_EQ(streamDestroys_, 1);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, Remote_FailedAllocationGivesTheSideStreamBack) {
  AddRemoteClient(/*shared=*/1);
  ScopedHook fail(g_ncclP2pAllocateShareableBuffer, [](size_t, int, ncclIpcDesc*, void**, int, ncclMemManager*,
                                                       ncclMemType_t, bool) { return ncclSystemError; });

  EXPECT_EQ(Connect(), ncclSystemError);

  EXPECT_EQ(streamCreates_, 1);
  EXPECT_EQ(streamDestroys_, 1);
  EXPECT_EQ(SideStreamRefs(), 0u);
}

// The relay serves a rank of its own process (several GPUs per process). The communicator of the relay does
// not wait for the connect of that rank either.
TEST_F(NetRecvPxnProxyConnectMicrotest, RemoteInTheSameProcess_HoldsTheSideStreamWhileItAllocates) {
  AddRemoteClient(/*shared=*/1, /*client=*/2, /*sameProcess=*/1);
  AddRemoteClient(/*shared=*/0, /*client=*/2, /*sameProcess=*/1);

  for (size_t i = 0; i < 2; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(streamRefsAtDevAlloc_, (std::vector<uint64_t>{1, 1}));
  EXPECT_EQ(streamCreateDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(streamDestroys_, 2);
}

// RCCL_PXN_RECV=1 allocates on the staging GPU, whose pooled stream belongs to the communicator of that GPU.
// A process without a communicator on that GPU has no stream there, and the receiving rank creates none:
// every allocation zeroes its buffer on a stream of its own.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_NoSideStreamOfTheStagingGpu_CreatesNoneAndUsesItsOwn) {
  AddLocalRelay(/*shared=*/1, /*pxnDev=*/3);
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);

  for (size_t i = 0; i < 2; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocDevs_, (std::vector<int>{3, 3}));
  EXPECT_EQ(streamRefsAtDevAlloc_, (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(streamCreates_, 0);
  EXPECT_EQ(zeroStreams_, (std::vector<hipStream_t>{kOwnStream, kOwnStream}));
  EXPECT_EQ(ownStreamCreates_, 2);
  EXPECT_EQ(ownStreamDestroys_, 2);
}

// The communicator of the staging GPU holds its stream: the receiving rank keeps a reference on it for as
// long as it allocates there, and allocates on it.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_HoldsTheSideStreamOfTheStagingGpuWhileItAllocates) {
  AddLocalRelay(/*shared=*/1, /*pxnDev=*/3);
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  ASSERT_EQ(ncclSideStreamAcquire(3), ncclSuccess);

  for (size_t i = 0; i < 2; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocDevs_, (std::vector<int>{3, 3}));
  EXPECT_EQ(streamRefsAtDevAlloc_, (std::vector<uint64_t>{2, 2}));
  EXPECT_EQ(zeroStreams_, (std::vector<hipStream_t>{kPooledStream, kPooledStream}));
  EXPECT_EQ(streamCreates_, 1);  // the one its owner created
  EXPECT_EQ(ownStreamCreates_, 0);
  EXPECT_EQ(streamDestroys_, 0);
  EXPECT_EQ(SideStreamRefs(3), 1u);          // left to its owner
  EXPECT_EQ(SideStreamRefs(kProxyDev), 0u);  // the stream of the proxy's own device is not touched
  ASSERT_EQ(ncclSideStreamRelease(3), ncclSuccess);
}

// The communicator of the staging GPU starts a burst of its own connects after the receiving rank found no
// stream, and ends it in the middle of an allocation of that rank: the allocation must not be on the stream of
// that burst.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_StreamCreatedAndDestroyedByItsOwnerMeanwhileIsNotUsed) {
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  beforeDevAlloc_ = [] { ASSERT_EQ(ncclSideStreamAcquire(3), ncclSuccess); };
  duringDevAlloc_ = [] { ASSERT_EQ(ncclSideStreamRelease(3), ncclSuccess); };

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(streamRefsAtDevAlloc_, std::vector<uint64_t>{1});  // the burst of the owner was under way
  EXPECT_EQ(streamCreates_, 1);
  EXPECT_EQ(streamDestroys_, 1);
  EXPECT_EQ(zeroStreams_, std::vector<hipStream_t>{kOwnStream});
}

// The reference goes back while the staging GPU is still current: a stream is looked up with its priority
// clamped to the range of the current device.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_GivesTheSideStreamBackBeforeItLeavesTheStagingGpu) {
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  ASSERT_EQ(ncclSideStreamAcquire(3), ncclSuccess);
  std::vector<int> rangeDevs;
  {
    ScopedHook range(g_hipDeviceGetStreamPriorityRange, [&](int* least, int* greatest) {
      rangeDevs.push_back(g_currentDevice);
      *least = *greatest = 0;
      return hipSuccess;
    });

    ASSERT_EQ(Connect(), ncclSuccess);
  }

  EXPECT_EQ(SideStreamRefs(3), 1u);
  EXPECT_GE(rangeDevs.size(), 3u);  // the lookup, the allocation, the release
  EXPECT_EQ(rangeDevs, std::vector<int>(rangeDevs.size(), 3));
  ASSERT_EQ(ncclSideStreamRelease(3), ncclSuccess);
}

// Keeping off the pool ends with the allocations on the staging GPU: the next receive of the thread that is
// not relayed uses the stream of its communicator again.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_ThreadUsesThePoolAgainAfterTheConnect) {
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  AddRecvConn(/*shared=*/0, /*useGdr=*/1);
  ASSERT_EQ(Connect(0), ncclSuccess);
  EXPECT_FALSE(sideStreamKeepOff);
  ASSERT_EQ(ncclSideStreamAcquire(kProxyDev), ncclSuccess);

  ASSERT_EQ(Connect(1), ncclSuccess);

  EXPECT_EQ(zeroStreams_, (std::vector<hipStream_t>{kOwnStream, kPooledStream}));
  ASSERT_EQ(ncclSideStreamRelease(kProxyDev), ncclSuccess);
}

// The communicator of the staging GPU ends a burst of its own connects, which releases the stream, in the
// middle of an allocation of the receiving rank: the stream has to survive until that rank is done with it.
TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_StreamReleasedByItsOwnerMeanwhileIsDestroyedAfterTheAllocations) {
  AddLocalRelay(/*shared=*/1, /*pxnDev=*/3);
  ASSERT_EQ(ncclSideStreamAcquire(3), ncclSuccess);
  int destroysDuringAlloc = -1;
  duringDevAlloc_ = [&] {
    ASSERT_EQ(ncclSideStreamRelease(3), ncclSuccess);
    destroysDuringAlloc = streamDestroys_;
  };

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(streamRefsAtDevAlloc_, std::vector<uint64_t>{2});
  EXPECT_EQ(destroysDuringAlloc, 0);
  EXPECT_EQ(streamCreates_, 1);  // the one the owner created
  EXPECT_EQ(streamDestroys_, 1);
  EXPECT_EQ(SideStreamRefs(3), 0u);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_FailedAllocationGivesTheSideStreamBack) {
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  ASSERT_EQ(ncclSideStreamAcquire(3), ncclSuccess);
  ScopedHook fail(g_hipExtMallocWithFlags, [](void**, size_t, unsigned) { return hipErrorOutOfMemory; });

  EXPECT_NE(Connect(), ncclSuccess);

  EXPECT_EQ(SideStreamRefs(3), 1u);
  EXPECT_EQ(streamDestroys_, 0);
  EXPECT_EQ(g_currentDevice, kProxyDev);
  ASSERT_EQ(ncclSideStreamRelease(3), ncclSuccess);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, LocalRelay_FailedAllocationWithoutASideStream_ThreadUsesThePoolAgain) {
  AddLocalRelay(/*shared=*/0, /*pxnDev=*/3);
  ScopedHook fail(g_hipExtMallocWithFlags, [](void**, size_t, unsigned) { return hipErrorOutOfMemory; });

  EXPECT_NE(Connect(), ncclSuccess);

  EXPECT_FALSE(sideStreamKeepOff);
  EXPECT_EQ(streamCreates_, 0);
  EXPECT_EQ(g_currentDevice, kProxyDev);
}

// A receive that is not relayed is requested by the communicator of the proxy, which holds the stream of its
// device and waits for the answer.
TEST_F(NetRecvPxnProxyConnectMicrotest, NotRelayed_DoesNotTakeTheSideStream) {
  AddRecvConn(/*shared=*/1, /*useGdr=*/1);
  AddRecvConn(/*shared=*/0, /*useGdr=*/1);

  for (size_t i = 0; i < 2; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  EXPECT_EQ(devAllocDevs_, (std::vector<int>{kProxyDev, kProxyDev}));
  EXPECT_EQ(streamRefsAtDevAlloc_, (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(streamCreates_, 0);
  EXPECT_EQ(streamDestroys_, 0);
}

TEST_F(NetRecvPxnProxyConnectMicrotest, NotRelayed_AllocatesOnTheSideStreamOfItsCommunicatorWithoutAReference) {
  AddRecvConn(/*shared=*/0, /*useGdr=*/1);
  ASSERT_EQ(ncclSideStreamAcquire(kProxyDev), ncclSuccess);

  ASSERT_EQ(Connect(), ncclSuccess);

  EXPECT_EQ(streamRefsAtDevAlloc_, std::vector<uint64_t>{1});
  EXPECT_EQ(zeroStreams_, std::vector<hipStream_t>{kPooledStream});
  ASSERT_EQ(ncclSideStreamRelease(kProxyDev), ncclSuccess);
}

// --- The proxy side: recvProxyFree

class NetRecvPxnProxyFreeMicrotest : public NetRecvPxnProxyConnectMicrotest {
 protected:
  ncclResult_t Free(size_t i = 0) { return FreeConn(i, recvProxyFree); }
};

TEST_F(NetRecvPxnProxyFreeMicrotest, LocalRelay_DedicatedBankAndControlBlockFreed) {
  AddLocalRelay(/*shared=*/0);
  ASSERT_EQ(Connect(), ncclSuccess);
  sets_.clear();

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(devFrees_, 1);
  EXPECT_EQ(hostFrees_, 1);
  EXPECT_EQ(ipcFrees_ + shmCloses_, 0);
  EXPECT_TRUE(live_.empty());
  EXPECT_EQ(net_.closedRecvs.size(), 1u);
  EXPECT_EQ(g_currentDevice, kProxyDev);
}

TEST_F(NetRecvPxnProxyFreeMicrotest, LocalRelay_PoolOfTheStagingGpuGoesWithItsLastConnection) {
  AddLocalRelay(1);
  AddLocalRelay(1);
  ASSERT_EQ(Connect(0), ncclSuccess);
  ASSERT_EQ(Connect(1), ncclSuccess);

  ASSERT_EQ(Free(0), ncclSuccess);
  ASSERT_NE(Peer(2), nullptr);
  EXPECT_EQ(Peer(2)->recv.refcount, 1);
  EXPECT_EQ(devFrees_, 0);

  ASSERT_EQ(Free(1), ncclSuccess);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);  // nothing of the rank is left behind
  EXPECT_TRUE(live_.empty());
}

// The sends of the rank hold the entry of the rank itself. They come and go without the relayed receives
// losing the entry they queue on.
TEST_F(NetRecvPxnProxyFreeMicrotest, LocalRelay_IndependentOfTheSendsOfTheRank) {
  ASSERT_EQ(sharedNetBuffersInit(&proxyState_, /*cuda=*/0, /*tpLocalRank=*/1, /*type=*/0, 1, 1, nullptr, nullptr,
                                 nullptr, nullptr),
            ncclSuccess);
  AddLocalRelay(1);
  ASSERT_EQ(Connect(), ncclSuccess);
  ncclProxyPeer* pool = Peer(2);
  ASSERT_NE(pool, nullptr);

  ncclProxyConnection sendConn{};
  sendConn.sameProcess = 1;
  ASSERT_EQ(sharedNetBuffersDestroy(&proxyState_, 1, 0, &sendConn), ncclSuccess);

  EXPECT_EQ(Peer(1), nullptr);
  EXPECT_EQ(Peer(2), pool);
  EXPECT_EQ(conns_[0].proxyAppendPtr, pool->recv.proxyAppend + 3);
  EXPECT_EQ(pool->recv.refcount, 1);

  ASSERT_EQ(Free(), ncclSuccess);
  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvPxnProxyFreeMicrotest, LocalRelayCuMem_ReleasesTheShareableBank) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  AddLocalRelay(/*shared=*/0);
  ASSERT_EQ(Connect(), ncclSuccess);
  CuMemReleaseHooks hooks(this);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(hooks.ipcFree.calls, 1);
  EXPECT_EQ(shmCloses_, 0);
  EXPECT_TRUE(live_.empty());
}

TEST_F(NetRecvPxnProxyFreeMicrotest, Remote_ClosesTheSharedControlBlockAndReleasesTheShareableBank) {
  AddRemoteClient(/*shared=*/0);
  ASSERT_EQ(Connect(), ncclSuccess);

  ASSERT_EQ(Free(), ncclSuccess);

  EXPECT_EQ(shmCloses_, 1);
  EXPECT_EQ(ipcFrees_, 1);
  EXPECT_EQ(hostFrees_, 0);
  EXPECT_EQ(devFrees_, 1);
  EXPECT_EQ(net_.closedRecvs.size(), 1u);
}

TEST_F(NetRecvPxnProxyFreeMicrotest, Remote_PoolOfAClientGoesWithItsLastConnection) {
  AddRemoteClient(1, 2);
  AddRemoteClient(1, 2);
  AddRemoteClient(1, 3);
  for (size_t i = 0; i < 3; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;

  ASSERT_EQ(Free(0), ncclSuccess);
  EXPECT_EQ(ipcFrees_, 0);
  ASSERT_NE(Peer(2), nullptr);

  ASSERT_EQ(Free(1), ncclSuccess);
  EXPECT_EQ(ipcFrees_, 1);  // the pool was shareable
  EXPECT_EQ(devFrees_, 1);
  EXPECT_EQ(Peer(2), nullptr);
  ASSERT_NE(Peer(3), nullptr);

  ASSERT_EQ(Free(2), ncclSuccess);
  EXPECT_EQ(ipcFrees_, 2);
  EXPECT_EQ(shmCloses_, 3);
  EXPECT_EQ(proxyState_.progressState.localPeers, nullptr);
}

TEST_F(NetRecvPxnProxyFreeMicrotest, Remote_SharedCommClosedByTheLastConnectionOfThatClient) {
  AddRemoteClient(1, 2)->maxRecvs = 2;
  AddRemoteClient(1, 2)->maxRecvs = 2;
  AddRemoteClient(1, 3)->maxRecvs = 2;
  for (size_t i = 0; i < 3; i++) ASSERT_EQ(Connect(i), ncclSuccess) << i;
  ncclProxyProgressState& ps = proxyState_.progressState;

  ASSERT_EQ(Free(0), ncclSuccess);
  EXPECT_EQ(ps.pxnRecvComms[2][2][6].recvRefCount[3], 1);
  EXPECT_TRUE(net_.closedRecvs.empty());

  ASSERT_EQ(Free(2), ncclSuccess);  // the only connection of client 3
  EXPECT_EQ(net_.closedRecvs.size(), 1u);
  EXPECT_EQ(ps.pxnRecvComms[2][2][6].recvRefCount[3], 1);

  ASSERT_EQ(Free(1), ncclSuccess);
  EXPECT_EQ(net_.closedRecvs.size(), 2u);
  EXPECT_EQ(ps.netComms[2], nullptr);  // the table of the proxy's own receives was never involved
}

// --- The proxy side: recvProxyRegBuffer

// The NIC must write into the staging GPU, so a relayed receive never registers the user buffer.
TEST_F(NetProxyRegBufferMicrotest, RecvReg_RelayedReceive_RegistersNothing) {
  for (bool remote : {false, true}) {
    for (int segments : {1, 2}) {  // a plain buffer and a multi-segment one
      SCOPED_TRACE(testing::Message() << "remote " << remote << " segments " << segments);
      recvRes_.pxnDev = remote ? -1 : 3;
      recvRes_.pxnRemote = remote ? 1 : 0;
      recvRes_.useGdr = ncclTopoGdrModeDefault;
      info_.numSegments = segments;

      ASSERT_EQ(Reg(/*send=*/false), ncclSuccess);

      EXPECT_EQ(done_, 1);
      EXPECT_EQ(resp_, nullptr);
    }
  }
  EXPECT_TRUE(net_.regMrs.empty());
  EXPECT_TRUE(net_.regMrDmaBufs.empty());
  EXPECT_TRUE(ncclIntruQueueEmpty(&recvConn_.proxyMemHandleQueue));
}

TEST_F(NetProxyRegBufferMicrotest, RecvReg_RelayedReceive_StillChecksTheMessage) {
  recvRes_.pxnDev = 3;

  EXPECT_EQ(Reg(false, sizeof(netRegInfo) - 1), ncclInternalError);
  EXPECT_EQ(Reg(false, sizeof(netRegInfo), 4), ncclInternalError);
}

// --- The client side: recvConnect and recvFree

class NetRecvPxnConnectMicrotest : public NetConnectMicrotest {
 protected:
  void* sharedRecvDevMems_[16] = {};
  std::vector<char> imported_ = std::vector<char>(kSimpleBytes);
  std::vector<char> pool_ = std::vector<char>(kSimpleBytes);
  std::vector<std::pair<int, size_t>> imports_;  // (rank of the proxy, size)
  int shmRank_ = -1, shmMaps_ = 0;

  void SetUp() override {
    NetConnectMicrotest::SetUp();
    proxyState_.sharedRecvDevMems = sharedRecvDevMems_;
  }

  // The proxy's pointers into its control block mean nothing in this process: recvConnect has to map the
  // block. The mapping is hostMem_.
  std::vector<char> proxyHost_;
  void ProxyInAnotherProcess() {
    proxyHost_.assign(hostMem_.size(), 0);
    map_.mems[NCCL_NET_MAP_HOSTMEM].cpuPtr = map_.mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = proxyHost_.data();
    map_.mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map_.mems[NCCL_NET_MAP_DEVMEM].gpuPtr = reinterpret_cast<char*>(0xDEAD000);
  }
  auto MapShm() {
    return [this](ncclComm*, int rank, shmIpcDesc*, void** hptr, void** dptr, shmIpcDesc*) {
      ++shmMaps_;
      shmRank_ = rank;
      *hptr = *dptr = hostMem_.data();
      return ncclSuccess;
    };
  }
  auto Import(std::vector<char>& memory) {
    return [this, &memory](ncclComm*, int rank, size_t size, ncclIpcDesc*, void** ptr, void* ownerPtr,
                           ncclMemType_t) {
      imports_.push_back({rank, size});
      EXPECT_EQ(ownerPtr, nullptr);
      EXPECT_EQ(*ptr, nullptr);  // never a stale pointer of the proxy
      *ptr = memory.data();
      return ncclSuccess;
    };
  }
  void Reconnect() {
    free(conn_.transportResources);
    conn_.transportResources = nullptr;
    conn_.conn = {};
  }
  connectMap* Map() { return static_cast<connectMap*>(conn_.transportResources); }

  // Lets recvFree release a bank that was imported with cuMem; `freed` is the address range it gives back.
  struct CuMemReleaseHooks {
    void* freed = nullptr;
    ScopedHook<ncclResult_t(ncclIpcDesc*)> ipcFree{g_ncclP2pFreeShareableBuffer,
                                                   [](ncclIpcDesc*) { return ncclSuccess; }};
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain{
        g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t*, void*) { return hipSuccess; }};
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release{
        g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; }};
    ScopedHook<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> range{
        g_hipMemGetAddressRange, [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t p) {
          *base = p;
          *size = kSimpleBytes;
          return hipSuccess;
        }};
    ScopedHook<hipError_t(void*, size_t)> unmap{g_hipMemUnmap, [](void*, size_t) { return hipSuccess; }};
    ScopedHook<hipError_t(void*, size_t)> addrFree{g_hipMemAddressFree, [this](void* p, size_t) {
                                                     freed = p;
                                                     return hipSuccess;
                                                   }};
  };
};

TEST_F(NetRecvPxnConnectMicrotest, NotRelayed_UsesTheBuffersOfTheOwnProxyAsTheyAre) {
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorInvalidDevice; });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });
  for (int cuMemOn : {0, 1}) {
    SCOPED_TRACE(cuMemOn);
    ScopedHook cuMem(g_cuMemEnable, [cuMemOn] { return cuMemOn; });
    Reconnect();

    ASSERT_EQ(RecvConnect(), ncclSuccess);

    EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], devMem_.data());
  }
  EXPECT_EQ(peer.calls + shm.calls + dev.calls, 0);
}

// RCCL_PXN_RECV=1: the kernel of this rank reads the staging buffers on the GPU next to the NIC.
TEST_F(NetRecvPxnConnectMicrotest, LocalRelay_PeersWithTheStagingGpu) {
  BuildMap(/*sameProcess=*/1, /*cudaDev=*/3, /*shared=*/0);
  int peerDev = -1;
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [&](int dev, unsigned) {
    peerDev = dev;
    return hipSuccess;
  });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls, 1);
  EXPECT_EQ(peerDev, 3);
  EXPECT_EQ(shm.calls + dev.calls, 0);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], devMem_.data());  // the proxy's pointer, same address space
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
  EXPECT_EQ(conn_.conn.tail, &RecvMem()->tail);
}

TEST_F(NetRecvPxnConnectMicrotest, LocalRelay_PeerAccessAlreadyEnabled_Accepted) {
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorPeerAccessAlreadyEnabled; });
  ScopedHook lastError(g_hipGetLastError, [] { return hipSuccess; });

  EXPECT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(lastError.calls, 1);  // clears the sticky error
}

TEST_F(NetRecvPxnConnectMicrotest, LocalRelay_PeerAccessFails_ReturnsInternalError) {
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorInvalidDevice; });

  EXPECT_EQ(RecvConnect(), ncclInternalError);
}

TEST_F(NetRecvPxnConnectMicrotest, LocalRelayCuMem_ImportsTheBankInsteadOfPeerAccess) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  BuildMap(1, 3, 0);
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipSuccess; });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  ScopedHook dev(g_ncclP2pImportShareableBuffer, Import(imported_));

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls + shm.calls, 0);
  ASSERT_EQ(imports_.size(), 1u);
  EXPECT_EQ(imports_[0].first, 2);  // the proxy connection of this rank
  EXPECT_EQ(imports_[0].second, kSimpleBytes);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], imported_.data());
  EXPECT_EQ(Map()->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, imported_.data());  // what recvFree releases
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
}

TEST_F(NetRecvPxnConnectMicrotest, LocalRelayCuMem_SharedPoolImportedOncePerStagingGpu) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  BuildMap(1, /*cudaDev=*/3, /*shared=*/1, /*sharedDevBank=*/true);
  map_.sharedPoolRank = 2;
  conn_.proxyConn.rank = kMyRank;  // the own proxy answers
  ScopedHook dev(g_ncclP2pImportShareableBuffer, Import(pool_));

  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(sharedRecvDevMems_[2], pool_.data());
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool_.data());
  EXPECT_EQ(sharedDevMems_[1], nullptr);  // the send pools are a table of their own
  EXPECT_EQ(sharedRecvDevMems_[1], nullptr);

  Reconnect();
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(dev.calls, 1);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool_.data());

  // The same proxy, another staging GPU: another pool.
  Reconnect();
  map_.cudaDev = 0;
  map_.sharedPoolRank = 0;
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(dev.calls, 2);
  EXPECT_EQ(sharedRecvDevMems_[0], pool_.data());
}

// RCCL_PXN_RECV=2: the proxy of another process answers.
TEST_F(NetRecvPxnConnectMicrotest, Remote_MapsTheControlBlockAndImportsTheBank) {
  BuildMap(/*sameProcess=*/0, /*cudaDev=*/comm_.cudaDev, /*shared=*/0);  // device indices may coincide
  ProxyInAnotherProcess();
  conn_.proxyConn.sameProcess = 0;
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorInvalidDevice; });
  ScopedHook shm(g_shmImportShareableBuffer, MapShm());
  ScopedHook dev(g_ncclP2pImportShareableBuffer, Import(imported_));

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  EXPECT_EQ(peer.calls, 0);
  EXPECT_EQ(shmMaps_, 1);
  EXPECT_EQ(shmRank_, 2);
  ASSERT_EQ(imports_.size(), 1u);
  EXPECT_EQ(imports_[0].first, 2);
  EXPECT_EQ(imports_[0].second, kSimpleBytes);
  EXPECT_EQ(conn_.conn.head, &SendMem()->head);
  EXPECT_EQ(conn_.conn.tail, &RecvMem()->tail);
  EXPECT_EQ(conn_.conn.connFifo, RecvMem()->connFifo);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], imported_.data());
  EXPECT_EQ(conn_.proxyConn.proxyProgress, recvProxyProgress);
}

TEST_F(NetRecvPxnConnectMicrotest, Remote_FifoModeIsWrittenThroughTheMapping) {
  BuildMap(0, 9, /*shared=*/1, /*sharedDevBank=*/true);
  ProxyInAnotherProcess();
  conn_.proxyConn.sameProcess = 0;
  ScopedHook shm(g_shmImportShareableBuffer, MapShm());
  ScopedHook dev(g_ncclP2pImportShareableBuffer, Import(pool_));

  ASSERT_EQ(RecvConnect(), ncclSuccess);

  for (int i = 0; i < NCCL_STEPS; i++) EXPECT_EQ(RecvMem()->connFifo[i].mode, NCCL_MODE_OFFSET) << i;
  for (char byte : proxyHost_) ASSERT_EQ(byte, 0);  // the proxy's own addresses were never touched
}

TEST_F(NetRecvPxnConnectMicrotest, Remote_SharedPoolImportedOncePerRelayProxy) {
  BuildMap(0, 9, /*shared=*/1, /*sharedDevBank=*/true);
  ProxyInAnotherProcess();
  map_.sharedPoolRank = 3;  // the key inside the proxy, the local rank of this client there
  conn_.proxyConn.sameProcess = 0;
  ScopedHook shm(g_shmImportShareableBuffer, MapShm());
  ScopedHook dev(g_ncclP2pImportShareableBuffer, Import(pool_));

  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(sharedRecvDevMems_[1], pool_.data());  // keyed by the proxy (conn_.proxyConn.tpLocalRank)
  EXPECT_EQ(sharedRecvDevMems_[3], nullptr);
  EXPECT_EQ(sharedDevMems_[1], nullptr);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool_.data());
  ASSERT_EQ(imports_.size(), 1u);
  EXPECT_EQ(imports_[0], (std::pair<int, size_t>{2, kSimpleBytes}));

  Reconnect();
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(dev.calls, 1);
  EXPECT_EQ(shmMaps_, 2);  // each connection has a control block of its own
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], pool_.data());

  // The proxy of another relay rank (another NIC): its own pool.
  Reconnect();
  conn_.proxyConn.rank = 0;
  conn_.proxyConn.tpLocalRank = 5;
  ASSERT_EQ(RecvConnect(), ncclSuccess);
  EXPECT_EQ(dev.calls, 2);
  EXPECT_EQ(imports_.back().first, 0);
  EXPECT_EQ(sharedRecvDevMems_[5], pool_.data());
}

// RCCL_PXN_RECV=2 with cuMem and the relay ranks in this process (one process drives several GPUs). Every
// relay proxy holds a pool of its own for this client and names it by the same key, the local rank of the
// client: the client has to tell the pools apart by the proxy, as it does for a proxy in another process.
TEST_F(NetRecvPxnConnectMicrotest, SameProcessRelayCuMem_SharedPoolImportedOncePerRelayProxy) {
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook peer(g_hipDeviceEnablePeerAccess, [](int, unsigned) { return hipErrorInvalidDevice; });
  ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclInternalError; });
  std::vector<char> poolOfRank2(kSimpleBytes), poolOfRank0(kSimpleBytes);
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [&](ncclComm*, int rank, size_t size, ncclIpcDesc*, void** ptr,
                                                     void*, ncclMemType_t) {
    imports_.push_back({rank, size});
    *ptr = rank == 2 ? poolOfRank2.data() : poolOfRank0.data();
    return ncclSuccess;
  });
  auto connectThrough = [&](int relayRank, int relaySlot, int relayDev) {
    Reconnect();
    BuildMap(/*sameProcess=*/1, relayDev, /*shared=*/1, /*sharedDevBank=*/true);
    map_.sharedPoolRank = 6;  // the key inside each relay proxy, the local rank of this client
    conn_.proxyConn.rank = relayRank;
    conn_.proxyConn.tpLocalRank = relaySlot;
    return RecvConnect();
  };

  ASSERT_EQ(connectThrough(/*relayRank=*/2, /*relaySlot=*/1, /*relayDev=*/3), ncclSuccess);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], poolOfRank2.data());
  EXPECT_EQ(sharedRecvDevMems_[1], poolOfRank2.data());  // keyed by the proxy
  EXPECT_EQ(sharedRecvDevMems_[6], nullptr);

  // Another relay rank of this process (another NIC): the NIC writes into the pool of that proxy.
  ASSERT_EQ(connectThrough(/*relayRank=*/0, /*relaySlot=*/5, /*relayDev=*/7), ncclSuccess);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], poolOfRank0.data());
  EXPECT_EQ(sharedRecvDevMems_[5], poolOfRank0.data());
  EXPECT_EQ(sharedRecvDevMems_[1], poolOfRank2.data());
  EXPECT_EQ(sharedRecvDevMems_[6], nullptr);

  // One more connection through each of them: nothing is imported twice.
  ASSERT_EQ(connectThrough(2, 1, 3), ncclSuccess);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], poolOfRank2.data());
  ASSERT_EQ(connectThrough(0, 5, 7), ncclSuccess);
  EXPECT_EQ(conn_.conn.buffs[NCCL_PROTO_SIMPLE], poolOfRank0.data());
  EXPECT_EQ(imports_, (std::vector<std::pair<int, size_t>>{{2, kSimpleBytes}, {0, kSimpleBytes}}));
  EXPECT_EQ(peer.calls + shm.calls, 0);
  EXPECT_EQ(sharedDevMems_[1], nullptr);  // the send pools are a table of their own
}

TEST_F(NetRecvPxnConnectMicrotest, Remote_ImportFails_ReturnsError) {
  BuildMap(0, 9, 0);
  ProxyInAnotherProcess();
  conn_.proxyConn.sameProcess = 0;
  {
    ScopedHook shm(g_shmImportShareableBuffer, [](auto...) { return ncclSystemError; });
    EXPECT_EQ(RecvConnect(), ncclSystemError);
  }
  Reconnect();
  ScopedHook shm(g_shmImportShareableBuffer, MapShm());
  {
    ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });
    EXPECT_EQ(RecvConnect(), ncclInternalError);
  }
  Reconnect();
  BuildMap(0, 9, 1, true);
  ProxyInAnotherProcess();
  ScopedHook dev(g_ncclP2pImportShareableBuffer, [](auto...) { return ncclInternalError; });
  EXPECT_EQ(RecvConnect(), ncclInternalError);
  EXPECT_EQ(sharedRecvDevMems_[1], nullptr);
}

TEST_F(NetRecvPxnConnectMicrotest, RecvFree_NotRelayed_ReleasesOnlyTheMap) {
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });
  // Also with the switch on: a rank next to its NIC keeps its buffers on its own GPU.
  for (int value : {0, 1, 2}) {
    for (int cuMemOn : {0, 1}) {
      SCOPED_TRACE(testing::Message() << "RCCL_PXN_RECV=" << value << " cuMem " << cuMemOn);
      ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", value}}));
      ScopedHook cuMem(g_cuMemEnable, [cuMemOn] { return cuMemOn; });
      map_.cudaDev = g_currentDevice;
      conn_.transportResources = HeapMap();

      EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
      conn_.transportResources = nullptr;
    }
  }
  EXPECT_EQ(ipcClose.calls + shmClose.calls + ipcFree.calls, 0);
}

// Library defaults: the map is released and nothing else happens, whatever the current device is.
TEST_F(NetRecvPxnConnectMicrotest, RecvFree_SwitchOff_NeverAsksForTheCurrentDevice) {
  ScopedHook get(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
  ScopedHook ipcFree(g_ncclP2pFreeShareableBuffer, [](ncclIpcDesc*) { return ncclSuccess; });
  for (int cuMemOn : {0, 1}) {
    SCOPED_TRACE(cuMemOn);
    ScopedHook cuMem(g_cuMemEnable, [cuMemOn] { return cuMemOn; });
    map_.cudaDev = 3;
    conn_.transportResources = HeapMap();

    EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
    conn_.transportResources = nullptr;
  }
  EXPECT_EQ(get.calls + ipcFree.calls, 0);
}

// Peer access maps nothing that could be released: the buffers belong to the proxy of this process.
TEST_F(NetRecvPxnConnectMicrotest, RecvFree_LocalRelay_ReleasesOnlyTheMap) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  map_.cudaDev = 3;
  conn_.transportResources = HeapMap();

  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(ipcClose.calls + shmClose.calls, 0);
}

TEST_F(NetRecvPxnConnectMicrotest, RecvFree_LocalRelayCuMem_ReleasesTheImportedBank) {
  ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
  map_.cudaDev = 3;
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  CuMemReleaseHooks bank;
  conn_.transportResources = HeapMap();

  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(bank.ipcFree.calls, 1);
  EXPECT_EQ(bank.freed, devMem_.data());
  EXPECT_EQ(shmClose.calls, 0);
}

TEST_F(NetRecvPxnConnectMicrotest, RecvFree_Remote_ClosesTheImportedBankAndTheControlBlock) {
  map_.sameProcess = 0;
  map_.cudaDev = g_currentDevice;  // device indices of two processes may coincide
  void* closedBank = nullptr;
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [&](void* p) {
    closedBank = p;
    return hipSuccess;
  });
  shmIpcDesc* closedShm = nullptr;
  ScopedHook shmClose(g_shmIpcClose, [&](shmIpcDesc* desc) {
    closedShm = desc;
    return ncclSuccess;
  });
  connectMap* map = HeapMap();
  shmIpcDesc* attached = &map->mems[NCCL_NET_MAP_HOSTMEM].attachDesc;  // compared by address only
  conn_.transportResources = map;

  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(ipcClose.calls, 1);
  EXPECT_EQ(closedBank, devMem_.data());
  EXPECT_EQ(shmClose.calls, 1);
  EXPECT_EQ(closedShm, attached);
}

// The shared pool stays imported until the proxy state goes away; a bank that was never imported (the
// connect failed half way) has no handle to close.
TEST_F(NetRecvPxnConnectMicrotest, RecvFree_Remote_ClosesOnlyWhatTheConnectionImported) {
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });

  BuildMap(0, 9, /*shared=*/1, /*sharedDevBank=*/true);
  sharedRecvDevMems_[1] = pool_.data();
  conn_.transportResources = HeapMap();
  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  EXPECT_EQ(ipcClose.calls, 0);
  EXPECT_EQ(shmClose.calls, 1);
  EXPECT_EQ(sharedRecvDevMems_[1], pool_.data());

  BuildMap(0, 9, 0);
  map_.mems[NCCL_NET_MAP_DEVMEM].gpuPtr = nullptr;
  conn_.transportResources = HeapMap();
  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;
  EXPECT_EQ(ipcClose.calls, 0);
  EXPECT_EQ(shmClose.calls, 2);
}

TEST_F(NetRecvPxnConnectMicrotest, RecvFree_RemoteCuMem_ReleasesTheShareableBank) {
  map_.sameProcess = 0;
  ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
  ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSuccess; });
  ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
  CuMemReleaseHooks bank;
  conn_.transportResources = HeapMap();

  EXPECT_EQ(recvFree(&comm_, &conn_), ncclSuccess);
  conn_.transportResources = nullptr;

  EXPECT_EQ(bank.ipcFree.calls, 1);
  EXPECT_EQ(bank.freed, devMem_.data());
  EXPECT_EQ(ipcClose.calls, 0);
  EXPECT_EQ(shmClose.calls, 1);
}

TEST_F(NetRecvPxnConnectMicrotest, RecvFree_ReleaseFails_ReturnsError) {
  map_.sameProcess = 0;
  conn_.transportResources = HeapMap();
  {
    ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipErrorInvalidValue; });
    EXPECT_EQ(recvFree(&comm_, &conn_), ncclUnhandledCudaError);
  }
  {
    ScopedHook ipcClose(g_hipIpcCloseMemHandle, [](void*) { return hipSuccess; });
    ScopedHook shmClose(g_shmIpcClose, [](shmIpcDesc*) { return ncclSystemError; });
    EXPECT_EQ(recvFree(&comm_, &conn_), ncclSystemError);
  }
  {
    // The bank of a relay in this process (cuMem): the current device tells whether it was imported.
    static_cast<connectMap*>(conn_.transportResources)->sameProcess = 1;
    ScopedHook param(g_loadParam, ParamOverride({{"RCCL_PXN_RECV", 1}}));
    ScopedHook cuMem(g_cuMemEnable, [] { return 1; });
    ScopedHook get(g_hipGetDevice, [](int*) { return hipErrorInvalidValue; });
    EXPECT_EQ(recvFree(&comm_, &conn_), ncclUnhandledCudaError);
  }
}

}  // namespace
