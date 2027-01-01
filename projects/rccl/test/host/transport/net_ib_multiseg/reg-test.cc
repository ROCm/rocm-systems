/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Host-only tests for src/transport/net_ib_multiseg/reg.cc: net_ib/reg-test.cc against the fork
 * (derived_transport_tests.cmake), then the fork's multi-segment tests.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>

#include "fakes/hip_fakes.h"

#undef NET_IB_REG_CC_PATH
#define NET_IB_REG_CC_PATH NET_IB_MSEG_REG_CC_PATH
#define NetIbRegMicrotest NetIbMsegRegMicrotest
#include "transport/derived_transport_tests_begin.h"
#include "transport/net_ib/reg-test.cc"
#include "transport/derived_transport_tests_end.h"

namespace {

// Two adjacent one-page segments, as the range walk returns them; fd 11 and 12 name them.
struct TwoSegmentArgs {
  explicit TwoSegmentArgs(size_t page) : storage(page * 3) {
    segAddrs[0] = storage.data();
    segAddrs[1] = storage.data() + page;
    segLens[0] = segLens[1] = page;
  }
  std::vector<unsigned char> storage;
  void* segAddrs[2];
  size_t segLens[2];
  uint64_t segOffsets[2] = {0, 0};
  int segFds[2] = {11, 12};
  ncclResult_t Register(void* comm, void** handle) {
    return IbMsegRegMrDmaBufMultiSeg(comm, 2, segAddrs, segLens, segOffsets, segFds, NCCL_PTR_CUDA, handle);
  }
};

// A send comm whose rails take `devs` in order.
template <class DevBase>
void InitSendComm(IbMsegSendComm& comm, std::initializer_list<DevBase> devs) {
  comm.base.isSend = true;
  comm.base.vProps.ndevs = static_cast<int>(devs.size());
  int d = 0;
  for (const DevBase& dev : devs) comm.devs[d++].base = dev;
}

// A multi-segment receive comm on one rail.
template <class DevBase>
void InitRecvComm(IbMsegRecvComm& comm, const DevBase& dev) {
  comm.base.isSend = false;
  comm.base.vProps.ndevs = 1;
  comm.devs[0].base = dev;
  comm.useMultiSeg = 1;
}

TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_LaterFailureUnwindsEarlierMrsAndLeavesHandleUntouched) {
  TwoSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  IbMsegSendComm comm{};
  InitSendComm(comm, {MakeDevBase(0), MakeDevBase(1)});
  ibv_mr mrs[2][2]{};
  ScopedHook reg(g_ibvRegDmabufMr, [&mrs](ibv_mr** out, ibv_pd* pd, uint64_t, size_t, uint64_t, int fd, int) {
    const int dev = pd == reinterpret_cast<ibv_pd*>(0x1000) ? 0 : 1;
    const int seg = fd == 11 ? 0 : 1;
    if (seg == 1 && dev == 1) return ncclRemoteError;
    *out = &mrs[seg][dev];
    return ncclSuccess;
  });
  std::vector<ibv_mr*> deregs;
  ScopedHook dereg(g_ibvDeregMr, [&deregs](ibv_mr* mr) {
    deregs.push_back(mr);
    return ncclSuccess;
  });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(args.Register(&comm, &handle), ncclRemoteError);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 4);
  ASSERT_EQ(deregs.size(), 3u);
  for (ibv_mr* mr : {&mrs[0][0], &mrs[0][1], &mrs[1][0]}) {
    EXPECT_EQ(std::count(deregs.begin(), deregs.end(), mr), 1);
  }
  EXPECT_EQ(IbMsegDevs[0].mrCache.population, 0);
  EXPECT_EQ(IbMsegDevs[1].mrCache.population, 0);
}

// The handle keeps one base and offsets, so a segment list with a gap fails before any MR is registered.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_GapBetweenSegmentsFailsBeforeRegistering) {
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  TwoSegmentArgs args(page);
  args.segAddrs[1] = args.storage.data() + 2 * page;
  IbMsegSendComm comm{};
  InitSendComm(comm, {MakeDevBase(0)});
  ScopedHook reg(g_ibvRegDmabufMr,
                 [](ibv_mr**, ibv_pd*, uint64_t, size_t, uint64_t, int, int) { return ncclSuccess; });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(args.Register(&comm, &handle), ncclInternalError);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 0);
}

// A resilient comm replays whole slots, so a multi-segment buffer declines on the send side too.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_ResilientCommDeclinesBeforeRegistering) {
  TwoSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  IbMsegSendComm comm{};
  InitSendComm(comm, {MakeDevBase(0)});
  comm.base.resiliency = reinterpret_cast<IbMsegResiliency*>(0x1);
  ScopedHook reg(g_ibvRegDmabufMr, [](ibv_mr**, ibv_pd*, uint64_t, size_t, uint64_t, int, int) {
    return ncclSuccess;
  });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(args.Register(&comm, &handle), ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 0);
}

// One MR per segment must fit under every rail's max_mr, counting MRs this process already cached; exactly at the
// limit still admits.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_PastTheDeviceMaxMrDeclinesAndAtTheLimitAdmits) {
  TwoSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  IbMsegSendComm comm{};
  InitSendComm(comm, {MakeDevBase(0), MakeDevBase(1)});
  IbMsegDevs[0].maxMr = 2;
  IbMsegDevs[1].maxMr = 2;
  IbMsegDevs[1].mrCache.population = 1;
  ibv_mr mrs[2][2]{};
  ScopedHook reg(g_ibvRegDmabufMr, [&mrs](ibv_mr** out, ibv_pd* pd, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &mrs[fd == 11 ? 0 : 1][pd == reinterpret_cast<ibv_pd*>(0x1000) ? 0 : 1];
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(args.Register(&comm, &handle), ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 0);

  IbMsegDevs[1].mrCache.population = 0;
  ASSERT_EQ(args.Register(&comm, &handle), ncclSuccess);
  EXPECT_EQ(reg.calls, 4);
  EXPECT_EQ(IbMsegDeregMr(&comm, handle), ncclSuccess);
}

TEST_F(NetIbMsegRegMicrotest, DeregMr_MultiSegmentReturnsFirstErrorAndStillDeregistersLaterSegments) {
  TwoSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  IbMsegSendComm comm{};
  InitSendComm(comm, {MakeDevBase(0)});
  ibv_mr mrs[2]{};
  ScopedHook reg(g_ibvRegDmabufMr, [&mrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &mrs[fd == 11 ? 0 : 1];
    return ncclSuccess;
  });
  std::vector<ibv_mr*> deregs;
  ScopedHook dereg(g_ibvDeregMr, [&deregs, &mrs](ibv_mr* mr) {
    deregs.push_back(mr);
    return mr == &mrs[0] ? ncclSystemError : ncclSuccess;
  });
  void* handle = nullptr;

  ASSERT_EQ(args.Register(&comm, &handle), ncclSuccess);
  ASSERT_EQ(static_cast<IbMsegMrHandle*>(handle)->seg.nSegments, 2);

  EXPECT_EQ(IbMsegDeregMr(&comm, handle), ncclSystemError);
  EXPECT_EQ(deregs, (std::vector<ibv_mr*>{&mrs[0], &mrs[1]}));
  EXPECT_EQ(IbMsegDevs[0].mrCache.population, 0);
}

// N segments, each in its own pages; fd 11 + s names segment s.
template <int N>
struct SegmentRunArgs {
  static constexpr int kSegs = N;
  explicit SegmentRunArgs(size_t page) : storage(page * kSegs) {
    for (int s = 0; s < kSegs; s++) {
      segAddrs[s] = storage.data() + s * page;
      segLens[s] = page;
      segOffsets[s] = 0;
      segFds[s] = 11 + s;
    }
  }
  std::vector<unsigned char> storage;
  void* segAddrs[kSegs];
  size_t segLens[kSegs];
  uint64_t segOffsets[kSegs];
  int segFds[kSegs];
  ncclResult_t Register(void* comm, void** handle) {
    return IbMsegRegMrDmaBufMultiSeg(comm, kSegs, segAddrs, segLens, segOffsets, segFds, NCCL_PTR_CUDA, handle);
  }
};

// Past the inline CTS limit.
using WideSegmentArgs = SegmentRunArgs<RCCL_IB_CTS_INLINE_SEGS + 1>;

// A receive registration past the inline limit publishes {va0, offsets, rkeys} in a remote-readable MR.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_RecvPastTheInlineLimitPublishesItsLayout) {
  WideSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  constexpr int kSegs = WideSegmentArgs::kSegs;
  IbMsegRecvComm comm{};
  InitRecvComm(comm, MakeDevBase(0));
  ibv_mr segMrs[kSegs]{};
  ScopedHook regSeg(g_ibvRegDmabufMr, [&segMrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    segMrs[fd - 11].rkey = 0x70 + (fd - 11);
    *out = &segMrs[fd - 11];
    return ncclSuccess;
  });
  ibv_mr layoutMr{};
  layoutMr.rkey = 0x5a;
  void* published = nullptr;
  ScopedHook regLayout(g_ibvRegMr, [&](ibv_mr** out, ibv_pd* pd, void* addr, size_t length, int flags) {
    EXPECT_EQ(pd, reinterpret_cast<ibv_pd*>(0x1000));
    EXPECT_EQ(length, rcclIbLayoutBlobBytes(kSegs, 1));
    EXPECT_EQ(flags, IBV_ACCESS_REMOTE_READ);
    published = addr;
    *out = &layoutMr;
    return ncclSuccess;
  });
  std::vector<ibv_mr*> deregs;
  ScopedHook dereg(g_ibvDeregMr, [&deregs](ibv_mr* mr) {
    deregs.push_back(mr);
    return ncclSuccess;
  });
  void* handle = nullptr;

  ASSERT_EQ(args.Register(&comm, &handle), ncclSuccess);
  auto* h = static_cast<IbMsegMrHandle*>(handle);
  ASSERT_NE(h->seg.layoutBlob, nullptr);
  EXPECT_EQ(h->seg.layoutBlob, published);
  EXPECT_EQ(h->seg.layoutMrs[0], &layoutMr);
  EXPECT_NE(h->seg.layoutGen, 0u);
  EXPECT_EQ(static_cast<uint64_t*>(h->seg.layoutBlob)[0], reinterpret_cast<uint64_t>(args.segAddrs[0]));
  for (int s = 0; s <= kSegs; s++) EXPECT_EQ(rcclIbLayoutBlobOff(h->seg.layoutBlob)[s], h->seg.segOff[s]);
  for (int s = 0; s < kSegs; s++) EXPECT_EQ(rcclIbLayoutBlobRkeys(h->seg.layoutBlob, kSegs, 0)[s], 0x70u + s);

  EXPECT_EQ(IbMsegDeregMr(&comm, handle), ncclSuccess);
  EXPECT_EQ(deregs.size(), static_cast<size_t>(kSegs + 1));
  EXPECT_EQ(std::count(deregs.begin(), deregs.end(), &layoutMr), 1);
}

// A receive past the inline limit needs one MR per segment plus its layout MR, so it is admitted only when max_mr
// has room for both; one short declines before any MR is registered.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_RecvPastTheInlineLimitBudgetsItsLayoutMr) {
  WideSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  constexpr int kSegs = WideSegmentArgs::kSegs;
  IbMsegRecvComm comm{};
  InitRecvComm(comm, MakeDevBase(0));
  ibv_mr segMrs[kSegs]{};
  ScopedHook regSeg(g_ibvRegDmabufMr, [&segMrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &segMrs[fd - 11];
    return ncclSuccess;
  });
  ibv_mr layoutMr{};
  ScopedHook regLayout(g_ibvRegMr, [&layoutMr](ibv_mr** out, ibv_pd*, void*, size_t, int) {
    *out = &layoutMr;
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = reinterpret_cast<void*>(0x1);

  const int savedMaxMr = IbMsegDevs[0].maxMr;
  IbMsegDevs[0].maxMr = kSegs;
  EXPECT_EQ(args.Register(&comm, &handle), ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(regSeg.calls + regLayout.calls, 0) << "the decline comes before any registration";

  IbMsegDevs[0].maxMr = kSegs + 1;
  const ncclResult_t admitted = args.Register(&comm, &handle);
  IbMsegDevs[0].maxMr = savedMaxMr;
  ASSERT_EQ(admitted, ncclSuccess);
  EXPECT_EQ(regSeg.calls, kSegs);
  EXPECT_EQ(regLayout.calls, 1);
  EXPECT_EQ(IbMsegDeregMr(&comm, handle), ncclSuccess);
}

// Only a receive past the inline limit has a layout MR, so a send past it and a receive at it admit at exactly one
// MR per segment.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_SendPastOrRecvAtTheInlineLimitAdmitsAtOneMrPerSegment) {
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  ibv_mr mrs[WideSegmentArgs::kSegs]{};
  ScopedHook reg(g_ibvRegDmabufMr, [&mrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &mrs[fd - 11];
    return ncclSuccess;
  });
  ScopedHook regLayout(g_ibvRegMr, [](ibv_mr**, ibv_pd*, void*, size_t, int) { return ncclSuccess; });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  const int savedMaxMr = IbMsegDevs[0].maxMr;

  WideSegmentArgs wide(page);
  IbMsegSendComm send{};
  InitSendComm(send, {MakeDevBase(0)});
  IbMsegDevs[0].maxMr = WideSegmentArgs::kSegs;
  void* sendHandle = nullptr;
  const ncclResult_t sendRet = wide.Register(&send, &sendHandle);
  if (sendRet == ncclSuccess) EXPECT_EQ(IbMsegDeregMr(&send, sendHandle), ncclSuccess);

  SegmentRunArgs<RCCL_IB_CTS_INLINE_SEGS> atLimit(page);
  IbMsegRecvComm recv{};
  InitRecvComm(recv, MakeDevBase(0));
  IbMsegDevs[0].maxMr = RCCL_IB_CTS_INLINE_SEGS;
  void* recvHandle = nullptr;
  const ncclResult_t recvRet = atLimit.Register(&recv, &recvHandle);
  IbMsegDevs[0].maxMr = savedMaxMr;

  EXPECT_EQ(sendRet, ncclSuccess);
  ASSERT_EQ(recvRet, ncclSuccess);
  EXPECT_EQ(regLayout.calls, 0);
  EXPECT_EQ(IbMsegDeregMr(&recv, recvHandle), ncclSuccess);
}

TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_LayoutRegistrationFailureUnwindsEverySegment) {
  WideSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  constexpr int kSegs = WideSegmentArgs::kSegs;
  IbMsegRecvComm comm{};
  InitRecvComm(comm, MakeDevBase(0));
  ibv_mr segMrs[kSegs]{};
  ScopedHook regSeg(g_ibvRegDmabufMr, [&segMrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &segMrs[fd - 11];
    return ncclSuccess;
  });
  ScopedHook regLayout(g_ibvRegMr, [](ibv_mr**, ibv_pd*, void*, size_t, int) { return ncclRemoteError; });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(args.Register(&comm, &handle), ncclRemoteError);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(dereg.calls, kSegs);
  EXPECT_EQ(IbMsegDevs[0].mrCache.population, 0);
}

// Within the inline limit nothing is published.
TEST_F(NetIbMsegRegMicrotest, RegMrDmaBufMultiSeg_RecvWithinTheInlineLimitPublishesNothing) {
  TwoSegmentArgs args(static_cast<size_t>(sysconf(_SC_PAGESIZE)));
  IbMsegRecvComm comm{};
  InitRecvComm(comm, MakeDevBase(0));
  ibv_mr mrs[2]{};
  ScopedHook reg(g_ibvRegDmabufMr, [&mrs](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    *out = &mrs[fd == 11 ? 0 : 1];
    return ncclSuccess;
  });
  ScopedHook regLayout(g_ibvRegMr, [](ibv_mr**, ibv_pd*, void*, size_t, int) { return ncclSuccess; });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = nullptr;

  ASSERT_EQ(args.Register(&comm, &handle), ncclSuccess);
  EXPECT_EQ(static_cast<IbMsegMrHandle*>(handle)->seg.layoutBlob, nullptr);
  EXPECT_EQ(regLayout.calls, 0);
  EXPECT_EQ(IbMsegDeregMr(&comm, handle), ncclSuccess);
}

#if NCCL_CUMEM_DMABUF_EXPORT_GATE
// A fake VMM range of 64 KiB segments; each export hands out a real /dev/null fd.
constexpr uintptr_t kRangeBase = 0x10000000;
constexpr size_t kRangeSegment = 0x10000;

class NetIbMsegRegRangeMicrotest : public NetIbMsegRegMicrotest {
 protected:
  void SetUp() override {
    NetIbMsegRegMicrotest::SetUp();
    InitSendComm(comm_, {MakeDevBase(0)});
  }

  // Every fd the walk exported must be closed again.
  void ExpectEveryFdClosed() {
    for (int fd : fds_) {
      const bool open = fcntl(fd, F_GETFD) != -1;
      EXPECT_FALSE(open) << "fd " << fd;
      if (open) close(fd);
    }
  }

  IbMsegSendComm comm_{};
  std::vector<int> fds_;
  ScopedHook<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> range_{
      g_hipMemGetAddressRange, [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
        *base = reinterpret_cast<hipDeviceptr_t>(reinterpret_cast<uintptr_t>(ptr) & ~(kRangeSegment - 1));
        *size = kRangeSegment;
        return hipSuccess;
      }};
  ScopedHook<hipError_t(void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long)> export_{
      g_hipMemGetHandleForAddressRange,
      [this](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long) {
        const int fd = open("/dev/null", O_RDONLY);
        *static_cast<int*>(handle) = fd;
        if (fd != -1) fds_.push_back(fd);
        return fd == -1 ? hipErrorInvalidValue : hipSuccess;
      }};
};

TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_RangeRegistrationFailureClosesEveryFdAndLeavesHandleUntouched) {
  ibv_mr firstMr{};
  ScopedHook reg(g_ibvRegDmabufMr, [this, &firstMr](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int fd, int) {
    if (fd != fds_[0]) return ncclRemoteError;
    *out = &firstMr;
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [&firstMr](ibv_mr* mr) {
    EXPECT_EQ(mr, &firstMr);
    return ncclSuccess;
  });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase), 2 * kRangeSegment, NCCL_PTR_CUDA,
                              /*flags=*/0, /*fd=*/-1, &handle),
            ncclRemoteError);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 2);
  EXPECT_EQ(dereg.calls, 1);
  EXPECT_EQ(fds_.size(), 2u);
  ExpectEveryFdClosed();
}

// The handle's tables come from the walk: an unaligned three-segment range gives three starts and four offsets.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_ThreeSegmentRangeSizesTheHandleFromTheWalk) {
  std::array<ibv_mr, 3> mrs{};
  int nReg = 0;
  ScopedHook reg(g_ibvRegDmabufMr, [&](ibv_mr** out, ibv_pd*, uint64_t, size_t, uint64_t, int, int) {
    *out = &mrs[nReg++];
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  constexpr size_t kHead = 0x100;
  void* handle = nullptr;

  ASSERT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase + kHead), 3 * kRangeSegment - 2 * kHead,
                              NCCL_PTR_CUDA, /*flags=*/0, /*fd=*/-1, &handle),
            ncclSuccess);
  auto* h = static_cast<IbMsegMrHandle*>(handle);
  ASSERT_EQ(h->seg.nSegments, 3);
  const uint64_t want[] = {0, kRangeSegment - kHead, 2 * kRangeSegment - kHead, 3 * kRangeSegment - 2 * kHead};
  for (int i = 0; i < 4; i++) EXPECT_EQ(h->seg.segOff[i], want[i]) << "offset " << i;
  EXPECT_EQ(h->seg.base, kRangeBase + kHead);
  EXPECT_EQ(h->seg.base + h->seg.segOff[2], kRangeBase + 2 * kRangeSegment);
  EXPECT_EQ(rcclIbSegMrAt(&h->seg, 2, 0), &mrs[2]);
  EXPECT_EQ(rcclIbSegMrAt(&h->seg, 2, 1), nullptr) << "slots past ndevs stay empty";
  EXPECT_EQ(h->mrs[0], &mrs[0]);
  EXPECT_EQ(IbMsegDeregMr(&comm_, handle), ncclSuccess);
  EXPECT_EQ(dereg.calls, 3);
  ExpectEveryFdClosed();
}

// A range starting inside a mapping registers its first page at that page's offset in the handle's fd.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_InteriorStartRegistersAtTheOffsetInTheHandle) {
  constexpr uintptr_t kHead = 0x1100;
  const uint64_t headPage = kHead & ~(static_cast<uintptr_t>(ncclOsGetPageSize()) - 1);
  std::vector<uint64_t> offsets;
  std::array<ibv_mr, 2> mrs{};
  ScopedHook reg(g_ibvRegDmabufMr, [&](ibv_mr** out, ibv_pd*, uint64_t offset, size_t, uint64_t, int, int) {
    *out = &mrs[offsets.size()];
    offsets.push_back(offset);
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = nullptr;

  ASSERT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase + kHead), 2 * kRangeSegment - kHead,
                              NCCL_PTR_CUDA, /*flags=*/0, /*fd=*/-1, &handle),
            ncclSuccess);
  EXPECT_EQ(offsets, (std::vector<uint64_t>{headPage, 0}));
  EXPECT_EQ(IbMsegDeregMr(&comm_, handle), ncclSuccess);
  ExpectEveryFdClosed();
}

// A host VMM range reports base 0, so each segment runs segSize bytes from where the walk stands.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_BaseZeroRangeStepsBySegmentSize) {
  ScopedHook<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> hostRange(
      g_hipMemGetAddressRange, [](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t) {
        *base = hipDeviceptr_t{};
        *size = kRangeSegment;
        return hipSuccess;
      });
  std::array<ibv_mr, 2> mrs{};
  std::vector<uint64_t> offsets;
  ScopedHook reg(g_ibvRegDmabufMr, [&](ibv_mr** out, ibv_pd*, uint64_t offset, size_t, uint64_t, int, int) {
    *out = &mrs[offsets.size()];
    offsets.push_back(offset);
    return ncclSuccess;
  });
  ScopedHook dereg(g_ibvDeregMr, [](ibv_mr*) { return ncclSuccess; });
  void* handle = nullptr;

  ASSERT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase + 0x100), 2 * kRangeSegment, NCCL_PTR_CUDA,
                              /*flags=*/0, /*fd=*/-1, &handle),
            ncclSuccess);
  auto* h = static_cast<IbMsegMrHandle*>(handle);
  ASSERT_EQ(h->seg.nSegments, 2);
  EXPECT_EQ(h->seg.segOff[1] - h->seg.segOff[0], kRangeSegment);
  EXPECT_EQ(h->seg.segOff[2] - h->seg.segOff[1], kRangeSegment);
  EXPECT_EQ(offsets, (std::vector<uint64_t>{0, 0}));
  EXPECT_EQ(fds_.size(), 2u);
  EXPECT_EQ(IbMsegDeregMr(&comm_, handle), ncclSuccess);
  ExpectEveryFdClosed();
}

// The count stops one past the cap, and the decline comes before any export.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_RangePastTheSegmentCapDeclinesBeforeExport) {
  ScopedHook reg(g_ibvRegDmabufMr, [](ibv_mr**, ibv_pd*, uint64_t, size_t, uint64_t, int, int) {
    return ncclSuccess;
  });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase),
                              (RCCL_IB_REG_SEG_DEFAULT + 4) * kRangeSegment, NCCL_PTR_CUDA, /*flags=*/0, /*fd=*/-1,
                              &handle),
            ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(range_.calls, RCCL_IB_REG_SEG_DEFAULT + 1);
  EXPECT_EQ(reg.calls, 0);
  EXPECT_TRUE(fds_.empty());
}

// The comm-level declines also come before any export.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_ResilientCommDeclinesARangeBeforeExport) {
  comm_.base.resiliency = reinterpret_cast<IbMsegResiliency*>(0x1);
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase), 2 * kRangeSegment, NCCL_PTR_CUDA,
                              /*flags=*/0, /*fd=*/-1, &handle),
            ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_TRUE(fds_.empty());
  comm_.base.resiliency = nullptr;
}

// The export walk re-queries each segment; a mapping that now reports nothing left at the walk pointer declines,
// and the fds already exported are closed.
TEST_F(NetIbMsegRegRangeMicrotest, RegMrDmaBuf_EmptySegmentOnTheExportWalkDeclinesAndClosesItsFds) {
  int queries = 0;
  ScopedHook<hipError_t(hipDeviceptr_t*, size_t*, hipDeviceptr_t)> shrinking(
      g_hipMemGetAddressRange, [&queries](hipDeviceptr_t* base, size_t* size, hipDeviceptr_t ptr) {
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        // Queries 1-2 count both segments, query 3 exports the first; query 4 sees the second one end at ptr.
        const uintptr_t b = ++queries == 4 ? p - kRangeSegment : (p & ~(kRangeSegment - 1));
        *base = reinterpret_cast<hipDeviceptr_t>(b);
        *size = kRangeSegment;
        return hipSuccess;
      });
  ScopedHook reg(g_ibvRegDmabufMr, [](ibv_mr**, ibv_pd*, uint64_t, size_t, uint64_t, int, int) {
    return ncclSuccess;
  });
  void* handle = reinterpret_cast<void*>(0x1);

  EXPECT_EQ(IbMsegRegMrDmaBuf(&comm_, reinterpret_cast<void*>(kRangeBase), 2 * kRangeSegment, NCCL_PTR_CUDA,
                              /*flags=*/0, /*fd=*/-1, &handle),
            ncclInvalidUsage);
  EXPECT_EQ(handle, reinterpret_cast<void*>(0x1));
  EXPECT_EQ(reg.calls, 0);
  EXPECT_EQ(fds_.size(), 1u);
  ExpectEveryFdClosed();
}
#endif

}  // namespace
