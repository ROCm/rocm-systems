/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/rma/rma_proxy.cc.
//
// AICOMRCCL-1851: cover the NCCL 2.30.7 fix of NVIDIA/nccl PR #2187,
// "rma_proxy: fix MR registration type for host-NUMA cpuAccessSignals".
//
// The defect: ncclRmaProxyCtxAllocGraph always passed NCCL_PTR_CUDA when
// registering cpuAccessSignalsDev. But allocMemCPUAccessible only returns
// device memory when GDRCopy is enabled; otherwise it returns host-NUMA pinned
// memory. A net plugin asked to register host memory as device memory rejects
// the registration, so RMA-proxy context creation failed outright. The fix
// derives the type from the GDR handle allocMemCPUAccessible hands back:
// non-NULL means GDRCopy-mapped device memory, NULL means host.
//
// This matters more on ROCm than upstream: GDRCopy is off by default, so the
// host-NUMA arm is the *default* path here, not an edge case.
//
// ncclRmaProxyCtxAllocGraph is file-static, so this TU reaches it by
// #include-ing the production .cc directly (via RMA_PROXY_CC_PATH), the
// standard microtest pattern (see MICROTEST_README.md).
//
// Two seams make these real tests of the fix rather than argument assertions:
//
//   1. allocMemCPUAccessible is a static template in gdrwrap.h, so it cannot be
//      stubbed at link time -- which is an advantage. The test pivots the real
//      helper on the real discriminator, the extern global ncclGdrCopy, and the
//      GDR handle the production code branches on is the one production code
//      produced.
//   2. The network is already an ncclRma_t function-pointer vtable. FakeRma
//      records every registration and, in StrictPlugin*, rejects a host pointer
//      offered as NCCL_PTR_CUDA exactly as a real plugin does -- so the test
//      reproduces the reported failure, not just the wrong argument value.

#include <gtest/gtest.h>

#include <hsa/hsa.h>
#include <fcntl.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "ScopedHook.h"
#include "fakes/hip_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/rccl_mseg_fakes.h"
#include "fakes/rma_fakes.h"
#include "fakes/rocmwrap_fakes.h"

// rma_proxy.cc declares params of its own. Route the generated bodies through
// g_loadParam so they stay per-test controllable and the real ncclLoadParam is
// never linked. Must precede the unit under test.
#include "fakes/param_redirect.h"

// Host cuMem stand-ins, defined after alloc.h and before comm.h brings in gdrwrap.h, so allocMemCPUAccessible
// reaches them. The fixture's retain hook reports these pointers as cuMem.
#include "alloc.h"
static std::set<void*> g_rmaCuMemHostPtrs;
static ncclResult_t FakeRmaCuMemHostAlloc(void** ptr, hipMemGenericAllocationHandle_t*, size_t size) {
    *ptr = std::calloc(1, size);
    if (*ptr == nullptr) return ncclSystemError;
    g_rmaCuMemHostPtrs.insert(*ptr);
    return ncclSuccess;
}
static ncclResult_t FakeRmaCuMemHostFree(void* ptr) {
    if (g_rmaCuMemHostPtrs.erase(ptr) == 0) {
        ADD_FAILURE() << "ncclCuMemHostFree on " << ptr << ", which ncclCuMemHostAlloc did not return";
        return ncclInternalError;
    }
    std::free(ptr);
    return ncclSuccess;
}
#undef ncclCuMemHostAlloc
#define ncclCuMemHostAlloc FakeRmaCuMemHostAlloc
#define ncclCuMemHostFree FakeRmaCuMemHostFree

#include "gin/gin_host.h"
#include "nccl.h"
#include "comm.h"
#include "rma/rma_proxy.h"

// --- Link-satisfying stubs for rma_proxy.cc's non-static externals ---------
//
// Defined here rather than in a shared fakes/ .cc because none of them has an
// owning fakes file today and this is the only binary that needs them.
// Symbols that do have an owning fakes file -- e.g. src/debug.cc's
// ncclSetThreadName, in fakes/nccl_fakes.cc -- must not be redefined here:
// this target links that fakes file.
// They must precede the #include of the unit under test.
// NCCL_PARAM(IbDataDirect, "IB_DATA_DIRECT", 1), declared by src/transport/net_ib/init.cc.
int64_t ncclParamIbDataDirect() { return 1; }
// src/graph/topo.cc and src/bootstrap.cc link seams for ncclRmaProxyConnectOnce.
static int g_localRmaDevCount = -1;
static int g_rmaAllGatherNRanks = 1;
static int g_peerRmaCommCount = 2;
static int g_rmaAllGatherCalls = 0;
static int g_lastSentRmaCommCount = -1;

ncclResult_t ncclTopoGetLocalRmaDevs(struct ncclComm*, int* localRmaDevs, int* localRmaCount) {
    if (g_localRmaDevCount < 0) return ncclInternalError;
    for (int i = 0; i < g_localRmaDevCount; i++) localRmaDevs[i] = i;
    *localRmaCount = g_localRmaDevCount;
    return ncclSuccess;
}

ncclResult_t bootstrapAllGather(void*, void* allData, int size) {
    g_rmaAllGatherCalls++;
    if (size == static_cast<int>(sizeof(int))) {
        int* counts = static_cast<int*>(allData);
        g_lastSentRmaCommCount = counts[0];
        for (int r = 1; r < g_rmaAllGatherNRanks; r++) counts[r] = g_peerRmaCommCount;
    }
    return ncclSuccess;
}
// src/rma/rma_proxy_progress.cc. Only the proxy thread calls it; never started here.
ncclResult_t ncclRmaProxyProgress(ncclRma_t*, void*) { return ncclInternalError; }
// src/rma/rma.cc. Only ncclRmaWantInternalCtx calls it; steered by the tests that drive that function.
static bool g_rmaProxyEnabled = false;
bool ncclRmaProxyEnabled(struct ncclComm*) { return g_rmaProxyEnabled; }
// src/dev_runtime.cc. Only ncclRmaWantInternalCtx calls these two. This target links neither
// dev_runtime.cc nor its fakes, so the LSA topology it asks about is plain values here.
static bool g_devrIsOneLsaTeam = false;
static int g_lsaTeamSize = 1;
bool ncclDevrIsOneLsaTeam(struct ncclComm*) { return g_devrIsOneLsaTeam; }
int computeLsaTeamSize(struct ncclComm*) { return g_lsaTeamSize; }
// Defined by src/init.cc. Not a hook: allocMemCPUAccessible() is a header-static
// template, so this global is the only way to steer it. NULL is production's
// default (NCCL_GDRCOPY_ENABLE defaults to 0) and selects host-NUMA memory.
gdr_t ncclGdrCopy = NULL;
// Defined by src/misc/rocmwrap.cc. 0 keeps allocMemCPUAccessible on the hipHostMalloc arm these tests hook;
// the host cuMem tests turn it on, which sends allocMemCPUAccessible to the stand-ins above.
static int g_rmaCuMemHostEnable = 0;
int ncclCuMemHostEnable() { return g_rmaCuMemHostEnable; }

// Pull the unit under test in directly so its file-static functions are
// reachable. Must come after the stubs and headers above are in scope.
#include RMA_PROXY_CC_PATH

// alloc.h data symbol owned by src/init.cc, referenced by the ncclCudaCalloc
// templates the GDRCopy-on arm walks through. Local because this target does
// not link fakes/comm_fakes.cc.
// Must follow the include, which brings allocationTracker into scope.
struct allocationTracker allocTracker[MAX_ALLOC_TRACK_NGPU] = {};
namespace {

// Sentinel GDRCopy handle. ncclGdrInit() on AMD returns this exact value for a
// supported arch (gdrwrap.h), so using it keeps the test honest about what a
// GDRCopy-enabled comm actually looks like here.
gdr_t const kGdrEnabled = (gdr_t)0x12345678L;

// ===========================================================================
// FakeRma -- stand-in for the RMA network behind the ncclRma_t vtable.
//
// Records every memory registration, and optionally enforces the type check a
// real plugin performs: a buffer that is host memory cannot be registered as
// NCCL_PTR_CUDA. `hostAddrs` is populated by the fixture's hipHostMalloc hook,
// so "is this host memory?" is answered by where the pointer actually came
// from, not by what the test guessed.
// ===========================================================================
struct Registration {
    void*    addr     = nullptr;
    size_t   size     = 0;
    int      type     = 0;
    uint64_t mrFlags  = 0;
    // Set only for regMrSymDmaBuf, with the fd and offset production passed.
    bool     dmaBuf   = false;
    int      fd       = -1;
    uint64_t offset   = 0;
};

struct FakeRma {
    std::vector<Registration> regs;
    std::vector<void*>        deregs;
    // When true, reject a registration whose declared type contradicts the
    // pointer's provenance -- what the net plugin in NVIDIA/nccl PR #2187 did.
    bool             strictMemType = false;
    // Refuse every registration past the first `rejectAfterNReg`. Used to prove
    // the success the other tests assert is a real oracle and not an
    // unconditional pass. -1 disables.
    int              rejectAfterNReg = -1;
    int              regAttempts     = 0;
    // Refuse this many regMrSymDmaBuf calls, as a NIC that rejects the exported fd does.
    int              rejectDmaBuf    = 0;
    // Refuse these registration attempts (1-based), as a NIC that fails an MR on every rank.
    std::set<int>    rejectRegAttempts;
    std::set<void*>* hostAddrs     = nullptr;
    int              destroyCtxCalls = 0;
    // destroyContext handed no context: a createContext that failed and whose cleanup still ran
    // the plugin's destroy. A real plugin dereferences it.
    int              nullDestroyCtxCalls = 0;
    // What createContext returns; anything but ncclSuccess leaves *rmaCtx unset.
    ncclResult_t     createContextResult = ncclSuccess;
    // What the last createContext was handed: its config and a copy of its
    // peerArray (production frees the array once createContext returns).
    ncclRmaConfig_t  createConfig{};
    std::vector<int> createPeers;
    int              ndev            = 2;
    int              listenCalls     = 0;

    const Registration* find(const void* addr) const {
        for (const auto& r : regs) {
            if (r.addr == addr) return &r;
        }
        return nullptr;
    }

    ncclResult_t reg(void* data, size_t size, int type, uint64_t mrFlags, void** mhandle) {
        ++regAttempts;
        if ((rejectAfterNReg >= 0 && regAttempts > rejectAfterNReg) || rejectRegAttempts.count(regAttempts) != 0 ||
            (strictMemType && type == NCCL_PTR_CUDA && hostAddrs != nullptr &&
             hostAddrs->count(data) != 0)) {
            // Mirror a real plugin: the registration is refused, nothing is
            // recorded, and no handle comes back.
            *mhandle = nullptr;
            return ncclInternalError;
        }
        regs.push_back({data, size, type, mrFlags});
        // Non-NULL and stable; production stores it but never dereferences it here.
        *mhandle = reinterpret_cast<void*>(regs.size());
        return ncclSuccess;
    }

    ncclRma_t vtable() {
        ncclRma_t v{};
        v.devices        = &FakeRma::TrampDevices;
        v.listen         = &FakeRma::TrampListen;
        v.createContext  = &FakeRma::TrampCreateContext;
        v.regMrSym       = &FakeRma::TrampRegMrSym;
        v.regMrSymDmaBuf = &FakeRma::TrampRegMrSymDmaBuf;
        v.deregMrSym     = &FakeRma::TrampDeregMrSym;
        v.destroyContext = &FakeRma::TrampDestroyContext;
        return v;
    }

    static FakeRma* current;

    // Production's rmaCtx and rmaCollComm are distinct objects: rmaCollComm from
    // connect(), rmaCtx from createContext(collComm, ...). Keep them distinct here
    // too, so production cannot pass one where the other belongs.
    struct Handle { FakeRma* rma; };
    Handle ctxH{this};
    Handle collH{this};

private:
    static FakeRma* Rma(void* h) { return static_cast<Handle*>(h)->rma; }
    static ncclResult_t TrampDevices(int* ndev) {
        *ndev = current ? current->ndev : 0;
        return ncclSuccess;
    }
    static ncclResult_t TrampListen(void*, int, void*, void**) {
        if (current) ++current->listenCalls;
        return ncclSuccess;
    }
    static ncclResult_t TrampCreateContext(void* collComm, ncclRmaConfig_t* config, void** rmaCtx) {
        FakeRma* rma      = Rma(collComm);
        if (rma->createContextResult != ncclSuccess) return rma->createContextResult;
        rma->createConfig = *config;
        rma->createPeers.assign(config->peerArray,
                                config->peerArray + (config->peerArray ? config->peerArrayCount : 0));
        *rmaCtx = &rma->ctxH;
        return ncclSuccess;
    }
    static ncclResult_t TrampRegMrSym(void* collComm, void* data, size_t size, int type,
                                      uint64_t mrFlags, void** mhandle) {
        return Rma(collComm)->reg(data, size, type, mrFlags, mhandle);
    }
    static ncclResult_t TrampRegMrSymDmaBuf(void* collComm, void* data, size_t size, int type,
                                            uint64_t offset, int fd, uint64_t mrFlags,
                                            void** mhandle) {
        FakeRma* rma = Rma(collComm);
        if (rma->rejectDmaBuf > 0) {
            --rma->rejectDmaBuf;
            *mhandle = nullptr;
            return ncclSystemError;
        }
        ncclResult_t res = rma->reg(data, size, type, mrFlags, mhandle);
        if (res == ncclSuccess) {
            rma->regs.back().dmaBuf = true;
            rma->regs.back().fd     = fd;
            rma->regs.back().offset = offset;
        }
        return res;
    }
    static ncclResult_t TrampDeregMrSym(void* collComm, void* mhandle) {
        Rma(collComm)->deregs.push_back(mhandle);
        return ncclSuccess;
    }
    static ncclResult_t TrampDestroyContext(void* rmaCtx) {
        if (rmaCtx == nullptr) {
            if (current) ++current->nullDestroyCtxCalls;
            return ncclInvalidArgument;
        }
        ++Rma(rmaCtx)->destroyCtxCalls;
        return ncclSuccess;
    }
};

FakeRma* FakeRma::current = nullptr;

// ===========================================================================
// Fixture: builds the minimum ncclComm a context needs, then drives the public
// lifecycle a production client uses -- ncclRmaProxyCreateContext, which runs
// ncclRmaProxyCtxAllocGraph, and ncclRmaProxyDestroyContext.
// ===========================================================================
class RmaProxyAllocGraphTest : public ::testing::Test {
protected:
    static constexpr int kNRanks    = 4;
    static constexpr int kNumRmaSig = 2;
    // The function derives this itself; recomputed here so the assertions do
    // not simply echo whatever production passed.
    static constexpr size_t kSignalsBufSize =
        static_cast<size_t>(kNRanks) * kNumRmaSig * sizeof(uint64_t);
    static constexpr size_t kFlushBufSize = static_cast<size_t>(kNRanks) * sizeof(uint64_t);

    std::unique_ptr<ncclComm>  comm_;
    // Owned by production: allocated in ncclRmaProxyCreateContext, released in
    // ncclRmaProxyDestroyContext.
    ncclRmaProxyCtx*           ctx_ = nullptr;
    ncclNetProperties_t        props_{};
    FakeRma                    rmaNet_;
    ncclRma_t                  rma_{};

    // Every pointer hipHostMalloc handed out during the test. FakeRma consults
    // this to decide whether a NCCL_PTR_CUDA registration is a lie.
    std::set<void*> hostAddrs_;
    std::unique_ptr<ScopedHook<hipError_t(void**, std::size_t, unsigned)>> hostMallocHook_;
    std::unique_ptr<ScopedHook<hipError_t(void*)>> hostFreeHook_;
    bool failHostMalloc_ = false;
    std::unique_ptr<ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)>> cuMemRetainHook_;
    std::unique_ptr<ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)>> cuMemReleaseHook_;

    gdr_t savedGdrCopy_ = NULL;

    void SetUp() override {
        ResetHipFakes();
        ResetRmaFakes();
        ResetNcclFakes();

        savedGdrCopy_ = ncclGdrCopy;
        ncclGdrCopy   = NULL;  // production default: GDRCopy off
        g_rmaCuMemHostEnable = 0;
        for (void* p : g_rmaCuMemHostPtrs) std::free(p);  // left by a test that failed before destroying its context
        g_rmaCuMemHostPtrs.clear();
        FakeRma::current       = &rmaNet_;
        g_localRmaDevCount     = -1;
        g_rmaAllGatherNRanks   = 1;
        g_peerRmaCommCount     = 2;
        g_rmaAllGatherCalls    = 0;
        g_lastSentRmaCommCount = -1;
        g_rmaProxyEnabled      = false;
        g_devrIsOneLsaTeam     = false;
        g_lsaTeamSize          = 1;
        // DMABUF_ENABLE=0 keeps ncclRmaProxyRegMrSym on its plain regMrSym arm: the
        // DMA-BUF arm reaches hsa_amd_portable_export_dmabuf through a function
        // pointer no host-only build can satisfy.
        g_loadParam = [](const char* env, int64_t deftVal) {
            return std::strcmp(env, "DMABUF_ENABLE") == 0 ? 0 : deftVal;
        };

        // The GDRCopy-on arm runs ncclGdrCudaCalloc -> ncclCudaCallocDebug,
        // which walks getSideStream() (real getBusId, from src/misc/utils.cc)
        // and then the no-side-stream fallback: create stream, allocate,
        // memsetAsync, synchronize, destroy. Open each of those gates; the
        // allocation seams already malloc for real, so the buffer the test
        // later inspects is genuine memory.
        g_hipDeviceGetPCIBusIdResult = hipSuccess;
        g_hipStreamCreateResult      = hipSuccess;
        g_hipAsyncOpsResult          = hipSuccess;
        g_hipStreamSynchronize       = [](hipStream_t) { return hipSuccess; };
        // Keep ncclCudaCalloc off the cuMem arm, which needs a real driver.
        g_cuMemEnable = [] { return 0; };
        // ncclRmaProxyDestroyContext's GDR arm reaches ncclCudaFree, which
        // queries the allocation range for its accounting before cudaFree.
        g_hipMemGetAddressRange = [](hipDeviceptr_t* pbase, std::size_t* psize,
                                     hipDeviceptr_t dptr) {
            if (pbase != nullptr) *pbase = dptr;
            if (psize != nullptr) *psize = 0;
            return hipSuccess;
        };

        hostMallocHook_ = std::make_unique<ScopedHook<hipError_t(void**, std::size_t, unsigned)>>(
            g_hipHostMalloc, [this](void** ptr, std::size_t size, unsigned) {
                void* p = failHostMalloc_ ? nullptr : std::malloc(size);
                if (p == nullptr) return hipErrorOutOfMemory;
                *ptr = p;
                hostAddrs_.insert(p);
                return hipSuccess;
            });
        // Host cuMem handed to hipHostFree is a test failure, and is left for ncclCuMemHostFree or SetUp to free.
        hostFreeHook_ = std::make_unique<ScopedHook<hipError_t(void*)>>(g_hipHostFree, [this](void* ptr) {
            if (g_rmaCuMemHostPtrs.count(ptr) != 0) {
                ADD_FAILURE() << "hipHostFree on host cuMem " << ptr;
                return hipErrorInvalidValue;
            }
            hostAddrs_.erase(ptr);
            std::free(ptr);
            return hipSuccess;
        });
        // freeMemCPUAccessible tells host cuMem from hipHostMalloc memory by retaining its handle.
        cuMemRetainHook_ = std::make_unique<ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)>>(
            g_hipMemRetainAllocationHandle, [](hipMemGenericAllocationHandle_t* handle, void* addr) {
                if (g_rmaCuMemHostPtrs.count(addr) == 0) return hipErrorInvalidValue;
                *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
                return hipSuccess;
            });
        cuMemReleaseHook_ = std::make_unique<ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)>>(
            g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });

        comm_ = std::make_unique<ncclComm>();
        comm_->rank              = 0;
        comm_->nRanks            = kNRanks;
        // CreateContext builds its peerArray over the rail; a base stride of 1
        // (one rail spanning every rank) is what init.cc picks for a flat comm.
        comm_->rmaBaseStride       = 1;
        comm_->rmaBaseStride_rcp32 = idivRcp32(1u);
        comm_->config.numRmaSig  = kNumRmaSig;
        comm_->memManager        = nullptr;
        ncclMemoryStackConstruct(&comm_->memPermanent);

        // A capable NIC, so no registration below can be steered by a missing
        // capability. The DMA-BUF bit is nonetheless never consulted here:
        // ncclRmaProxyRegMrSym tests ncclParamDmaBufEnable() first, and the
        // fixture pins that to 0 (see DMABUF_ENABLE above).
        props_.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_CUDA | NCCL_PTR_DMABUF;
        // Drives maxInflightRequests and the circular-buffer queue size; 0
        // would leave production sanitizing down to a zero-length queue.
        props_.maxRecvs   = 1;

        rmaNet_.hostAddrs = &hostAddrs_;
        rma_ = rmaNet_.vtable();
        comm_->rmaState.rmaProxyState.ncclRma = &rma_;
    }

    void TearDown() override {
        DestroyCtx();
        // persistentQueues / inProgressQueues live on this stack, not the heap.
        ncclMemoryStackDestruct(&comm_->memPermanent);
        hostFreeHook_.reset();
        hostMallocHook_.reset();
        cuMemReleaseHook_.reset();
        cuMemRetainHook_.reset();
        ncclGdrCopy = savedGdrCopy_;
        g_rmaCuMemHostEnable = 0;
        ResetRmaFakes();
        ResetHipFakes();
        ResetNcclFakes();
    }

    // The entry point a production client calls. On failure production destroys
    // the partial context itself, so ctx_ is only adopted on success.
    ncclResult_t CreateCtx(int rankStride = 1) {
        void* out = nullptr;
        const int destroysBefore = rmaNet_.destroyCtxCalls;
        ncclResult_t res =
            ncclRmaProxyCreateContext(comm_.get(), &rmaNet_.collH, rankStride, props_, 0, &out);
        if (res == ncclSuccess) {
            ctx_ = static_cast<ncclRmaProxyCtx*>(out);
            // A successful create must not have torn the context back down.
            EXPECT_EQ(destroysBefore, rmaNet_.destroyCtxCalls);
        }
        return res;
    }

    void DestroyCtx() {
        if (ctx_ == nullptr) return;
        EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyContext(&rma_, ctx_));
        ctx_ = nullptr;
        // Production has released every CPU-accessible buffer it allocated, so
        // no recorded address is live. Stale entries would otherwise make the
        // next arm's provenance check fire on a recycled pointer.
        hostAddrs_.clear();
        // The registration log now refers to freed pointers.
        rmaNet_.regs.clear();
    }

    // Preamble shared by the two tests that sweep both GDR arms in a loop:
    // select the arm, tear the previous pass's context down (a no-op on the
    // first pass), and rebuild. Wrap call sites in ASSERT_NO_FATAL_FAILURE --
    // a failed ASSERT here only returns from this helper.
    void ReCreateCtxForArm(gdr_t gdr) {
        DestroyCtx();
        ncclGdrCopy = gdr;
        ASSERT_EQ(ncclSuccess, CreateCtx()) << "gdr=" << (void*)gdr;
    }

    // The cpuAccessSignals registration, located by the address production
    // actually allocated (not by position in the call sequence).
    const Registration* CpuAccessSignalsReg() const {
        return rmaNet_.find(ctx_->cpuAccessSignalsDev);
    }
    const Registration* FlushBufReg() const { return rmaNet_.find(ctx_->flushBufDev); }
};

// ---------------------------------------------------------------------------
// The regression anchor. GDRCopy off -- ROCm's default -- so
// allocMemCPUAccessible returns host-NUMA pinned memory and nulls the GDR
// handle. Pre-fix, this registration went out as NCCL_PTR_CUDA.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, GdrCopyOff_RegistersCpuAccessSignalsAsHost) {
    ncclGdrCopy = NULL;

    ASSERT_EQ(ncclSuccess, CreateCtx());

    // Premise check: the allocator really did take the host arm. Without this,
    // a change that made allocMemCPUAccessible always return device memory
    // would leave the type assertion below passing for the wrong reason.
    EXPECT_EQ(nullptr, ctx_->cpuAccessSignalsGdrHandle);
    ASSERT_NE(nullptr, ctx_->cpuAccessSignalsDev);

    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg) << "cpuAccessSignalsDev was never registered";
    EXPECT_EQ(NCCL_PTR_HOST, reg->type)
        << "host-NUMA cpuAccessSignals registered as device memory (NVIDIA/nccl PR #2187)";
    EXPECT_EQ(kSignalsBufSize, reg->size);
}

// ---------------------------------------------------------------------------
// The other arm. GDRCopy on -> allocMemCPUAccessible returns GDRCopy-mapped
// device memory with a non-NULL handle, and the registration must stay CUDA.
// Pins the fix against an over-correction to an unconditional NCCL_PTR_HOST.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, GdrCopyOn_RegistersCpuAccessSignalsAsCuda) {
    ncclGdrCopy = kGdrEnabled;

    ASSERT_EQ(ncclSuccess, CreateCtx());

    ASSERT_NE(nullptr, ctx_->cpuAccessSignalsGdrHandle)
        << "GDRCopy path did not produce a handle; the premise of this test is gone";
    ASSERT_NE(nullptr, ctx_->cpuAccessSignalsDev);

    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg) << "cpuAccessSignalsDev was never registered";
    EXPECT_EQ(NCCL_PTR_CUDA, reg->type);
    // ncclGdrCudaCalloc rounds its allocation up to GPU_PAGE_SIZE, so this is
    // the arm where a registration sized from the padded block instead of
    // signalsBufSize would otherwise go unnoticed.
    EXPECT_EQ(kSignalsBufSize, reg->size);
}

// ---------------------------------------------------------------------------
// The defect as reported, rather than as an argument value: a plugin that
// rejects a host pointer offered as device memory. Pre-fix this made
// ncclRmaProxyCtxAllocGraph -- and so RMA-proxy context creation -- fail.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, StrictPluginRejectsWrongMemoryType_AllocGraphStillSucceeds) {
    ncclGdrCopy          = NULL;
    rmaNet_.strictMemType = true;

    ASSERT_EQ(ncclSuccess, CreateCtx())
        << "net plugin rejected the cpuAccessSignals registration due to wrong memory type "
           "(NVIDIA/nccl PR #2187)";

    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg);
    EXPECT_EQ(NCCL_PTR_HOST, reg->type);
}

// ---------------------------------------------------------------------------
// Negative control for the three tests above. They all assert context creation
// returns ncclSuccess, which is only evidence if a refused cpuAccessSignals
// registration can still make it fail -- i.e. if the NCCLCHECK around that
// registration really does propagate. Pin that oracle.
//
// Registration order under ncclRmaProxyCreateContext is signalsDev (from
// ncclRmaProxyCtxAlloc), then cpuAccessSignals, then flushBuf. Allowing exactly
// one registration therefore refuses the cpuAccessSignals one specifically; the
// size check below fails loudly if that order ever changes.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, PluginRefusesCpuAccessSignalsRegistration_CreateContextFails) {
    ncclGdrCopy             = NULL;
    rmaNet_.rejectAfterNReg = 1;

    EXPECT_NE(ncclSuccess, CreateCtx())
        << "a refused MR registration did not propagate out of "
           "ncclRmaProxyCtxAllocGraph; the ncclSuccess assertions in the other "
           "tests prove nothing";
    // Production stopped at the refusal: signalsDev got through, nothing after.
    EXPECT_EQ(1u, rmaNet_.regs.size());
}

// A collective backend fails a refused registration on every rank, so ranks whose graph signals were never host
// cuMem retry too, or the ranks that moved theirs to hipHostMalloc would wait on them.
TEST_F(RmaProxyAllocGraphTest, RefusedCpuAccessSignalsRegistrationIsRetriedOnce) {
    for (gdr_t gdr : {(gdr_t)NULL, kGdrEnabled}) {
        SCOPED_TRACE(testing::Message() << "gdr=" << (void*)gdr);
        ncclGdrCopy               = gdr;
        rmaNet_.regAttempts       = 0;
        rmaNet_.rejectRegAttempts = {2};  // signalsDev registers first
        ASSERT_EQ(ncclSuccess, CreateCtx());
        EXPECT_EQ(4, rmaNet_.regAttempts);  // signalsDev, the refused signals, their retry, flushBuf
        EXPECT_NE(nullptr, CpuAccessSignalsReg());
        DestroyCtx();

        // Once: a second refusal fails the context instead of retrying again.
        rmaNet_.regAttempts       = 0;
        rmaNet_.rejectRegAttempts = {2, 3};
        EXPECT_NE(ncclSuccess, CreateCtx());
        EXPECT_EQ(3, rmaNet_.regAttempts);
    }
}

// ---------------------------------------------------------------------------
// The flush buffer in the same function is allocated with
// hipExtMallocWithFlags(hipDeviceMallocFinegrained) regardless of GDRCopy, so
// its registration is unconditionally NCCL_PTR_CUDA. Guards against the fix
// leaking one line further down.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, FlushBufferStaysCudaOnBothGdrArms) {
    for (gdr_t gdr : {(gdr_t)NULL, kGdrEnabled}) {
        ASSERT_NO_FATAL_FAILURE(ReCreateCtxForArm(gdr));

        const Registration* reg = FlushBufReg();
        ASSERT_NE(nullptr, reg) << "flushBufDev was never registered, gdr=" << (void*)gdr;
        EXPECT_EQ(NCCL_PTR_CUDA, reg->type) << "gdr=" << (void*)gdr;
        EXPECT_EQ(kFlushBufSize, reg->size) << "gdr=" << (void*)gdr;
    }
}

// allocMemCPUAccessible / freeMemCPUAccessible's host arm runs while a graph
// capture may be active. Each hipHostMalloc and hipHostFree is bracketed by a
// switch to relaxed capture mode and a restore of the mode the thread held on
// entry. The thread starts in thread-local mode so a second request for
// relaxed cannot be mistaken for that restore.
TEST_F(RmaProxyAllocGraphTest, GdrCopyOff_RelaxesCaptureModeAroundHostAllocAndFree) {
    ncclGdrCopy = NULL;
    hipStreamCaptureMode threadMode = hipStreamCaptureModeThreadLocal;
    std::vector<std::string> trace;

    ScopedHook<hipError_t(hipStreamCaptureMode*)> exchange(
        g_hipThreadExchangeStreamCaptureMode, [&](hipStreamCaptureMode* mode) {
            trace.push_back("exchange:" + std::to_string(static_cast<int>(*mode)));
            hipStreamCaptureMode previous = *mode;
            *mode = threadMode;
            threadMode = previous;
            return hipSuccess;
        });
    // Shadows the fixture hook for this test. Keep hostAddrs_ in step so the
    // registration provenance check still sees these pointers.
    ScopedHook<hipError_t(void**, std::size_t, unsigned)> mallocTrace(
        g_hipHostMalloc, [this, &trace](void** ptr, std::size_t size, unsigned) {
            trace.push_back("hostMalloc");
            void* p = std::malloc(size);
            if (p == nullptr) return hipErrorOutOfMemory;
            *ptr = p;
            hostAddrs_.insert(p);
            return hipSuccess;
        });
    ScopedHook<hipError_t(void*)> freeTrace(g_hipHostFree, [this, &trace](void* ptr) {
        trace.push_back("hostFree");
        hostAddrs_.erase(ptr);
        std::free(ptr);
        return hipSuccess;
    });

    ASSERT_EQ(ncclSuccess, CreateCtx());
    DestroyCtx();

    const std::string relaxed = "exchange:" + std::to_string(static_cast<int>(hipStreamCaptureModeRelaxed));
    const std::string restored = "exchange:" + std::to_string(static_cast<int>(hipStreamCaptureModeThreadLocal));
    ASSERT_FALSE(trace.empty());
    // The free's cuMem probe is a bracket of its own, with no host call inside.
    for (size_t i = 0; i + 1 < trace.size();) {
        if (trace[i] == relaxed && trace[i + 1] == restored) trace.erase(trace.begin() + i, trace.begin() + i + 2);
        else i++;
    }
    ASSERT_EQ(0u, trace.size() % 3) << "a host alloc or free was not bracketed by two exchanges";
    bool sawMalloc = false;
    bool sawFree = false;
    for (size_t i = 0; i < trace.size(); i += 3) {
        EXPECT_EQ(relaxed, trace[i]) << i;
        EXPECT_TRUE(trace[i + 1] == "hostMalloc" || trace[i + 1] == "hostFree") << trace[i + 1];
        EXPECT_EQ(restored, trace[i + 2]) << i;
        sawMalloc = sawMalloc || trace[i + 1] == "hostMalloc";
        sawFree = sawFree || trace[i + 1] == "hostFree";
    }
    EXPECT_TRUE(sawMalloc);
    EXPECT_TRUE(sawFree);
    // The last restore put the thread back where the test started.
    EXPECT_EQ(hipStreamCaptureModeThreadLocal, threadMode);
}

// ---------------------------------------------------------------------------
// The per-peer in-flight limit is the plugin's request count after the
// multi-segment cap for the comm's rcclMultiSegRma.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, MaxInflightRequestsTakesTheMultiSegmentCap) {
    props_.maxRecvs = 4;
    comm_->rcclMultiSegRma = true;
    std::vector<std::pair<bool, uint32_t>> calls;
    ScopedHook cap(g_rmaMaxInflightRequests, [&](bool multiSeg, uint32_t n) {
        calls.emplace_back(multiSeg, n);
        return 32u;
    });
    ASSERT_EQ(ncclSuccess, CreateCtx());
    EXPECT_EQ(32u, ctx_->maxInflightRequests);
    ASSERT_EQ(1u, calls.size());
    EXPECT_TRUE(calls[0].first);
    EXPECT_EQ(uint32_t{NCCL_NET_MAX_REQUESTS * 4}, calls[0].second);
}

// ---------------------------------------------------------------------------
// The RMA_USE_DMABUF=0 default strips DMA-BUF only from a NIC that takes GPU VAs: one without NCCL_PTR_CUDA
// registers GPU memory only through DMA-BUF. RMA_USE_DMABUF=1 keeps it everywhere.
// ---------------------------------------------------------------------------
TEST(RmaProxyStripDmaBufTest, DefaultStripsOnlyWhereTheNicTakesGpuVas) {
    for (int useDmaBuf : {0, 1}) {
        ScopedHook param(g_loadParam, ParamOverride({{"RCCL_RMA_USE_DMABUF", useDmaBuf}}));
        for (int cuda : {0, NCCL_PTR_CUDA}) {
            SCOPED_TRACE(testing::Message() << "RMA_USE_DMABUF=" << useDmaBuf << " cuda=" << cuda);
            ncclNetProperties_t props{};
            props.ptrSupport = NCCL_PTR_HOST | NCCL_PTR_DMABUF | cuda;
            rcclRmaProxyStripDmaBuf(&props);
            EXPECT_EQ(useDmaBuf == 0 && cuda != 0, (props.ptrSupport & NCCL_PTR_DMABUF) == 0);
            EXPECT_EQ(NCCL_PTR_HOST | cuda, props.ptrSupport & ~NCCL_PTR_DMABUF);
        }
    }
}

#if NCCL_CUMEM_HOST_GATE && NCCL_CUMEM_DMABUF_EXPORT_GATE
// ---------------------------------------------------------------------------
// Host cuMem has no pages ibv_reg_mr can pin, so a host registration of it goes through its DMA-BUF fd.
// Host memory that is not a cuMem allocation keeps the plain registration.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, HostCuMemRegistersThroughItsDmaBuf_OtherHostMemoryStaysPlain_FailedExportFails) {
    ScopedHook<int64_t(const char*, int64_t)> dmaBufOn(g_loadParam, ParamOverride({{"DMABUF_ENABLE", 1}}));
    g_rmaCuMemHostEnable = 1;
    char cuMemBuf[64] = {};
    char otherBuf[64] = {};
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t*, void*)> retain(
        g_hipMemRetainAllocationHandle, [&](hipMemGenericAllocationHandle_t* handle, void* addr) {
            if (addr != cuMemBuf) return hipErrorInvalidValue;
            *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(0x77);
            return hipSuccess;
        });
    ScopedHook<hipError_t(hipMemGenericAllocationHandle_t)> release(
        g_hipMemRelease, [](hipMemGenericAllocationHandle_t) { return hipSuccess; });
    std::vector<int> fds;
    hipError_t exportResult = hipSuccess;
    ScopedHook<hipError_t(void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long)> exporter(
        g_hipMemGetHandleForAddressRange,
        [&](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long) {
            if (exportResult != hipSuccess) return exportResult;
            int fd = open("/dev/null", O_RDONLY);
            fds.push_back(fd);
            *static_cast<int*>(handle) = fd;
            return hipSuccess;
        });
    void* mh = nullptr;
    ASSERT_EQ(ncclSuccess, ncclRmaProxyRegMrSym(&rma_, &rmaNet_.collH, props_, cuMemBuf, sizeof(cuMemBuf),
                                                NCCL_PTR_HOST, NCCL_NET_MR_FLAG_FORCE_SO, &mh));
    ASSERT_EQ(1u, rmaNet_.regs.size());
    ASSERT_EQ(1u, fds.size());
    EXPECT_TRUE(rmaNet_.regs[0].dmaBuf);
    EXPECT_EQ(fds[0], rmaNet_.regs[0].fd);
    EXPECT_EQ(NCCL_PTR_HOST, rmaNet_.regs[0].type);
    EXPECT_EQ((uint64_t)NCCL_NET_MR_FLAG_FORCE_SO, rmaNet_.regs[0].mrFlags);
    EXPECT_EQ(-1, fcntl(fds[0], F_GETFD)) << "the exported fd was left open";

    ASSERT_EQ(ncclSuccess, ncclRmaProxyRegMrSym(&rma_, &rmaNet_.collH, props_, otherBuf, sizeof(otherBuf),
                                                NCCL_PTR_HOST, 0, &mh));
    ASSERT_EQ(2u, rmaNet_.regs.size());
    EXPECT_FALSE(rmaNet_.regs[1].dmaBuf);

    // ibv_reg_mr can't pin host cuMem, so a failed export fails the registration instead of falling back.
    exportResult = hipErrorNotSupported;
    EXPECT_EQ(ncclSystemError, ncclRmaProxyRegMrSym(&rma_, &rmaNet_.collH, props_, cuMemBuf, sizeof(cuMemBuf),
                                                    NCCL_PTR_HOST, 0, &mh));
    EXPECT_EQ(2u, rmaNet_.regs.size());
    EXPECT_EQ(1u, fds.size());
}

// Host cuMem on, DMA-BUF on and exportable; the GPU buffers' ROCr export fails, so they register plain and only the
// host cuMem path is under test.
class RmaProxyHostCuMemDmaBufTest : public RmaProxyAllocGraphTest {
protected:
    using ExportFn = hipError_t(void*, hipDeviceptr_t, size_t, hipMemRangeHandleType, unsigned long long);
    std::unique_ptr<ScopedHook<int64_t(const char*, int64_t)>> dmaBufOn_;
    std::unique_ptr<ScopedHook<ExportFn>> export_;
    std::vector<int> fds_;

    void SetUp() override {
        RmaProxyAllocGraphTest::SetUp();
        dmaBufOn_ = std::make_unique<ScopedHook<int64_t(const char*, int64_t)>>(
            g_loadParam, ParamOverride({{"DMABUF_ENABLE", 1}}));
        export_ = std::make_unique<ScopedHook<ExportFn>>(
            g_hipMemGetHandleForAddressRange, [this](void* handle, hipDeviceptr_t, size_t, hipMemRangeHandleType,
                                                     unsigned long long) {
                fds_.push_back(open("/dev/null", O_RDONLY));
                *static_cast<int*>(handle) = fds_.back();
                return hipSuccess;
            });
        pfn_hsa_amd_portable_export_dmabuf = FailExportDmaBuf;
        g_rmaCuMemHostEnable = 1;
        ncclGdrCopy = NULL;
    }
    void TearDown() override {
        pfn_hsa_amd_portable_export_dmabuf = nullptr;
        export_.reset();
        dmaBufOn_.reset();
        RmaProxyAllocGraphTest::TearDown();
    }
};

// Graph signals on host cuMem register through DMA-BUF even where NCCL_RMA_USE_DMABUF=0 strips it for a NIC that
// takes GPU VAs: that strip applies only to GDRCopy memory.
TEST_F(RmaProxyHostCuMemDmaBufTest, HostCuMemGraphSignalsKeepDmaBufWhereGpuMemoryStripsIt) {
    ASSERT_NE(0, props_.ptrSupport & NCCL_PTR_CUDA) << "premise: the NIC takes GPU VAs, so the strip would apply";
    ASSERT_EQ(ncclSuccess, CreateCtx());
    ASSERT_EQ(1u, g_rmaCuMemHostPtrs.count(ctx_->cpuAccessSignals)) << "graph signals did not take host cuMem";
    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg);
    EXPECT_EQ(NCCL_PTR_HOST, reg->type);
    EXPECT_TRUE(reg->dmaBuf) << "host cuMem graph signals fell back to ibv_reg_mr";
    EXPECT_EQ(-1, fcntl(reg->fd, F_GETFD)) << "the exported fd was left open";
    DestroyCtx();
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty());
}

// A NIC that refuses the DMA-BUF registration doesn't fail the context: the graph signals move to hipHostMalloc
// and register through ibv_reg_mr.
TEST_F(RmaProxyHostCuMemDmaBufTest, RefusedDmaBufMovesGraphSignalsToHipHostMalloc) {
    rmaNet_.rejectDmaBuf = 1;
    ASSERT_EQ(ncclSuccess, CreateCtx());
    EXPECT_EQ(0, rmaNet_.rejectDmaBuf) << "premise: the signals tried DMA-BUF first";
    ASSERT_EQ(1u, fds_.size());
    EXPECT_EQ(-1, fcntl(fds_[0], F_GETFD)) << "the refused fd was left open";
    EXPECT_EQ(1u, g_rmaCuMemHostPtrs.count(ctx_->opSeqs));
    EXPECT_EQ(0u, g_rmaCuMemHostPtrs.count(ctx_->cpuAccessSignals)) << "the refused host cuMem was not freed";
    EXPECT_EQ(1u, hostAddrs_.count(ctx_->cpuAccessSignals)) << "graph signals did not move to hipHostMalloc";
    EXPECT_EQ(ctx_->cpuAccessSignals, ctx_->cpuAccessSignalsDev);
    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg);
    EXPECT_EQ(NCCL_PTR_HOST, reg->type);
    EXPECT_FALSE(reg->dmaBuf);
    DestroyCtx();
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty()) << "a host cuMem buffer was freed through the wrong call or leaked";
}

// A rank that cannot get the pinned replacement still joins the retry, on its host cuMem, as its peers retry too.
TEST_F(RmaProxyHostCuMemDmaBufTest, FailedHipHostMallocStillRetriesOnTheHostCuMem) {
    rmaNet_.rejectDmaBuf = 2;
    failHostMalloc_ = true;
    EXPECT_NE(ncclSuccess, CreateCtx());
    EXPECT_EQ(0, rmaNet_.rejectDmaBuf) << "the signals did not retry through DMA-BUF";
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty()) << "the failed context leaked host cuMem";
}
#endif

// Without DMA-BUF the NIC can't register host cuMem, so the graph signals it registers stay on hipHostMalloc and
// ibv_reg_mr while the buffers only the GPU and proxy share keep host cuMem. Runs in gate-off builds too.
TEST_F(RmaProxyAllocGraphTest, HostCuMemWithoutDmaBuf_GraphSignalsStayOnHipHostMalloc) {
    g_rmaCuMemHostEnable = 1;
    ncclGdrCopy = NULL;

    ASSERT_EQ(ncclSuccess, CreateCtx());
    EXPECT_EQ(1u, g_rmaCuMemHostPtrs.count(ctx_->opSeqs));
    EXPECT_EQ(0u, g_rmaCuMemHostPtrs.count(ctx_->cpuAccessSignals));
    EXPECT_EQ(1u, hostAddrs_.count(ctx_->cpuAccessSignals)) << "graph signals did not come from hipHostMalloc";
    const Registration* reg = CpuAccessSignalsReg();
    ASSERT_NE(nullptr, reg);
    EXPECT_EQ(NCCL_PTR_HOST, reg->type);
    EXPECT_FALSE(reg->dmaBuf);
    DestroyCtx();
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty()) << "a host cuMem buffer was freed through the wrong call or leaked";
}

// The probe result is per device and a reclaim may run with another device current, so host cuMem is freed by what
// the pointer is, not by the current device's probe result.
TEST_F(RmaProxyAllocGraphTest, HostCuMemIsFreedAsCuMemWhileTheCurrentDeviceReportsItOff) {
    g_rmaCuMemHostEnable = 1;
    ASSERT_EQ(ncclSuccess, CreateCtx());
    ASSERT_EQ(1u, g_rmaCuMemHostPtrs.count(ctx_->opSeqs)) << "premise: opSeqs took host cuMem";
    g_rmaCuMemHostEnable = 0;
    DestroyCtx();
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty()) << "host cuMem was freed through hipHostFree";
}

// GDRCopy graph signals are GPU memory even while host cuMem is on, so they are freed through GDRCopy, never
// through hipHostFree.
TEST_F(RmaProxyAllocGraphTest, GdrCopyWithHostCuMem_GraphSignalsFreeThroughGdrCopy) {
    ncclGdrCopy = kGdrEnabled;
    g_rmaCuMemHostEnable = 1;
    std::vector<void*> hostFrees;
    ScopedHook<hipError_t(void*)> freeTrace(g_hipHostFree, [this, &hostFrees](void* ptr) {
        hostFrees.push_back(ptr);
        if (hostAddrs_.erase(ptr) == 0) return hipErrorInvalidValue;
        std::free(ptr);
        return hipSuccess;
    });

    ASSERT_EQ(ncclSuccess, CreateCtx());
    ASSERT_NE(nullptr, ctx_->cpuAccessSignalsGdrHandle) << "premise: the graph signals took GDRCopy";
    void* signals = ctx_->cpuAccessSignals;
    DestroyCtx();
    EXPECT_EQ(hostFrees.end(), std::find(hostFrees.begin(), hostFrees.end(), signals))
        << "GDRCopy graph signals were freed through hipHostFree";
    EXPECT_TRUE(g_rmaCuMemHostPtrs.empty());
}

// ---------------------------------------------------------------------------
// Window registration over one RMA comm whose backend supports DMA-BUF. With
// DMABUF_ENABLE=1 the develop path still registers plain here: the fixture's
// cuMem-off and RMA_USE_DMABUF=0 defaults strip its DMA-BUF bit, so it never exports.
// ---------------------------------------------------------------------------
class RmaProxyRegisterWindowTest : public RmaProxyAllocGraphTest {
protected:
    char  window_[4096] = {};
    void* wins_[NCCL_GIN_MAX_CONNECTIONS] = {};
    std::unique_ptr<ScopedHook<int64_t(const char*, int64_t)>> dmaBufOn_;

    void SetUp() override {
        RmaProxyAllocGraphTest::SetUp();
        dmaBufOn_ = std::make_unique<ScopedHook<int64_t(const char*, int64_t)>>(
            g_loadParam, ParamOverride({{"DMABUF_ENABLE", 1}}));
        auto& state        = comm_->rmaState.rmaProxyState;
        state.rmaCommCount = 1;
        state.rmaComms[0]  = &rmaNet_.collH;
        state.props[0]     = props_;
    }
    void TearDown() override {
        dmaBufOn_.reset();
        RmaProxyAllocGraphTest::TearDown();
    }
};

// With comm->rcclMultiSegRma a multi-segment window reaches the backend as fd -1
// (offset 0, the export flags), so a per-segment backend walks the segments itself.
TEST_F(RmaProxyRegisterWindowTest, MultiSeg_FlagOn_PassesFdMinusOneWithoutAnExport) {
    comm_->rcclMultiSegRma = true;
    ASSERT_EQ(ncclSuccess, rcclRmaProxyRegisterMultiSeg(comm_.get(), window_, sizeof(window_), wins_));
    ASSERT_EQ(1u, rmaNet_.regs.size());
    const Registration& reg = rmaNet_.regs[0];
    EXPECT_TRUE(reg.dmaBuf);
    EXPECT_EQ(-1, reg.fd);
    EXPECT_EQ(0u, reg.offset);
    EXPECT_EQ(static_cast<void*>(window_), reg.addr);
    EXPECT_EQ(sizeof(window_), reg.size);
    EXPECT_EQ(NCCL_PTR_CUDA, reg.type);
    EXPECT_NE(nullptr, wins_[0]);
}

// Without DMA-BUF on the backend the per-segment window still exports nothing: it registers plain.
TEST_F(RmaProxyRegisterWindowTest, MultiSeg_FlagOnWithoutDmaBufSupport_RegistersPlain) {
    comm_->rcclMultiSegRma = true;
    comm_->rmaState.rmaProxyState.props[0].ptrSupport &= ~NCCL_PTR_DMABUF;
    ASSERT_EQ(ncclSuccess, rcclRmaProxyRegisterMultiSeg(comm_.get(), window_, sizeof(window_), wins_));
    ASSERT_EQ(1u, rmaNet_.regs.size());
    EXPECT_FALSE(rmaNet_.regs[0].dmaBuf);
    EXPECT_EQ(NCCL_PTR_CUDA, rmaNet_.regs[0].type);
}

// Flag off, or the single-segment entry with the flag on, keeps the develop registration.
TEST_F(RmaProxyRegisterWindowTest, FlagOffOrSingleSegment_KeepsTheDevelopPath) {
    ASSERT_EQ(ncclSuccess, rcclRmaProxyRegisterMultiSeg(comm_.get(), window_, sizeof(window_), wins_));
    comm_->rcclMultiSegRma = true;
    ASSERT_EQ(ncclSuccess, ncclRmaProxyRegister(comm_.get(), window_, sizeof(window_), wins_));
    ASSERT_EQ(2u, rmaNet_.regs.size());
    for (const Registration& reg : rmaNet_.regs) {
        EXPECT_FALSE(reg.dmaBuf);
        EXPECT_EQ(NCCL_PTR_CUDA, reg.type);
    }
}

// ---------------------------------------------------------------------------
// Whichever type is chosen, the proxy polls these signals from the host, so the
// registration must keep NCCL_NET_MR_FLAG_FORCE_SO.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, ForceStrongOrderingPreservedOnBothGdrArms) {
    for (gdr_t gdr : {(gdr_t)NULL, kGdrEnabled}) {
        ASSERT_NO_FATAL_FAILURE(ReCreateCtxForArm(gdr));

        const Registration* reg = CpuAccessSignalsReg();
        ASSERT_NE(nullptr, reg) << "cpuAccessSignalsDev was never registered, gdr="
                                << (void*)gdr;
        EXPECT_EQ(static_cast<uint64_t>(NCCL_NET_MR_FLAG_FORCE_SO), reg->mrFlags)
            << "gdr=" << (void*)gdr;
    }
}

// ---------------------------------------------------------------------------
// NCCL 2.32.6 host RMA rail connections: with NCCL_CROSS_NIC=0 init.cc sets
// rmaBaseStride to the ranks per host, the network is connected per rail, and a
// context addresses world ranks at ctxStride = rmaBaseStride * rankStride only.
// 8 ranks, 2 per host, rank 5: rail {1,3,5,7} (rail peers 0..3, this rank is 2);
// a user context at rankStride 2 reaches world ranks 1 and 5 only.
// ---------------------------------------------------------------------------
class RmaProxyRailTest : public RmaProxyAllocGraphTest {
protected:
    // 8 ranks, 2 per host: the rail of an odd rank is {1,3,5,7}.
    ncclResult_t CreateRailCtx(int rank, int rankStride) {
        comm_->nRanks              = 8;
        comm_->rank                = rank;
        comm_->rmaBaseStride       = 2;
        comm_->rmaBaseStride_rcp32 = idivRcp32(2u);
        return CreateCtx(rankStride);
    }
};

TEST_F(RmaProxyRailTest, ContextMapsWorldRanksToRailPeersAtItsStride) {
    ASSERT_EQ(ncclSuccess, CreateRailCtx(/*rank=*/5, /*rankStride=*/2));
    EXPECT_EQ(4, ctx_->ctxStride);
    // The plugin is asked for rail peers, not world ranks: this rank's own (2) and 0.
    EXPECT_EQ(1, rmaNet_.createConfig.nContexts);
    EXPECT_EQ((std::vector<int>{0, 2}), rmaNet_.createPeers);

    // Rail peer -> world rank. This pins ncclRmaProxyPeerToWorld only; the
    // order ncclRmaProxyConnectOnce gathers the railmates' handles in is not
    // driven here.
    EXPECT_EQ(1, ncclRmaProxyPeerToWorld(comm_.get(), 0));
    EXPECT_EQ(3, ncclRmaProxyPeerToWorld(comm_.get(), 1));
    EXPECT_EQ(7, ncclRmaProxyPeerToWorld(comm_.get(), 3));

    // iput/iputSignal take the rail peer, not the world rank.
    int peer = -1;
    EXPECT_EQ(ncclSuccess, ncclRmaProxyWorldToPeer(ctx_, 1, &peer));
    EXPECT_EQ(0, peer);
    EXPECT_EQ(ncclSuccess, ncclRmaProxyWorldToPeer(ctx_, 5, &peer));
    EXPECT_EQ(2, peer);
    // On the rail but another context's; off the rail; outside the comm.
    EXPECT_EQ(ncclInvalidArgument, ncclRmaProxyWorldToPeer(ctx_, 3, &peer));
    EXPECT_EQ(ncclInvalidArgument, ncclRmaProxyWorldToPeer(ctx_, 2, &peer));
    EXPECT_EQ(ncclInvalidArgument, ncclRmaProxyWorldToPeer(ctx_, 9, &peer));
}

// Rank 7 is rail peer 3, so its context's peers start at 3 % rankStride = 1:
// {1, 3}, world ranks 3 and 7. A peerArray that started at 0 would hand the
// plugin {0, 2}, another context's peers.
TEST_F(RmaProxyRailTest, PeerArrayStartsAtThisRanksResidueOnTheRail) {
    ASSERT_EQ(ncclSuccess, CreateRailCtx(/*rank=*/7, /*rankStride=*/2));
    EXPECT_EQ(4, ctx_->ctxStride);
    EXPECT_EQ((std::vector<int>{1, 3}), rmaNet_.createPeers);

    int peer = -1;
    EXPECT_EQ(ncclSuccess, ncclRmaProxyWorldToPeer(ctx_, 3, &peer));
    EXPECT_EQ(1, peer);
    EXPECT_EQ(ncclSuccess, ncclRmaProxyWorldToPeer(ctx_, 7, &peer));
    EXPECT_EQ(3, peer);
    EXPECT_EQ(ncclInvalidArgument, ncclRmaProxyWorldToPeer(ctx_, 1, &peer));
    EXPECT_EQ(ncclInvalidArgument, ncclRmaProxyWorldToPeer(ctx_, 6, &peer));
}

// At rankStride 1 the context reaches the whole rail: every rail peer, in order.
TEST_F(RmaProxyRailTest, StrideOneContextConnectsTheWholeRail) {
    ASSERT_EQ(ncclSuccess, CreateRailCtx(/*rank=*/5, /*rankStride=*/1));
    EXPECT_EQ(2, ctx_->ctxStride);
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), rmaNet_.createPeers);
}

// ---------------------------------------------------------------------------
// ROCM-34699: When any rank's local RMA NIC is cross-domain on gfx1250,
// ncclTopoGetLocalRmaDevs reports count 0 so all ranks see 0 after the
// bootstrapAllGather and return ncclInvalidUsage without hanging peers.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, ConnectOnce_LocalWithNoUsableNicRejectsAfterAllGather) {
    comm_->rank   = 0;
    comm_->nRanks = 2;
    comm_->globalRmaProxySupport = true;
    comm_->rmaState.rmaProxyState.connected = false;
    g_localRmaDevCount   = 0;
    g_rmaAllGatherNRanks = 2;
    g_peerRmaCommCount   = 2;

    EXPECT_EQ(ncclInvalidUsage, ncclRmaProxyConnectOnce(comm_.get()));
    EXPECT_EQ(1, g_rmaAllGatherCalls);
    EXPECT_EQ(0, g_lastSentRmaCommCount);
    EXPECT_EQ(0, rmaNet_.listenCalls);
    EXPECT_FALSE(comm_->rmaState.rmaProxyState.connected);
    EXPECT_FALSE(comm_->globalRmaProxySupport);
}

TEST_F(RmaProxyAllocGraphTest, ConnectOnce_PeerWithNoUsableNicRejectsAfterAllGather) {
    comm_->rank   = 0;
    comm_->nRanks = 2;
    comm_->globalRmaProxySupport = true;
    comm_->rmaState.rmaProxyState.connected = false;
    g_localRmaDevCount   = 2;
    g_rmaAllGatherNRanks = 2;
    g_peerRmaCommCount   = 0;

    EXPECT_EQ(ncclInvalidUsage, ncclRmaProxyConnectOnce(comm_.get()));
    EXPECT_EQ(1, g_rmaAllGatherCalls);
    EXPECT_EQ(2, g_lastSentRmaCommCount);
    EXPECT_EQ(0, rmaNet_.listenCalls);
    EXPECT_FALSE(comm_->rmaState.rmaProxyState.connected);
    EXPECT_FALSE(comm_->globalRmaProxySupport);
}

// ---------------------------------------------------------------------------
// AICOMRCCL-4266: ncclRmaWantInternalCtx decides whether ncclRmaProxyConnectOnce builds the
// internal RMA contexts that only the hierarchical CE collectives use. Every context is a
// full-rail QP mesh, so building them for a comm that can never take that path can exhaust a
// NIC's queues and fail init. The path needs a symmetric comm whose LSA team covers the
// largest node (ncclHierCeAvailable), which a comm with unequal ranks per node never
// satisfies. The decision gates a collective (ncclRmaProxyCreateContext), so every rank of
// a comm must reach the same answer; a rank that builds the contexts alone leaves its
// peers' handshake unanswered.
// ---------------------------------------------------------------------------
class RmaProxyInternalCtxTest : public RmaProxyAllocGraphTest {
protected:
    // 2 nodes of 4 ranks each, CTA policy ZERO, proxy enabled, a symmetric comm with a LSA
    // team of one node: the one shape that provisions the internal contexts.
    void SetUp() override {
        RmaProxyAllocGraphTest::SetUp();
        comm_->nRanks           = 8;
        comm_->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
        comm_->nNodes           = 2;
        comm_->maxLocalRanks    = 4;
        comm_->symmetricSupport = 1;
        g_rmaProxyEnabled       = true;
        g_devrIsOneLsaTeam      = false;
        g_lsaTeamSize           = 4;
    }
};

TEST_F(RmaProxyInternalCtxTest, EqualNodesWithZeroCtaPolicy_ProvisionsInternalContexts) {
    EXPECT_TRUE(ncclRmaWantInternalCtx(comm_.get()));
}

// 2 ranks on one node and 4 on the other: the LSA team is their gcd (2), below the largest
// node (4), so the hierarchical CE path is never taken and nothing needs the contexts.
TEST_F(RmaProxyInternalCtxTest, LsaTeamSmallerThanLargestNode_DoesNotProvisionInternalContexts) {
    g_lsaTeamSize = 2;
    EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get()));
}

// A comm without symmetric windows never takes the hierarchical CE path, and once the device
// runtime is initialised its LSA team is each rank's own node (not the comm-wide gcd). With 4
// ranks on one node and 2 on the other, the larger node's ranks would pass the LSA comparison and
// the smaller node's would not, so only the larger node would build the contexts. Every rank
// must answer alike, and the answer is that the contexts are not built.
TEST_F(RmaProxyInternalCtxTest, NonSymmetricComm_DoesNotProvisionInternalContextsOnAnyNode) {
    comm_->symmetricSupport = 0;
    comm_->maxLocalRanks    = 4;
    const int ownNodeSizes[] = {4, 2};  // the larger node's ranks, then the smaller node's
    for (int ownNodeSize : ownNodeSizes) {
        g_lsaTeamSize = ownNodeSize;
        EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get())) << "rank on a node of " << ownNodeSize;
    }
}

// One LSA team spanning the comm means the CE collectives run over load/store, not RMA.
TEST_F(RmaProxyInternalCtxTest, SingleLsaTeam_DoesNotProvisionInternalContexts) {
    g_devrIsOneLsaTeam = true;
    EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get()));
}

// Each of the other terms alone turns the baseline provisioning off.
TEST_F(RmaProxyInternalCtxTest, WithoutZeroCtaPolicyMultiNodeOrProxy_DoesNotProvisionInternalContexts) {
    ASSERT_TRUE(ncclRmaWantInternalCtx(comm_.get()));

    comm_->config.CTAPolicy = NCCL_CTA_POLICY_DEFAULT;
    EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get())) << "CTA policy without ZERO";
    comm_->config.CTAPolicy = NCCL_CTA_POLICY_ZERO;
    ASSERT_TRUE(ncclRmaWantInternalCtx(comm_.get()));

    comm_->nNodes = 1;
    EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get())) << "single node";
    comm_->nNodes = 2;
    ASSERT_TRUE(ncclRmaWantInternalCtx(comm_.get()));

    g_rmaProxyEnabled = false;
    EXPECT_FALSE(ncclRmaWantInternalCtx(comm_.get())) << "RMA proxy disabled";
}

// ---------------------------------------------------------------------------
// AICOMRCCL-4266: when the plugin's createContext fails (e.g. the NIC rejects a QP), the context
// shell is destroyed by ncclRmaProxyCreateContext's own cleanup with rmaCtx still NULL. That
// teardown must skip the plugin's destroyContext, which dereferences its argument.
// ---------------------------------------------------------------------------
TEST_F(RmaProxyAllocGraphTest, PluginCreateContextFailure_IsReturnedWithoutDestroyingANullPluginContext) {
    rmaNet_.createContextResult = ncclSystemError;
    EXPECT_EQ(ncclSystemError, CreateCtx());
    EXPECT_EQ(nullptr, ctx_);
    EXPECT_EQ(0, rmaNet_.nullDestroyCtxCalls);
    EXPECT_EQ(0, rmaNet_.destroyCtxCalls);
}

// ncclRmaProxyCtxAlloc callocs circularBuffers, pis and cis one after the other, so an allocation
// failure between them hands the teardown a context with the buffers but no indices. The pending
// descriptor walk reads both indices, so it must be skipped, and the buffer array still released.
TEST_F(RmaProxyAllocGraphTest, DestroyContext_CircularBuffersWithoutIndices_SkipsThePendingWalk) {
    auto* partial = static_cast<ncclRmaProxyCtx*>(calloc(1, sizeof(ncclRmaProxyCtx)));
    ASSERT_NE(nullptr, partial);
    partial->comm      = comm_.get();
    partial->queueSize = 4;
    partial->circularBuffers =
        static_cast<ncclRmaProxyDesc**>(calloc(static_cast<size_t>(comm_->nRanks) * partial->queueSize, sizeof(void*)));
    ASSERT_NE(nullptr, partial->circularBuffers);

    // The buffers are freed by the teardown; a crash here is the failure this test pins.
    EXPECT_EQ(ncclSuccess, ncclRmaProxyDestroyContext(&rma_, partial));
}

}  // namespace
