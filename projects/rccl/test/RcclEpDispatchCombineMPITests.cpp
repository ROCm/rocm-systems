/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Multi-GPU end-to-end dispatch and combine for rccl_ep.
//
// The single-GPU tests in device/RcclEpTests.cpp cover the wave primitives and
// the window layout arithmetic. Everything below needs peer memory and a
// communicator, so it runs one process per rank under MPI, in the same shape as
// SymmetricWindowMPITests.cpp. Dispatch and combine move data over LSA peer memory,
// so the eight ranks have to share a node.
//
// Build and run:
//   ./install.sh --debug -t --enable-mpi-tests --enable-rccl-ep-tests
//   NCCL_CUMEM_ENABLE=1 mpirun -np 8 --bind-to none \
//     ./build/debug/test/rccl-UnitTestsMPI --gtest_filter=RcclEpDispatchCombineTest.*
//
// What is asserted, and why the expected value is computable on the host: dispatch
// stages a token once per DESTINATION RANK rather than once per expert, and the
// top-k weights ride along as payload without being applied by the reduction.
// So handing combine exactly what dispatch produced -- an identity expert --
// returns each token scaled by the number of distinct ranks that own its top-k
// experts. That single equality exercises the routing plan, the peer stores, the
// receive-side concatenation and the reduction together, and it is computable on
// the host from topk_idx alone.

#include "MPITestBase.hpp"
#include "MPIHelpers.hpp"
#include "ResourceGuards.hpp"
#include "TestChecks.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef MPI_TESTS_ENABLED

using namespace MPITestConstants;

// rccl_ep is reached through its flat C ABI; it is header-only otherwise and is
// not hipified, so nothing here includes its device headers.
extern "C" {
int ep_unique_id_size();
int ep_get_unique_id(char* out);
void* ep_create(int rank, int num_ranks, const char* unique_id, int max_tokens_per_rank, int hidden,
                int device);
int ep_configure(void* handle, int num_experts, int num_topk);
void ep_destroy(void* handle);
int ep_plan(void* handle, uintptr_t topk_idx, int num_tokens, uintptr_t slot, uintptr_t send_list,
            uintptr_t sendc, uintptr_t stream);
int ep_dispatch(void* handle, uintptr_t x, uintptr_t x_sf, uintptr_t topk_idx, uintptr_t topk_w,
                int num_tokens, uintptr_t send_list, uintptr_t sendc, int use_fp8, int num_sms,
                uintptr_t out_x, uintptr_t out_sf, uintptr_t out_topk, uintptr_t out_tw,
                uintptr_t out_src, uintptr_t stream);
int ep_combine(void* handle, uintptr_t y, uintptr_t in_w, uintptr_t row_map, uintptr_t recv_topk,
               uintptr_t recv_src, int num_recv, uintptr_t topk_idx, int num_tokens,
               uintptr_t bias0, uintptr_t bias1, int grouped, uintptr_t out, uintptr_t out_w,
               int num_sms, uintptr_t stream);
}

namespace RcclUnitTesting
{

namespace {

// The MoE shape these kernels are built for. Anything much smaller measures the fixed
// per-call cost (launch plus the device-side barrier) rather than the transfer: at
// 256 x 1024 that floor is ~62 us against ~5 us of payload.
constexpr int kRanks         = 8;     // one node's worth; rccl_ep dispatch is intranode
constexpr int kTokens        = 4096;
constexpr int kHidden        = 7168;  // multiple of 8: ep_create rejects odd hidden
constexpr int kTopk          = 6;
constexpr int kExpertsPerRank = 32;   // 256 experts across eight ranks
constexpr int kNumSms        = 32;    // past saturation; 64 measures slower, not faster
constexpr int kWarmup        = 10;
constexpr int kIters         = 20;   // each timed separately; the minimum is reported

// Values of the form 1 + m/128 land in [1, 2), where bf16 spacing is exactly 1/128, so
// the payload survives the round trip bit-for-bit. m encodes the source rank, so a row
// delivered from the wrong rank is visible rather than matching by coincidence. Tokens
// 16 apart on the same rank do alias.
float TokenValue(int rank, int token)
{
    return 1.0f + static_cast<float>((rank * 16 + (token % 16)) % 128) / 128.0f;
}

// Unique per (rank, token, k, salt) and exact in float, so a misplaced or stale weight is visible.
float WeightFor(int rank, int token, int k, int numTopk, int salt)
{
    return static_cast<float>((rank * kTokens + token) * numTopk + k) + 0.5f * salt;
}

// Experts are chosen by OWNER rather than by index, so the number of distinct ranks a
// token reaches actually varies. With a flat index expression that count is constant at
// every interesting rank count -- always 4 at eight ranks -- which would make the
// assertion below indistinguishable from a plain "scaled by num_topk" check and would
// never exercise combine's per-rank grouping.
int ExpertFor(int rank, int token, int k, int numExperts, int nRanks)
{
    const int perRank = numExperts / nRanks;
    // Every third token deliberately puts two of its experts on one rank.
    const int owner = ((token % 3) == 0 && k == 1)
                          ? ((token * 5) + rank) % nRanks
                          : ((token * 5) + (k * 7) + rank) % nRanks;
    return owner * perRank + ((token + k) % perRank);
}

class RcclEpDispatchCombineTest : public MPITestBase
{
protected:
    void* handle_ = nullptr;
    int   rank_ = 0, nRanks_ = 0, device_ = 0, numExperts_ = 0, topk_ = kTopk;

    void TearDown() override
    {
        if (handle_ != nullptr) {
            ep_destroy(handle_);
            handle_ = nullptr;
        }
        MPITestBase::TearDown();
    }

    // ENVIRONMENT ONLY. A runtime without symmetric memory, or a run that is not eight
    // ranks on one node, is a reason to skip. rccl_ep itself failing is not, and this
    // used to share one bool with the ep_create/ep_configure calls below -- which turned
    // a null handle or a rejected configure into a green skip, the precise outcome these
    // tests exist to catch.
    bool EnvReady()
    {
        if (!validateTestPrerequisites(kRanks, kNoProcessLimit, kNoPowerOfTwoRequired,
                                       kRequireSingleNode, kRequireSingleNode)) {
            return false;
        }
        const char* cuMemEnv = std::getenv("NCCL_CUMEM_ENABLE");
        if (cuMemEnv == nullptr || std::string(cuMemEnv) != "1") return false;

        rank_   = MPIEnvironment::world_rank;
        nRanks_ = MPIEnvironment::world_size;

        // MPIEnvironment already bound this rank to its local device; adopt that rather
        // than re-deriving from the global rank. Per-rank, so agree before the collectives.
        int localOk = (hipGetDevice(&device_) == hipSuccess) ? 1 : 0;
        int deviceOk = 0;
        if (MPI_Allreduce(&localOk, &deviceOk, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD) != MPI_SUCCESS) {
            return false;
        }
        return deviceOk != 0;
    }

    // The library calls, all of them red on failure. Every rank calls in unconditionally
    // and the verdict is taken afterwards: ASSERT_MPI_* is itself an allreduce, so
    // asserting on rank 0's unique id BEFORE the Bcast would leave the other seven
    // blocked in it. (A rank that fails *inside* ep_configure still wedges the rest --
    // that is a known library defect, not one a test-side assertion can reach.)
    //
    // `num_experts` must be a multiple of the rank count, so the owner of an expert is
    // simply index / experts_per_rank.
    void CreateEp(int numExperts, int numTopk)
    {
        numExperts_ = numExperts;
        topk_       = numTopk;

        std::vector<char> uid;
        BroadcastUid(&uid);
        if (HasFatalFailure() || IsSkipped()) return;

        handle_ = ep_create(rank_, nRanks_, uid.data(), kTokens, kHidden, device_);
        ASSERT_MPI_TRUE(handle_ != nullptr);
        ASSERT_MPI_EQ(0, ep_configure(handle_, numExperts_, topk_));
    }

    int DistinctDestinations(const std::vector<int32_t>& topk, int token) const
    {
        const int expertsPerRank = numExperts_ / nRanks_;
        std::set<int> owners;
        for (int k = 0; k < topk_; ++k) {
            owners.insert(topk[static_cast<size_t>(token) * topk_ + k] / expertsPerRank);
        }
        return static_cast<int>(owners.size());
    }

    // Rank 0 makes a unique id and every rank gets a copy.
    void BroadcastUid(std::vector<char>* uid)
    {
        uid->assign(static_cast<size_t>(ep_unique_id_size()), 0);
        int idOk = (rank_ != 0 || ep_get_unique_id(uid->data()) == 0) ? 1 : 0;
        ASSERT_MPI_EQ(MPI_SUCCESS, MPI_Bcast(uid->data(), static_cast<int>(uid->size()), MPI_BYTE, 0,
                                             MPI_COMM_WORLD));
        ASSERT_MPI_EQ(1, idOk);
    }

    // Bounded ep_create: a missed num_ranks rejection would wait in init for ranks that never join.
    void CreateBounded(const std::vector<char>& uid, int rank, int numRanks, int maxTokens, int hidden,
                       const char* caseName, void** out)
    {
        *out = nullptr;
        std::promise<void*> result;
        std::future<void*> done = result.get_future();
        std::thread worker([&result, uid, rank, numRanks, maxTokens, hidden, dev = device_]() {
            result.set_value(ep_create(rank, numRanks, uid.data(), maxTokens, hidden, dev));
        });
        if (done.wait_for(std::chrono::seconds(60)) != std::future_status::ready) {
            std::fprintf(stderr, "[rank %d] ep_create timed out after 60s: %s; aborting the MPI job\n",
                         rank_, caseName);
            std::fflush(stderr);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            std::_Exit(EXIT_FAILURE);
        }
        worker.join();
        *out = done.get();
    }

    // Plan, dispatch, combine with an identity expert, and check every token came back
    // scaled by the number of distinct ranks that own its top-k experts -- see the file
    // header for why that value is computable on the host. Reads numExperts_ and topk_,
    // so it can be re-run after a reconfigure at a different shape.
    void RoundTrip();

    // One dispatch, every output row checked against host routing (payload, and fp8 scales);
    // rows past nRecv must keep the sentinel.
    void CheckDispatchOutputs(int useFp8);
};

// CreateEp and RoundTrip have to be void to use the ASSERT_MPI_* macros, and an
// assertion inside a subroutine only returns from that subroutine -- both the FAIL()
// arm and the GTEST_SKIP() arm. A caller that ignores that runs on with a null handle,
// so every call to one of them goes through this.
#define ASSERT_EP_STEP(call)                          \
    do {                                              \
        call;                                         \
        if (HasFatalFailure() || IsSkipped()) return; \
    } while (0)

// Plain hipMalloc: only rccl_ep's own window has to be symmetric, not the payload.
struct EpBuffers
{
    void* x = nullptr;        // [T, H]      bf16 (or fp8 when dispatching fp8)
    void* xSf = nullptr;      // [T, H/128]  float, the fp8 input scales
    void* topkIdx = nullptr;  // [T, K]      int32
    void* topkW = nullptr;    // [T, K]      float
    void* slot = nullptr;     // [R, T]      int32
    void* sendList = nullptr; // [R, T]      int32
    void* sendc = nullptr;    // [R]         int32
    void* outX = nullptr;     // [cap, H]
    void* outSf = nullptr;    // [cap, H/128] float, fp8 only
    void* outTopk = nullptr;  // [cap, K]    int32
    void* outTw = nullptr;    // [cap, K]    float
    void* outSrc = nullptr;   // [cap]       int32
    void* combined = nullptr; // [T, H]      bf16

    void Free()
    {
        for (void* p : {x, xSf, topkIdx, topkW, slot, sendList, sendc, outX, outSf, outTopk, outTw,
                        outSrc, combined}) {
            if (p != nullptr) (void)hipFree(p);
        }
    }
};

double GigabytesPerSecond(size_t bytes, float milliseconds)
{
    if (milliseconds <= 0.0f) return 0.0;
    return static_cast<double>(bytes) / (static_cast<double>(milliseconds) * 1.0e6);
}

// A received row costs its payload plus the routing metadata that travels with it; both
// cross the link, so both count toward the achieved rate.
size_t DispatchBytesPerRow(bool useFp8, size_t hiddenSf)
{
    const size_t payload =
        useFp8 ? (kHidden + hiddenSf * sizeof(float)) : (kHidden * sizeof(__hip_bfloat16));
    return payload + kTopk * sizeof(int32_t) + kTopk * sizeof(float);
}

// Combine carries the payload back with its weights, but not the expert indices.
size_t CombineBytesPerRow() { return kHidden * sizeof(__hip_bfloat16) + kTopk * sizeof(float); }

void RcclEpDispatchCombineTest::RoundTrip()
{
    const int    cap       = nRanks_ * kTokens;
    const size_t hiddenSf  = (kHidden + 127) / 128;
    hipStream_t  stream    = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipStreamCreate(&stream));
    SCOPE_EXIT(if (stream != nullptr) (void)hipStreamDestroy(stream));

    std::vector<__hip_bfloat16> hX(static_cast<size_t>(kTokens) * kHidden);
    std::vector<int32_t>        hTopk(static_cast<size_t>(kTokens) * topk_);
    std::vector<float>          hTopkW(static_cast<size_t>(kTokens) * topk_, 1.0f / topk_);
    for (int t = 0; t < kTokens; ++t) {
        const __hip_bfloat16 v = __float2bfloat16(TokenValue(rank_, t));
        std::fill_n(hX.begin() + static_cast<size_t>(t) * kHidden, kHidden, v);
        for (int k = 0; k < topk_; ++k) {
            hTopk[static_cast<size_t>(t) * topk_ + k] = ExpertFor(rank_, t, k, numExperts_, nRanks_);
        }
    }

    EpBuffers b;
    SCOPE_EXIT(b.Free());
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.x,        hX.size() * sizeof(__hip_bfloat16)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkIdx,  hTopk.size() * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkW,    hTopkW.size() * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.slot,     static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendList, static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendc,    static_cast<size_t>(nRanks_) * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outX,     static_cast<size_t>(cap) * kHidden * sizeof(__hip_bfloat16)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSf,    static_cast<size_t>(cap) * hiddenSf * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTopk,  static_cast<size_t>(cap) * topk_ * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTw,    static_cast<size_t>(cap) * topk_ * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSrc,   static_cast<size_t>(cap) * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.combined, static_cast<size_t>(kTokens) * kHidden * sizeof(__hip_bfloat16)));

    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.x, hX.data(), hX.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(b.topkIdx, hTopk.data(), hTopk.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.topkW, hTopkW.data(), hTopkW.size() * sizeof(float), hipMemcpyHostToDevice));

    ASSERT_MPI_EQ(0, ep_plan(handle_, (uintptr_t)b.topkIdx, kTokens, (uintptr_t)b.slot,
                             (uintptr_t)b.sendList, (uintptr_t)b.sendc, (uintptr_t)stream));

    const int nRecv = ep_dispatch(handle_, (uintptr_t)b.x, 0, (uintptr_t)b.topkIdx,
                                  (uintptr_t)b.topkW, kTokens, (uintptr_t)b.sendList,
                                  (uintptr_t)b.sendc, /*use_fp8=*/0, kNumSms, (uintptr_t)b.outX, 0,
                                  (uintptr_t)b.outTopk, (uintptr_t)b.outTw, (uintptr_t)b.outSrc,
                                  (uintptr_t)stream);
    ASSERT_MPI_TRUE(nRecv >= 0);
    ASSERT_MPI_TRUE(nRecv <= cap);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Poison the destination first: 0xFF bytes read back as NaN in bf16, so a token
    // combine never writes fails the comparison instead of matching whatever the
    // allocator happened to leave there. Zero-filling would not do -- rank 0 token 0
    // legitimately expects 0.
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.combined, 0xFF,
                                        static_cast<size_t>(kTokens) * kHidden * sizeof(__hip_bfloat16)));

    // Identity expert: combine is handed exactly what dispatch produced.
    ASSERT_MPI_EQ(0, ep_combine(handle_, (uintptr_t)b.outX, 0, /*row_map=*/0, (uintptr_t)b.outTopk,
                                (uintptr_t)b.outSrc, nRecv, (uintptr_t)b.topkIdx, kTokens, 0, 0,
                                /*grouped=*/1, (uintptr_t)b.combined, 0, kNumSms, (uintptr_t)stream));
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    std::vector<__hip_bfloat16> hOut(static_cast<size_t>(kTokens) * kHidden);
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(hOut.data(), b.combined, hOut.size() * sizeof(__hip_bfloat16),
                                        hipMemcpyDeviceToHost));

    // A uniform spread would be satisfied by any implementation that scaled by a constant.
    {
        std::set<int> spread;
        for (int t = 0; t < kTokens; ++t) spread.insert(DistinctDestinations(hTopk, t));
        ASSERT_MPI_GT(spread.size(), 1u);
    }

    int mismatches = 0;
    for (int t = 0; t < kTokens && mismatches < 8; ++t) {
        const float stored = __bfloat162float(__float2bfloat16(TokenValue(rank_, t)));
        const float expected = stored * static_cast<float>(DistinctDestinations(hTopk, t));
        // bf16 keeps ~8 significant bits, so scale the tolerance with the value.
        const float tol = 0.03f * std::max(1.0f, expected);
        for (int j = 0; j < kHidden; j += 97) {  // stride: every element of a row is identical
            const float got = __bfloat162float(hOut[static_cast<size_t>(t) * kHidden + j]);
            // Negated rather than `> tol`: the poison above reads back as NaN, and every
            // comparison against NaN is false, so `> tol` would let an unwritten row pass.
            if (!(std::abs(got - expected) <= tol)) {
                ADD_FAILURE() << "rank " << rank_ << " token " << t << " element " << j
                              << ": got " << got << ", expected " << expected << " (= value "
                              << stored << " x " << DistinctDestinations(hTopk, t)
                              << " destination ranks)";
                ++mismatches;
                break;
            }
        }
    }
}


void RcclEpDispatchCombineTest::CheckDispatchOutputs(int useFp8)
{
    constexpr int     kGuardRows = 64;
    constexpr uint8_t kPoison    = 0x7B;
    const int         cap        = nRanks_ * kTokens;
    const size_t      hiddenSf   = (kHidden + 127) / 128;
    const size_t      xBytes     = useFp8 ? 1 : sizeof(__hip_bfloat16);
    const int         myLo       = rank_ * (numExperts_ / nRanks_);
    const int         myHi       = myLo + numExperts_ / nRanks_;
    // Fresh routing and weights per pass, so window metadata left by an earlier pass cannot match.
    const int         salt       = useFp8;
    hipStream_t       stream     = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipStreamCreate(&stream));
    SCOPE_EXIT(if (stream != nullptr) (void)hipStreamDestroy(stream));

    std::vector<std::vector<int32_t>> allTopk(nRanks_, std::vector<int32_t>(static_cast<size_t>(kTokens) * topk_));
    for (int s = 0; s < nRanks_; ++s) {
        for (int t = 0; t < kTokens; ++t) {
            for (int k = 0; k < topk_; ++k) {
                allTopk[s][static_cast<size_t>(t) * topk_ + k] = ExpertFor(s, t + salt, k, numExperts_, nRanks_);
            }
        }
    }
    const std::vector<int32_t>& hTopk = allTopk[rank_];

    // fp8 rows are opaque bytes to dispatch: tag the first and last 4 bytes with (rank, token).
    // Scales are unique per (rank, token, block) and exact in float.
    auto fp8Tag  = [](int s, int t) { return static_cast<uint32_t>(s * kTokens + t + 1); };
    auto scaleOf = [&](int s, int t, size_t j) {
        return static_cast<float>((static_cast<size_t>(s) * kTokens + t) * hiddenSf + j) + 0.25f;
    };

    std::vector<uint8_t> hX(static_cast<size_t>(kTokens) * kHidden * xBytes);
    std::vector<float>   hXsf(static_cast<size_t>(kTokens) * hiddenSf);
    std::vector<float>   hTopkW(static_cast<size_t>(kTokens) * topk_);
    for (int t = 0; t < kTokens; ++t) {
        uint8_t* row = hX.data() + static_cast<size_t>(t) * kHidden * xBytes;
        if (useFp8) {
            const uint32_t tag = fp8Tag(rank_, t);
            std::memcpy(row, &tag, sizeof(tag));
            std::memcpy(row + kHidden - sizeof(tag), &tag, sizeof(tag));
        } else {
            std::fill_n(reinterpret_cast<__hip_bfloat16*>(row), kHidden, __float2bfloat16(TokenValue(rank_, t)));
        }
        for (size_t j = 0; j < hiddenSf; ++j) {
            hXsf[static_cast<size_t>(t) * hiddenSf + j] = scaleOf(rank_, t, j);
        }
        for (int k = 0; k < topk_; ++k) {
            hTopkW[static_cast<size_t>(t) * topk_ + k] = WeightFor(rank_, t, k, topk_, salt);
        }
    }

    EpBuffers b;
    SCOPE_EXIT(b.Free());
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.x,        hX.size()));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.xSf,      hXsf.size() * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkIdx,  hTopk.size() * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkW,    hTopkW.size() * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.slot,     static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendList, static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendc,    static_cast<size_t>(nRanks_) * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outX,     static_cast<size_t>(cap) * kHidden * xBytes));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSf,    static_cast<size_t>(cap) * hiddenSf * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTopk,  static_cast<size_t>(cap) * topk_ * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTw,    static_cast<size_t>(cap) * topk_ * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSrc,   static_cast<size_t>(cap) * sizeof(int32_t)));

    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.x, hX.data(), hX.size(), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.xSf, hXsf.data(), hXsf.size() * sizeof(float), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(b.topkIdx, hTopk.data(), hTopk.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.topkW, hTopkW.data(), hTopkW.size() * sizeof(float), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.outX, kPoison, static_cast<size_t>(cap) * kHidden * xBytes));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.outSf, kPoison, static_cast<size_t>(cap) * hiddenSf * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.outTopk, kPoison, static_cast<size_t>(cap) * topk_ * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.outTw, kPoison, static_cast<size_t>(cap) * topk_ * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMemset(b.outSrc, kPoison, static_cast<size_t>(cap) * sizeof(int32_t)));

    ASSERT_MPI_EQ(0, ep_plan(handle_, (uintptr_t)b.topkIdx, kTokens, (uintptr_t)b.slot,
                             (uintptr_t)b.sendList, (uintptr_t)b.sendc, (uintptr_t)stream));
    const int nRecv = ep_dispatch(handle_, (uintptr_t)b.x, useFp8 ? (uintptr_t)b.xSf : 0, (uintptr_t)b.topkIdx,
                                  (uintptr_t)b.topkW, kTokens, (uintptr_t)b.sendList, (uintptr_t)b.sendc, useFp8,
                                  kNumSms, (uintptr_t)b.outX, useFp8 ? (uintptr_t)b.outSf : 0,
                                  (uintptr_t)b.outTopk, (uintptr_t)b.outTw, (uintptr_t)b.outSrc,
                                  (uintptr_t)stream);
    ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

    // Rows this rank receives: every source's tokens with an expert in [myLo, myHi), in order.
    std::vector<std::pair<int, int>> want;
    for (int s = 0; s < nRanks_; ++s) {
        for (int t = 0; t < kTokens; ++t) {
            const int32_t* row = allTopk[s].data() + static_cast<size_t>(t) * topk_;
            if (std::any_of(row, row + topk_, [&](int32_t e) { return e >= myLo && e < myHi; })) {
                want.emplace_back(s, t);
            }
        }
    }
    EXPECT_EQ(static_cast<int>(want.size()), nRecv) << "rank " << rank_;
    ASSERT_MPI_EQ(static_cast<int>(want.size()), nRecv);

    const int rows = std::min(cap, nRecv + kGuardRows);
    std::vector<int32_t> gotTopk(static_cast<size_t>(rows) * topk_);
    std::vector<float>   gotTw(static_cast<size_t>(rows) * topk_);
    std::vector<int32_t> gotSrc(static_cast<size_t>(rows));
    // bf16: first element of each row (every element is identical). fp8: the head and tail tags.
    std::vector<__hip_bfloat16> gotX0(static_cast<size_t>(rows));
    std::vector<uint32_t>       gotHead(static_cast<size_t>(rows)), gotTail(static_cast<size_t>(rows));
    std::vector<float>          gotSf(useFp8 ? static_cast<size_t>(rows) * hiddenSf : 0);
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(gotTopk.data(), b.outTopk, gotTopk.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(gotTw.data(), b.outTw, gotTw.size() * sizeof(float), hipMemcpyDeviceToHost));
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(gotSrc.data(), b.outSrc, gotSrc.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    if (useFp8) {
        const uint8_t* outX = static_cast<const uint8_t*>(b.outX);
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy2D(gotHead.data(), sizeof(uint32_t), outX, kHidden, sizeof(uint32_t),
                                              static_cast<size_t>(rows), hipMemcpyDeviceToHost));
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy2D(gotTail.data(), sizeof(uint32_t), outX + kHidden - sizeof(uint32_t),
                                              kHidden, sizeof(uint32_t), static_cast<size_t>(rows),
                                              hipMemcpyDeviceToHost));
        ASSERT_MPI_EQ(hipSuccess,
                      hipMemcpy(gotSf.data(), b.outSf, gotSf.size() * sizeof(float), hipMemcpyDeviceToHost));
    } else {
        ASSERT_MPI_EQ(hipSuccess, hipMemcpy2D(gotX0.data(), sizeof(__hip_bfloat16), b.outX,
                                              kHidden * sizeof(__hip_bfloat16), sizeof(__hip_bfloat16),
                                              static_cast<size_t>(rows), hipMemcpyDeviceToHost));
    }

    int32_t        poisonI;
    float          poisonF;
    uint32_t       poisonU;
    __hip_bfloat16 poisonB;
    std::memset(&poisonI, kPoison, sizeof(poisonI));
    std::memset(&poisonF, kPoison, sizeof(poisonF));
    std::memset(&poisonU, kPoison, sizeof(poisonU));
    std::memset(&poisonB, kPoison, sizeof(poisonB));

    int bad = 0;
    auto report = [&](int row, const char* what, double got, double expected) {
        if (bad++ < 8) {
            ADD_FAILURE() << (useFp8 ? "fp8" : "bf16") << " rank " << rank_ << " row " << row << " " << what
                          << ": got " << got << ", expected " << expected;
        }
    };
    for (int i = 0; i < nRecv; ++i) {
        const int s = want[i].first, t = want[i].second;
        if (gotSrc[i] != s * kTokens + t) report(i, "outSrc", gotSrc[i], s * kTokens + t);
        for (int k = 0; k < topk_; ++k) {
            const int32_t e        = allTopk[s][static_cast<size_t>(t) * topk_ + k];
            const int32_t expTopk  = (e >= myLo && e < myHi) ? e - myLo : -1;
            const float   expTw    = WeightFor(s, t, k, topk_, salt);
            const size_t  idx      = static_cast<size_t>(i) * topk_ + k;
            if (gotTopk[idx] != expTopk) report(i, "outTopk", gotTopk[idx], expTopk);
            if (gotTw[idx] != expTw) report(i, "outTw", gotTw[idx], expTw);
        }
        if (useFp8) {
            if (gotHead[i] != fp8Tag(s, t)) report(i, "outX head", gotHead[i], fp8Tag(s, t));
            if (gotTail[i] != fp8Tag(s, t)) report(i, "outX tail", gotTail[i], fp8Tag(s, t));
            for (size_t j = 0; j < hiddenSf; ++j) {
                const float got = gotSf[static_cast<size_t>(i) * hiddenSf + j];
                if (got != scaleOf(s, t, j)) report(i, "outSf", got, scaleOf(s, t, j));
            }
        } else {
            const float expX = __bfloat162float(__float2bfloat16(TokenValue(s, t)));
            if (__bfloat162float(gotX0[i]) != expX) report(i, "outX", __bfloat162float(gotX0[i]), expX);
        }
    }
    for (int i = nRecv; i < rows; ++i) {
        if (gotSrc[i] != poisonI) report(i, "outSrc past nRecv", gotSrc[i], poisonI);
        for (int k = 0; k < topk_; ++k) {
            const size_t idx = static_cast<size_t>(i) * topk_ + k;
            if (gotTopk[idx] != poisonI) report(i, "outTopk past nRecv", gotTopk[idx], poisonI);
            if (std::memcmp(&gotTw[idx], &poisonF, sizeof(float)) != 0) {
                report(i, "outTw past nRecv", gotTw[idx], poisonF);
            }
        }
        if (useFp8) {
            if (gotHead[i] != poisonU) report(i, "outX past nRecv", gotHead[i], poisonU);
            for (size_t j = 0; j < hiddenSf; ++j) {
                const float* got = &gotSf[static_cast<size_t>(i) * hiddenSf + j];
                if (std::memcmp(got, &poisonF, sizeof(float)) != 0) report(i, "outSf past nRecv", *got, poisonF);
            }
        } else if (std::memcmp(&gotX0[i], &poisonB, sizeof(poisonB)) != 0) {
            report(i, "outX past nRecv", __bfloat162float(gotX0[i]), __bfloat162float(poisonB));
        }
    }
    ASSERT_MPI_EQ(0, bad);
}

} // namespace

TEST_F(RcclEpDispatchCombineTest, DispatchCombineRoundTrip)
{
    if (!EnvReady()) {
        GTEST_SKIP() << "rccl_ep needs NCCL_CUMEM_ENABLE=1 and 8 ranks on a single node";
    }
    ASSERT_EP_STEP(CreateEp(nRanks_ * kExpertsPerRank, kTopk));
    ASSERT_EP_STEP(RoundTrip());
}

// The round trip reads dispatch's outputs only through the combined sum, and combine uses
// recv_topk only by sign, so check the epilogue's rebase, placement and carried fields directly.
TEST_F(RcclEpDispatchCombineTest, DispatchOutputsMatchHostRouting)
{
    if (!EnvReady()) {
        GTEST_SKIP() << "rccl_ep needs NCCL_CUMEM_ENABLE=1 and 8 ranks on a single node";
    }
    ASSERT_EP_STEP(CreateEp(nRanks_ * kExpertsPerRank, kTopk));
    ASSERT_EP_STEP(CheckDispatchOutputs(/*useFp8=*/0));
    ASSERT_EP_STEP(CheckDispatchOutputs(/*useFp8=*/1));
}

// ep_configure is re-enterable: called again at a different shape it tears the window
// down, reallocates and re-registers it, rebuilds the devComm and refills the peer
// views. Nothing else covered that path, and it is not hypothetical -- the Python
// layer reconfigures whenever a caller changes num_experts or num_topk between steps.
//
// The second shape changes BOTH: num_experts alone would leave the window the same
// size, so a reconfigure that quietly kept the old allocation would still pass. topk
// scales `y` and `cw`, so the round trip below can only hold if the new layout is the
// one in force. Running the round trip at each shape is what proves the first configure
// was live too, rather than only the last one.
TEST_F(RcclEpDispatchCombineTest, ReconfigureBetweenShapes)
{
    if (!EnvReady()) {
        GTEST_SKIP() << "rccl_ep needs NCCL_CUMEM_ENABLE=1 and 8 ranks on a single node";
    }

    ASSERT_EP_STEP(CreateEp(nRanks_ * (kExpertsPerRank / 2), kTopk / 2));
    ASSERT_EP_STEP(RoundTrip());

    numExperts_ = nRanks_ * kExpertsPerRank;
    topk_       = kTopk;
    ASSERT_MPI_EQ(0, ep_configure(handle_, numExperts_, topk_));
    ASSERT_EP_STEP(RoundTrip());

    // Repeating the shape it already has is the early-return branch, and it must not
    // free and rebuild a window the caller is still using -- the round trip after it
    // reads the same window.
    ASSERT_MPI_EQ(0, ep_configure(handle_, numExperts_, topk_));
    ASSERT_EP_STEP(RoundTrip());
}

// Each case breaks one ep_create argument. A missed rejection shows as a non-null handle or a timeout.
TEST_F(RcclEpDispatchCombineTest, CreateRejectsOutOfRangeArguments)
{
    if (!EnvReady()) {
        GTEST_SKIP() << "rccl_ep needs NCCL_CUMEM_ENABLE=1 and 8 ranks on a single node";
    }

    constexpr int kEpMaxRanks = 16;  // rccl_ep's kMaxRanks. This file stays off rccl_ep's device headers.
    struct Case { const char* name; int numRanks; int maxTokens; int hidden; };
    const Case rejected[] = {
        {"num_ranks kMaxRanks + 1",    kEpMaxRanks + 1, kTokens, kHidden},
        {"max_tokens_per_rank 0",      nRanks_, 0,       kHidden},
        {"max_tokens_per_rank -1",     nRanks_, -1,      kHidden},
        {"hidden 7 (not a multiple)",  nRanks_, kTokens, 7},
        {"hidden 12 (remainder 4)",    nRanks_, kTokens, 12},
        {"hidden 0",                   nRanks_, kTokens, 0},
        {"hidden -8",                  nRanks_, kTokens, -8},
    };
    // A rejected create never reaches init, so all rejected cases share one id.
    std::vector<char> uid;
    ASSERT_EP_STEP(BroadcastUid(&uid));
    for (const Case& c : rejected) {
        SCOPED_TRACE(c.name);
        void* h        = nullptr;
        ASSERT_EP_STEP(CreateBounded(uid, rank_, c.numRanks, c.maxTokens, c.hidden, c.name, &h));
        if (h != nullptr) ep_destroy(h);
        ASSERT_MPI_TRUE(h == nullptr);
    }

    {
        // Valid 1-rank communicator: each rank makes its own, as rank 0 of 1.
        std::vector<char> localUid(static_cast<size_t>(ep_unique_id_size()), 0);
        ASSERT_MPI_EQ(0, ep_get_unique_id(localUid.data()));
        void* solo = nullptr;
        ASSERT_EP_STEP(CreateBounded(localUid, 0, 1, kTokens, kHidden, "valid single-rank shape", &solo));
        ASSERT_MPI_TRUE(solo != nullptr);
        ep_destroy(solo);
    }

    void* h        = nullptr;
    ASSERT_EP_STEP(BroadcastUid(&uid));
    ASSERT_EP_STEP(CreateBounded(uid, rank_, nRanks_, /*maxTokens=*/1, /*hidden=*/8,
                                "valid minimum shape", &h));
    handle_ = h;  // TearDown destroys it
    ASSERT_MPI_TRUE(handle_ != nullptr);
}

TEST_F(RcclEpDispatchCombineTest, DispatchBf16AndFp8Bandwidth)
{
    if (!EnvReady()) {
        GTEST_SKIP() << "rccl_ep needs NCCL_CUMEM_ENABLE=1 and 8 ranks on a single node";
    }
    ASSERT_EP_STEP(CreateEp(nRanks_ * kExpertsPerRank, kTopk));

    const int    cap      = nRanks_ * kTokens;
    const size_t hiddenSf = (kHidden + 127) / 128;
    hipStream_t  stream   = nullptr;
    ASSERT_MPI_EQ(hipSuccess, hipStreamCreate(&stream));
    SCOPE_EXIT(if (stream != nullptr) (void)hipStreamDestroy(stream));

    std::vector<__hip_bfloat16> hX(static_cast<size_t>(kTokens) * kHidden, __float2bfloat16(1.0f));
    std::vector<int32_t>        hTopk(static_cast<size_t>(kTokens) * kTopk);
    std::vector<float>          hTopkW(static_cast<size_t>(kTokens) * kTopk, 1.0f / kTopk);
    for (int t = 0; t < kTokens; ++t) {
        for (int k = 0; k < kTopk; ++k) {
            hTopk[static_cast<size_t>(t) * kTopk + k] = ExpertFor(rank_, t, k, numExperts_, nRanks_);
        }
    }

    EpBuffers b;
    SCOPE_EXIT(b.Free());
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.x,        hX.size() * sizeof(__hip_bfloat16)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkIdx,  hTopk.size() * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.topkW,    hTopkW.size() * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.slot,     static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendList, static_cast<size_t>(nRanks_) * kTokens * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.sendc,    static_cast<size_t>(nRanks_) * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outX,     static_cast<size_t>(cap) * kHidden * sizeof(__hip_bfloat16)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSf,    static_cast<size_t>(cap) * hiddenSf * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTopk,  static_cast<size_t>(cap) * kTopk * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outTw,    static_cast<size_t>(cap) * kTopk * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.outSrc,   static_cast<size_t>(cap) * sizeof(int32_t)));
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.combined, static_cast<size_t>(kTokens) * kHidden * sizeof(__hip_bfloat16)));

    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.x, hX.data(), hX.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess,
                  hipMemcpy(b.topkIdx, hTopk.data(), hTopk.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.topkW, hTopkW.data(), hTopkW.size() * sizeof(float), hipMemcpyHostToDevice));

    // The fp8 phase must be given real scales: ep_dispatch casts x_sf straight through
    // and device/dispatch.h indexes it unconditionally, so a null here is a device-side
    // null dereference rather than a skipped copy.
    const std::vector<float> hXsf(static_cast<size_t>(kTokens) * hiddenSf, 1.0f);
    ASSERT_MPI_EQ(hipSuccess, hipMalloc(&b.xSf, hXsf.size() * sizeof(float)));
    ASSERT_MPI_EQ(hipSuccess, hipMemcpy(b.xSf, hXsf.data(), hXsf.size() * sizeof(float), hipMemcpyHostToDevice));

    ASSERT_MPI_EQ(0, ep_plan(handle_, (uintptr_t)b.topkIdx, kTokens, (uintptr_t)b.slot,
                             (uintptr_t)b.sendList, (uintptr_t)b.sendc, (uintptr_t)stream));

    hipEvent_t start, stop;
    ASSERT_MPI_EQ(hipSuccess, hipEventCreate(&start));
    ASSERT_MPI_EQ(hipSuccess, hipEventCreate(&stop));
    SCOPE_EXIT((void)hipEventDestroy(start); (void)hipEventDestroy(stop));

    struct Phase { const char* name; int useFp8; };
    for (const Phase& phase : {Phase{"dispatch bf16", 0}, Phase{"dispatch fp8", 1}}) {
        SCOPED_TRACE(phase.name);
        int nRecv = -1;
        for (int i = 0; i < kWarmup; ++i) {
            nRecv = ep_dispatch(handle_, (uintptr_t)b.x, phase.useFp8 ? (uintptr_t)b.xSf : 0,
                                (uintptr_t)b.topkIdx,
                                (uintptr_t)b.topkW, kTokens, (uintptr_t)b.sendList,
                                (uintptr_t)b.sendc, phase.useFp8, kNumSms, (uintptr_t)b.outX,
                                phase.useFp8 ? (uintptr_t)b.outSf : 0, (uintptr_t)b.outTopk,
                                (uintptr_t)b.outTw, (uintptr_t)b.outSrc, (uintptr_t)stream);
            ASSERT_MPI_TRUE(nRecv >= 0);
        }
        ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

        // Each iteration is timed on its own, behind a barrier. Without the barrier the
        // in-kernel peer wait absorbs the spread in host launch times and the sample
        // measures rank skew rather than the transfer. Errors are accumulated instead of
        // asserted in place: every rank must reach the same number of barriers, so a rank
        // returning early here would hang the rest.
        std::vector<float> samples;
        samples.reserve(kIters);
        bool timingOk = true;
        for (int i = 0; i < kIters; ++i) {
            timingOk &= (hipStreamSynchronize(stream) == hipSuccess);
            MPI_Barrier(MPI_COMM_WORLD);
            timingOk &= (hipEventRecord(start, stream) == hipSuccess);
            (void)ep_dispatch(handle_, (uintptr_t)b.x, phase.useFp8 ? (uintptr_t)b.xSf : 0,
                              (uintptr_t)b.topkIdx, (uintptr_t)b.topkW,
                              kTokens, (uintptr_t)b.sendList, (uintptr_t)b.sendc, phase.useFp8,
                              kNumSms, (uintptr_t)b.outX, phase.useFp8 ? (uintptr_t)b.outSf : 0,
                              (uintptr_t)b.outTopk, (uintptr_t)b.outTw, (uintptr_t)b.outSrc,
                              (uintptr_t)stream);
            timingOk &= (hipEventRecord(stop, stream) == hipSuccess);
            timingOk &= (hipEventSynchronize(stop) == hipSuccess);
            float ms = 0.0f;
            timingOk &= (hipEventElapsedTime(&ms, start, stop) == hipSuccess);
            samples.push_back(ms);
        }
        ASSERT_MPI_TRUE(timingOk);
        std::sort(samples.begin(), samples.end());

        const size_t bytes =
            static_cast<size_t>(nRecv) * DispatchBytesPerRow(phase.useFp8 != 0, hiddenSf);
        if (rank_ == 0) {
            // MPI tests only build under --debug, and this is wall clock for the whole call
            // rather than an isolated kernel time, so treat it as a regression signal and
            // not as achieved bandwidth.
            printf("[ rccl_ep  ] %-14s %6d rows, %7.1f MB | min %8.3f us %6.1f GB/s"
                   " | med %8.3f us %6.1f GB/s (debug build)\n",
                   phase.name, nRecv, static_cast<double>(bytes) / 1.0e6,
                   samples.front() * 1000.0, GigabytesPerSecond(bytes, samples.front()),
                   samples[samples.size() / 2] * 1000.0,
                   GigabytesPerSecond(bytes, samples[samples.size() / 2]));
            fflush(stdout);
        }

        if (phase.useFp8 == 0) {
            ASSERT_MPI_EQ(0, ep_combine(handle_, (uintptr_t)b.outX, 0, 0, (uintptr_t)b.outTopk,
                                        (uintptr_t)b.outSrc, nRecv, (uintptr_t)b.topkIdx, kTokens, 0, 0, 1,
                                        (uintptr_t)b.combined, 0, kNumSms, (uintptr_t)stream));
            ASSERT_MPI_EQ(hipSuccess, hipStreamSynchronize(stream));

            std::vector<float> cSamples;
            cSamples.reserve(kIters);
            bool combineOk = true;
            for (int i = 0; i < kIters; ++i) {
                combineOk &= (hipStreamSynchronize(stream) == hipSuccess);
                MPI_Barrier(MPI_COMM_WORLD);
                combineOk &= (hipEventRecord(start, stream) == hipSuccess);
                (void)ep_combine(handle_, (uintptr_t)b.outX, 0, 0, (uintptr_t)b.outTopk,
                                 (uintptr_t)b.outSrc, nRecv, (uintptr_t)b.topkIdx, kTokens, 0, 0, 1,
                                 (uintptr_t)b.combined, 0, kNumSms, (uintptr_t)stream);
                combineOk &= (hipEventRecord(stop, stream) == hipSuccess);
                combineOk &= (hipEventSynchronize(stop) == hipSuccess);
                float cms = 0.0f;
                combineOk &= (hipEventElapsedTime(&cms, start, stop) == hipSuccess);
                cSamples.push_back(cms);
            }
            ASSERT_MPI_TRUE(combineOk);
            std::sort(cSamples.begin(), cSamples.end());

            const size_t cbytes = static_cast<size_t>(nRecv) * CombineBytesPerRow();
            if (rank_ == 0) {
                printf("[ rccl_ep  ] %-14s %6d rows, %7.1f MB | min %8.3f us %6.1f GB/s"
                       " | med %8.3f us %6.1f GB/s (debug build)\n",
                       "combine bf16", nRecv, static_cast<double>(cbytes) / 1.0e6,
                       cSamples.front() * 1000.0, GigabytesPerSecond(cbytes, cSamples.front()),
                       cSamples[cSamples.size() / 2] * 1000.0,
                       GigabytesPerSecond(cbytes, cSamples[cSamples.size() / 2]));
                fflush(stdout);
            }
        }
    }
}

} // namespace RcclUnitTesting

#endif // MPI_TESTS_ENABLED
