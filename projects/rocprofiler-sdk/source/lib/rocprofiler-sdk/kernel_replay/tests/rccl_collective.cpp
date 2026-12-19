// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/kernel_replay/rccl_collective.hpp"
#include "lib/rocprofiler-sdk/kernel_replay/untracked_memory.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rccl_kr = rocprofiler::kernel_replay::rccl_collective;
namespace um      = rocprofiler::kernel_replay::untracked_memory;
namespace ms      = rocprofiler::kernel_replay::memory_snapshot;

namespace
{
class RcclCollectiveTest : public ::testing::Test
{
protected:
    void SetUp() override { rccl_kr::reset_for_test(); }
    void TearDown() override
    {
        rccl_kr::register_group_flush_callback(nullptr);
        rccl_kr::reset_for_test();
    }
};

um::pointer_facts_t
make_hsa_facts(uint64_t base, uint64_t size, bool cpu, bool gpu)
{
    auto f                   = um::pointer_facts_t{};
    f.pointer_info_succeeded = true;
    f.type                   = um::pointer_facts_t::type_t::hsa;
    f.owner_is_cpu           = cpu;
    f.owner_is_gpu           = gpu;
    f.in_agent_allocation    = gpu;
    f.allocation_base        = base;
    f.allocation_size        = size;
    return f;
}
}  // namespace

TEST_F(RcclCollectiveTest, IdentifiesRcclDeviceKernels)
{
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("ncclDevKernel_Generic_4"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("ncclDevKernel_Generic_4.kd"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel(
        "ncclDevKernel_AllReduce_SUM_f32_RING_LL(ncclDevKernelArgsStorage<4096ul>).kd"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("ncclSymkRun_AllReduce_LDMC.kd"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("ncclGenkRun_AllReduce.kd"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("oneRankReduce"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("ncclCeLocalReduceKernelVec.kd"));
    EXPECT_TRUE(rccl_kr::is_rccl_collective_kernel("mscclKernel.kd"));

    EXPECT_FALSE(rccl_kr::is_rccl_collective_kernel(""));
    EXPECT_FALSE(rccl_kr::is_rccl_collective_kernel("vector_add.kd"));
    EXPECT_FALSE(rccl_kr::is_rccl_collective_kernel("__amd_rocclr_copyBuffer.kd"));
}

TEST_F(RcclCollectiveTest, TracksProcessLocalCliquesAndMultiProcessDetection)
{
    int               c0     = 0;
    int               c1     = 0;
    const void* const all[2] = {&c0, &c1};

    rccl_kr::register_comm_init_all(all, 2);
    EXPECT_TRUE(rccl_kr::is_comm_process_local(&c0));
    EXPECT_TRUE(rccl_kr::is_comm_process_local(&c1));
    EXPECT_TRUE(rccl_kr::has_multi_rank_communicator());

    rccl_kr::unregister_comm(&c0);
    EXPECT_FALSE(rccl_kr::is_comm_process_local(&c0));
    EXPECT_FALSE(rccl_kr::is_comm_process_local(&c1));

    rccl_kr::unregister_comm(&c1);
    EXPECT_FALSE(rccl_kr::has_multi_rank_communicator());

    // Multi-process communicator: 4 total ranks, only 2 registered in this process.
    const std::array<uint8_t, 16> mpi_uid = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    int                           m0      = 0;
    int                           m1      = 0;
    rccl_kr::register_comm_init_rank(&m0, 4, mpi_uid.data(), mpi_uid.size());
    rccl_kr::register_comm_init_rank(&m1, 4, mpi_uid.data(), mpi_uid.size());
    EXPECT_FALSE(rccl_kr::is_comm_process_local(&m0));
    EXPECT_FALSE(rccl_kr::is_comm_process_local(&m1));
    EXPECT_TRUE(rccl_kr::has_multi_rank_communicator());

    // Process-local communicator initialized via ncclCommInitRank: 2 total ranks, both local.
    const std::array<uint8_t, 16> local_uid = {9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6};
    int                           l0        = 0;
    int                           l1        = 0;
    rccl_kr::register_comm_init_rank(&l0, 2, local_uid.data(), local_uid.size());
    EXPECT_FALSE(rccl_kr::is_comm_process_local(&l0));
    rccl_kr::register_comm_init_rank(&l1, 2, local_uid.data(), local_uid.size());
    EXPECT_TRUE(rccl_kr::is_comm_process_local(&l0));
    EXPECT_TRUE(rccl_kr::is_comm_process_local(&l1));
}

TEST_F(RcclCollectiveTest, DecidesSynchronizedAllOrNothingPlan)
{
    EXPECT_FALSE(rccl_kr::decide_collective_plan({}, /*process_local=*/true).can_replay);

    const auto multi_proc = rccl_kr::decide_collective_plan({{true, 3, false}, {true, 3, false}},
                                                            /*process_local=*/false);
    EXPECT_FALSE(multi_proc.can_replay);
    EXPECT_NE(multi_proc.decline_reason, nullptr);

    // One rank opts out -> whole collective declines (all-or-nothing).
    const auto opt_out = rccl_kr::decide_collective_plan({{true, 3, false}, {false, 1, false}},
                                                         /*process_local=*/true);
    EXPECT_FALSE(opt_out.can_replay);
    EXPECT_NE(opt_out.decline_reason, nullptr);

    // Finite ranks agree on the minimum pass count so all ranks stay synchronized.
    const auto finite_min = rccl_kr::decide_collective_plan({{true, 5, false}, {true, 3, false}},
                                                            /*process_local=*/true);
    EXPECT_TRUE(finite_min.can_replay);
    EXPECT_FALSE(finite_min.indefinite);
    EXPECT_EQ(finite_min.agreed_passes, 3u);

    // Mixed indefinite + finite uses the finite bound.
    const auto mixed = rccl_kr::decide_collective_plan({{true, 0, true}, {true, 4, false}},
                                                       /*process_local=*/true);
    EXPECT_TRUE(mixed.can_replay);
    EXPECT_FALSE(mixed.indefinite);
    EXPECT_EQ(mixed.agreed_passes, 4u);

    // All indefinite remains indefinite.
    const auto all_indef =
        rccl_kr::decide_collective_plan({{true, 0, true}, {true, 0, true}}, /*process_local=*/true);
    EXPECT_TRUE(all_indef.can_replay);
    EXPECT_TRUE(all_indef.indefinite);
}

TEST_F(RcclCollectiveTest, NestedGroupScopeDeliversFlushOnceWithProcessLocality)
{
    static int  flush_calls      = 0;
    static bool last_local_state = false;
    flush_calls                  = 0;
    last_local_state             = false;

    rccl_kr::register_group_flush_callback([](bool local) {
        ++flush_calls;
        last_local_state = local;
    });

    int               c0     = 0;
    int               c1     = 0;
    const void* const all[2] = {&c0, &c1};
    rccl_kr::register_comm_init_all(all, 2);

    EXPECT_FALSE(rccl_kr::in_rccl_group());
    rccl_kr::on_group_start();
    EXPECT_TRUE(rccl_kr::in_rccl_group());
    rccl_kr::on_group_start();
    rccl_kr::note_group_comm(&c0);
    rccl_kr::note_group_comm(&c1);
    rccl_kr::on_group_end();
    EXPECT_TRUE(rccl_kr::in_rccl_group());
    EXPECT_EQ(flush_calls, 0);

    rccl_kr::on_group_end();
    EXPECT_FALSE(rccl_kr::in_rccl_group());
    EXPECT_EQ(flush_calls, 1);
    EXPECT_TRUE(last_local_state);

    // Multi-process comm inside a group reports process_local == false.
    const std::array<uint8_t, 8> uid = {1, 3, 5, 7, 9, 11, 13, 15};
    int                          m0  = 0;
    rccl_kr::register_comm_init_rank(&m0, 2, uid.data(), uid.size());
    rccl_kr::on_group_start();
    rccl_kr::note_group_comm(&m0);
    rccl_kr::on_group_end();
    EXPECT_EQ(flush_calls, 2);
    EXPECT_FALSE(last_local_state);
}

TEST_F(RcclCollectiveTest, CollectiveUntrackedMemoryAcceptsPeerSnapshotsAndHostFifo)
{
    constexpr uint64_t gpu0_buf     = 0x000010000000ULL;
    constexpr uint64_t gpu1_peer    = 0x000020000000ULL;
    constexpr uint64_t work_fifo    = 0x000030000000ULL;
    constexpr uint64_t vmem_dev     = 0x000040000000ULL;
    constexpr uint64_t untracked_dv = 0x000050000000ULL;

    auto snaps = std::vector<ms::snapshot_t>(2);
    snaps[0].regions.push_back(ms::snapshot_region_t{
        4096, reinterpret_cast<void*>(gpu0_buf), ms::liveness_kind::tracked_allocation});
    snaps[1].regions.push_back(ms::snapshot_region_t{
        4096, reinterpret_cast<void*>(gpu1_peer), ms::liveness_kind::tracked_fine_grained_device});

    const auto covered = um::covered_spans(snaps);
    ASSERT_EQ(covered.size(), 2u);

    std::array<uint64_t, 3> kernarg = {gpu0_buf + 64, gpu1_peer + 128, work_fifo};
    const auto              ka_addr = reinterpret_cast<uint64_t>(kernarg.data());

    auto facts = [&](uint64_t addr) {
        if(addr == ka_addr) return make_hsa_facts(ka_addr, sizeof(kernarg), /*cpu=*/true, false);
        if(addr == work_fifo) return make_hsa_facts(work_fifo, 4096, /*cpu=*/true, false);
        if(addr == vmem_dev)
        {
            auto f                   = um::pointer_facts_t{};
            f.pointer_info_succeeded = true;
            f.type                   = um::pointer_facts_t::type_t::vmem;
            return f;
        }
        if(addr == untracked_dv)
            return make_hsa_facts(untracked_dv, 4096, /*cpu=*/false, /*gpu=*/true);
        auto f                   = um::pointer_facts_t{};
        f.pointer_info_succeeded = true;
        f.host_mappings_ok       = true;
        f.type                   = um::pointer_facts_t::type_t::unknown;
        return f;
    };

    // Local GPU VRAM + peer GPU fine-grained VRAM + host-pinned workFifoBuf -> replayable.
    EXPECT_TRUE(um::can_replay_collective_dispatch(reinterpret_cast<const uint8_t*>(kernarg.data()),
                                                   sizeof(kernarg),
                                                   nullptr,
                                                   covered,
                                                   facts));

    // VMM pointer (e.g. NCCL_CUMEM_ENABLE=1) -> declined cleanly.
    kernarg[2] = vmem_dev;
    EXPECT_FALSE(
        um::can_replay_collective_dispatch(reinterpret_cast<const uint8_t*>(kernarg.data()),
                                           sizeof(kernarg),
                                           nullptr,
                                           covered,
                                           facts));

    // Uncovered device VRAM pointer -> declined cleanly.
    kernarg[2] = untracked_dv;
    EXPECT_FALSE(
        um::can_replay_collective_dispatch(reinterpret_cast<const uint8_t*>(kernarg.data()),
                                           sizeof(kernarg),
                                           nullptr,
                                           covered,
                                           facts));
}
