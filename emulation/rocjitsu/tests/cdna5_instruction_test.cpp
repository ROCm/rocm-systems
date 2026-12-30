// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_sim_test_common.h"
#include "decode_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/operand.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vds.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vglobal.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop1.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop2.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vop3.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/vopd.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::test::cdna5;

class BarrierSpanPlugin final : public ExecutionPlugin {
public:
  BarrierSpanPlugin() : ExecutionPlugin("barrier_span") {}

  struct Resolution {
    size_t span_size = 0;
    std::vector<uint32_t> workgroup_ids;
    std::thread::id callback_thread;
    uint32_t active_instructions = 0;
    BarrierKind kind = BarrierKind::Workgroup;
  };

  void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &,
                                        amdgpu::Wavefront &) override {
    active_instructions_.fetch_add(1, std::memory_order_relaxed);
  }

  void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &,
                                       amdgpu::Wavefront &) override {
    active_instructions_.fetch_sub(1, std::memory_order_relaxed);
  }

  void onAmdgpuBarrierResolved(std::span<amdgpu::Wavefront *> wavefronts,
                               BarrierKind kind) override {
    Resolution resolution;
    resolution.span_size = wavefronts.size();
    resolution.kind = kind;
    resolution.callback_thread = std::this_thread::get_id();
    resolution.active_instructions = active_instructions_.load(std::memory_order_relaxed);
    std::vector<uint32_t> workgroups;
    for (const auto *wf : wavefronts) {
      workgroups.push_back(wf->wg_id());
    }
    std::ranges::sort(workgroups);
    workgroups.erase(std::ranges::unique(workgroups).begin(), workgroups.end());
    resolution.workgroup_ids = std::move(workgroups);
    std::lock_guard<std::mutex> lock(mutex_);
    resolutions_.push_back(std::move(resolution));
  }

  std::vector<Resolution> resolutions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resolutions_;
  }

private:
  std::atomic<uint32_t> active_instructions_{0};
  mutable std::mutex mutex_;
  std::vector<Resolution> resolutions_;
};

/// Records the barrier hooks in the order they fire.
class BarrierHookRecorder final : public ExecutionPlugin {
public:
  BarrierHookRecorder() : ExecutionPlugin("barrier_hook_recorder") {}

  enum class Hook { Signaled, Resolved, RoundCompleted, WaitPassed, StateRead };

  struct Event {
    Hook hook = Hook::Signaled;
    /// The signalling, waiting or reading wave (Signaled, WaitPassed,
    /// StateRead).
    const amdgpu::Wavefront *wave = nullptr;
    /// Sorted: the waves the completion notified (Resolved), or the ones whose
    /// completion bit it set (RoundCompleted).
    std::vector<const amdgpu::Wavefront *> members;
    /// Resolved only.
    BarrierKind kind = BarrierKind::Workgroup;
    /// Every hook except Resolved.
    BarrierRound round;
    /// Workgroup of `wave`, or of each member, captured when the hook fires.
    std::vector<uint32_t> workgroups;

    bool operator==(const Event &) const = default;
  };

  static Event signaled(const amdgpu::Wavefront *wave, BarrierRound round) {
    return {.hook = Hook::Signaled,
            .wave = wave,
            .members = {},
            .kind = BarrierKind::Workgroup,
            .round = round,
            .workgroups = {wave->wg_id()}};
  }

  static Event resolved(std::vector<const amdgpu::Wavefront *> members, BarrierKind kind) {
    return membersEvent(Hook::Resolved, std::move(members), kind, {});
  }

  static Event roundCompleted(std::vector<const amdgpu::Wavefront *> members, BarrierRound round) {
    return membersEvent(Hook::RoundCompleted, std::move(members), BarrierKind::Workgroup, round);
  }

  static Event waitPassed(const amdgpu::Wavefront *wave, BarrierRound round) {
    return {.hook = Hook::WaitPassed,
            .wave = wave,
            .members = {},
            .kind = BarrierKind::Workgroup,
            .round = round,
            .workgroups = {wave->wg_id()}};
  }

  static Event stateRead(const amdgpu::Wavefront *wave, BarrierRound round) {
    return {.hook = Hook::StateRead,
            .wave = wave,
            .members = {},
            .kind = BarrierKind::Workgroup,
            .round = round,
            .workgroups = {wave->wg_id()}};
  }

  void onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wf, const BarrierRound &round) override {
    record(signaled(&wf, round));
  }

  void onAmdgpuBarrierResolved(std::span<amdgpu::Wavefront *> wavefronts,
                               BarrierKind kind) override {
    record(resolved({wavefronts.begin(), wavefronts.end()}, kind));
  }

  void onAmdgpuBarrierRoundCompleted(std::span<amdgpu::Wavefront *> /*notified*/,
                                     std::span<amdgpu::Wavefront *> armed,
                                     const BarrierRound &round) override {
    record(roundCompleted({armed.begin(), armed.end()}, round));
  }

  void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wf, const BarrierRound &round) override {
    record(waitPassed(&wf, round));
  }

  void onAmdgpuBarrierStateRead(const amdgpu::Wavefront &wf, const BarrierRound &round) override {
    record(stateRead(&wf, round));
  }

  std::vector<Event> events() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return events_;
  }

  std::vector<Event> events(Hook hook) const {
    std::vector<Event> matching;
    for (const Event &event : events()) {
      if (event.hook == hook) {
        matching.push_back(event);
      }
    }
    return matching;
  }

private:
  static Event membersEvent(Hook hook, std::vector<const amdgpu::Wavefront *> members,
                            BarrierKind kind, BarrierRound round) {
    std::ranges::sort(members);
    std::vector<uint32_t> workgroups;
    for (const auto *member : members) {
      workgroups.push_back(member->wg_id());
    }
    return {.hook = hook,
            .wave = nullptr,
            .members = std::move(members),
            .kind = kind,
            .round = round,
            .workgroups = std::move(workgroups)};
  }

  void record(Event event) {
    std::lock_guard<std::mutex> lock(mutex_);
    events_.push_back(std::move(event));
  }

  mutable std::mutex mutex_;
  std::vector<Event> events_;
};

void PrintTo(const BarrierHookRecorder::Event &event, std::ostream *os) {
  static constexpr const char *kHooks[] = {"Signaled", "Resolved", "RoundCompleted", "WaitPassed",
                                           "StateRead"};
  *os << kHooks[static_cast<int>(event.hook)] << "{wave=" << event.wave << " members=[";
  for (const auto *member : event.members) {
    *os << member << ' ';
  }
  *os << "] kind=" << static_cast<int>(event.kind)
      << " round={kind=" << static_cast<int>(event.round.kind)
      << " bit=" << static_cast<int>(event.round.completion_bit)
      << " named=" << event.round.named_id << " gen=" << event.round.generation << "}}";
}

TEST(Gfx1250SimulationTest, VClsI32CountsLeadingSignBits) {
  struct Case {
    uint32_t input;
    uint32_t expected;
  };
  constexpr std::array cases{
      Case{0x00000000u, 0xFFFFFFFFu}, Case{0xFFFFFFFFu, 0xFFFFFFFFu}, Case{0x00000001u, 31u},
      Case{0x00000002u, 30u},         Case{0x00000003u, 30u},         Case{0x00000007u, 29u},
      Case{0x0000FFFFu, 16u},         Case{0x40000000u, 1u},          Case{0x7FFFFFFFu, 1u},
      Case{0x80000000u, 1u},          Case{0xFFFFFFFEu, 31u},         Case{0xFFFFFC00u, 22u},
  };
  constexpr uint32_t kSrc = 0;
  constexpr uint32_t kDst = 2;
  const auto vop1 = cdna5::build_vop1(cdna5::kVClsI32Vop1, {.src0 = 256 + kSrc, .vdst = kDst});
  const auto vop3 = cdna5::build_vop3(cdna5::kVClsI32Vop3, {.vdst = kDst, .src0 = 256 + kSrc});

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec((uint64_t{1} << cases.size()) - 1);

  const uint32_t vgpr_base = wf->vgpr_alloc().base;
  for (uint32_t lane = 0; lane < cases.size(); ++lane) {
    sim.cu()->write_vgpr(vgpr_base + kSrc, lane, cases[lane].input);
  }

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  auto check_encoding = [&](const auto &words, std::string_view expected_mnemonic) {
    SCOPED_TRACE(expected_mnemonic);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(std::string_view(inst->mnemonic()), expected_mnemonic);

    for (uint32_t lane = 0; lane < cases.size(); ++lane) {
      sim.cu()->write_vgpr(vgpr_base + kDst, lane, 0xDEADBEEFu);
    }
    EXPECT_TRUE(sim.cu()->execute_instruction(inst.get(), *wf).succeeded());

    for (uint32_t lane = 0; lane < cases.size(); ++lane) {
      EXPECT_EQ(sim.cu()->read_vgpr(vgpr_base + kDst, lane), cases[lane].expected)
          << "lane " << lane << ", input 0x" << std::hex << cases[lane].input;
    }
  };

  check_encoding(vop1, "v_cls_i32_e32");
  check_encoding(vop3, "v_cls_i32");
}

TEST(Gfx1250SimulationTest, PackedBf16ArithmeticRoundsOnceAndHonorsOverflowMode) {
  struct Case {
    uint16_t opcode;
    uint16_t a, b, c;
    uint16_t expected, saturated;
  };
  constexpr std::array cases{
      // Exact midpoint rounds down to even, or up when the retained bit is odd.
      Case{cdna5::kVPkAddBf16Vop3p, 0x3f80, 0x3b80, 0, 0x3f80, 0x3f80},
      Case{cdna5::kVPkAddBf16Vop3p, 0x3f81, 0x3b80, 0, 0x3f82, 0x3f82},
      Case{cdna5::kVPkMulBf16Vop3p, 0xbfed, 0x4007, 0, 0xc07a, 0xc07a},
      Case{cdna5::kVPkMulBf16Vop3p, 0x8000, 0x3f80, 0, 0x8000, 0x8000},
      Case{cdna5::kVPkMulBf16Vop3p, 0x0001, 0x3f80, 0, 0x0001, 0x0001},
      Case{cdna5::kVPkMulBf16Vop3p, 0x7f7f, 0x4000, 0, 0x7f80, 0x7f7f},
      Case{cdna5::kVPkMulBf16Vop3p, 0xff7f, 0x4000, 0, 0xff80, 0xff7f},
      Case{cdna5::kVPkMulBf16Vop3p, 0x7f80, 0x3f80, 0, 0x7f80, 0x7f80},
      Case{cdna5::kVPkAddBf16Vop3p, 0x7f7f, 0x7f7f, 0, 0x7f80, 0x7f7f},
      // The FP32 intermediate rounds away the tiny addend before BF16 narrowing.
      Case{cdna5::kVPkFmaBf16Vop3p, 0x3fc0, 0x3f83, 0x0001, 0x3fc4, 0x3fc4},
      Case{cdna5::kVPkFmaBf16Vop3p, 0x7f7f, 0x4000, 0xff7f, 0x7f7f, 0x7f7f},
      Case{cdna5::kVPkFmaBf16Vop3p, 0x7f7f, 0x4000, 0x0000, 0x7f80, 0x7f7f},
  };
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  sim.cu()->restore_arithmetic_policy({amdgpu::ArithmeticSemantics::BitExactBestEffort});
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  std::unique_ptr<Decoder> decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const uint32_t vb = wf->vgpr_alloc().base;
  wf->set_exec(1);
  auto pack = [](uint16_t low, uint16_t high) { return uint32_t{low} | (uint32_t{high} << 16); };
  for (const Case &c : cases) {
    SCOPED_TRACE(c.opcode);
    SCOPED_TRACE(c.a);
    const std::array<uint32_t, 2> words = cdna5::build_vop3p(
        c.opcode,
        {.vdst = 3, .opsel_hi_2 = 1, .src0 = 256, .src1 = 257, .src2 = 258, .opsel_hi = 3});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    // Use distinct halves and an inactive lane to cover packing and EXEC.
    sim.cu()->write_vgpr(vb, 0, pack(c.a, 0x4000));
    sim.cu()->write_vgpr(vb + 1, 0, pack(c.b, 0x4000));
    sim.cu()->write_vgpr(vb + 2, 0, pack(c.c, 0));
    for (uint32_t round_mode = 0; round_mode < 4; ++round_mode) {
      for (bool overflow : {false, true}) {
        // All MODE rounding fields vary; denorm flushing is requested throughout.
        wf->set_mode_raw(round_mode | (round_mode << 2) |
                         (overflow ? amdgpu::Wavefront::FP16_OVFL_BIT : 0));
        sim.cu()->write_vgpr(vb + 3, 1, 0xdeadbeef);
        EXPECT_TRUE(sim.cu()->execute_instruction(inst.get(), *wf).succeeded());
        EXPECT_EQ(sim.cu()->read_vgpr(vb + 3, 0),
                  pack(overflow ? c.saturated : c.expected, 0x4080));
        EXPECT_EQ(sim.cu()->read_vgpr(vb + 3, 1), 0xdeadbeefu);
      }
    }
  }
}

TEST(Gfx1250SimulationTest, SGetPcI64ReturnsNextInstructionAddress) {
  constexpr uint64_t kKernelAddr = 0x10000;
  const uint32_t code[] = {
      0xBE844700u, // s_get_pc_i64 s[4:5]
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kKernelAddr, code, std::size(code));
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel_object, 32, 32);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
  const auto &wf = sim.snapshot->snapshots().front();
  uint64_t entry_pc = kKernelAddr + sizeof(rocjitsu::amdhsa::kernel_descriptor_t);
  EXPECT_EQ(wf.sgpr64(4), entry_pc + sizeof(uint32_t));
}

TEST(Gfx1250SimulationTest, SAddPcI64SkipsRelativeToNextPc) {
  const uint32_t code[] = {
      0xBE804B84u, // s_add_pc_i64 4
      0xBE840081u, // s_mov_b32 s4, 1
      0xBE840082u, // s_mov_b32 s4, 2
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(4), 2u);
}

TEST(Gfx1250SimulationTest, SAddPcI64NegativeLiteralJumpsBackwardFromNextPc) {
  const auto initial_branch = cdna5::build_sopp(cdna5::kSBranchSopp, {.simm16 = 2});
  const auto set_result = cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 130, .sdst = 4});
  const auto add_pc = cdna5::build_sop1(cdna5::kSAddPcI64Sop1, {.ssrc0 = 255});
  const std::array code{
      initial_branch[0], // Branch forward to s_add_pc_i64.
      set_result[0],     // Backward-jump target: s_mov_b32 s4, 2.
      S_ENDPGM_GFX12,
      add_pc[0],  // s_add_pc_i64 0xfffffff0.
      0xfffffff0u // -16 bytes from the next PC reaches set_result.
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code.data(), code.size());
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(4), 2u);
}

TEST(Gfx1250SimulationTest, SAddPcI64WrapsAtUnsignedBoundaries) {
  const auto add_one = cdna5::build_sop1(cdna5::kSAddPcI64Sop1, {.ssrc0 = 129});
  const auto add_minus_one = cdna5::build_sop1(cdna5::kSAddPcI64Sop1, {.ssrc0 = 193});

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> increment(decode_valid(*decoder, add_one.data()));
  std::unique_ptr<Instruction> decrement(decode_valid(*decoder, add_minus_one.data()));
  ASSERT_NE(increment, nullptr);
  ASSERT_NE(decrement, nullptr);

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.cu()->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf, nullptr);

  wf->pc = 0x7fffffffffffffffULL;
  EXPECT_TRUE(sim.cu()->execute_instruction(increment.get(), *wf).succeeded());
  EXPECT_EQ(wf->pc, 0x8000000000000000ULL);

  wf->pc = 0;
  EXPECT_TRUE(sim.cu()->execute_instruction(decrement.get(), *wf).succeeded());
  EXPECT_EQ(wf->pc, 0xffffffffffffffffULL);

  wf->pc = 0x8000000000000000ULL;
  EXPECT_TRUE(sim.cu()->execute_instruction(decrement.get(), *wf).succeeded());
  EXPECT_EQ(wf->pc, 0x7fffffffffffffffULL);
}

TEST(Gfx1250SimulationTest, SSetPcI64JumpsToScalarAddress) {
  constexpr uint64_t kKernelAddr = 0x10000;
  constexpr uint32_t kTargetWord = 5;
  uint64_t entry_pc = kKernelAddr + sizeof(rocjitsu::amdhsa::kernel_descriptor_t);
  uint64_t target_pc = entry_pc + kTargetWord * sizeof(uint32_t);
  std::vector<uint32_t> code = {
      0xBE8400FFu,    static_cast<uint32_t>(target_pc), // s_mov_b32 s4, target_pc[31:0]
      0xBE850080u,                                      // s_mov_b32 s5, 0
      0xBE804804u,                                      // s_set_pc_i64 s[4:5]
      0xBE860081u,                                      // s_mov_b32 s6, 1
      0xBE860082u,                                      // s_mov_b32 s6, 2
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kKernelAddr, code.data(), code.size());
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel_object, 32, 32);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
  EXPECT_EQ(sim.snapshot->snapshots().front().sgpr(6), 2u);
}

TEST(Gfx1250SimulationTest, SSwapPcI64StoresReturnAddressAndJumps) {
  constexpr uint64_t kKernelAddr = 0x10000;
  constexpr uint32_t kReturnWord = 4;
  constexpr uint32_t kTargetWord = 5;
  uint64_t entry_pc = kKernelAddr + sizeof(rocjitsu::amdhsa::kernel_descriptor_t);
  uint64_t return_pc = entry_pc + kReturnWord * sizeof(uint32_t);
  uint64_t target_pc = entry_pc + kTargetWord * sizeof(uint32_t);
  std::vector<uint32_t> code = {
      0xBE8400FFu,    static_cast<uint32_t>(target_pc), // s_mov_b32 s4, target_pc[31:0]
      0xBE850080u,                                      // s_mov_b32 s5, 0
      0xBE864904u,                                      // s_swap_pc_i64 s[6:7], s[4:5]
      0xBE880081u,                                      // s_mov_b32 s8, 1
      0xBE880082u,                                      // s_mov_b32 s8, 2
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(kKernelAddr, code.data(), code.size());
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel_object, 32, 32);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 1u);
  const auto &wf = sim.snapshot->snapshots().front();
  EXPECT_EQ(wf.sgpr64(6), return_pc);
  EXPECT_EQ(wf.sgpr(8), 2u);
}

TEST(Gfx1250SimulationTest, SBitreplicateB64B32DuplicatesEachSourceBit) {
  const uint32_t code[] = {
      0xBE8200FFu,
      0x80000001u, // s_mov_b32 s2, 0x80000001
      0xBE841402u, // s_bitreplicate_b64_b32 s[4:5], s2
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr64(4), 0xC000000000000003ULL);
}

TEST(Gfx1250SimulationTest, SGetShaderCyclesU64ReadsSimulationTime) {
  const uint32_t code[] = {
      0xBE840600u, // s_get_shader_cycles_u64 s[4:5]
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // A restored realtime epoch must leave the raw simulation tick unchanged.
  sim.cu()->restore_model_realtime(simdojo::TICKS_PER_SECOND);
  sim.engine->schedule_event_async(sim.cp()->doorbell_event(), 17);
  ASSERT_TRUE(sim.engine->step());
  ASSERT_EQ(sim.engine->global_time(), 17u);

  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  const auto observed_time = wf->sgpr64(4);
  EXPECT_GE(observed_time, 17u);
  EXPECT_LE(observed_time, sim.engine->global_time());
}

TEST(Gfx1250SimulationTest, SSendmsgRtnReadsRealtimeAndReportsUnmappedDoorbell) {
  const uint32_t code[] = {
      0xBE844D83u, // s_sendmsg_rtn_b64 s[4:5], sendmsg(MSG_RTN_GET_REALTIME)
      0xBE864C80u, // s_sendmsg_rtn_b32 s6, sendmsg(MSG_RTN_GET_DOORBELL)
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  constexpr uint64_t ticks_per_ns = simdojo::TICKS_PER_SECOND / 1'000'000'000;
  sim.engine->schedule_event_async(sim.cp()->doorbell_event(), 23 * ticks_per_ns);
  ASSERT_TRUE(sim.engine->step());
  ASSERT_EQ(sim.engine->global_time(), 23u * ticks_per_ns);

  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  const auto observed_time = wf->sgpr64(4);
  EXPECT_GE(observed_time, 23u);
  EXPECT_LE(observed_time, sim.engine->global_time() / ticks_per_ns);
  EXPECT_EQ(wf->sgpr(6), 0xbadu);
}

void check_sendmsg_cluster_placement(std::span<const uint32_t> xcc_mask) {
  const uint32_t code[] = {
      0xBE8700C1u, // s_mov_b32 s7, -1
      0xBE844C87u, // s_sendmsg_rtn_b32 s4, sendmsg(MSG_RTN_GET_SE_AID_ID)
      0xBE864D87u, // s_sendmsg_rtn_b64 s[6:7], sendmsg(MSG_RTN_GET_SE_AID_ID)
      0xBFC70000u, // s_wait_kmcnt 0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto kernel = sim.write_kernel(0x10000, code, std::size(code));
  auto queue = test::make_fanout_queue(sim.memory, sim.cp());
  if (!xcc_mask.empty()) {
    amdgpu::QueueCuSelection selected(std::in_place);
    for (uint32_t xcc : xcc_mask) {
      ASSERT_LT(xcc, sim.soc->num_xcds());
      const auto &cus = sim.soc->xcd(xcc)->command_processor()->compute_units();
      selected->insert(selected->end(), cus.begin(), cus.end());
    }
    sim.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, selected);
  }

  // Fill both shader engines on each participating MI455X XCC.
  const uint32_t num_xccs =
      xcc_mask.empty() ? sim.soc->num_xcds() : static_cast<uint32_t>(xcc_mask.size());
  ASSERT_GT(num_xccs, 1u);
  const uint32_t clusters = 16 * num_xccs;
  constexpr uint32_t kPeers = 2;
  queue->dispatch_clustered(kernel, clusters, kPeers, 32);
  sim.engine->run();

  ASSERT_EQ(sim.snapshot->snapshots().size(), clusters * kPeers);
  bool saw_second_engine = false;
  for (uint32_t wg = 0; wg < clusters * kPeers; ++wg) {
    SCOPED_TRACE(wg);
    const auto *wave = sim.snapshot->by_wg_id(wg);
    ASSERT_NE(wave, nullptr);
    const uint32_t shard = (wg / kPeers) % num_xccs;
    const uint32_t xcc = xcc_mask.empty() ? shard : xcc_mask[shard];
    const uint32_t expected = (xcc << 16) | wave->shader_engine_id;
    ASSERT_EQ(wave->sgpr(4), expected);
    ASSERT_EQ(wave->sgpr64(6), expected);
    saw_second_engine |= wave->shader_engine_id == 1;
  }
  EXPECT_TRUE(saw_second_engine);
}

TEST(Gfx1250SimulationTest, SSendmsgRtnReportsClusterPlacement) {
  check_sendmsg_cluster_placement({});
}

TEST(Gfx1250SimulationTest, SSendmsgRtnPreservesDeviceXccIdsOnMaskedQueue) {
  constexpr uint32_t xccs[] = {2, 6};
  check_sendmsg_cluster_placement(xccs);
}

TEST(Gfx1250SimulationTest, SSendmsgRtnChecksPlacementBounds) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);

  sim.cu()->set_xcc_id(15);
  sim.cu()->set_shader_engine_location(15, 0);
  const auto placement = wf->cu().return_message(0x87);
  ASSERT_TRUE(placement.succeeded());
  EXPECT_EQ(placement.value(), 0x000f000fu);

  auto expect_rejected = [&](std::optional<uint32_t> xcc, uint32_t se) {
    sim.cu()->set_xcc_id(xcc);
    sim.cu()->set_shader_engine_location(se, 0);
    wf->clear_instruction_execution_error();
    EXPECT_TRUE(wf->cu().return_message(0x87).failed());
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnsupportedOperandValue);
  };
  expect_rejected(std::nullopt, 0);
  expect_rejected(16, 0);
  expect_rejected(0, 16);
}

TEST(Gfx1250SimulationTest, SMovrelsReadsM0IndexedScalarSources) {
  const uint32_t code[] = {
      0xBEFD0081u,                 // s_mov_b32 m0, 1
      0xBE8200FFu,    0x11111111u, // s_mov_b32 s2, 0x11111111
      0xBE8300FFu,    0x22222222u, // s_mov_b32 s3, 0x22222222
      0xBE8400FFu,    0x33333333u, // s_mov_b32 s4, 0x33333333
      0xBE8500FFu,    0x44444444u, // s_mov_b32 s5, 0x44444444
      0xBE884002u,                 // s_movrels_b32 s8, s2
      0xBEFD0082u,                 // s_mov_b32 m0, 2 (DWORD offset, even for B64)
      0xBE8A4102u,                 // s_movrels_b64 s[10:11], s[2:3]
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(8), 0x22222222u);
  EXPECT_EQ(wf->sgpr64(10), 0x4444444433333333ULL);
}

TEST(Gfx1250SimulationTest, SMovreldWritesM0IndexedScalarDestinations) {
  const uint32_t code[] = {
      0xBEFD0081u,                 // s_mov_b32 m0, 1
      0xBE8200FFu,    0x55555555u, // s_mov_b32 s2, 0x55555555
      0xBE8300FFu,    0x66666666u, // s_mov_b32 s3, 0x66666666
      0xBE884202u,                 // s_movreld_b32 s8, s2
      0xBEFD0082u,                 // s_mov_b32 m0, 2 (DWORD offset, even for B64)
      0xBE8A4302u,                 // s_movreld_b64 s[10:11], s[2:3]
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(9), 0x55555555u);
  EXPECT_EQ(wf->sgpr64(12), 0x6666666655555555ULL);
}

TEST(Gfx1250SimulationTest, SMovrelsd2B32UsesSeparatePackedM0Offsets) {
  const uint32_t code[] = {
      0xBEFD00FFu,    0x0014000au, // s_mov_b32 m0, (20 << 16) | 10
      0xBE9100FFu,    0x88888888u, // s_mov_b32 s17, 0x88888888
      0xBE854407u,                 // s_movrelsd_2_b32 s5, s7
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(25), 0x88888888u);
}

TEST(Gfx1250SimulationTest, SplitNamedBarrierOpsReportIdleState) {
  const uint32_t code[] = {
      0xBEFD0081u,                 // s_mov_b32 m0, 1
      0xBE8400FFu,    0xFFFFFFFFu, // s_mov_b32 s4, -1
      0xBE80517Du,                 // s_barrier_init m0
      0xBE80527Du,                 // s_barrier_join m0
      0xBE80577Du,                 // s_wakeup_barrier m0
      0xBE84507Du,                 // s_get_barrier_state s4, m0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->sgpr(4), 0u);
}

TEST(Gfx1250SimulationTest, NamedBarrierSignalIsfirstPreservesSccWithoutAllocation) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint32_t, 1> signal_words = {0xBE804F7Du};
  std::unique_ptr<Instruction> signal(decode_valid(*decoder, signal_words.data()));
  ASSERT_NE(signal, nullptr);

  wf->set_m0((2u << 16) | 1u);
  wf->write_scc(true);
  EXPECT_TRUE(sim.cu()->execute_instruction(signal.get(), *wf).succeeded());
  EXPECT_TRUE(wf->read_scc());
}

void expect_barrier_init_reads_implicit_m0(uint32_t init_encoding, uint32_t init_m0) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2, 4);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint32_t, 1> init_words = {init_encoding};
  const std::array<uint32_t, 1> join_words = {0xBE805281u};   // s_barrier_join 1
  const std::array<uint32_t, 1> signal_words = {0xBE804F81u}; // s_barrier_signal_isfirst 1
  const std::array<uint32_t, 1> state_words = {0xBE845081u};  // s_get_barrier_state s4, 1
  std::unique_ptr<Instruction> init(decode_valid(*decoder, init_words.data()));
  std::unique_ptr<Instruction> join(decode_valid(*decoder, join_words.data()));
  std::unique_ptr<Instruction> signal(decode_valid(*decoder, signal_words.data()));
  std::unique_ptr<Instruction> state(decode_valid(*decoder, state_words.data()));
  ASSERT_NE(init, nullptr);
  ASSERT_NE(join, nullptr);
  ASSERT_NE(signal, nullptr);
  ASSERT_NE(state, nullptr);

  wf0->set_m0(init_m0);
  EXPECT_TRUE(cu->execute_instruction(init.get(), *wf0).succeeded());
  for (auto *wf : {wf0, wf1}) {
    EXPECT_TRUE(cu->execute_instruction(join.get(), *wf).succeeded());
  }

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf0).succeeded());
  EXPECT_TRUE(wf0->read_scc());
  EXPECT_TRUE(cu->execute_instruction(state.get(), *wf0).succeeded());
  EXPECT_EQ(read_wave_sgpr(*cu, *wf0, 4), 0x01010021u);
  wf0->barrier_wait(1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf1).succeeded());
  EXPECT_FALSE(wf1->read_scc());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(cu->execute_instruction(state.get(), *wf1).succeeded());
  EXPECT_EQ(read_wave_sgpr(*cu, *wf1, 4), 0x01000021u);
}

TEST(Gfx1250SimulationTest, NamedBarrierInitImmediateReadsMemberCountFromImplicitM0) {
  expect_barrier_init_reads_implicit_m0(0xBE805181u, 2u << 16); // s_barrier_init 1
}

TEST(Gfx1250SimulationTest, NamedBarrierInitM0ReadsMemberCountFromImplicitM0) {
  expect_barrier_init_reads_implicit_m0(0xBE80517Du, (2u << 16) | 1u); // s_barrier_init m0
}

TEST(Gfx1250SimulationTest, NamedBarrierSynchronizesJoinedWavesAcrossPhases) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2, 4);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint32_t, 1> join_words = {0xBE80527Du};
  const std::array<uint32_t, 1> signal_words = {0xBE804F7Du};
  const std::array<uint32_t, 1> wait_words = {0xBF940001u};
  const std::array<uint32_t, 1> state_words = {0xBE84507Du};
  std::unique_ptr<Instruction> join(decode_valid(*decoder, join_words.data()));
  std::unique_ptr<Instruction> signal(decode_valid(*decoder, signal_words.data()));
  std::unique_ptr<Instruction> wait(decode_valid(*decoder, wait_words.data()));
  std::unique_ptr<Instruction> state(decode_valid(*decoder, state_words.data()));
  ASSERT_NE(join, nullptr);
  ASSERT_NE(signal, nullptr);
  ASSERT_NE(wait, nullptr);
  ASSERT_NE(state, nullptr);
  ASSERT_EQ(std::string_view(join->mnemonic()), "s_barrier_join");
  ASSERT_EQ(std::string_view(signal->mnemonic()), "s_barrier_signal_isfirst");
  ASSERT_EQ(std::string_view(wait->mnemonic()), "s_barrier_wait");
  ASSERT_EQ(std::string_view(state->mnemonic()), "s_get_barrier_state");

  for (auto *wf : {wf0, wf1}) {
    wf->set_m0(1);
    EXPECT_TRUE(cu->execute_instruction(join.get(), *wf).succeeded());
    wf->set_m0((2u << 16) | 1u);
  }

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf0).succeeded());
  EXPECT_TRUE(wf0->read_scc());
  EXPECT_TRUE(cu->execute_instruction(wait.get(), *wf0).succeeded());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf1).succeeded());
  EXPECT_FALSE(wf1->read_scc());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(cu->execute_instruction(wait.get(), *wf1).succeeded());
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);

  EXPECT_TRUE(cu->execute_instruction(state.get(), *wf0).succeeded());
  EXPECT_EQ(read_wave_sgpr(*cu, *wf0, 4), 0x01000021u);

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf1).succeeded());
  EXPECT_TRUE(wf1->read_scc());
  EXPECT_TRUE(cu->execute_instruction(wait.get(), *wf1).succeeded());
  EXPECT_EQ(wf1->state(), amdgpu::WfState::BARRIER);

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf0).succeeded());
  EXPECT_FALSE(wf0->read_scc());
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
  EXPECT_TRUE(cu->execute_instruction(wait.get(), *wf0).succeeded());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
}

TEST(Gfx1250SimulationTest, WorkgroupBarrierSignalAndWaitUseDedicatedCompletionState) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2, 4);

  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  EXPECT_EQ(wf0->barrier_state(-1), 0x01010021u);
  wf0->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);

  EXPECT_FALSE(wf1->barrier_signal(-1, 0));
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(wf1->barrier_state(-1), 0x01000021u);
  wf1->barrier_wait(-1);
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
}

TEST(Gfx1250SimulationTest, WorkgroupBarrierCompletesAfterUnsignaledWaveTerminates) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *waiting = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *terminating = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(waiting, nullptr);
  ASSERT_NE(terminating, nullptr);
  cu->begin_workgroup(0, 0, 2);

  EXPECT_TRUE(waiting->barrier_signal(-1, 0));
  waiting->barrier_wait(-1);
  EXPECT_EQ(waiting->state(), amdgpu::WfState::BARRIER);

  terminating->halt();
  EXPECT_EQ(waiting->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(waiting->barrier_state(-1), 0x00000011u);
}

TEST(Gfx1250SimulationTest, NamedBarrierMembershipPersistsAfterJoinedWaveTerminates) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *waiting = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *terminating = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(waiting, nullptr);
  ASSERT_NE(terminating, nullptr);
  cu->begin_workgroup(0, 0, 2, 4);

  waiting->barrier_init(1, 2);
  waiting->barrier_join(1);
  terminating->barrier_join(1);
  EXPECT_TRUE(waiting->barrier_signal(1, 0));
  waiting->barrier_wait(1);
  EXPECT_EQ(waiting->state(), amdgpu::WfState::BARRIER);

  terminating->halt();
  EXPECT_EQ(waiting->state(), amdgpu::WfState::BARRIER);
  EXPECT_EQ(waiting->barrier_state(1), 0x01010021u);
}

TEST(Gfx1250SimulationTest, WorkgroupAndTrapBarriersKeepIndependentSignalCounts) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2);

  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  EXPECT_EQ(wf0->barrier_state(-1), 0x00010021u);
  EXPECT_EQ(wf0->barrier_state(-2), 0u);

  wf0->set_status_raw(wf0->status_raw() | (1u << 5));
  EXPECT_TRUE(wf0->barrier_signal(-2, 0));
  EXPECT_EQ(wf0->barrier_state(-2), 0x00010021u);
  EXPECT_EQ(wf0->barrier_state(-1), 0x00010021u);
}

TEST(Gfx1250SimulationTest, WorkgroupSignalIsfirstAcceptsNegativeInlineBarrierId) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint32_t, 1> signal_words = {0xBE804FC1u}; // s_barrier_signal_isfirst -1
  std::unique_ptr<Instruction> signal(decode_valid(*decoder, signal_words.data()));
  ASSERT_NE(signal, nullptr);

  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf0).succeeded());
  EXPECT_TRUE(wf0->read_scc());
  EXPECT_TRUE(cu->execute_instruction(signal.get(), *wf1).succeeded());
  EXPECT_FALSE(wf1->read_scc());
}

TEST(Gfx1250SimulationTest, NamedBarrierLeaveCompletesReducedMembership) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  auto *wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu->begin_workgroup(0, 0, 2, 4);

  wf0->barrier_init(1, 2);
  EXPECT_EQ(wf0->barrier_state(1), 0x01000021u);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  EXPECT_TRUE(wf0->barrier_signal(1, 0));
  wf0->barrier_wait(7); // Any nonnegative immediate waits on the joined named barrier.
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);

  EXPECT_FALSE(wf1->barrier_leave());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(wf0->barrier_state(1), 0x01000011u);
  EXPECT_TRUE(wf0->barrier_leave());
  EXPECT_EQ(wf0->barrier_state(1), 0x01000001u);
}

TEST(Gfx1250SimulationTest, AqlDescriptorAllocatesNamedBarriersForTwoWaveKernel) {
  constexpr uint64_t kKernelAddr = 0x10000;
  const uint32_t code[] = {
      0xBEFD0081u, // s_mov_b32 m0, 1
      0xBE80527Du, // s_barrier_join m0
      0xBEFD00FFu,
      0x00020001u, // s_mov_b32 m0, (2 << 16) | 1
      0xBE804E7Du, // s_barrier_signal m0
      0xBF940007u, // s_barrier_wait 7 (the joined named barrier)
      0xBE84507Du, // s_get_barrier_state s4, m0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto plugin = std::make_unique<BarrierSpanPlugin>();
  auto *barrier_span = plugin.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
  uint64_t kernel_object = sim.write_kernel(kKernelAddr, code, std::size(code), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch(kernel_object, 64, 64);
  step_until_halted(*sim.engine, *sim.cu());

  ASSERT_EQ(sim.snapshot->snapshots().size(), 2u);
  for (const auto &wf : sim.snapshot->snapshots()) {
    EXPECT_EQ(wf.sgpr(4), 0x01000021u);
  }
  const auto resolutions = barrier_span->resolutions();
  ASSERT_EQ(resolutions.size(), 1u);
  EXPECT_EQ(resolutions[0].kind, BarrierKind::Named);
}

TEST(Gfx1250SimulationTest, ParallelClusterBarrierSynchronizesWorkgroupsAcrossComputeUnits) {
  constexpr auto read_first_workitem =
      cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4});
  constexpr auto is_first_wave =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128});
  constexpr auto skip_signal = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 1});
  const uint32_t code[] = {
      read_first_workitem[0], // v_readfirstlane_b32 s4, v0
      is_first_wave[0],       // s_cmp_eq_u32 s4, 0
      skip_signal[0],         // s_cbranch_scc0 wait
      0xBE804EC3u,            // s_barrier_signal -3
      0xBF94FFFDu,            // s_barrier_wait -3
      0xBE8450C3u,            // s_get_barrier_state s4, -3
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto plugin = std::make_unique<BarrierSpanPlugin>();
  auto *barrier_span = plugin.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
  sim.cp()->set_dispatch_threads(2);
  ASSERT_EQ(sim.cp()->dispatch_threads(), 2u);
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64);
  const auto cp_thread = std::this_thread::get_id();
  step_until_xcd_halted(sim);

  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);
  for (const auto &wf : sim.snapshot->snapshots()) {
    const uint32_t state = wf.sgpr(4);
    const uint32_t member_count = (state >> 4) & 0x7fu;
    EXPECT_EQ(state & 0x07000001u, 0x01000001u);
    EXPECT_EQ((state >> 16) & 0x7fu, 0u);
    EXPECT_TRUE(member_count == 1 || member_count == 2);
  }
  const auto resolutions = barrier_span->resolutions();
  ASSERT_EQ(resolutions.size(), 1u);
  EXPECT_EQ(resolutions[0].span_size, 4u);
  EXPECT_EQ(resolutions[0].kind, BarrierKind::Cluster);
  EXPECT_EQ(resolutions[0].workgroup_ids, (std::vector<uint32_t>{0, 1}));
  EXPECT_EQ(resolutions[0].callback_thread, cp_thread);
  EXPECT_EQ(resolutions[0].active_instructions, 0u);
}

TEST(Gfx1250SimulationTest, ClusterBarrierCompletesAfterWorkgroupTerminatesEarly) {
  constexpr auto is_first_workgroup =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 2, .ssrc1 = 128});
  constexpr auto exit_first_workgroup = cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 2});
  const uint32_t code[] = {
      is_first_workgroup[0],   // s_cmp_eq_u32 s2, 0
      exit_first_workgroup[0], // s_cbranch_scc1 end
      0xBE804EC3u,             // s_barrier_signal -3
      0xBF94FFFDu,             // s_barrier_wait -3
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code));
  test::AqlQueue queue(sim.memory, sim.cp());
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32);
  step_until_xcd_halted(sim);

  ASSERT_EQ(sim.snapshot->snapshots().size(), 2u);
}

// --- Split-barrier hooks: each counted signal, each completed round and each
// --- passed wait is reported with the round it belongs to. ---

BarrierRound workgroupRound(uint64_t generation) {
  return {.kind = BarrierKind::Workgroup,
          .completion_bit = amdgpu::kWorkgroupBarrierBit,
          .named_id = 0,
          .generation = generation};
}

BarrierRound namedRound(uint32_t named_id, uint64_t generation) {
  return {.kind = BarrierKind::Named,
          .completion_bit = amdgpu::kNamedBarrierBit,
          .named_id = named_id,
          .generation = generation};
}

BarrierRound clusterRound(uint64_t generation) {
  return {.kind = BarrierKind::Cluster,
          .completion_bit = amdgpu::kClusterBarrierBit,
          .named_id = 0,
          .generation = generation};
}

/// Two wave32 waves of one workgroup with four named barriers, and a recorder
/// of the barrier hooks.
class Gfx1250SplitBarrierHookTest : public ::testing::Test {
protected:
  using Event = BarrierHookRecorder::Event;
  using Hook = BarrierHookRecorder::Hook;

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(sim.initialize());
    auto plugin = std::make_unique<BarrierHookRecorder>();
    recorder = plugin.get();
    ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
    cu = sim.cu();
    wf0 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
    wf1 = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, 32);
    ASSERT_NE(wf0, nullptr);
    ASSERT_NE(wf1, nullptr);
    cu->begin_workgroup(0, 0, /*wf_count=*/2, /*num_named_barriers=*/4);
  }

  static Event signaled(const amdgpu::Wavefront *wave, BarrierRound round) {
    return BarrierHookRecorder::signaled(wave, round);
  }
  static Event resolved(std::vector<const amdgpu::Wavefront *> members, BarrierKind kind) {
    return BarrierHookRecorder::resolved(std::move(members), kind);
  }
  static Event completed(std::vector<const amdgpu::Wavefront *> members, BarrierRound round) {
    return BarrierHookRecorder::roundCompleted(std::move(members), round);
  }
  static Event waitPassed(const amdgpu::Wavefront *wave, BarrierRound round) {
    return BarrierHookRecorder::waitPassed(wave, round);
  }
  static Event stateRead(const amdgpu::Wavefront *wave, BarrierRound round) {
    return BarrierHookRecorder::stateRead(wave, round);
  }

  /// Execute one encoded instruction on `wf`.
  void execute(uint32_t word, amdgpu::Wavefront *wf) {
    auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
    ASSERT_NE(decoder, nullptr);
    const std::array<uint32_t, 1> words = {word};
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());
  }

  Gfx1250Sim sim;
  BarrierHookRecorder *recorder = nullptr;
  decltype(sim.cu()) cu = nullptr;
  amdgpu::Wavefront *wf0 = nullptr;
  amdgpu::Wavefront *wf1 = nullptr;
};

// Both waves signal, then each passes its wait with the bit already set.
TEST_F(Gfx1250SplitBarrierHookTest, HooksFireAtSignalCompletionAndWait) {
  const BarrierRound round = workgroupRound(0);
  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  EXPECT_FALSE(wf1->barrier_signal(-1, 0));
  wf0->barrier_wait(-1);
  wf1->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round), signaled(wf1, round),
                                resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({wf0, wf1}, round), waitPassed(wf0, round),
                                waitPassed(wf1, round)}));
}

// A wave parked in s_barrier_wait passes it when the last signal completes
// the round, after the round is reported.
TEST_F(Gfx1250SplitBarrierHookTest, WaitBeforeCompletionPassesAfterRoundCompleted) {
  const BarrierRound round = workgroupRound(0);
  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  wf0->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);
  EXPECT_FALSE(wf1->barrier_signal(-1, 0));
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round), signaled(wf1, round),
                                resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({wf0, wf1}, round), waitPassed(wf0, round)}));
  wf1->barrier_wait(-1);
  EXPECT_EQ(recorder->events().back(), waitPassed(wf1, round));
}

// The completion bit is a flag, not a count (CDNA5 ISA 5.6.1): wave 0's bit,
// set by round 0, is still set when round 1 completes, so round 1 notifies
// both waves but sets only wave 1's bit. Wave 0's wait passes for round 0 and
// its next wait parks.
TEST_F(Gfx1250SplitBarrierHookTest, WaitPassedReportsRoundThatSetTheBit) {
  const BarrierRound round0 = workgroupRound(0);
  const BarrierRound round1 = workgroupRound(1);
  wf0->barrier_signal(-1, 0);
  wf1->barrier_signal(-1, 0);
  wf1->barrier_wait(-1);
  wf1->barrier_signal(-1, 0);
  wf0->barrier_signal(-1, 0);
  wf0->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  wf0->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round0), signaled(wf1, round0),
                                resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({wf0, wf1}, round0), waitPassed(wf1, round0),
                                signaled(wf1, round1), signaled(wf0, round1),
                                resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({wf1}, round1), waitPassed(wf0, round0)}));
}

// S_BARRIER_JOIN clears the joining wave's completion bit and S_BARRIER_INIT
// discards counted signals (CDNA5 ISA 5.6.3, Table 22), so each starts a new
// generation for the waves it affects. Wave 1 never rejoined, so its bit still
// holds the first round.
TEST_F(Gfx1250SplitBarrierHookTest, JoinAndInitDiscardPendingRound) {
  // Generation 0 is discarded by the first init, 1 completes, and 2 is
  // discarded by the second init.
  const BarrierRound first = namedRound(1, 1);
  const BarrierRound second = namedRound(1, 3);
  wf0->barrier_init(1, 2);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  wf0->barrier_signal(1, 0);
  wf1->barrier_signal(1, 0);
  wf0->barrier_join(1);
  wf0->barrier_init(1, 2);
  wf0->barrier_signal(1, 0);
  wf1->barrier_signal(1, 0);
  wf0->barrier_wait(1);
  wf1->barrier_wait(1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(
      recorder->events(),
      (std::vector<Event>{signaled(wf0, first), signaled(wf1, first),
                          resolved({wf0, wf1}, BarrierKind::Named), completed({wf0, wf1}, first),
                          signaled(wf0, second), signaled(wf1, second),
                          resolved({wf0, wf1}, BarrierKind::Named), completed({wf0}, second),
                          waitPassed(wf0, second), waitPassed(wf1, first)}));
}

// These signals act as S_NOP (CDNA5 ISA 5.6, 5.6.3 and 15.3, S_BARRIER_SIGNAL):
// the null barrier, an unallocated named barrier, the trap barrier without
// PRIV, the cluster and cluster trap barriers outside a cluster, and any
// barrier in a single-wave workgroup. The matching waits act as S_NOP too.
TEST_F(Gfx1250SplitBarrierHookTest, IgnoredSignalsFireNoHook) {
  constexpr int32_t kUnallocatedNamedBarrier = 5; // SetUp allocates 1-4.
  for (int32_t id : {0, kUnallocatedNamedBarrier, -2, -3, -4}) {
    SCOPED_TRACE(id);
    EXPECT_FALSE(wf0->barrier_signal(id, 0));
    wf0->barrier_wait(id);
    EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  }
  auto *single = cu->dispatch_wf(/*wg_id=*/1, 0, kGfx1250ScalarSlots, 32);
  ASSERT_NE(single, nullptr);
  cu->begin_workgroup(0, 1, /*wf_count=*/1);
  EXPECT_FALSE(single->barrier_signal(-1, 0));
  single->barrier_wait(-1);
  EXPECT_EQ(single->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder->events(), std::vector<Event>{});
}

// A wave ending without signalling completes the round for the others
// (CDNA5 ISA 5.6); only the waves that signalled report a signal.
TEST_F(Gfx1250SplitBarrierHookTest, EndedWaveCompletesRoundWithoutSignal) {
  const BarrierRound round = workgroupRound(0);
  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  wf0->barrier_wait(-1);
  wf1->halt();
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round), resolved({wf0}, BarrierKind::Workgroup),
                                completed({wf0}, round), waitPassed(wf0, round)}));
}

// S_BARRIER_LEAVE may complete the barrier if the other members have already
// signalled (CDNA5 ISA 5.6.3, Table 22).
TEST_F(Gfx1250SplitBarrierHookTest, LeaveCompletesNamedRound) {
  // Generation 0 is discarded by the init.
  const BarrierRound round = namedRound(1, 1);
  wf0->barrier_init(1, 2);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  EXPECT_TRUE(wf0->barrier_signal(1, 0));
  wf0->barrier_wait(1);
  EXPECT_FALSE(wf1->barrier_leave());
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round), resolved({wf0}, BarrierKind::Named),
                                completed({wf0}, round), waitPassed(wf0, round)}));
}

// Both waves signal two rounds without waiting. Round 1 notifies them again,
// but their completion bits are still set by round 0, so it arms neither.
TEST_F(Gfx1250SplitBarrierHookTest, RoundThatSetsNoBitArmsNoWave) {
  const BarrierRound round0 = workgroupRound(0);
  const BarrierRound round1 = workgroupRound(1);
  for (int pass = 0; pass < 2; ++pass) {
    wf0->barrier_signal(-1, 0);
    wf1->barrier_signal(-1, 0);
  }
  EXPECT_EQ(recorder->events(),
            (std::vector<Event>{signaled(wf0, round0), signaled(wf1, round0),
                                resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({wf0, wf1}, round0), signaled(wf0, round1),
                                signaled(wf1, round1), resolved({wf0, wf1}, BarrierKind::Workgroup),
                                completed({}, round1)}));
}

// The existing hook keeps its members and kind on every completion path.
TEST_F(Gfx1250SplitBarrierHookTest, ResolvedHookUnchangedForSignalledRound) {
  wf0->barrier_signal(-1, 0);
  wf1->barrier_signal(-1, 0);
  EXPECT_EQ(recorder->events(Hook::Resolved),
            (std::vector<Event>{resolved({wf0, wf1}, BarrierKind::Workgroup)}));
}

TEST_F(Gfx1250SplitBarrierHookTest, ResolvedHookUnchangedForEndedWave) {
  wf0->barrier_signal(-1, 0);
  wf1->halt();
  EXPECT_EQ(recorder->events(Hook::Resolved),
            (std::vector<Event>{resolved({wf0}, BarrierKind::Workgroup)}));
}

TEST_F(Gfx1250SplitBarrierHookTest, ResolvedHookUnchangedForLeave) {
  wf0->barrier_init(1, 2);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  wf0->barrier_signal(1, 0);
  wf1->barrier_leave();
  EXPECT_EQ(recorder->events(Hook::Resolved),
            (std::vector<Event>{resolved({wf0}, BarrierKind::Named)}));
}

// The CU's barrier-resolved callback gets the waves a workgroup round releases
// from a wait, once, after the plugins: not a member that signalled without
// waiting, nor one whose later wait passes at once.
TEST_F(Gfx1250SplitBarrierHookTest, ResolvedCallbackGetsTheWavesAWorkgroupRoundReleases) {
  std::vector<std::vector<amdgpu::Wavefront *>> released;
  size_t plugin_events = 0;
  cu->set_on_barrier_resolved([&](std::span<amdgpu::Wavefront *> waves) {
    for (const amdgpu::Wavefront *wave : waves) {
      EXPECT_EQ(wave->state(), amdgpu::WfState::RUNNING);
    }
    released.emplace_back(waves.begin(), waves.end());
    plugin_events = recorder->events().size();
  });
  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  wf0->barrier_wait(-1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);
  EXPECT_FALSE(wf1->barrier_signal(-1, 0));
  EXPECT_EQ(released, (std::vector<std::vector<amdgpu::Wavefront *>>{{wf0}}));
  EXPECT_EQ(plugin_events, recorder->events().size());
  wf1->barrier_wait(-1);
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(released.size(), 1u);
}

// A round that releases no wave does not call the callback.
TEST_F(Gfx1250SplitBarrierHookTest, ResolvedCallbackSkipsARoundThatReleasesNoWave) {
  size_t calls = 0;
  cu->set_on_barrier_resolved([&](std::span<amdgpu::Wavefront *>) { ++calls; });
  EXPECT_TRUE(wf0->barrier_signal(-1, 0));
  EXPECT_FALSE(wf1->barrier_signal(-1, 0));
  EXPECT_EQ(recorder->events(Hook::RoundCompleted).size(), 1u);
  EXPECT_EQ(calls, 0u);
}

TEST_F(Gfx1250SplitBarrierHookTest, ResolvedCallbackGetsTheWavesANamedRoundReleases) {
  std::vector<std::vector<amdgpu::Wavefront *>> released;
  cu->set_on_barrier_resolved([&](std::span<amdgpu::Wavefront *> waves) {
    released.emplace_back(waves.begin(), waves.end());
  });
  wf0->barrier_init(1, 2);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  EXPECT_TRUE(wf0->barrier_signal(1, 0));
  wf0->barrier_wait(1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::BARRIER);
  EXPECT_FALSE(wf1->barrier_signal(1, 0));
  EXPECT_EQ(wf0->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(released, (std::vector<std::vector<amdgpu::Wavefront *>>{{wf0}}));
}

// A cluster round calls each CU's callback, on the command processor's
// thread, with the waves it released there: workgroup 1 signals only after
// both waves of workgroup 0 park in their wait, and waits on nothing itself.
TEST(Gfx1250SimulationTest, ClusterRoundCallsTheResolvedCallbackWithTheReleasedWaves) {
  constexpr int16_t kDelay = 16;
  // TTMP6[3:0] is the workgroup's X position in its cluster.
  constexpr uint16_t kTtmp6 = 114;
  constexpr auto is_first_workgroup =
      cdna5::build_sopc(cdna5::kSBitcmp0B32Sopc, {.ssrc0 = kTtmp6, .ssrc1 = 128});
  constexpr auto to_second = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 6});
  constexpr auto read_first_workitem =
      cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4});
  constexpr auto is_first_wave =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128});
  constexpr auto skip_signal = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 1});
  std::vector<uint32_t> code = {
      is_first_workgroup[0],  // s_bitcmp0_b32 ttmp6, 0
      to_second[0],           // s_cbranch_scc0 second
      read_first_workitem[0], // v_readfirstlane_b32 s4, v0
      is_first_wave[0],       // s_cmp_eq_u32 s4, 0
      skip_signal[0],         // s_cbranch_scc0 wait
      0xBE804EC3u,            // s_barrier_signal -3
      0xBF94FFFDu,            // wait: s_barrier_wait -3
      S_ENDPGM_GFX12,
  };
  code.insert(code.end(), kDelay, 0xBF800000u); // second: s_nop
  code.insert(code.end(), {
                              read_first_workitem[0], // v_readfirstlane_b32 s4, v0
                              is_first_wave[0],       // s_cmp_eq_u32 s4, 0
                              skip_signal[0],         // s_cbranch_scc0 end
                              0xBE804EC3u,            // s_barrier_signal -3
                              S_ENDPGM_GFX12,         // end
                          });

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  struct Release {
    amdgpu::ComputeUnitCore *cu;
    std::vector<uint32_t> workgroups;
    std::thread::id thread;
  };
  std::vector<Release> releases;
  for (amdgpu::ComputeUnitCore *cu : sim.cp()->compute_units()) {
    cu->set_on_barrier_resolved([&releases, cu](std::span<amdgpu::Wavefront *> waves) {
      Release release{cu, {}, std::this_thread::get_id()};
      for (const amdgpu::Wavefront *wave : waves) {
        EXPECT_EQ(wave->state(), amdgpu::WfState::RUNNING);
        release.workgroups.push_back(wave->wg_id());
      }
      releases.push_back(std::move(release));
    });
  }
  uint64_t kernel_object = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  // Two workgroups of two wave32 waves each.
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64);
  const std::thread::id cp_thread = std::this_thread::get_id();
  step_until_xcd_halted(sim);
  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);

  ASSERT_EQ(releases.size(), 1u);
  EXPECT_EQ(releases[0].workgroups, (std::vector<uint32_t>{0, 0}));
  EXPECT_EQ(releases[0].thread, cp_thread);
}

using CuReleases = std::vector<std::pair<amdgpu::ComputeUnitCore *, std::vector<uint32_t>>>;

// Runs one cluster of three single-wave workgroups on the CUs of `cus` and
// returns, in call order, each barrier-resolved callback's CU and the
// workgroups of the waves it got. The first two workgroups signal and wait,
// and the third signals last without waiting.
void run_cluster_with_a_late_signaller(Gfx1250Sim &sim,
                                       std::span<amdgpu::ComputeUnitCore *const> cus,
                                       CuReleases &releases) {
  constexpr int16_t kDelay = 16;
  // TTMP6[3:0] is the workgroup's X position in its cluster.
  constexpr uint16_t kTtmp6 = 114;
  constexpr auto is_third_workgroup =
      cdna5::build_sopc(cdna5::kSBitcmp1B32Sopc, {.ssrc0 = kTtmp6, .ssrc1 = 129});
  constexpr auto to_third = cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 3});
  std::vector<uint32_t> code = {
      is_third_workgroup[0], // s_bitcmp1_b32 ttmp6, 1
      to_third[0],           // s_cbranch_scc1 third
      0xBE804EC3u,           // s_barrier_signal -3
      0xBF94FFFDu,           // s_barrier_wait -3
      S_ENDPGM_GFX12,
  };
  code.insert(code.end(), kDelay, 0xBF800000u); // third: s_nop
  code.push_back(0xBE804EC3u);                  // s_barrier_signal -3
  code.push_back(S_ENDPGM_GFX12);

  for (amdgpu::ComputeUnitCore *cu : sim.cp()->compute_units()) {
    cu->set_on_barrier_resolved([&releases, cu](std::span<amdgpu::Wavefront *> waves) {
      std::vector<uint32_t> workgroups;
      for (const amdgpu::Wavefront *wave : waves) {
        workgroups.push_back(wave->wg_id());
      }
      releases.emplace_back(cu, std::move(workgroups));
    });
  }
  uint64_t kernel_object = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  amdgpu::QueueCuSelection enabled(std::in_place, cus.begin(), cus.end());
  sim.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, enabled);
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/3,
                           /*workgroup_size_x=*/32);
  step_until_xcd_halted(sim);
  ASSERT_EQ(sim.snapshot->snapshots().size(), 3u);
}

// A CU holding several workgroups of a cluster gets one callback per round,
// with the released waves of all of them.
TEST(Gfx1250SimulationTest, ClusterRoundCallsTheResolvedCallbackOncePerCu) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const std::array cus = {sim.cu(0)};
  CuReleases releases;
  ASSERT_NO_FATAL_FAILURE(run_cluster_with_a_late_signaller(sim, cus, releases));

  EXPECT_EQ(releases, (CuReleases{{sim.cu(0), {0, 1}}}));
}

// A round calls the callback of every CU it releases waves on: with two CUs,
// the queue places workgroups 0 and 2 on CU 0 and workgroup 1 on CU 1, so
// each CU gets its waiting workgroup. One instruction per quantum on serial
// dispatch interleaves the CUs, so both waiting waves park before the round
// completes.
TEST(Gfx1250SimulationTest, ClusterRoundCallsTheResolvedCallbackOfEachCu) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  sim.cp()->set_dispatch_threads(1);
  const std::array cus = {sim.cu(0), sim.cu(1)};
  for (amdgpu::ComputeUnitCore *cu : cus) {
    cu->set_functional_quantum(1);
  }
  CuReleases releases;
  ASSERT_NO_FATAL_FAILURE(run_cluster_with_a_late_signaller(sim, cus, releases));

  EXPECT_EQ(releases, (CuReleases{{sim.cu(0), {0}}, {sim.cu(1), {1}}}));
}

// S_GET_BARRIER_STATE reports the round whose signals its count includes. A
// count of zero is not reported, nor are the state reads made by
// s_barrier_signal_isfirst and by the simulator itself.
TEST_F(Gfx1250SplitBarrierHookTest, StateReadReportsTheRoundInProgress) {
  constexpr uint32_t kNamedState = 0xBE845081u;     // s_get_barrier_state s4, 1
  constexpr uint32_t kWorkgroupState = 0xBE8450C1u; // s_get_barrier_state s4, -1
  constexpr uint32_t kNamedIsfirst = 0xBE804F81u;   // s_barrier_signal_isfirst 1
  // Generation 0 is discarded by the init.
  const BarrierRound named = namedRound(1, 1);
  const BarrierRound workgroup = workgroupRound(0);
  wf0->barrier_init(1, 2);
  wf0->barrier_join(1);
  wf1->barrier_join(1);
  ASSERT_NO_FATAL_FAILURE(execute(kNamedState, wf1));
  EXPECT_TRUE(recorder->events().empty());

  wf0->barrier_signal(1, 0);
  ASSERT_NO_FATAL_FAILURE(execute(kNamedState, wf1));
  EXPECT_EQ((read_wave_sgpr(*cu, *wf1, 4) >> 16) & 0x7fu, 1u);
  EXPECT_EQ((wf0->barrier_state(1) >> 16) & 0x7fu, 1u);
  wf0->barrier_signal(-1, 0);
  ASSERT_NO_FATAL_FAILURE(execute(kWorkgroupState, wf1));
  ASSERT_NO_FATAL_FAILURE(execute(kNamedIsfirst, wf1));
  EXPECT_EQ(
      recorder->events(),
      (std::vector<Event>{signaled(wf0, named), stateRead(wf1, named), signaled(wf0, workgroup),
                          stateRead(wf1, workgroup), signaled(wf1, named),
                          resolved({wf0, wf1}, BarrierKind::Named), completed({wf0, wf1}, named)}));
}

// A cluster round counts one signal per workgroup (CDNA5 ISA 5.6.6). As the
// ISA recommends, one wave per workgroup signals; every wave of the cluster is
// notified and passes its wait.
TEST(Gfx1250SimulationTest, ClusterRoundReportsOneSignalPerWorkgroupAndEveryWait) {
  constexpr auto read_first_workitem =
      cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4});
  constexpr auto is_first_wave =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128});
  constexpr auto skip_signal = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 1});
  const uint32_t code[] = {
      read_first_workitem[0], // v_readfirstlane_b32 s4, v0
      is_first_wave[0],       // s_cmp_eq_u32 s4, 0
      skip_signal[0],         // s_cbranch_scc0 wait
      0xBE804EC3u,            // s_barrier_signal -3
      0xBF94FFFDu,            // s_barrier_wait -3
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto plugin = std::make_unique<BarrierHookRecorder>();
  auto *recorder = plugin.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
  uint64_t kernel_object = sim.write_kernel(0x10000, code, std::size(code), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  // Two workgroups of two wave32 waves each.
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64);
  step_until_xcd_halted(sim);
  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);

  using Hook = BarrierHookRecorder::Hook;
  const BarrierRound round = clusterRound(0);
  const auto signals = recorder->events(Hook::Signaled);
  ASSERT_EQ(signals.size(), 2u);
  std::vector<uint32_t> signalling_workgroups;
  for (const auto &signal : signals) {
    EXPECT_EQ(signal.round, round);
    signalling_workgroups.push_back(signal.workgroups.front());
  }
  std::ranges::sort(signalling_workgroups);
  EXPECT_EQ(signalling_workgroups, (std::vector<uint32_t>{0, 1}));

  const auto completions = recorder->events(Hook::RoundCompleted);
  ASSERT_EQ(completions.size(), 1u);
  EXPECT_EQ(completions[0].round, round);
  std::vector<uint32_t> member_workgroups = completions[0].workgroups;
  std::ranges::sort(member_workgroups);
  EXPECT_EQ(member_workgroups, (std::vector<uint32_t>{0, 0, 1, 1}));

  const auto waits = recorder->events(Hook::WaitPassed);
  ASSERT_EQ(waits.size(), 4u);
  for (const auto &wait : waits) {
    EXPECT_EQ(wait.round, round);
  }
}

// Only a workgroup's first cluster signal in a round is counted (CDNA5 ISA
// 5.6.6). Both waves of workgroup 0 signal before workgroup 1's first wave
// does, so the second wave's signal is ignored and reports nothing. Reading
// the cluster barrier's count before the wait reports no state read, even
// when the count is nonzero.
TEST(Gfx1250SimulationTest, ClusterRoundIgnoresAWorkgroupsSecondSignal) {
  // Long enough for both waves of workgroup 0 to signal first.
  constexpr int16_t kDelay = 16;
  // TTMP6[3:0] is the workgroup's X position in its cluster.
  constexpr uint16_t kTtmp6 = 114;
  constexpr auto is_first_workgroup =
      cdna5::build_sopc(cdna5::kSBitcmp0B32Sopc, {.ssrc0 = kTtmp6, .ssrc1 = 128});
  constexpr auto signal_now = cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = kDelay + 3});
  constexpr auto read_first_workitem =
      cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4});
  constexpr auto is_first_wave =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128});
  constexpr auto skip_signal = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = kDelay + 1});
  std::vector<uint32_t> code = {
      is_first_workgroup[0],  // s_bitcmp0_b32 ttmp6, 0
      signal_now[0],          // s_cbranch_scc1 signal
      read_first_workitem[0], // v_readfirstlane_b32 s4, v0
      is_first_wave[0],       // s_cmp_eq_u32 s4, 0
      skip_signal[0],         // s_cbranch_scc0 read
  };
  code.insert(code.end(), kDelay, 0xBF800000u); // s_nop
  code.insert(code.end(), {
                              0xBE804EC3u, // signal: s_barrier_signal -3
                              0xBE8550C3u, // read: s_get_barrier_state s5, -3
                              0xBF94FFFDu, // wait: s_barrier_wait -3
                              S_ENDPGM_GFX12,
                          });

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto plugin = std::make_unique<BarrierHookRecorder>();
  auto *recorder = plugin.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
  uint64_t kernel_object = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  // Two workgroups of two wave32 waves each.
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64);
  step_until_xcd_halted(sim);
  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);

  using Hook = BarrierHookRecorder::Hook;
  const BarrierRound round = clusterRound(0);
  const auto signals = recorder->events(Hook::Signaled);
  ASSERT_EQ(signals.size(), 2u);
  EXPECT_EQ(signals[0].round, round);
  EXPECT_EQ(signals[0].workgroups, (std::vector<uint32_t>{0}));
  EXPECT_EQ(signals[1].round, round);
  EXPECT_EQ(signals[1].workgroups, (std::vector<uint32_t>{1}));

  const auto completions = recorder->events(Hook::RoundCompleted);
  ASSERT_EQ(completions.size(), 1u);
  EXPECT_EQ(completions[0].round, round);
  std::vector<uint32_t> member_workgroups = completions[0].workgroups;
  std::ranges::sort(member_workgroups);
  EXPECT_EQ(member_workgroups, (std::vector<uint32_t>{0, 0, 1, 1}));

  const auto waits = recorder->events(Hook::WaitPassed);
  ASSERT_EQ(waits.size(), 4u);
  for (const auto &wait : waits) {
    EXPECT_EQ(wait.round, round);
  }

  // A wave of workgroup 0 reads the count after its own signal and before
  // workgroup 1's, so it sees one signal.
  const auto read_one_signal = [](const auto &wf) { return ((wf.sgpr(5) >> 16) & 0x7fu) == 1u; };
  EXPECT_TRUE(std::ranges::any_of(sim.snapshot->snapshots(), read_one_signal));
  EXPECT_TRUE(recorder->events(Hook::StateRead).empty());
}

// A workgroup that ends completes the cluster round its peer signalled
// (CDNA5 ISA 5.6.6), and that completion starts the barrier's next generation
// like any other: the surviving workgroup's second round is generation 1, and
// each of its waves passes one wait for each round.
TEST(Gfx1250SimulationTest, ClusterRoundCompletedByAnExitingWorkgroupAdvancesTheGeneration) {
  // Long enough for workgroup 0 to signal and park in its first wait before
  // workgroup 1 ends.
  constexpr int16_t kDelay = 16;
  // TTMP6[3:0] is the workgroup's X position in its cluster.
  constexpr uint16_t kTtmp6 = 114;
  constexpr auto is_first_workgroup =
      cdna5::build_sopc(cdna5::kSBitcmp0B32Sopc, {.ssrc0 = kTtmp6, .ssrc1 = 128});
  constexpr auto exit_workgroup = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 8});
  constexpr auto read_first_workitem =
      cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4});
  constexpr auto is_first_wave =
      cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128});
  constexpr auto skip_signal = cdna5::build_sopp(cdna5::kSCbranchScc0Sopp, {.simm16 = 1});
  std::vector<uint32_t> code = {
      is_first_workgroup[0],  // s_bitcmp0_b32 ttmp6, 0
      exit_workgroup[0],      // s_cbranch_scc0 end
      read_first_workitem[0], // v_readfirstlane_b32 s4, v0
      is_first_wave[0],       // s_cmp_eq_u32 s4, 0
      skip_signal[0],         // s_cbranch_scc0 first_wait
      0xBE804EC3u,            // s_barrier_signal -3
      0xBF94FFFDu,            // first_wait: s_barrier_wait -3
      skip_signal[0],         // s_cbranch_scc0 second_wait
      0xBE804EC3u,            // s_barrier_signal -3
      0xBF94FFFDu,            // second_wait: s_barrier_wait -3
  };
  code.insert(code.end(), kDelay, 0xBF800000u); // end: s_nop
  code.push_back(S_ENDPGM_GFX12);

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto plugin = std::make_unique<BarrierHookRecorder>();
  auto *recorder = plugin.get();
  ASSERT_TRUE(sim.plugin_group->add(std::move(plugin)));
  sim.cp()->set_dispatch_threads(2);
  ASSERT_EQ(sim.cp()->dispatch_threads(), 2u);
  uint64_t kernel_object = sim.write_kernel(0x10000, code.data(), code.size(), 104, 32, 2, false,
                                            false, false, 0, 0, 0, 0, 0, 1);
  test::AqlQueue queue(sim.memory, sim.cp());
  // Two workgroups of two wave32 waves each.
  queue.dispatch_clustered(kernel_object, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/64);
  step_until_xcd_halted(sim);
  ASSERT_EQ(sim.snapshot->snapshots().size(), 4u);

  using Hook = BarrierHookRecorder::Hook;
  const BarrierRound round0 = clusterRound(0);
  const BarrierRound round1 = clusterRound(1);

  // Only workgroup 0's first wave signals, once for each round.
  const auto signals = recorder->events(Hook::Signaled);
  ASSERT_EQ(signals.size(), 2u);
  EXPECT_EQ(signals[0].round, round0);
  EXPECT_EQ(signals[1].round, round1);
  EXPECT_EQ(signals[0].wave, signals[1].wave);
  EXPECT_EQ(signals[0].workgroups, (std::vector<uint32_t>{0}));

  // Each round notifies the two waves of the surviving workgroup.
  const auto completions = recorder->events(Hook::RoundCompleted);
  ASSERT_EQ(completions.size(), 2u);
  EXPECT_EQ(completions[0].round, round0);
  EXPECT_EQ(completions[0].workgroups, (std::vector<uint32_t>{0, 0}));
  EXPECT_EQ(completions[1].round, round1);
  EXPECT_EQ(completions[1].workgroups, (std::vector<uint32_t>{0, 0}));

  // Each surviving wave passes a wait for round 0, then one for round 1.
  const auto waits = recorder->events(Hook::WaitPassed);
  ASSERT_EQ(waits.size(), 4u);
  std::map<const amdgpu::Wavefront *, std::vector<uint64_t>> generations;
  for (const auto &wait : waits) {
    EXPECT_EQ(wait.round.kind, BarrierKind::Cluster);
    EXPECT_EQ(wait.workgroups, (std::vector<uint32_t>{0}));
    generations[wait.wave].push_back(wait.round.generation);
  }
  ASSERT_EQ(generations.size(), 2u);
  for (const auto &[wave, passed] : generations) {
    EXPECT_EQ(passed, (std::vector<uint64_t>{0, 1}));
  }
}

TEST(Gfx1250SimulationTest, VgprMsbModeTracksModeRegisterLayout) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: this test mutates and reads live wavefront MODE state.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);

  constexpr uint8_t kSetLayout = 0xB9;  // src0=1, src1=2, src2=3, dst=2.
  constexpr uint8_t kModeLayout = 0xE6; // dst,src0,src1,src2 packed in MODE.
  static_assert(amdgpu::set_vgpr_msb_to_mode_layout(kSetLayout) == kModeLayout);
  static_assert(amdgpu::mode_layout_to_set_vgpr_msb(kModeLayout) == kSetLayout);
  for (uint32_t layout = 0; layout <= 0xFF; ++layout) {
    wf->set_vgpr_msb_mode(static_cast<uint8_t>(layout));
    EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::None), 0u);
    EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src0), layout & 3u);
    EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src1), (layout >> 2) & 3u);
    EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src2), (layout >> 4) & 3u);
    EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Dst), (layout >> 6) & 3u);
    EXPECT_EQ(wf->vgpr_msb_for_role(static_cast<amdgpu::VgprMsbRole>(255)), 0u);
    EXPECT_EQ(amdgpu::mode_layout_to_set_vgpr_msb(
                  amdgpu::set_vgpr_msb_to_mode_layout(static_cast<uint8_t>(layout))),
              layout);
    EXPECT_EQ(amdgpu::set_vgpr_msb_to_mode_layout(
                  amdgpu::mode_layout_to_set_vgpr_msb(static_cast<uint8_t>(layout))),
              layout);
  }

  wf->set_vgpr_msb_mode(kSetLayout);
  EXPECT_EQ(wf->vgpr_msb_mode(), kSetLayout);
  EXPECT_EQ((wf->mode_raw() & amdgpu::VGPR_MSB_MODE_MASK) >> amdgpu::VGPR_MSB_MODE_SHIFT,
            kModeLayout);
  EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src0), 1u);
  EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src1), 2u);
  EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Src2), 3u);
  EXPECT_EQ(wf->vgpr_msb_for_role(amdgpu::VgprMsbRole::Dst), 2u);

  wf->set_mode_raw(kModeLayout << amdgpu::VGPR_MSB_MODE_SHIFT);
  EXPECT_EQ(wf->vgpr_msb_mode(), kSetLayout);
}

TEST(Gfx1250SimulationTest, SSetVgprMsbUpdatesWavefrontMode) {
  constexpr uint8_t kSetLayout = 0xB9;
  constexpr uint8_t kModeLayout = amdgpu::set_vgpr_msb_to_mode_layout(kSetLayout);
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const uint32_t code[] = {S_SET_VGPR_MSB | kSetLayout, S_ENDPGM_GFX12};

  // The s_set_vgpr_msb result lives in the wavefront MODE register; capture it at
  // halt so it survives the wave freeing itself.
  auto *snapshot = sim.snapshot;
  uint64_t kernel_object =
      sim.write_kernel(0x10000, code, std::size(code), 104, kGfx1250Wave32VgprAllocation);
  {
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch(kernel_object, 32, 32);
  }
  step_until_halted(*sim.engine, *sim.cu());
  ASSERT_EQ(snapshot->snapshots().size(), 1u);
  const auto &wf = snapshot->snapshots().front();

  EXPECT_EQ(wf.vgpr_msb_mode, kSetLayout);
  EXPECT_EQ((wf.mode_raw & amdgpu::VGPR_MSB_MODE_MASK) >> amdgpu::VGPR_MSB_MODE_SHIFT, kModeLayout);
}

TEST(Gfx1250SimulationTest, SetregModeClobbersVgprMsbFromUnshiftedSourceBits) {
  constexpr uint8_t kInitialSetLayout = 0x41;
  constexpr uint8_t kClobberedModeLayout = 0xA5;
  constexpr uint8_t kExpectedSetLayout = amdgpu::mode_layout_to_set_vgpr_msb(kClobberedModeLayout);
  constexpr uint16_t kModeBitZeroHwreg = amdgpu::MODE_HWREG;
  constexpr auto setreg =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kModeBitZeroHwreg});
  constexpr uint32_t kLiteral =
      (static_cast<uint32_t>(kClobberedModeLayout) << amdgpu::VGPR_MSB_MODE_SHIFT) | 1u;
  const uint32_t code[] = {
      S_SET_VGPR_MSB | kInitialSetLayout,
      setreg[0],
      kLiteral,
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->vgpr_msb_mode, kExpectedSetLayout);
  EXPECT_EQ((wf->mode_raw & amdgpu::VGPR_MSB_MODE_MASK) >> amdgpu::VGPR_MSB_MODE_SHIFT,
            kClobberedModeLayout);
}

TEST(Gfx1250SimulationTest, SetVgprMsbImmediatelyAfterSetregModeIsDropped) {
  constexpr uint8_t kClobberedModeLayout = 0xA5;
  constexpr uint8_t kExpectedSetLayout = amdgpu::mode_layout_to_set_vgpr_msb(kClobberedModeLayout);
  constexpr uint8_t kDroppedSetLayout = 0xC3;
  constexpr uint16_t kModeBitZeroHwreg = amdgpu::MODE_HWREG;
  constexpr auto setreg =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kModeBitZeroHwreg});
  constexpr uint32_t kLiteral = static_cast<uint32_t>(kClobberedModeLayout)
                                << amdgpu::VGPR_MSB_MODE_SHIFT;
  const uint32_t code[] = {
      setreg[0],
      kLiteral,
      S_SET_VGPR_MSB | kDroppedSetLayout,
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->vgpr_msb_mode, kExpectedSetLayout);
}

TEST(Gfx1250SimulationTest, InterveningNopEndsSetregVgprMsbHazard) {
  constexpr uint8_t kFollowingSetLayout = 0xC3;
  constexpr uint16_t kModeBitZeroHwreg = amdgpu::MODE_HWREG;
  constexpr auto setreg =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kModeBitZeroHwreg});
  constexpr auto nop = cdna5::build_sopp(cdna5::kSNopSopp);
  constexpr uint32_t kLiteral = 0xA5u << amdgpu::VGPR_MSB_MODE_SHIFT;
  const uint32_t code[] = {
      setreg[0], kLiteral, nop[0], S_SET_VGPR_MSB | kFollowingSetLayout, S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->vgpr_msb_mode, kFollowingSetLayout);
}

TEST(Gfx1250SimulationTest, NonModeSetregImm32DoesNotArmVgprMsbHazard) {
  constexpr uint8_t kFollowingSetLayout = 0xC3;
  constexpr uint16_t kWaveSchedModeHwreg = 26u | (31u << 11);
  constexpr auto setreg =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = kWaveSchedModeHwreg});
  constexpr uint32_t kLiteral = 0xA5A55A5Au;
  const uint32_t code[] = {
      setreg[0],
      kLiteral,
      S_SET_VGPR_MSB | kFollowingSetLayout,
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->vgpr_msb_mode, kFollowingSetLayout);
}

TEST(Gfx1250SimulationTest, InterveningTrapEndsSetregVgprMsbHazard) {
  constexpr uint8_t kFollowingSetLayout = 0xC3;
  constexpr auto setreg =
      cdna5::build_sopk(cdna5::kSSetregImm32B32Sopk, {.simm16 = amdgpu::MODE_HWREG});
  constexpr auto trap = cdna5::build_sopp(cdna5::kSTrapSopp, {.simm16 = 1});
  constexpr uint32_t kLiteral = 0xA5u << amdgpu::VGPR_MSB_MODE_SHIFT;
  const uint32_t code[] = {
      setreg[0], kLiteral, trap[0], S_SET_VGPR_MSB | kFollowingSetLayout, S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code));
  ASSERT_NE(wf, nullptr);
  EXPECT_EQ(wf->vgpr_msb_mode, kFollowingSetLayout);
}

TEST(Gfx1250SimulationTest, VgprMsbRolesSelectHighVgprBanks) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: this test drives Operand read/write against live VGPR banks.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  ASSERT_GE(wf->vgpr_alloc().count, kGfx1250Wave32VgprAllocation);

  constexpr uint32_t kLane = 0;
  constexpr uint8_t kSetLayout = 0xB9; // src0=1, src1=2, src2=3, dst=2.
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(kSetLayout);
  cu.write_vgpr(vb + 5, kLane, 0xDEADBEEFu);
  cu.write_vgpr(vb + 1 * 256 + 2, kLane, 0x11111111u);
  cu.write_vgpr(vb + 2 * 256 + 3, kLane, 0x22222222u);
  cu.write_vgpr(vb + 3 * 256 + 4, kLane, 0x33333333u);

  cdna5::Operand src0(32, cdna5::OperandType::OPR_SRC, 256 + 2);
  cdna5::Operand src1(32, cdna5::OperandType::OPR_VGPR, 3);
  cdna5::Operand src2(32, cdna5::OperandType::OPR_SRC_VGPR, 256 + 4);
  cdna5::Operand dst(32, cdna5::OperandType::OPR_VGPR, 5);
  src0.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src0);
  src1.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src1);
  src2.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src2);
  dst.set_vgpr_msb_role(amdgpu::VgprMsbRole::Dst);

  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(src0, kLane), 0x11111111u);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(src1, kLane), 0x22222222u);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(src2, kLane), 0x33333333u);

  amdgpu::RegisterAccess(*wf).write_lane(dst, kLane, 0x44444444u);
  EXPECT_EQ(cu.read_vgpr(vb + 2 * 256 + 5, kLane), 0x44444444u);
  EXPECT_EQ(cu.read_vgpr(vb + 5, kLane), 0xDEADBEEFu);
}

TEST(Gfx1250SimulationTest, Vop2ShiftSelectsOperandBanksAndCrossesBankBoundary) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  auto &cu = *sim.cu();
  cu.set_plugin_group(nullptr);
  wf->set_vgpr_msb_mode(0xc6); // SRC0 bank 2, SRC1 bank 1, DST bank 3.
  wf->set_exec(0x55555555);
  const uint32_t base = wf->vgpr_alloc().base;
  constexpr uint32_t keep = 0xdeadbeef;
  const auto decoder = Decoder::create(IsaFamily::Cdna5);
  for (uint16_t selector : {261, 129}) { // v5 or inline 1.
    for (uint32_t lane = 0; lane < 32; ++lane) {
      cu.write_vgpr(base + 517, lane, lane + 1);
      cu.write_vgpr(base + 511, lane, 0x12345678);
      cu.write_vgpr(base + 512, lane, 0x9abcdef0);
      for (uint32_t reg : {7, 8, 775, 776}) {
        cu.write_vgpr(base + reg, lane, keep);
      }
    }
    const auto words =
        cdna5::build_vop2(cdna5::kVLshlrevB64Vop2, {.src0 = selector, .vsrc1 = 255, .vdst = 7});
    auto inst = decoder->decode_window(words);
    ASSERT_TRUE(inst.succeeded());
    ASSERT_TRUE(cu.execute_instruction(inst.value().get(), *wf).succeeded());
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint64_t shifted = 0x9abcdef012345678ull << (selector == 261 ? lane + 1 : 1);
      EXPECT_EQ(cu.read_vgpr(base + 775, lane), lane % 2 ? keep : uint32_t(shifted));
      EXPECT_EQ(cu.read_vgpr(base + 776, lane), lane % 2 ? keep : uint32_t(shifted >> 32));
      EXPECT_EQ(cu.read_vgpr(base + 7, lane), keep);
      EXPECT_EQ(cu.read_vgpr(base + 8, lane), keep);
    }
  }
}

TEST(Gfx1250SimulationTest, VMovDppReadsSelectedHighVgprBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  ASSERT_GE(wf->vgpr_alloc().count, kGfx1250Wave32VgprAllocation);

  constexpr uint32_t kSrc = 7;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kHighBank = 256;
  constexpr uint32_t kHighValueBase = 0x42000000u;
  constexpr uint32_t kLowAliasBase = 0xDEAD0000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  cdna5::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  // Preserve legacy gfx1250 bit-move handling: DPP sign bits are ignored.
  raw.src0_neg = 1;
  wf->set_m0(0);
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  for (const uint8_t mode : {uint8_t{0x01}, uint8_t{0x41}}) {
    SCOPED_TRACE(testing::Message() << "vgpr_msb_mode=" << static_cast<uint32_t>(mode));
    wf->set_vgpr_msb_mode(mode); // SRC0=bank 1; DST=bank 0 or bank 1.
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu.write_vgpr(vb + kSrc, lane, kLowAliasBase + lane);
      cu.write_vgpr(vb + kHighBank + kSrc, lane, kHighValueBase + lane);
      cu.write_vgpr(vb + kDst, lane, 0u);
      cu.write_vgpr(vb + kHighBank + kDst, lane, 0u);
    }

    for (bool relative : {false, true}) {
      if (relative) {
        cdna5::VMovrelsB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
        inst.execute_impl(*wf);
      } else {
        cdna5::VMovB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
        inst.execute_impl(*wf);
      }

      const uint32_t dst_bank = (mode >> 6) & 0x3u;
      for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
        EXPECT_EQ(cu.read_vgpr(vb + dst_bank * kHighBank + kDst, lane),
                  kHighValueBase + (lane ^ 1u))
            << "lane " << lane;
      }
    }
  }
}

TEST(Gfx1250SimulationTest, VMovDpp8ReadsSelectedHighVgprBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  ASSERT_GE(wf->vgpr_alloc().count, kGfx1250Wave32VgprAllocation);

  constexpr uint32_t kSrc = 7;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kHighBank = 256;
  constexpr uint32_t kHighValueBase = 0x43000000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x01); // SRC0=bank 1; DST=bank 0.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kSrc, lane, 0u);
    cu.write_vgpr(vb + kHighBank + kSrc, lane, kHighValueBase + lane);
  }

  cdna5::Vop1VopDpp8MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP8_FI_1;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.lane_sel_0 = 1;
  raw.lane_sel_1 = 0;
  raw.lane_sel_2 = 3;
  raw.lane_sel_3 = 2;
  raw.lane_sel_4 = 5;
  raw.lane_sel_5 = 4;
  raw.lane_sel_6 = 7;
  raw.lane_sel_7 = 6;

  cdna5::VMovB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kHighValueBase + (lane ^ 1u)) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, VMovDppPreservesMaskedHighDestinationLanes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kSrc = 7;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kHighBank = 256;
  constexpr uint32_t kSourceBase = 0x44000000u;
  constexpr uint32_t kOldHighDstBase = 0x55000000u;
  constexpr uint32_t kLowDstBase = 0x66000000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x41); // SRC0=bank 1; DST=bank 1.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kHighBank + kSrc, lane, kSourceBase + lane);
    cu.write_vgpr(vb + kHighBank + kDst, lane, kOldHighDstBase + lane);
    cu.write_vgpr(vb + kDst, lane, kLowDstBase + lane);
  }

  cdna5::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0x1; // Only lanes 0-15 may be updated.

  cdna5::VMovB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint32_t expected = lane < 16 ? kSourceBase + (lane ^ 1u) : kOldHighDstBase + lane;
    EXPECT_EQ(cu.read_vgpr(vb + kHighBank + kDst, lane), expected) << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kLowDstBase + lane) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, VAddDppReadsHighBanksAndPreservesMaskedHighDst) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kSrc0 = 2;
  constexpr uint32_t kSrc1 = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kSrc0Base = 1000;
  constexpr uint32_t kSrc1Base = 2000;
  constexpr uint32_t kOldHighDstBase = 3000;
  constexpr uint32_t kLowDstBase = 4000;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x49); // SRC0=bank 1; SRC1=bank 2; DST=bank 1.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kSrc0, lane, 10u);
    cu.write_vgpr(vb + kSrc1, lane, 20u);
    cu.write_vgpr(vb + kBankStride + kSrc0, lane, kSrc0Base + lane);
    cu.write_vgpr(vb + 2 * kBankStride + kSrc1, lane, kSrc1Base + lane);
    cu.write_vgpr(vb + kBankStride + kDst, lane, kOldHighDstBase + lane);
    cu.write_vgpr(vb + kDst, lane, kLowDstBase + lane);
  }

  cdna5::Vop2VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc0;
  raw.vsrc1 = kSrc1;
  raw.vdst = kDst;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0x1;

  cdna5::VAddNcU32Vop2 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint32_t expected =
        lane < 16 ? kSrc0Base + (lane ^ 1u) + kSrc1Base + lane : kOldHighDstBase + lane;
    EXPECT_EQ(cu.read_vgpr(vb + kBankStride + kDst, lane), expected) << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kLowDstBase + lane) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, VCvtF64DppPreservesBothMaskedHighDstDwords) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kSrc = 7;
  constexpr uint32_t kDst = 20;
  constexpr uint32_t kHighBank = 256;
  constexpr uint32_t kSourceBase = 100;
  constexpr uint64_t kOldDstBase = 0x5500000066000000ULL;
  constexpr uint32_t kLowDstLoBase = 0x77000000u;
  constexpr uint32_t kLowDstHiBase = 0x88000000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x41); // SRC0=bank 1; DST=bank 1.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint64_t old_dst = kOldDstBase + lane;
    cu.write_vgpr(vb + kHighBank + kSrc, lane, kSourceBase + lane);
    cu.write_vgpr(vb + kHighBank + kDst, lane, static_cast<uint32_t>(old_dst));
    cu.write_vgpr(vb + kHighBank + kDst + 1, lane, static_cast<uint32_t>(old_dst >> 32));
    cu.write_vgpr(vb + kDst, lane, kLowDstLoBase + lane);
    cu.write_vgpr(vb + kDst + 1, lane, kLowDstHiBase + lane);
  }

  cdna5::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = amdgpu::dpp::ROW_SELECT_BASE; // row-select lane 0
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0x1;

  cdna5::VCvtF64I32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint64_t actual =
        static_cast<uint64_t>(cu.read_vgpr(vb + kHighBank + kDst, lane)) |
        (static_cast<uint64_t>(cu.read_vgpr(vb + kHighBank + kDst + 1, lane)) << 32);
    const uint64_t expected =
        lane < 16 ? std::bit_cast<uint64_t>(static_cast<double>(kSourceBase)) : kOldDstBase + lane;
    EXPECT_EQ(actual, expected) << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kLowDstLoBase + lane) << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst + 1, lane), kLowDstHiBase + lane) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, VAddF32Vop3DppPreservesMaskedHighDestinationLanes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kSrc0 = 2;
  constexpr uint32_t kSrc1 = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kOldHighDstBase = 0x55000000u;
  constexpr uint32_t kLowDstBase = 0x66000000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x49); // SRC0=bank 1; SRC1=bank 2; DST=bank 1.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kBankStride + kSrc0, lane,
                  std::bit_cast<uint32_t>(static_cast<float>(lane + 1)));
    cu.write_vgpr(vb + 2 * kBankStride + kSrc1, lane, std::bit_cast<uint32_t>(100.0f));
    cu.write_vgpr(vb + kBankStride + kDst, lane, kOldHighDstBase + lane);
    cu.write_vgpr(vb + kDst, lane, kLowDstBase + lane);
  }

  cdna5::Vop3VopDpp16MachineInst raw{};
  raw.vdst = kDst;
  raw.src0 = amdgpu::SRC_DPP;
  raw.src1 = 256 + kSrc1;
  raw.vsrc0 = kSrc0;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0x1;

  cdna5::VAddF32Vop3 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    const uint32_t expected = lane < 16
                                  ? std::bit_cast<uint32_t>(static_cast<float>((lane ^ 1u) + 101))
                                  : kOldHighDstBase + lane;
    EXPECT_EQ(cu.read_vgpr(vb + kBankStride + kDst, lane), expected) << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kLowDstBase + lane) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, ModeBit27DoesNotIndexVmovDppOperands) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kSrc = 7;
  constexpr uint32_t kDst = 8;
  constexpr uint32_t kHighBank = 256;
  constexpr uint32_t kGprIdxOffset = 16;
  constexpr uint32_t kExpectedBase = 0x77000000u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x01); // SRC0=bank 1; DST=bank 0.
  wf->set_mode_raw(wf->mode_raw() | amdgpu::Wavefront::GPR_IDX_EN_BIT);
  wf->set_m0((1u << 12u) | kGprIdxOffset); // Index SRC0 only.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kHighBank + kSrc, lane, kExpectedBase + lane);
    cu.write_vgpr(vb + kHighBank + kGprIdxOffset + kSrc, lane, 0u);
  }

  cdna5::Vop1VopDpp16MachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.vsrc0 = kSrc;
  raw.vdst = kDst;
  raw.dpp_ctrl = 0xB1; // quad_perm:[1,0,3,2]
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;

  cdna5::VMovB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kExpectedBase + (lane ^ 1u)) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, PackedTrue16SourcesIgnoreModeBit27) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: this test drives Operand reads against live VGPR banks.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  ASSERT_GE(wf->vgpr_alloc().count, kGfx1250Wave32VgprAllocation);

  constexpr uint32_t kLane = 0;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_mode_raw(amdgpu::Wavefront::GPR_IDX_EN_BIT);
  wf->set_m0((1u << 12u) | 16u);
  cu.write_vgpr(vb + 2, kLane, 0xAAAA1111u);
  cu.write_vgpr(vb + 18, kLane, 0xBBBB2222u);

  cdna5::Operand lo(16, cdna5::OperandType::OPR_VGPR, 2, true);
  cdna5::Operand hi(16, cdna5::OperandType::OPR_VGPR, 128 + 2, true);
  lo.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src0);
  hi.set_vgpr_msb_role(amdgpu::VgprMsbRole::Src0);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(lo, kLane), 0x1111u);
  EXPECT_EQ(amdgpu::RegisterAccess(*wf).read_lane(hi, kLane), 0xAAAAu);
}

TEST(Gfx1250SimulationTest, PackedTrue16InstructionIgnoresModeBit27) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kSrc = 2;
  constexpr uint32_t kDst = 3;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kGprIdxOffset = 16;
  constexpr uint32_t kLowAlias = 0x55556666u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x41); // SRC0=bank 1; DST=bank 1.
  wf->set_mode_raw(wf->mode_raw() | amdgpu::Wavefront::GPR_IDX_EN_BIT);
  wf->set_m0((0x9u << 12u) | kGprIdxOffset); // Index SRC0 and DST.
  cu.write_vgpr(vb + kSrc, 0, kLowAlias);
  cu.write_vgpr(vb + kDst, 0, kLowAlias);
  cu.write_vgpr(vb + kBankStride + kSrc, 0, 0xABCD1234u);
  cu.write_vgpr(vb + kBankStride + kDst, 0, 0xEEEE1111u);
  cu.write_vgpr(vb + kBankStride + kGprIdxOffset + kSrc, 0, kLowAlias);
  cu.write_vgpr(vb + kBankStride + kGprIdxOffset + kDst, 0, 0xEEEE1111u);

  cdna5::Vop1MachineInst raw{};
  raw.src0 = 256 + 128 + kSrc; // High half of the encoded VGPR source.
  raw.vdst = kDst;
  cdna5::VMovB16Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu.read_vgpr(vb + kBankStride + kDst, 0), 0xEEEEABCDu);
  EXPECT_EQ(cu.read_vgpr(vb + kBankStride + kGprIdxOffset + kDst, 0), 0xEEEE1111u);
  EXPECT_EQ(cu.read_vgpr(vb + kDst, 0), kLowAlias);
}

TEST(Gfx1250SimulationTest, DsPermuteUsesIndependentHighOperandBanks) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);

  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData = 2;
  constexpr uint32_t kDst = 3;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kValueBase = 0x12340000u;
  constexpr uint32_t kLowAlias = 0xDEADBEEFu;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0xC9); // SRC0=bank 1; SRC1=bank 2; DST=bank 3.
  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    cu.write_vgpr(vb + kBankStride + kAddr, lane, lane * 4);
    cu.write_vgpr(vb + 2 * kBankStride + kData, lane, kValueBase + lane);
    cu.write_vgpr(vb + 3 * kBankStride + kDst, lane, 0u);
    cu.write_vgpr(vb + kAddr, lane, kLowAlias);
    cu.write_vgpr(vb + kData, lane, kLowAlias);
    cu.write_vgpr(vb + kDst, lane, kLowAlias);
  }

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData;
  raw.vdst = kDst;
  cdna5::DsPermuteB32Vds inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
    EXPECT_EQ(cu.read_vgpr(vb + 3 * kBankStride + kDst, lane), kValueBase + lane)
        << "lane " << lane;
    EXPECT_EQ(cu.read_vgpr(vb + kDst, lane), kLowAlias) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, DsStore2addrUsesSrc2HighBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData0 = 2;
  constexpr uint32_t kData1 = 3;
  constexpr uint32_t kSrc0Bank = 1;
  constexpr uint32_t kSrc1Bank = 2;
  constexpr uint32_t kSrc2Bank = 3;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kAddress = 0x20;
  constexpr uint32_t kExpected0 = 0x12345678u;
  constexpr uint32_t kExpected1 = 0x9ABCDEF0u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(kSrc0Bank | (kSrc1Bank << 2) | (kSrc2Bank << 4));
  cu.write_vgpr(vb + kSrc0Bank * kBankStride + kAddr, 0, kAddress);
  cu.write_vgpr(vb + kSrc1Bank * kBankStride + kData0, 0, kExpected0);
  cu.write_vgpr(vb + kSrc2Bank * kBankStride + kData1, 0, kExpected1);
  cu.write_vgpr(vb + kAddr, 0, 0x100u);
  cu.write_vgpr(vb + kData0, 0, 0xDEADBEEFu);
  cu.write_vgpr(vb + kData1, 0, 0xDEADBEEFu);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData0;
  raw.data1 = kData1;
  raw.offset0 = 1;
  raw.offset1 = 2;
  cdna5::DsStore2addrB32Vds inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  auto *state = inst.data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->per_lane_addr[0], wf->lds_base() + kAddress + 4);
  EXPECT_EQ(state->ds2_per_lane_addr[0], wf->lds_base() + kAddress + 8);
  uint32_t actual0 = 0;
  uint32_t actual1 = 0;
  std::memcpy(&actual0, state->store_data.data(), sizeof(actual0));
  std::memcpy(&actual1, state->ds2_store_data.data(), sizeof(actual1));
  EXPECT_EQ(actual0, kExpected0);
  EXPECT_EQ(actual1, kExpected1);
}

TEST(Gfx1250SimulationTest, DsStorexchg2addrB64ExchangesBothAddresses) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(256));
  wf->set_lds_size(256);
  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData0 = 2;
  constexpr uint32_t kData1 = 4;
  constexpr uint32_t kDst = 6;
  constexpr uint32_t kAddress = 0x20;
  constexpr uint64_t kOld0 = 0x1122334455667788ull;
  constexpr uint64_t kOld1 = 0x99AABBCCDDEEFF00ull;
  constexpr uint64_t kNew0 = 0x0123456789ABCDEFull;
  constexpr uint64_t kNew1 = 0xFEDCBA9876543210ull;
  const uint32_t vb = wf->vgpr_alloc().base;

  cu.write_vgpr(vb + kAddr, 0, kAddress);
  cu.write_vgpr(vb + kData0, 0, static_cast<uint32_t>(kNew0));
  cu.write_vgpr(vb + kData0 + 1, 0, static_cast<uint32_t>(kNew0 >> 32));
  cu.write_vgpr(vb + kData1, 0, static_cast<uint32_t>(kNew1));
  cu.write_vgpr(vb + kData1 + 1, 0, static_cast<uint32_t>(kNew1 >> 32));
  cu.lds().write64(wf->lds_base() + kAddress + 8, kOld0);
  cu.lds().write64(wf->lds_base() + kAddress + 24, kOld1);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData0;
  raw.data1 = kData1;
  raw.vdst = kDst;
  raw.offset0 = 1;
  raw.offset1 = 3;
  auto *inst =
      new cdna5::DsStorexchg2addrRtnB64Vds(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst->execute_impl(*wf);

  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->wf_size, wf->wf_size());
  EXPECT_EQ(state->per_lane_addr[0], wf->lds_base() + kAddress + 8);
  EXPECT_EQ(state->ds2_per_lane_addr[0], wf->lds_base() + kAddress + 24);

  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(inst, *wf);

  EXPECT_EQ(cu.lds().read64(wf->lds_base() + kAddress + 8), kNew0);
  EXPECT_EQ(cu.lds().read64(wf->lds_base() + kAddress + 24), kNew1);
  const uint64_t returned0 =
      cu.read_vgpr(vb + kDst, 0) | (static_cast<uint64_t>(cu.read_vgpr(vb + kDst + 1, 0)) << 32);
  const uint64_t returned1 = cu.read_vgpr(vb + kDst + 2, 0) |
                             (static_cast<uint64_t>(cu.read_vgpr(vb + kDst + 3, 0)) << 32);
  EXPECT_EQ(returned0, kOld0);
  EXPECT_EQ(returned1, kOld1);
}

TEST(Gfx1250SimulationTest, NonReturningDsAddU32DoesNotWriteVgpr) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(64));
  wf->set_lds_size(64);
  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData = 2;
  constexpr uint32_t kUnusedVdst = 4;
  constexpr uint32_t kAddress = 0x20;
  constexpr uint32_t kInitial = 0x1020'3040u;
  constexpr uint32_t kAddend = 0x0102'0304u;
  constexpr uint32_t kVgprSentinel = 0xA1A2'A3A4u;
  const uint32_t vb = wf->vgpr_alloc().base;

  cu.write_vgpr(vb + kAddr, 0, kAddress);
  cu.write_vgpr(vb + kData, 0, kAddend);
  cu.write_vgpr(vb + kUnusedVdst, 0, kVgprSentinel);
  cu.lds().write32(wf->lds_base() + kAddress, kInitial);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData;
  raw.vdst = kUnusedVdst;
  auto *inst = new cdna5::DsAddU32Vds(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst->execute_impl(*wf);

  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_FALSE(state->is_load);

  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(inst, *wf);

  EXPECT_EQ(cu.lds().read32(wf->lds_base() + kAddress), kInitial + kAddend);
  EXPECT_EQ(cu.read_vgpr(vb + kUnusedVdst, 0), kVgprSentinel);
}

TEST(Gfx1250SimulationTest, NonReturningDsAddU64DoesNotWriteVgpr) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(64));
  wf->set_lds_size(64);
  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData = 2;
  constexpr uint32_t kUnusedVdst = 4;
  constexpr uint32_t kAddress = 0x20;
  constexpr uint64_t kInitial = 0x0102'0304'0506'0708ULL;
  constexpr uint64_t kAddend = 0x1011'1213'1415'1617ULL;
  constexpr uint64_t kVgprSentinel = 0xA1A2'A3A4'B1B2'B3B4ULL;
  const uint32_t vb = wf->vgpr_alloc().base;

  cu.write_vgpr(vb + kAddr, 0, kAddress);
  cu.write_vgpr(vb + kData, 0, static_cast<uint32_t>(kAddend));
  cu.write_vgpr(vb + kData + 1, 0, static_cast<uint32_t>(kAddend >> 32));
  cu.write_vgpr(vb + kUnusedVdst, 0, static_cast<uint32_t>(kVgprSentinel));
  cu.write_vgpr(vb + kUnusedVdst + 1, 0, static_cast<uint32_t>(kVgprSentinel >> 32));
  cu.lds().write64(wf->lds_base() + kAddress, kInitial);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData;
  raw.vdst = kUnusedVdst;
  auto *inst = new cdna5::DsAddU64Vds(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst->execute_impl(*wf);

  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_FALSE(state->is_load);

  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(inst, *wf);

  EXPECT_EQ(cu.lds().read64(wf->lds_base() + kAddress), kInitial + kAddend);
  const uint64_t vgpr_value = cu.read_vgpr(vb + kUnusedVdst, 0) |
                              (static_cast<uint64_t>(cu.read_vgpr(vb + kUnusedVdst + 1, 0)) << 32);
  EXPECT_EQ(vgpr_value, kVgprSentinel);
}

TEST(Gfx1250SimulationTest, DsStorexchg2addrStride64B32UsesScaledOffsetsForActiveLanes) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x5u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(1024));
  wf->set_lds_size(1024);
  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData0 = 2;
  constexpr uint32_t kData1 = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kLane0Address = 0x20;
  constexpr uint32_t kLane2Address = 0x40;
  constexpr uint32_t kOffset0 = 256;
  constexpr uint32_t kOffset1 = 768;
  constexpr uint32_t kLane0New0 = 0x01020304;
  constexpr uint32_t kLane0New1 = 0x11121314;
  constexpr uint32_t kLane2New0 = 0x21222324;
  constexpr uint32_t kLane2New1 = 0x31323334;
  constexpr uint32_t kLane0Old0 = 0x41424344;
  constexpr uint32_t kLane0Old1 = 0x51525354;
  constexpr uint32_t kLane2Old0 = 0x61626364;
  constexpr uint32_t kLane2Old1 = 0x71727374;
  constexpr uint32_t kInactiveSentinel = 0xDEADBEEF;
  const uint32_t vb = wf->vgpr_alloc().base;

  cu.write_vgpr(vb + kAddr, 0, kLane0Address);
  cu.write_vgpr(vb + kAddr, 2, kLane2Address);
  cu.write_vgpr(vb + kData0, 0, kLane0New0);
  cu.write_vgpr(vb + kData1, 0, kLane0New1);
  cu.write_vgpr(vb + kData0, 2, kLane2New0);
  cu.write_vgpr(vb + kData1, 2, kLane2New1);
  cu.write_vgpr(vb + kDst, 1, kInactiveSentinel);
  cu.write_vgpr(vb + kDst + 1, 1, kInactiveSentinel);

  const uint32_t lane0_addr0 = wf->lds_base() + kLane0Address + kOffset0;
  const uint32_t lane0_addr1 = wf->lds_base() + kLane0Address + kOffset1;
  const uint32_t lane2_addr0 = wf->lds_base() + kLane2Address + kOffset0;
  const uint32_t lane2_addr1 = wf->lds_base() + kLane2Address + kOffset1;
  cu.lds().write32(lane0_addr0, kLane0Old0);
  cu.lds().write32(lane0_addr1, kLane0Old1);
  cu.lds().write32(lane2_addr0, kLane2Old0);
  cu.lds().write32(lane2_addr1, kLane2Old1);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData0;
  raw.data1 = kData1;
  raw.vdst = kDst;
  raw.offset0 = 1;
  raw.offset1 = 3;
  auto *inst = new cdna5::DsStorexchg2addrStride64RtnB32Vds(
      reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst->execute_impl(*wf);

  auto *state = inst->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->per_lane_addr[0], lane0_addr0);
  EXPECT_EQ(state->ds2_per_lane_addr[0], lane0_addr1);
  EXPECT_EQ(state->per_lane_addr[2], lane2_addr0);
  EXPECT_EQ(state->ds2_per_lane_addr[2], lane2_addr1);

  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(inst, *wf);

  EXPECT_EQ(cu.lds().read32(lane0_addr0), kLane0New0);
  EXPECT_EQ(cu.lds().read32(lane0_addr1), kLane0New1);
  EXPECT_EQ(cu.lds().read32(lane2_addr0), kLane2New0);
  EXPECT_EQ(cu.lds().read32(lane2_addr1), kLane2New1);
  EXPECT_EQ(cu.read_vgpr(vb + kDst, 0), kLane0Old0);
  EXPECT_EQ(cu.read_vgpr(vb + kDst + 1, 0), kLane0Old1);
  EXPECT_EQ(cu.read_vgpr(vb + kDst, 2), kLane2Old0);
  EXPECT_EQ(cu.read_vgpr(vb + kDst + 1, 2), kLane2Old1);
  EXPECT_EQ(cu.read_vgpr(vb + kDst, 1), kInactiveSentinel);
  EXPECT_EQ(cu.read_vgpr(vb + kDst + 1, 1), kInactiveSentinel);
}

TEST(Gfx1250SimulationTest, DsStorexchg2addrSameAddressAppliesBothExchangesInOrder) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(64));
  wf->set_lds_size(64);
  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kData0 = 2;
  constexpr uint32_t kData1 = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kAddress = 0x20;
  constexpr uint32_t kOld = 0x11223344;
  constexpr uint32_t kNew0 = 0x55667788;
  constexpr uint32_t kNew1 = 0x99AABBCC;
  const uint32_t vb = wf->vgpr_alloc().base;

  cu.write_vgpr(vb + kAddr, 0, kAddress);
  cu.write_vgpr(vb + kData0, 0, kNew0);
  cu.write_vgpr(vb + kData1, 0, kNew1);
  cu.lds().write32(wf->lds_base() + kAddress, kOld);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.data0 = kData0;
  raw.data1 = kData1;
  raw.vdst = kDst;
  auto *inst =
      new cdna5::DsStorexchg2addrRtnB32Vds(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst->execute_impl(*wf);

  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(inst, *wf);

  EXPECT_EQ(cu.read_vgpr(vb + kDst, 0), kOld);
  EXPECT_EQ(cu.read_vgpr(vb + kDst + 1, 0), kNew0);
  EXPECT_EQ(cu.lds().read32(wf->lds_base() + kAddress), kNew1);
}

TEST(Gfx1250SimulationTest, DsTransposeLoadUsesHighDestinationBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kAddr = 1;
  constexpr uint32_t kDst = 20;
  constexpr uint32_t kDstBank = 2;
  constexpr uint32_t kBankStride = 256;
  const uint32_t vb = wf->vgpr_alloc().base;
  sim.cu()->write_vgpr(vb + kAddr, 0, 0u);
  wf->set_vgpr_msb_mode(kDstBank << 6);

  cdna5::VdsMachineInst raw{};
  raw.addr = kAddr;
  raw.vdst = kDst;
  cdna5::DsLoadTr4B64Vds inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  auto *state = inst.data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->dst_reg_base, vb + kDstBank * kBankStride + kDst);
}

TEST(Gfx1250SimulationTest, Vop2FmamkUsesSrc2HighBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kAddend = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kSrc2Bank = 2;
  constexpr uint32_t kBankStride = 256;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(kSrc2Bank << 4);
  cu.write_vgpr(vb + kAddend, 0, std::bit_cast<uint32_t>(100.0f));
  cu.write_vgpr(vb + kSrc2Bank * kBankStride + kAddend, 0, std::bit_cast<uint32_t>(4.0f));

  cdna5::Vop2InstLiteralMachineInst raw{};
  raw.src0 = 242; // Inline 1.0f.
  raw.vsrc1 = kAddend;
  raw.vdst = kDst;
  raw.simm32 = std::bit_cast<uint32_t>(2.0f);
  cdna5::VFmamkF32Vop2 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu.read_vgpr(vb + kDst, 0), std::bit_cast<uint32_t>(6.0f));
}

TEST(Gfx1250SimulationTest, VopdFmamkUsesSrc2HighBank) {
  constexpr uint32_t kSrc0InlineOne = 242;
  constexpr uint32_t kAddend = 3;
  constexpr uint32_t kDst = 4;
  constexpr uint32_t kSrc2Bank = 2;
  constexpr uint32_t kBankStride = 256;
  const std::array<uint32_t, 3> words = {
      (0x32u << 26) | (static_cast<uint32_t>(VopdOp::FmamkF32) << 22) |
          (static_cast<uint32_t>(VopdOp::MovB32) << 17) | (kAddend << 9) | kSrc0InlineOne,
      (kDst << 24) | 128u,
      std::bit_cast<uint32_t>(2.0f),
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);
  wf->set_vgpr_msb_mode(kSrc2Bank << 4);
  const uint32_t vb = wf->vgpr_alloc().base;
  cu->write_vgpr(vb + kAddend, 0, std::bit_cast<uint32_t>(100.0f));
  cu->write_vgpr(vb + kSrc2Bank * kBankStride + kAddend, 0, std::bit_cast<uint32_t>(4.0f));

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(std::string_view(inst->mnemonic()), "v_dual_fmamk_f32 :: v_dual_mov_b32");
  EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());

  EXPECT_EQ(cu->read_vgpr(vb + kDst, 0), std::bit_cast<uint32_t>(6.0f));
}

TEST(Gfx1250SimulationTest, VSwapUsesIndependentSourceAndDestinationBanks) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kSrc = 1;
  constexpr uint32_t kDst = 2;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kOldDst = 0x11112222u;
  constexpr uint32_t kHighSrc = 0x33334444u;
  constexpr uint32_t kLowSrc = 0x55556666u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();

  wf->set_vgpr_msb_mode(0x01); // SRC0=bank 1; DST=bank 0.
  cu.write_vgpr(vb + kSrc, 0, kLowSrc);
  cu.write_vgpr(vb + kBankStride + kSrc, 0, kHighSrc);
  cu.write_vgpr(vb + kDst, 0, kOldDst);

  cdna5::Vop1MachineInst raw{};
  raw.src0 = 256 + kSrc;
  raw.vdst = kDst;
  cdna5::VSwapB32Vop1 inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  EXPECT_EQ(cu.read_vgpr(vb + kDst, 0), kHighSrc);
  EXPECT_EQ(cu.read_vgpr(vb + kBankStride + kSrc, 0), kOldDst);
  EXPECT_EQ(cu.read_vgpr(vb + kSrc, 0), kLowSrc);
}

TEST(Gfx1250SimulationTest, AsyncToLdsUsesDstAndSrc0HighBanks) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kVaddr = 10;
  constexpr uint32_t kLdsAddr = 20;
  constexpr uint32_t kSrc0Bank = 1;
  constexpr uint32_t kDstBank = 2;
  constexpr uint32_t kBankStride = 256;
  constexpr uint64_t kGlobalAddr = 0x1000;
  constexpr uint32_t kLdsOffset = 0x40;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(256));
  wf->set_lds_size(256);
  wf->set_vgpr_msb_mode((kDstBank << 6) | kSrc0Bank);
  cu.write_vgpr(vb + kSrc0Bank * kBankStride + kVaddr, 0, static_cast<uint32_t>(kGlobalAddr));
  cu.write_vgpr(vb + kSrc0Bank * kBankStride + kVaddr + 1, 0,
                static_cast<uint32_t>(kGlobalAddr >> 32));
  cu.write_vgpr(vb + kDstBank * kBankStride + kLdsAddr, 0, kLdsOffset);
  cu.write_vgpr(vb + kLdsAddr, 0, 0x80u);

  cdna5::VglobalMachineInst raw{};
  raw.saddr = 124; // null
  raw.vaddr = kVaddr;
  raw.vdst = kLdsAddr;
  cdna5::GlobalLoadAsyncToLdsB8Vglobal inst(reinterpret_cast<const cdna5::MachineInst *>(&raw));
  inst.execute_impl(*wf);

  auto *state = inst.data_as<amdgpu::VectorMemState>();
  ASSERT_NE(state, nullptr);
  EXPECT_EQ(state->per_lane_addr[0], kGlobalAddr);
  EXPECT_EQ(state->per_lane_lds_addr[0], wf->lds_base() + kLdsOffset);
}

TEST(Gfx1250SimulationTest, AddtidStoresUseSrc1HighBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  // Resident wave: these tests inject instructions directly (execute_impl) and read
  // live register state, so they need a live wavefront, not a run-to-halt snapshot.
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1u);

  constexpr uint32_t kData = 5;
  constexpr uint32_t kSrc1Bank = 2;
  constexpr uint32_t kBankStride = 256;
  constexpr uint32_t kExpected = 0x12345678u;
  const uint32_t vb = wf->vgpr_alloc().base;
  auto &cu = *sim.cu();
  wf->set_vgpr_msb_mode(kSrc1Bank << 2);
  cu.write_vgpr(vb + kData, 0, 0xDEADBEEFu);
  cu.write_vgpr(vb + kSrc1Bank * kBankStride + kData, 0, kExpected);

  cdna5::VdsMachineInst ds_raw{};
  ds_raw.data0 = kData;
  cdna5::DsStoreAddtidB32Vds ds_inst(reinterpret_cast<const cdna5::MachineInst *>(&ds_raw));
  ds_inst.execute_impl(*wf);
  auto *ds_state = ds_inst.data_as<amdgpu::VectorMemState>();
  ASSERT_NE(ds_state, nullptr);
  uint32_t ds_value = 0;
  std::memcpy(&ds_value, ds_state->store_data.data(), sizeof(ds_value));
  EXPECT_EQ(ds_value, kExpected);

  write_wave_sgpr(cu, *wf, 0, 0u);
  write_wave_sgpr(cu, *wf, 1, 0u);
  cdna5::VglobalMachineInst global_raw{};
  global_raw.saddr = 0;
  global_raw.vsrc = kData;
  cdna5::GlobalStoreAddtidB32Vglobal global_inst(
      reinterpret_cast<const cdna5::MachineInst *>(&global_raw));
  global_inst.execute_impl(*wf);
  auto *global_state = global_inst.data_as<amdgpu::VectorMemState>();
  ASSERT_NE(global_state, nullptr);
  uint32_t global_value = 0;
  std::memcpy(&global_value, global_state->store_data.data(), sizeof(global_value));
  EXPECT_EQ(global_value, kExpected);
}

TEST(Gfx1250SimulationTest, DsLoadTransposeIgnoresExecForAddressesAndMasks) {
  for (const uint64_t architectural_exec : {uint64_t{0}, uint64_t{1} << 7}) {
    SCOPED_TRACE(architectural_exec);
    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize());
    amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
    ASSERT_NE(wf, nullptr);
    wf->set_exec(architectural_exec);

    constexpr uint32_t kAddr = 5;
    constexpr uint32_t kDst = 10;
    constexpr uint32_t kOffset = 16;
    const uint32_t vgpr_base = wf->vgpr_alloc().base;
    auto &cu = *sim.cu();
    wf->set_lds_base(cu.allocate_lds(512));
    wf->set_lds_size(512);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      cu.write_vgpr(vgpr_base + kAddr, lane, lane * 8u);
    }

    cdna5::VdsMachineInst raw{};
    raw.addr = kAddr;
    raw.vdst = kDst;
    raw.offset0 = kOffset;
    cdna5::DsLoadTr8B64Vds instruction(reinterpret_cast<const cdna5::MachineInst *>(&raw));
    instruction.execute_impl(*wf);

    auto *state = instruction.data_as<amdgpu::VectorMemState>();
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(state->lane_mask, 0xFFFF'FFFFu);
    EXPECT_EQ(state->exec_mask, 0xFFFF'FFFFu);
    EXPECT_EQ(wf->exec(), architectural_exec);
    for (uint32_t lane = 0; lane < wf->wf_size(); ++lane) {
      EXPECT_EQ(state->per_lane_addr[lane], wf->lds_base() + kOffset + lane * 8u);
    }
  }
}

TEST(Gfx1250SimulationTest, DsAddtidLoadAndStoreUseM0ByteBaseAddresses) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  amdgpu::Wavefront *wf = sim.dispatch_scratch_wf(kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(0x3u);

  auto &cu = *sim.cu();
  wf->set_lds_base(cu.allocate_lds(0x4000));
  wf->set_lds_size(0x4000);
  constexpr uint32_t kM0ByteBase = 0x1000;
  wf->set_m0(kM0ByteBase);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  const uint32_t vb = wf->vgpr_alloc().base;
  constexpr uint32_t kLane0Data = 0x12345678u;
  constexpr uint32_t kLane1Data = 0x9ABCDEF0u;
  cu.write_vgpr(vb + 5, 0, kLane0Data);
  cu.write_vgpr(vb + 5, 1, kLane1Data);
  const uint32_t expected0 = wf->lds_base() + kM0ByteBase + 0x1234;
  const uint32_t expected1 = expected0 + sizeof(uint32_t);

  const uint32_t store_words[] = {0xDAC01234u, 0x00000500u};
  std::unique_ptr<Instruction> store(decode_valid(*decoder, store_words));
  ASSERT_NE(store, nullptr);
  ASSERT_EQ(std::string_view(store->mnemonic()), "ds_store_addtid_b32");
  EXPECT_TRUE(cu.execute_instruction(store.get(), *wf).succeeded());
  auto *store_state = store->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(store_state, nullptr);
  EXPECT_EQ(store_state->per_lane_addr[0], expected0);
  EXPECT_EQ(store_state->per_lane_addr[1], expected1);
  uint32_t lane0_data = 0;
  uint32_t lane1_data = 0;
  std::memcpy(&lane0_data, &store_state->store_data[0], sizeof(lane0_data));
  std::memcpy(&lane1_data, &store_state->store_data[4], sizeof(lane1_data));
  EXPECT_EQ(lane0_data, kLane0Data);
  EXPECT_EQ(lane1_data, kLane1Data);
  amdgpu::LocalMemPipeline local_pipeline;
  local_pipeline.issue(store.release(), *wf);
  EXPECT_EQ(cu.lds().read32(expected0), kLane0Data);
  EXPECT_EQ(cu.lds().read32(expected1), kLane1Data);

  const uint32_t load_words[] = {0xDAC41234u, 0x08000000u};
  std::unique_ptr<Instruction> load(decode_valid(*decoder, load_words));
  ASSERT_NE(load, nullptr);
  ASSERT_EQ(std::string_view(load->mnemonic()), "ds_load_addtid_b32");
  EXPECT_TRUE(cu.execute_instruction(load.get(), *wf).succeeded());
  auto *load_state = load->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(load_state, nullptr);
  EXPECT_EQ(load_state->per_lane_addr[0], expected0);
  EXPECT_EQ(load_state->per_lane_addr[1], expected1);
  const uint32_t load_dst_base = load_state->dst_reg_base;
  local_pipeline.issue(load.release(), *wf);
  EXPECT_EQ(cu.read_vgpr(load_dst_base, 0), kLane0Data);
  EXPECT_EQ(cu.read_vgpr(load_dst_base, 1), kLane1Data);

  wf->set_m0(0);
  std::unique_ptr<Instruction> default_m0_store(decode_valid(*decoder, store_words));
  ASSERT_NE(default_m0_store, nullptr);
  EXPECT_TRUE(cu.execute_instruction(default_m0_store.get(), *wf).succeeded());
  auto *default_m0_state = default_m0_store->data_as<amdgpu::VectorMemState>();
  ASSERT_NE(default_m0_state, nullptr);
  EXPECT_EQ(default_m0_state->per_lane_addr[0], wf->lds_base() + 0x1234);
  EXPECT_EQ(default_m0_state->per_lane_addr[1], wf->lds_base() + 0x1238);
}

TEST(Gfx1250SimulationTest, VMovrelsReadsM0RelativeVgpr) {
  const uint32_t code[] = {
      0xBEFD0082u, // s_mov_b32 m0, 2
      0x7E1402FFu,
      0x00000063u, // v_mov_b32_e32 v10, 99
      0x7E028708u, // v_movrels_b32_e32 v1, v8
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code), 16);
  ASSERT_NE(wf, nullptr);

  for (uint32_t lane = 0; lane < wf->wf_size; ++lane) {
    EXPECT_EQ(wf->vgpr(1, lane), 99u) << "lane " << lane;
  }
}

TEST(Gfx1250ExecutionTest, Vopd3SwapsAliasedRegistersOnlyOnWritableLanes) {
  constexpr auto swap = make_vopd3_pair(
      {.op = VopdOp::MovB32, .src0 = vopd_src0_vgpr(5), .src1 = 0, .src2 = 0, .dst = 2},
      {.op = VopdOp::MovB32, .src0 = vopd_src0_vgpr(2), .src1 = 0, .src2 = 0, .dst = 5});
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, swap.data()));
  ASSERT_NE(inst, nullptr);
  // Bank zero exercises the private paired writer. The high bank is remapped
  // and must produce the same result through the staged pair.
  sim.cu()->set_plugin_group(nullptr);
  ASSERT_FALSE(sim.cu()->observes_register_access());
  for (uint32_t bank : {0u, 1u}) {
    // Both MOV operands use SRC0. Keep DST in the same bank so the pair aliases.
    wf->set_vgpr_msb_mode(bank | (bank << 6));
    const uint32_t base = wf->vgpr_alloc().base + 256 * bank;
    for (uint32_t exec : {~0u, 0x8123'4567u}) {
      const uint32_t mask = exec == UINT32_MAX ? UINT32_MAX : 0xAAAA'AAAAu;
      wf->set_exec(exec);
      wf->set_vgpr_write_mask(mask);
      for (uint32_t lane = 0; lane < 32; ++lane) {
        sim.cu()->write_vgpr(base + 2, lane, lane);
        sim.cu()->write_vgpr(base + 5, lane, ~lane);
      }
      ASSERT_TRUE(sim.cu()->execute_instruction(inst.get(), *wf).succeeded());
      for (uint32_t lane = 0; lane < 32; ++lane) {
        const bool active = ((exec & mask) >> lane) & 1;
        EXPECT_EQ(sim.cu()->read_vgpr(base + 2, lane), active ? ~lane : lane);
        EXPECT_EQ(sim.cu()->read_vgpr(base + 5, lane), active ? lane : ~lane);
      }
    }
  }
}

TEST(Gfx1250SimulationTest, VopdMulDx9ZeroOverridesNanProducts) {
  constexpr auto dx9_mul = make_vopd3_pair(
      {.op = VopdOp::MulDx9ZeroF32, .src0 = vopd_src0_vgpr(0), .src1 = 1, .src2 = 0, .dst = 4},
      {.op = VopdOp::MulDx9ZeroF32, .src0 = vopd_src0_vgpr(0), .src1 = 2, .src2 = 0, .dst = 5});
  constexpr auto ieee_mul = make_vopd3_pair(
      {.op = VopdOp::MulF32, .src0 = vopd_src0_vgpr(0), .src1 = 1, .src2 = 0, .dst = 6},
      {.op = VopdOp::MulF32, .src0 = vopd_src0_vgpr(0), .src1 = 2, .src2 = 0, .dst = 7});

  std::vector<uint32_t> code;
  append_instruction(code, make_vmov_b32_literal(0, 0x7FC00000u)); // quiet NaN
  append_instruction(code, make_vmov_b32_literal(1, 0x00000000u)); // +0.0f
  append_instruction(code, make_vmov_b32_literal(2, 0x80000000u)); // -0.0f
  append_instruction(code, dx9_mul);
  append_instruction(code, ieee_mul);
  append_instruction(code, S_ENDPGM_GFX12);

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code.data(), code.size(), 16);
  ASSERT_NE(wf, nullptr);

  for (uint32_t lane = 0; lane < wf->wf_size; ++lane) {
    EXPECT_EQ(wf->vgpr(4, lane), 0x00000000u) << "lane " << lane;
    EXPECT_EQ(wf->vgpr(5, lane), 0x00000000u) << "lane " << lane;
    EXPECT_TRUE(std::isnan(std::bit_cast<float>(wf->vgpr(6, lane)))) << "lane " << lane;
    EXPECT_TRUE(std::isnan(std::bit_cast<float>(wf->vgpr(7, lane)))) << "lane " << lane;
  }
}

TEST(Gfx1250ExecutionTest, BufferResultBoundIncludesSeparateStatusAtAllocationEdge) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(16);
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (uint8_t dst : {11, 12, 13}) {
    for (uint8_t tfe : {0, 1}) {
      const auto words =
          cdna5::build_vbuffer(cdna5::kBufferLoadB128Vbuffer, {.tfe = tfe, .vdata = dst});
      std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(wf->memory_destination_out_of_range(*inst), dst + 4 + tfe > 16);
      wf->set_vgpr_msb_mode(1u << 6);
      EXPECT_TRUE(wf->memory_destination_out_of_range(*inst));
      wf->set_vgpr_msb_mode(0);
    }
  }
}

TEST(Gfx1250ExecutionTest, Vopd3RequiresBothDestinationsInTheCurrentBank) {
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf(16);
  ASSERT_NE(wf, nullptr);
  wf->set_exec(1);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (uint8_t dst : {15, 17}) {
    const auto words =
        make_vopd3_pair({.op = VopdOp::MovB32, .src0 = 129, .src1 = 0, .src2 = 0, .dst = 4},
                        {.op = VopdOp::MovB32, .src0 = 129, .src1 = 0, .src2 = 0, .dst = dst});
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, words.data()));
    ASSERT_NE(inst, nullptr);
    wf->set_vgpr_msb_mode(1u << 6);
    EXPECT_TRUE(wf->discards_valu_result(*inst));
    wf->set_vgpr_msb_mode(0);
    sim.cu()->write_vgpr(wf->vgpr_alloc().base + 4, 0, 0);
    ASSERT_TRUE(sim.cu()->execute_instruction(inst.get(), *wf).succeeded());
    EXPECT_EQ(sim.cu()->read_vgpr(wf->vgpr_alloc().base + 4, 0), dst == 15 ? 1u : 0u);
  }
}

TEST(Gfx1250SimulationTest, VopdFmaUsesSingleRounding) {
  constexpr uint32_t kSrc0 = 0x3F800001u;
  constexpr uint32_t kSrc1 = 0x3F7FFFFFu;
  constexpr uint32_t kSrc2 = 0xBF800000u;
  constexpr auto fma = make_vopd3_pair(
      {.op = VopdOp::FmaF32, .src0 = vopd_src0_vgpr(0), .src1 = 1, .src2 = 2, .dst = 4},
      {.op = VopdOp::FmaF32, .src0 = vopd_src0_vgpr(0), .src1 = 1, .src2 = 2, .dst = 5});
  const uint32_t expected = std::bit_cast<uint32_t>(std::fma(
      std::bit_cast<float>(kSrc0), std::bit_cast<float>(kSrc1), std::bit_cast<float>(kSrc2)));
  ASSERT_EQ(expected, 0x337FFFFEu);

  std::vector<uint32_t> code;
  append_instruction(code, make_vmov_b32_literal(0, kSrc0));
  append_instruction(code, make_vmov_b32_literal(1, kSrc1));
  append_instruction(code, make_vmov_b32_literal(2, kSrc2));
  append_instruction(code, fma);
  append_instruction(code, S_ENDPGM_GFX12);

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code.data(), code.size(), 16);
  ASSERT_NE(wf, nullptr);

  for (uint32_t lane = 0; lane < wf->wf_size; ++lane) {
    EXPECT_EQ(wf->vgpr(4, lane), expected) << "lane " << lane;
    EXPECT_EQ(wf->vgpr(5, lane), expected) << "lane " << lane;
  }
}

TEST(Gfx1250SimulationTest, VopdFmacUsesDestinationAccumulator) {
  const uint32_t code[] = {
      0x7E0002FFu,
      0x40000000u, // v_mov_b32_e32 v0, 2.0f
      0x7E1202FFu,
      0x3F800000u, // v_mov_b32_e32 v9, 1.0f
      0x7E1402FFu,
      0x40400000u, // v_mov_b32_e32 v10, 3.0f
      0x7E1C02FFu,
      0x40800000u, // v_mov_b32_e32 v14, 4.0f
      0xC900150Eu,    0x0A0800FFu,
      0x3F000000u, // v_dual_add_f32 v10, v14, v10 :: v_dual_fmac_f32 v9, 0.5f, v0
      S_ENDPGM_GFX12,
  };

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  const auto *wf = dispatch_one_wave(sim, code, std::size(code), 16);
  ASSERT_NE(wf, nullptr);

  for (uint32_t lane = 0; lane < wf->wf_size; ++lane) {
    EXPECT_EQ(wf->vgpr(10, lane), 0x40E00000u) << "lane " << lane;
    EXPECT_EQ(wf->vgpr(9, lane), 0x40000000u) << "lane " << lane;
  }
}

TEST(Gfx1250ExecutionTest, UnsupportedVopd3SlotDoesNotCommitMixedWidthPair) {
  constexpr VopdOp kInvalidVopd3Op = static_cast<VopdOp>(63);
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  const uint32_t base = wf->vgpr_alloc().base;
  for (bool invalid_x : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "invalid_x=" << invalid_x);
    const auto words = make_vopd3_pair({.op = invalid_x ? kInvalidVopd3Op : VopdOp::AddF64,
                                        .src0 = vopd_src0_vgpr(2),
                                        .src1 = 4,
                                        .src2 = 0,
                                        .dst = 8},
                                       {.op = invalid_x ? VopdOp::AddF64 : kInvalidVopd3Op,
                                        .src0 = vopd_src0_vgpr(6),
                                        .src1 = 10,
                                        .src2 = 0,
                                        .dst = 12});
    // Invalid encodings cannot reach this fallback through the decoder.
    cdna5::Vopd inst(reinterpret_cast<const cdna5::MachineInst *>(words.data()));
    wf->set_exec(0xAAAA'AAAA);
    wf->set_vcc(0x12345678);
    wf->write_scc(1);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      for (uint32_t reg = 0; reg < 16; ++reg) {
        sim.cu()->write_vgpr(base + reg, lane, 100u * reg + lane);
      }
    }
    ASSERT_NE(inst.execute, nullptr);
    wf->clear_instruction_execution_error();
    inst.execute(inst, wf);
    EXPECT_EQ(wf->instruction_execution_error(),
              amdgpu::InstructionExecutionError::UnimplementedInstruction);
    EXPECT_EQ(wf->exec(), 0xAAAA'AAAAu);
    EXPECT_EQ(wf->vcc(), 0x12345678u);
    EXPECT_EQ(wf->read_scc(), 1u);
    EXPECT_FALSE(wf->is_halted());
    for (uint32_t lane = 0; lane < 32; ++lane) {
      for (uint32_t reg = 0; reg < 16; ++reg) {
        EXPECT_EQ(sim.cu()->read_vgpr(base + reg, lane), 100u * reg + lane);
      }
    }
  }
}

TEST(Gfx1250ExecutionTest, Vopd3CndmaskAppliesB32NegModifiers) {
  constexpr auto cndmask = make_vopd3_pair(
      {.op = VopdOp::CndmaskB32, .src0 = vopd_src0_vgpr(0), .src1 = 1, .src2 = 106, .dst = 2},
      {.op = VopdOp::CndmaskB32, .src0 = vopd_src0_vgpr(3), .src1 = 4, .src2 = 106, .dst = 5},
      /*negx=*/0x1, /*negy=*/0x2);

  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *cu = sim.cu();
  auto *wf = cu->dispatch_wf(0, 0, kGfx1250ScalarSlots, kGfx1250Wave32VgprAllocation);
  ASSERT_NE(wf, nullptr);
  ASSERT_EQ(wf->wf_size(), 32u);
  wf->set_exec(0x3u);
  wf->set_vcc(0x1u);

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(decoder, nullptr);
  std::unique_ptr<Instruction> inst(decode_valid(*decoder, cndmask.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_EQ(std::string_view(inst->mnemonic()), "v_dual_cndmask_b32 :: v_dual_cndmask_b32");

  const uint32_t vb = wf->vgpr_alloc().base;
  cu->write_vgpr(vb + 0, 0, 0x3F800000u);
  cu->write_vgpr(vb + 0, 1, 0x3F000000u);
  cu->write_vgpr(vb + 1, 0, 0x11223344u);
  cu->write_vgpr(vb + 1, 1, 0x55667788u);
  cu->write_vgpr(vb + 3, 0, 0x40000000u);
  cu->write_vgpr(vb + 3, 1, 0x40400000u);
  cu->write_vgpr(vb + 4, 0, 0x3F800000u);
  cu->write_vgpr(vb + 4, 1, 0x3F000000u);

  EXPECT_TRUE(cu->execute_instruction(inst.get(), *wf).succeeded());

  EXPECT_EQ(cu->read_vgpr(vb + 2, 0), 0x11223344u);
  EXPECT_EQ(cu->read_vgpr(vb + 2, 1), 0xBF000000u);
  EXPECT_EQ(cu->read_vgpr(vb + 5, 0), 0xBF800000u);
  EXPECT_EQ(cu->read_vgpr(vb + 5, 1), 0x40400000u);
}

// Independent mixed-width slots obey guest rounding and preserve inactive lanes.
TEST(Gfx1250ExecutionTest, Vopd3MixedWidthGuestRounding) {
  const auto words = make_vopd3_pair(
      {.op = VopdOp::AddF64, .src0 = vopd_src0_vgpr(0), .src1 = 4, .src2 = 0, .dst = 2},
      {.op = VopdOp::AddF32, .src0 = vopd_src0_vgpr(6), .src1 = 7, .src2 = 0, .dst = 9});
  Gfx1250Sim sim;
  ASSERT_NO_FATAL_FAILURE(sim.initialize());
  auto *wf = sim.dispatch_scratch_wf();
  ASSERT_NE(wf, nullptr);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
  ASSERT_NE(instruction, nullptr);
  const uint32_t base = wf->vgpr_alloc().base;
  for (uint32_t rounding : {0u, 1u}) {
    wf->set_mode_raw(0xf0u | (rounding << 2));
    wf->set_exec(0x80000001u);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      sim.cu()->write_vgpr(base, lane, 0);
      sim.cu()->write_vgpr(base + 1, lane, 0x3ff00000u); // FP64 1.
      sim.cu()->write_vgpr(base + 4, lane, 0);
      sim.cu()->write_vgpr(base + 5, lane, 0x3ca00000u); // Half an ULP at 1.
      sim.cu()->write_vgpr(base + 2, lane, 0x40000000u); // Inactive X destination.
      sim.cu()->write_vgpr(base + 6, lane, 0x40000000u); // Disjoint Y input: FP32 2.
      sim.cu()->write_vgpr(base + 3, lane, 0xdeadbeefu);
      sim.cu()->write_vgpr(base + 7, lane, 0x3f800000u);
      sim.cu()->write_vgpr(base + 9, lane, 0xdeadbeefu);
    }
    ASSERT_TRUE(sim.cu()->execute_instruction(instruction.get(), *wf).succeeded());
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const bool active = lane == 0 || lane == 31;
      EXPECT_EQ(sim.cu()->read_vgpr(base + 2, lane), active ? rounding : 0x40000000u);
      EXPECT_EQ(sim.cu()->read_vgpr(base + 3, lane), active ? 0x3ff00000u : 0xdeadbeefu);
      EXPECT_EQ(sim.cu()->read_vgpr(base + 9, lane), active ? 0x40400000u : 0xdeadbeefu);
    }
  }
}

// Dual FP64 selection applies guest input flushing but retains selected subnormal outputs.
TEST(Gfx1250ExecutionTest, Vopd3MinMaxInputDenormals) {
  for (bool maximum : {false, true}) {
    for (bool flush : {false, true}) {
      SCOPED_TRACE(::testing::Message() << maximum << ':' << flush);
      Gfx1250Sim sim;
      ASSERT_NO_FATAL_FAILURE(sim.initialize());
      auto *wf = sim.dispatch_scratch_wf();
      ASSERT_NE(wf, nullptr);
      wf->set_exec(1);
      wf->set_mode_raw(flush ? 0x80 : 0x40);
      const uint32_t base = wf->vgpr_alloc().base;
      sim.cu()->write_vgpr(base, 0, 1);
      sim.cu()->write_vgpr(base + 1, 0, maximum ? 0 : 0x80000000U);
      sim.cu()->write_vgpr(base + 4, 0, 0);
      sim.cu()->write_vgpr(base + 5, 0, 0);
      sim.cu()->write_vgpr(base + 6, 0, 0x12345678U);
      const auto words = make_vopd3_pair(
          {.op = maximum ? VopdOp::MaxNumF64 : VopdOp::MinNumF64,
           .src0 = vopd_src0_vgpr(0),
           .src1 = 4,
           .src2 = 0,
           .dst = 2},
          {.op = VopdOp::MovB32, .src0 = vopd_src0_vgpr(6), .src1 = 0, .src2 = 0, .dst = 9});
      auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
      std::unique_ptr<Instruction> instruction(decode_valid(*decoder, words.data()));
      ASSERT_NE(instruction, nullptr);
      ASSERT_EQ(instruction->flags() & INVALID_VOPD_OPERANDS, 0U);
      ASSERT_TRUE(sim.cu()->execute_instruction(instruction.get(), *wf).succeeded());
      EXPECT_EQ(sim.cu()->read_vgpr(base + 2, 0), flush ? 0U : 1U);
      EXPECT_EQ(sim.cu()->read_vgpr(base + 3, 0), maximum ? 0U : 0x80000000U);
      EXPECT_EQ(sim.cu()->read_vgpr(base + 9, 0), 0x12345678U);
    }
  }
}
} // namespace
