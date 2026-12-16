// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amdgpu_vm_test_util.h"

#include "command_processor_placement_test_access.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/amdgpu/workgroup_processor.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

namespace {

using namespace rocjitsu;
using namespace rocjitsu::vm_test;

TEST(RdnaDispatchTest, AqlShaderExportsHaveReadyStorageAndHonorFrontendBackpressure) {
  using amdgpu::Wavefront;
  struct Case {
    bool hold, skip, empty, done;
    unsigned target;
  };
  class ExportFrontend final : public ExecutionPlugin {
  public:
    explicit ExportFrontend(Case input) : ExecutionPlugin("export_frontend"), input_(input) {}
    void onAmdgpuWavefrontDispatched(Wavefront &wave) override {
      if (input_.hold) {
        wave.set_status_raw(wave.status_raw() & ~Wavefront::kStatusExportReadyMask);
      }
      if (input_.skip) {
        wave.set_status_raw(wave.status_raw() | (1u << 18));
      }
      if (input_.empty) {
        wave.set_exec(0);
      }
    }
    void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &inst, Wavefront &) override {
      ++total_issued;
      if (inst.mnemonic() == "exp" || inst.mnemonic() == "export") {
        ++before;
      }
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &inst, Wavefront &) override {
      if (inst.mnemonic() == "exp" || inst.mnemonic() == "export") {
        ++after;
      }
    }
    void onAmdgpuReadVgprLanes(const Wavefront *, uint32_t, uint64_t lanes, uint8_t) override {
      read_lanes |= lanes;
    }
    void onAmdgpuWavefrontHalted(Wavefront &wave) override {
      const auto rows = wave.shader_exports();
      exports.assign(rows.begin(), rows.end());
    }
    unsigned before = 0, after = 0, total_issued = 0;
    uint64_t read_lanes = 0;
    std::vector<amdgpu::ShaderExportRow> exports;

  private:
    Case input_;
  };
  for (const char *arch : {"rdna3", "rdna3_5", "rdna4"}) {
    for (const auto c : {Case{false, false, false, true, 0}, Case{true, false, false, true, 0},
                         Case{true, true, false, true, 0}, Case{true, false, true, false, 0},
                         Case{true, false, true, true, 0}, Case{true, false, true, false, 12}}) {
      for (bool diagnose : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << " held=" << c.hold << " skip=" << c.skip
                                        << " empty=" << c.empty << " done=" << c.done
                                        << " target=" << c.target << " diagnostics=" << diagnose);
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 1));
        f.cu()->restore_wait_diagnostics(diagnose ? amdgpu::MemoryWaitDiagnostics::Warn
                                                  : amdgpu::MemoryWaitDiagnostics::Off,
                                         amdgpu::MemoryWaitDiagnostics::Off);
        auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
        auto frontend = std::make_unique<ExportFrontend>(c);
        auto *observed = frontend.get();
        ASSERT_TRUE(group->add(std::move(frontend)));
        f.soc_ptr->set_plugin_group(group);
        group->onInit();
        const uint8_t target = static_cast<uint8_t>(c.target);
        const auto words =
            f.cu()->arch() == rocjitsu::IsaFamily::Rdna4
                ? rdna4::build_vexport({.en = 1, .tgt = target, .done = c.done, .vsrc0 = 0})
                : rdna3::build_exp({.en = 1, .tgt = target, .done = c.done, .vsrc0 = 0});
        constexpr uint32_t endpgm = 0xbfb00000u;
        const uint32_t code[] = {words[0], words[1], endpgm};
        const auto kernel = f.write_kernel(0x1000, code, sizeof(code), 32, 16);
        test::AqlQueue queue(f.mem(), f.cp());
        queue.dispatch(kernel, 2, 2);
        Wavefront *wave = nullptr;
        for (unsigned step = 0; step < 64 && f.engine->step(); ++step) {
          wave = f.cu()->wf(0);
          if (wave && (wave->state() == amdgpu::WfState::EXPORT_WAIT || wave->is_halted())) {
            break;
          }
        }
        ASSERT_NE(wave, nullptr);
        const bool writes = !c.skip && (!c.empty || c.done || c.target == 12);
        if (c.hold && writes) {
          ASSERT_EQ(wave->state(), amdgpu::WfState::EXPORT_WAIT);
          EXPECT_TRUE(wave->shader_exports().empty());
          EXPECT_EQ(wave->pc, kernel + sizeof(amdhsa::kernel_descriptor_t));
          // A transient grant revoked before issue must leave hooks and inputs untouched.
          wave->set_status_raw(wave->status_raw() | Wavefront::kStatusExportReadyMask);
          wave->set_status_raw(wave->status_raw() & ~Wavefront::kStatusExportReadyMask);
          for (unsigned step = 0; step < 3; ++step) {
            ASSERT_TRUE(f.engine->step());
          }
          EXPECT_EQ(observed->before, 0u);
          EXPECT_EQ(observed->after, 0u);
          EXPECT_EQ(observed->total_issued, 0u);
          EXPECT_EQ(observed->read_lanes, 0u);
          wave->set_status_raw(wave->status_raw() | Wavefront::kStatusExportReadyMask);
          for (unsigned step = 0; step < 64 && !wave->is_halted(); ++step) {
            ASSERT_TRUE(f.engine->step());
          }
        }
        ASSERT_TRUE(wave->is_halted());
        EXPECT_EQ(observed->before, 1u);
        EXPECT_EQ(observed->after, 1u);
        EXPECT_EQ(observed->total_issued, 2u);
        EXPECT_EQ(observed->read_lanes, writes && !c.empty ? 3u : 0u);
        ASSERT_EQ(observed->exports.size(), unsigned(writes));
        if (writes) {
          const auto &output = observed->exports.front();
          EXPECT_EQ(output.done, c.done);
          EXPECT_EQ(output.target, c.target);
          EXPECT_EQ(output.valid_lanes, c.empty ? 0u : 3u);
          if (!c.empty) {
            EXPECT_EQ(output.values[0][0], 0u);
            EXPECT_EQ(output.values[1][0], 1u);
          }
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx10SubvectorScratchChecksTheFirstRealAccess) {
  // Resolve a TTMP load while privileged, then optionally leave privilege
  // before the loop. Its issued destination survives the change in status.
  class ScratchAccess final : public ExecutionPlugin {
  public:
    ScratchAccess(RegisterRef reg, bool drop)
        : ExecutionPlugin("subvector_scratch_access"), reg_(reg), drop_(drop) {}
    uint64_t loop_pc = 0;
    std::string effects;
    void onAmdgpuReadScalarRegister(const amdgpu::Wavefront *wave, RegisterRef reg) override {
      if (wave && wave->pc == loop_pc && reg == reg_) {
        effects += 'r';
      }
    }
    void onAmdgpuWriteScalarRegister(const amdgpu::Wavefront *wave, RegisterRef reg) override {
      if (wave && wave->pc == loop_pc && reg == reg_) {
        effects += 'w';
      }
    }
    void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t, uint32_t, uint32_t,
                                     std::span<amdgpu::Wavefront *> waves) override {
      if (reg_.cls != RegClass::TTMP) {
        return;
      }
      for (auto *wave : waves) {
        wave->set_status_raw(wave->status_raw() | amdgpu::Wavefront::kStatusPrivMask);
      }
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      if (drop_ && inst.mnemonic() == "s_load_dword") {
        wave.set_status_raw(wave.status_raw() & ~amdgpu::Wavefront::kStatusPrivMask);
      }
    }

  private:
    RegisterRef reg_;
    bool drop_;
  };
  constexpr uint32_t begin = 0xbd800001, end = 0xbe000001; // branch over one NOP
  struct Case {
    uint32_t opcode;
    uint8_t low, high, saved, scratch;
    bool drop_priv = false, consume = true;
  };
  for (const auto c : {
           Case{SOPP_S_NOP, 0, 0, 7, 8}, Case{begin, 0, 0, 7, 8},
           Case{begin, 0, 0, 7, 8, false, false}, Case{begin, 1, 0, 7, 8}, Case{begin, 0, 1, 7, 8},
           Case{end, 1, 0, 0, 8}, Case{end, 1, 0, 7, 8}, Case{end, 0, 1, 7, 8},
           Case{end, 0, 0, 0, 8}, Case{begin, 1, 0, 7, 108}, Case{begin, 1, 0, 7, 108, true},
           Case{end, 1, 0, 7, 108, true}, Case{begin, 1, 0, 7, 125}, // NULL scratch, later s8 read
       }) {
    for (const auto &[arch, width] : {std::pair{"rdna1", 32u}, std::pair{"rdna1", 64u},
                                      std::pair{"rdna2", 32u}, std::pair{"rdna2", 64u}}) {
      for (const bool waited : {false, true}) {
        SCOPED_TRACE(std::format(
            "{} opcode={:#x} EXEC={}:{} saved={} selector={} priv_drop={} next={} wave{} wait={}",
            arch, c.opcode, c.high, c.low, c.saved, c.scratch, c.drop_priv, c.consume, width,
            waited));
        const bool ttmp = c.scratch == 108;
        const uint32_t reg = ttmp ? 108 : 8;
        const uint32_t op =
            c.opcode == SOPP_S_NOP ? SOPP_S_NOP : c.opcode | (uint32_t{c.scratch} << 16);
        const uint32_t code[] = {
            0xbe8003ff,
            0x4000,
            0xbe810380,                          // s[0:1] = load address
            0xbe800380u | (reg << 16) | c.saved, // initial value also equals memory
            0xbefe0380u + c.low,
            0xbeff0380u + c.high,
            0xf4000000u | (reg << 6),
            0xfa000000, // s_load_dword
            waited ? 0xbf8cc07fu : SOPP_S_NOP,
            op,
            SOPP_S_NOP,
            c.consume ? (0xbe8b0300u | reg) : SOPP_S_NOP, // s_mov_b32 s11, s8 or ttmp0
            0xbf8c0000u,
            SOPP_S_ENDPGM};
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 1, 64, 128, 64));
        PluginSinkConfig config;
        auto &race = config.emplace<StringSink>();
        auto group = std::make_shared<ExecutionPluginGroup>(std::move(config));
        ASSERT_TRUE(group->add(std::make_unique<plugins::race_detector::RaceDetectorPlugin>()));
        auto observer = std::make_unique<ScratchAccess>(ttmp ? RegisterRef{RegClass::TTMP, 0, 1}
                                                             : RegisterRef{RegClass::SGPR, 8, 1},
                                                        c.drop_priv);
        auto *observed = observer.get();
        ASSERT_TRUE(group->add(std::move(observer)));
        f.soc_ptr->set_plugin_group(group);
        group->onInit();
        f.mem()->write32(0x4000, c.saved);
        const auto kernel =
            f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0, 0, false, 0, 0, width == 32);
        observed->loop_pc = kernel + sizeof(amdhsa::kernel_descriptor_t) + 9 * sizeof(uint32_t);
        test::AqlQueue queue(f.mem(), f.cp());
        queue.dispatch(kernel, width, width);
        testing::internal::CaptureStderr();
        f.engine->run();
        const auto log = testing::internal::GetCapturedStderr();
        ASSERT_EQ(f.engine->last_exit().code, 0) << log;
        const bool loop_write =
            !c.drop_priv &&
            (c.opcode == begin ? c.low || c.high : c.opcode == end && !c.high && c.saved);
        const bool loop_read =
            c.opcode == end || (c.opcode == begin && f.cu()->arch() == rocjitsu::IsaFamily::Rdna1);
        std::string expected_effects;
        if (c.scratch == reg && loop_read) {
          expected_effects += 'r';
        }
        if (c.scratch == reg && loop_write) {
          expected_effects += 'w';
        }
        EXPECT_EQ(observed->effects, expected_effects);
        const bool accessed_by_loop = !expected_effects.empty();
        const bool hazard = !waited && (accessed_by_loop || c.consume);
        EXPECT_EQ(f.cu()->memory_wait_diagnostic_count(), unsigned(hazard)) << log;
        EXPECT_EQ(race.str().find(ttmp ? "Race on TTMP ttmp0 [" : "Race on SGPR s8 [") !=
                      std::string::npos,
                  hazard)
            << race.str();
        if (hazard) {
          const auto pc = kernel + sizeof(amdhsa::kernel_descriptor_t) +
                          (accessed_by_loop ? 9 : 11) * sizeof(uint32_t);
          const bool write = expected_effects == "w";
          EXPECT_NE(log.find(std::format("pc={:#x}: {} of {}", pc, write ? "overwrite" : "read",
                                         ttmp ? "ttmp0" : "s8")),
                    std::string::npos)
              << log;
          EXPECT_NE(race.str().find(std::format("==>  {:#x}  ", pc)), std::string::npos)
              << race.str();
          EXPECT_NE(race.str().find(write ? " access=write " : " access=read "), std::string::npos)
              << race.str();
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx10SubvectorControlUsesBothExecWordsAtEitherWaveSize) {
  constexpr uint32_t begin = 0xbd840001, end = 0xbe040001; // s4, skip the following instruction
  struct Case {
    uint32_t op, lo, hi, scratch, result_lo, result_hi, result_scratch;
    bool branches;
  };
  for (const auto &c : {
           Case{begin, 0, 0, 7, 0, 0, 7, true}, Case{begin, 0, 3, 7, 0, 3, 0, false},
           Case{begin, 5, 0, 7, 5, 0, 0, false}, Case{begin, 5, 3, 7, 5, 0, 3, false},
           Case{end, 5, 3, 7, 7, 3, 7, false}, Case{end, 0, 3, 0, 0, 3, 0, false},
           Case{end, 5, 0, 0, 5, 0, 0, false}, Case{end, 0, 0, 3, 0, 3, 0, true},
           Case{end, 5, 0, 3, 0, 3, 5, true},
           // The encoded scratch operand can itself name an EXEC word.
           Case{0xbdfe0001, 5, 3, 7, 3, 0, 7, false}, // BEGIN exec_lo
           Case{0xbdff0001, 5, 3, 7, 5, 0, 7, false}, // BEGIN exec_hi
           Case{0xbe7e0001, 5, 0, 7, 0, 5, 7, true},  // END exec_lo
           Case{0xbe7f0001, 5, 3, 7, 3, 3, 7, false}, // END exec_hi
       }) {
    for (const char *arch : {"rdna1", "rdna2"}) {
      for (unsigned width : {32u, 64u}) {
        SCOPED_TRACE(std::format("{} wave{} opcode={:#x} EXEC={:#x}:{:#x} scratch={}", arch, width,
                                 c.op, c.hi, c.lo, c.scratch));
        const uint32_t code[] = {0x7e0e0280,             // v_mov_b32 v7, 0
                                 0xbefe0380 + c.lo,      // s_mov_b32 exec_lo, lo
                                 0xbeff0380 + c.hi,      // s_mov_b32 exec_hi, hi
                                 0xbe840380 + c.scratch, // s_mov_b32 s4, scratch
                                 0xbe850380,
                                 c.op,
                                 0xbe850381, // s5 = 1 only when control falls through
                                 0xbe860380,
                                 0xbf880001,
                                 0xbe860381, // s6 = 1 when the wave-sized EXEC is nonzero
                                 0x7e0e0281, // v_mov_b32 v7, 1 in the resulting active lanes
                                 0xbe88047e, // s_mov_b64 s[8:9], exec reads the raw pair
                                 SOPP_S_ENDPGM};
        VmFixture f;
        ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 1, 64, 128, 64));
        auto *captured = f.capture_halts();
        const auto kernel =
            f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0, 0, false, 0, 0, width == 32);
        test::AqlQueue queue(f.mem(), f.cp());
        queue.dispatch(kernel, width, width);
        f.engine->run();
        ASSERT_EQ(captured->snapshots().size(), 1u);
        const auto &wave = captured->snapshots().front();
        const uint64_t result = (uint64_t{c.result_hi} << 32) | c.result_lo;
        EXPECT_EQ(wave.wf_size, width);
        EXPECT_EQ(wave.sgpr(4), c.result_scratch);
        EXPECT_EQ(wave.sgpr(5), !c.branches);
        EXPECT_EQ(wave.sgpr64(8), result);
        EXPECT_EQ(wave.sgpr(6), width == 32 ? c.result_lo != 0 : result != 0);
        for (unsigned lane = 0; lane < width; ++lane) {
          EXPECT_EQ(wave.vgpr(7, lane), (result >> lane) & 1u) << "lane " << lane;
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx10SubvectorLoopRestoresExecAfterBothPasses) {
  class ScratchWrites final : public ExecutionPlugin {
  public:
    ScratchWrites() : ExecutionPlugin("subvector_scratch_writes") {}
    void onAmdgpuWriteScalarRegister(const amdgpu::Wavefront *wf, RegisterRef reg) override {
      if (reg.cls == RegClass::SGPR && reg.index == 4) {
        exec.push_back(wf->exec_raw());
      }
    }
    std::vector<uint64_t> exec;
  };
  const uint32_t code[] = {
      0x7e0e0280, 0xbefe0385,   0xbeff0383, // v7=0; EXEC_LO=5; EXEC_HI=3
      0xbe850380, 0xbd840003,               // s5=0; BEGIN s4, after END
      0xb7850001, 0x7e0e0205,   0xbe04fffd, // s_addk_i32 s5,1; v_mov_b32 v7,s5; END s4,-3
      0xbe88047e, SOPP_S_ENDPGM};           // s_mov_b64 s[8:9],exec
  for (const char *arch : {"rdna1", "rdna2"}) {
    for (unsigned width : {32u, 64u}) {
      SCOPED_TRACE(std::format("{} wave{}", arch, width));
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 1, 64, 128, 64));
      test::HaltSnapshotPlugin *captured;
      auto group = test::make_halt_snapshot_group(&captured);
      auto writes = std::make_unique<ScratchWrites>();
      auto *observed = writes.get();
      ASSERT_TRUE(group->add(std::move(writes)));
      f.soc_ptr->set_plugin_group(group);
      const auto kernel =
          f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0, 0, false, 0, 0, width == 32);
      test::AqlQueue queue(f.mem(), f.cp());
      queue.dispatch(kernel, width, width);
      f.engine->run();
      ASSERT_EQ(captured->snapshots().size(), 1u);
      const auto &wave = captured->snapshots().front();
      EXPECT_EQ(wave.sgpr(4), 5u);
      EXPECT_EQ(wave.sgpr(5), 2u);
      // Each scratch write precedes the EXEC update for its pass.
      EXPECT_EQ(observed->exec, (std::vector<uint64_t>{0x0000000300000005ULL, 5}));
      EXPECT_EQ(wave.sgpr64(8), 0x0000000300000005ULL);
      for (unsigned lane = 0; lane < width; ++lane) {
        EXPECT_EQ(wave.vgpr(7, lane), lane == 0 || lane == 2     ? 1u
                                      : lane == 32 || lane == 33 ? 2u
                                                                 : 0u)
            << "lane " << lane;
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030GdsTrapPreservesCountersAndEarlierSourcesAtTheSamePc) {
  constexpr uint64_t tba = 0x9000;
  class HandlerEntry final : public ExecutionPlugin {
  public:
    HandlerEntry() : ExecutionPlugin("gds_handler_entry") {}
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &,
                                          amdgpu::Wavefront &wf) override {
      if (pc != tba) {
        return;
      }
      const auto *scoreboard = wf.memory_wait_scoreboard();
      ASSERT_NE(scoreboard, nullptr);
      exp.push_back(scoreboard->outstanding(amdgpu::WaitCounterKind::Exp));
      ds.push_back(scoreboard->outstanding(amdgpu::WaitCounterKind::Ds));
    }
    std::vector<uint64_t> exp, ds;
  };
  for (uint32_t width : {32u, 64u}) {
    for (bool previous_read : {false, true}) {
      SCOPED_TRACE(::testing::Message() << width << " lanes, previous read=" << previous_read);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 1, 1, 64, 128, 64));
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      auto observer = std::make_unique<HandlerEntry>();
      auto *entry = observer.get();
      ASSERT_TRUE(group->add(std::move(observer)));
      f.soc_ptr->set_plugin_group(group);
      const uint32_t code[] = {
          0x7e000280,
          0xbefc03ff,
          previous_read ? 0x00800008u : 0x00800000u, // v0=0; M0 window
          previous_read ? 0xbe800380u : 0xbe800381u, // s0=0 for two reads or 1 for a single read
          0xba800501,
          1, // s_setreg_imm32_b32 MODE[20],1
          0xd8da0000,
          0x04000000, // again: ds_read_b32 v4,v0 gds
          0xbf8cc07f,
          0xbf068100,
          0xbf850004, // wait LGKM only; if s0==1 branch to end
          0xbe800381,
          0xbefc03ff,
          0x00800000, // set s0=1 and shrink M0.size to zero
          0xbf82fff7,
          SOPP_S_ENDPGM};                    // branch to the very same GDS read
      f.mem()->write32(tba, 0x87fe7e7e);     // s_and_b64 exec,exec,exec
      f.mem()->write32(tba + 4, 0xbe80226c); // s_rfe_b64 ttmp[0:1]
      f.cu()->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
        return amdgpu::ComputeUnitCore::TrapHandlerConfig{tba, 0, false};
      });
      const auto kernel =
          f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0, 0, false, 0, 0, width == 32);
      test::AqlQueue queue(f.mem(), f.cp());
      queue.dispatch(kernel, 1, width);
      f.engine->run();
      EXPECT_EQ(entry->exp, std::vector<uint64_t>{previous_read ? 2u : 1u});
      EXPECT_EQ(entry->ds, std::vector<uint64_t>{1u});
      EXPECT_EQ(f.cu()->memory_wait_diagnostic_count(), previous_read ? 1u : 0u);
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030MemoryViolationEntersHandlerOrInterruptsAndHalts) {
  enum class Handler { Disabled, Returns, Missing, Nested };
  constexpr uint64_t shared = 0x0001'0000'0000'0000, tba = 0x9000;
  constexpr uint32_t mem_viol = 1u << 8;
  for (uint32_t width : {32u, 64u}) {
    for (Handler handler :
         {Handler::Disabled, Handler::Returns, Handler::Missing, Handler::Nested}) {
      SCOPED_TRACE(::testing::Message() << width << " handler " << static_cast<int>(handler));
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 1, 1, 64, 128, 64));
      f.cu()->set_apertures(shared, shared + 0xffff, 0, 0);
      auto *halts = f.capture_halts();
      const uint32_t kernel_code[] = {
          0xbeff03ff,   width == 32 ? 0x12345678u : 0u, // wave32 scalar scratch in EXEC_HI
          0x7e0002ff,   1024,
          0x7e0202ff,   shared >> 32, // v[0:1] outside LDS allocation
          0xdc300000,   0x087d0000,   // flat_load_dword v8, v[0:1]; initially disabled
          0xb904f803,                 // s_getreg_b32 s4, hwreg(HW_REG_TRAPSTS)
          0xba800501,   handler != Handler::Disabled, // s_setreg_imm32_b32 MODE[20], enable
          0xdc300000,   0x087d0000,                   // repeat with MEM_VIOL already sticky
          0xbe8c037f,   0xbe860381,
          SOPP_S_ENDPGM}; // s12 = EXEC_HI; s6 = 1; s_endpgm
      const uint32_t handler_code[] = {0xb909f803,
                                       0xb90a0142, // s9 = TRAPSTS; s10 = STATUS.PRIV
                                       handler == Handler::Nested ? 0xdc300000u : SOPP_S_NOP,
                                       handler == Handler::Nested ? 0x087d0000u : SOPP_S_NOP,
                                       0xbef8037f,
                                       0xbeff0380,
                                       0xbeff0378, // save, clobber and restore EXEC_HI as ROCr does
                                       0xbe80226c}; // s_rfe_b64 ttmp[0:1]
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(handler_code), sizeof(handler_code),
                          tba);
      if (handler != Handler::Missing) {
        f.cu()->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
          return amdgpu::ComputeUnitCore::TrapHandlerConfig{tba, 0x8800, false};
        });
      }
      std::vector<uint64_t> interrupts;
      f.cu()->set_queue_exception_handler([&](uint32_t queue, uint32_t pid, uint64_t status, bool,
                                              amdgpu::QueueExceptionDeliveryPolicy) {
        EXPECT_EQ(queue, 1u);
        EXPECT_EQ(pid, 0u);
        interrupts.push_back(status);
        return true;
      });
      const uint64_t kernel = f.write_kernel(0x1000, kernel_code, sizeof(kernel_code), 104, 16, 0,
                                             512, false, 0, 0, width == 32);
      test::AqlQueue queue(f.mem(), f.cp());
      queue.dispatch(kernel, 1, width);
      for (unsigned i = 0; i < 100 && f.engine->step(); ++i) {
      }
      const uint64_t next_pc = kernel + sizeof(amdhsa::kernel_descriptor_t) + 13 * sizeof(uint32_t);
      if (handler == Handler::Missing || handler == Handler::Nested) {
        ASSERT_EQ(interrupts, std::vector<uint64_t>{KFD_EC_MASK(EC_QUEUE_WAVE_APERTURE_VIOLATION)});
        ASSERT_TRUE(halts->snapshots().empty());
        const auto *wave = f.cu()->wf(0);
        ASSERT_NE(wave, nullptr);
        EXPECT_TRUE(wave->debug_paused());
        EXPECT_TRUE(wave->status_raw() & amdgpu::Wavefront::kStatusFatalHaltMask);
        EXPECT_EQ(wave->trapsts(), mem_viol);
        EXPECT_EQ(wave->pc, handler == Handler::Nested ? tba + 16 : next_pc);
        EXPECT_EQ(wave->debug_read_sgpr(6), 0u);
      } else {
        ASSERT_TRUE(interrupts.empty());
        ASSERT_EQ(halts->snapshots().size(), 1u);
        const auto &wave = halts->snapshots().front();
        EXPECT_EQ(wave.sgpr(4), kGfx10TrapstsDpRate | mem_viol);
        EXPECT_EQ(wave.sgpr(6), 1u);
        EXPECT_EQ(wave.sgpr(12), width == 32 ? 0x12345678u : 0u);
        EXPECT_EQ(wave.sgpr(9), handler == Handler::Returns ? kGfx10TrapstsDpRate | mem_viol : 0u);
        EXPECT_EQ(wave.sgpr(10), handler == Handler::Returns ? 1u : 0u);
        if (handler == Handler::Returns) {
          EXPECT_EQ(wave.ttmp(0), next_pc);
          EXPECT_EQ(wave.ttmp(1), 0u);
          EXPECT_EQ(wave.ttmp(14), 0x8800u);
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030DeferredMemoryViolationUsesTheRetiredPc) {
  constexpr uint64_t data = 0x4000, tba = 0x9000, shared = 0x0001'0000'0000'0000;
  class DeferredRead final : public amdgpu::AddressSpaceTranslator {
  public:
    amdgpu::VmTranslationResult translate(uint64_t address, size_t size,
                                          amdgpu::VmAccessKind kind) const override {
      if (address == data && kind == amdgpu::VmAccessKind::Read && blocked) {
        ++attempts;
        return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .translation = {}};
      }
      return identity.translate(address, size, kind);
    }
    bool blocked = true;
    mutable unsigned attempts = 0;
    amdgpu::IdentityAddressSpaceTranslator identity;
  };
  for (bool paused_retry : {false, true}) {
    SCOPED_TRACE(paused_retry);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 1, 1, 64, 128, 64));
    f.cu()->set_apertures(shared, shared + 0xffff, 0, 0);
    auto *halts = f.capture_halts();
    auto translation = std::make_shared<DeferredRead>();
    const auto address_space = f.soc_ptr->gpu_vm().register_address_space(
        17, translation, std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*f.mem()));
    ASSERT_TRUE(address_space);
    const uint32_t code[] = {0xba800501,   1,
                             0x7e0402ff,   data,
                             0x7e060280, // MODE[20] = 1, v2 = data, v3 = 0
                             0xbefe0382,   0x7e0602ff,
                             shared >> 32, 0xbefe0383,     // lane 1 uses the LDS aperture
                             0xdc300000,   0x087d0002,     // flat_load_dword v8,v[2:3]
                             0xb909f803,   SOPP_S_ENDPGM}; // s9 = TRAPSTS
    f.mem()->write32(tba, 0xbe80226c);                     // s_rfe_b64 ttmp[0:1]
    f.cu()->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
      return amdgpu::ComputeUnitCore::TrapHandlerConfig{tba, 0, false};
    });
    f.mem()->write32(data, 0x89abcdef);
    const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 16, 0, 512);
    using Queue = test::AqlQueue;
    Queue queue(f.mem(), f.cp(), Queue::DEFAULT_RING_ADDR, Queue::DEFAULT_RING_SIZE,
                Queue::DEFAULT_READ_PTR_ADDR, Queue::DEFAULT_WRITE_PTR_ADDR,
                Queue::DEFAULT_DOORBELL_ADDR, false, 1, address_space, 17);
    queue.dispatch(kernel, 2, 32);
    for (unsigned i = 0; i < 100 && translation->attempts == 0; ++i) {
      ASSERT_TRUE(f.engine->step());
    }
    auto *wave = f.cu()->wf(0);
    ASSERT_NE(wave, nullptr);
    ASSERT_EQ(wave->state(), amdgpu::WfState::VM_RETRY);
    const uint64_t next_pc = kernel + sizeof(amdhsa::kernel_descriptor_t) + 11 * sizeof(uint32_t);
    EXPECT_EQ(wave->pc, next_pc);
    EXPECT_EQ(wave->trapsts(), 0u);
    EXPECT_FALSE(wave->wait_counters().empty());
    translation->blocked = false;
    if (paused_retry) {
      wave->set_runtime_suspended(true);
      f.cu()->retry_paused_queue_memory(17, 1, /*replay_loads=*/true);
      EXPECT_EQ(wave->pc, tba);
      EXPECT_TRUE(wave->in_trap_handler());
      EXPECT_TRUE(wave->wait_counters().empty());
      wave->set_runtime_suspended(false);
      f.cu()->schedule_work();
    }
    f.engine->run();
    ASSERT_EQ(halts->snapshots().size(), 1u);
    const auto &snap = halts->snapshots().front();
    EXPECT_EQ(snap.sgpr(9), kGfx10TrapstsDpRate | 1u << 8);
    EXPECT_EQ(snap.ttmp(0), next_pc);
    EXPECT_EQ(snap.ttmp(1), 0u);
    EXPECT_EQ(snap.vgpr(8, 0), 0x89abcdefu);
    EXPECT_EQ(snap.vgpr(8, 1), 0u);
  }
}

TEST(RdnaDispatchTest, Gfx1030StatusInTgReflectsLaunchedWorkgroupSize) {
  constexpr uint32_t code[] = {0xb90c02c2u, 0xbf810000u}; // s_getreg_b32 s12, STATUS[11]; s_endpgm
  for (uint16_t threads : {16, 64}) {
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna2", 1, 4, /*lds_size_kb=*/64,
                                               /*sgprs_per_wf=*/128, /*vgprs_per_wf=*/64));
    auto *snapshots = fixture.capture_halts();
    const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code), 104, 8, 2, 0, false, 0,
                                                 0, /*wavefront_size32=*/true);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.dispatch(kernel, threads, threads);
    fixture.engine->run();
    ASSERT_EQ(snapshots->snapshots().size(), (threads + 31u) / 32u);
    for (const auto &wave : snapshots->snapshots()) {
      EXPECT_EQ(wave.sgpr(12), threads > 32 ? 1u : 0u);
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030TfeChecksDescriptorVgprsInsideLargerCuBlock) {
  // LLVM gfx1030 encodings. The first fetch fits its data in v15 but would need
  // v16 for TFE. The other two fetches fit inside the requested 16 VGPRs.
  constexpr uint32_t code[] = {
      0xbe8003ff, 0x4000,     // s_mov_b32 s0, 0x4000
      0xbe810380,             // s_mov_b32 s1, 0
      0xbe8203ff, 0x100,      // s_mov_b32 s2, 256
      0xbe8303ff, 0x31014000, // s_mov_b32 s3, BUFFER format and bounds
      0x7e0402ff, 0xcafef00d, // v_mov_b32 v2, status sentinel
      0x7e1e02ff, 0xfeedbeef, // v_mov_b32 v15, data sentinel
      0xe0300000, 0x80800f00, // buffer_load_dword v[15:16], off, s[0:3], 0 tfe
      0xe0300000, 0x80800100, // buffer_load_dword v[1:2], off, s[0:3], 0 tfe
      0xe0300000, 0x80000c00, // buffer_load_dword v12, off, s[0:3], 0
      0xbf8c3f70, 0xbf810000, // s_waitcnt vmcnt(0); s_endpgm
  };
  for (bool wave32 : {false, true}) {
    SCOPED_TRACE(wave32);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna2", 1, 4, /*lds_size_kb=*/64,
                                               /*sgprs_per_wf=*/128, /*vgprs_per_wf=*/256));
    auto *snapshots = fixture.capture_halts();
    fixture.mem()->write32(0x4000, 0x76543210);
    const uint64_t kernel =
        fixture.write_kernel(0x1000, code, sizeof(code), 104, 16, 0, 0, false, 0, 0, wave32);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.dispatch(kernel, 32, 32);
    fixture.engine->run();
    ASSERT_EQ(snapshots->snapshots().size(), 1u);
    const auto &wave = snapshots->snapshots().front();
    ASSERT_EQ(wave.wf_size, wave32 ? 32u : 64u);
    ASSERT_EQ(wave.num_vgprs, 16u);
    ASSERT_EQ(fixture.cu()->vgpr_allocation_block_size(), 256u);
    EXPECT_EQ(wave.vgpr(15, 0), 0xfeedbeefu);
    EXPECT_EQ(wave.vgpr(1, 0), 0x76543210u);
    EXPECT_EQ(wave.vgpr(2, 0), 0xcafef00du);
    EXPECT_EQ(wave.vgpr(12, 0), 0x76543210u);
  }
}

TEST(RdnaDispatchTest, Gfx1030NullifiedMemoryTuplePreservesThePendingScalarSource) {
  enum class Form {
    BufferResource,
    BufferOffset,
    TypedBuffer,
    BufferAtomic,
    NoReturnAtomic,
    Global,
    Image,
    Resinfo
  };
  for (auto form : {Form::BufferResource, Form::BufferOffset, Form::TypedBuffer, Form::BufferAtomic,
                    Form::NoReturnAtomic, Form::Global, Form::Image, Form::Resinfo}) {
    const bool image = form == Form::Image || form == Form::Resinfo;
    for (bool fits : {false, true}) {
      for (bool wait_after : {false, true}) {
        for (bool empty_exec : {false, true}) {
          if (empty_exec && form != Form::BufferResource && form != Form::BufferOffset) {
            continue;
          }
          SCOPED_TRACE(testing::Message()
                       << "form=" << static_cast<unsigned>(form) << " fits=" << fits
                       << " wait=" << wait_after << " EXEC=0 " << empty_exec);
          const uint8_t dst = fits ? 14 : 15;
          std::array<uint32_t, 2> probe;
          switch (form) {
          case Form::BufferResource:
          case Form::BufferOffset:
            probe = rdna2::build_mubuf(
                rdna2::kBufferLoadDwordx2,
                {.vdata = dst,
                 .srsrc = static_cast<uint8_t>(form == Form::BufferOffset ? 2 : 1),
                 .soffset = static_cast<uint8_t>(form == Form::BufferOffset ? 4 : 128)});
            break;
          case Form::TypedBuffer:
            probe = rdna2::build_mtbuf(rdna2::kTbufferLoadFormatXy,
                                       {.format = 22, .vdata = dst, .srsrc = 1, .soffset = 128});
            break;
          case Form::BufferAtomic:
          case Form::NoReturnAtomic:
            probe = rdna2::build_mubuf(rdna2::kBufferAtomicAddX2,
                                       {.glc = uint8_t(form == Form::BufferAtomic),
                                        .vdata = dst,
                                        .srsrc = 1,
                                        .soffset = 128});
            break;
          case Form::Global:
            probe = rdna2::build_flat(rdna2::kFlatLoadDwordx2, {.seg = 2, .saddr = 4, .vdst = dst});
            break;
          case Form::Image:
          case Form::Resinfo:
            probe = rdna2::build_mimg(form == Form::Image ? rdna2::kImageLoadMimg
                                                          : rdna2::kImageGetResinfoMimg,
                                      {.dim = 1, .dmask = 3, .vdata = dst, .srsrc = 1});
            break;
          }
          // The SMEM producer writes the resource base, SOFFSET, or a zero image descriptor.
          // The final S_MOV is the first real reader if the probe skipped that scalar source.
          const uint32_t code[] = {0xbe8003ff,
                                   0x4000,
                                   0xbe810380,
                                   0xbe850380,
                                   0xbe8603ff,
                                   0x100,
                                   0xbe8703ff,
                                   image ? 0u : 0x3103c000u,
                                   0xbe8803ff,
                                   0x5000,
                                   0xbe890380,
                                   0xbe8a03ff,
                                   0x100,
                                   0xbe8b03ff,
                                   0x3103c000,
                                   0x7e000280,
                                   empty_exec ? 0xbefe0480u : SOPP_S_NOP,
                                   0xf4000100,
                                   0xfa000000, // s_load_dword s4,s[0:1],0
                                   probe[0],
                                   probe[1],
                                   wait_after ? 0xbf8c0000u : SOPP_S_NOP,
                                   0xbe8c0304,
                                   SOPP_S_ENDPGM}; // s_mov_b32 s12,s4
          VmFixture f;
          ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 1, 4, 64, 128, 256));
          PluginSinkConfig config;
          auto &race = config.emplace<StringSink>();
          auto plugins = std::make_shared<ExecutionPluginGroup>(std::move(config));
          ASSERT_TRUE(plugins->add(std::make_unique<plugins::race_detector::RaceDetectorPlugin>()));
          f.soc_ptr->set_plugin_group(plugins);
          plugins->onInit();
          f.mem()->write32(0x4000, form == Form::BufferOffset || image ? 0 : 0x5000);
          const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 16, 0, 1024);
          test::AqlQueue queue(f.mem(), f.cp());
          queue.dispatch(kernel, 32, 32);
          testing::internal::CaptureStderr();
          f.engine->run();
          const auto log = testing::internal::GetCapturedStderr();
          EXPECT_EQ(f.engine->last_exit().code, 0) << log;
          const bool probe_reads = fits || form == Form::Image || form == Form::NoReturnAtomic;
          const bool hazard = probe_reads || !wait_after;
          EXPECT_EQ(f.cu()->memory_wait_diagnostic_count(), unsigned(hazard)) << log;
          EXPECT_EQ(race.str().find("Race on SGPR s4 [") != std::string::npos, hazard)
              << race.str();
          if (hazard) {
            const auto pc = kernel + sizeof(amdhsa::kernel_descriptor_t) +
                            (probe_reads ? 19 : 22) * sizeof(uint32_t);
            EXPECT_NE(log.find(std::format("pc={:#x}: read of s4", pc)), std::string::npos) << log;
            EXPECT_NE(race.str().find(std::format("==>  {:#x}  ", pc)), std::string::npos)
                << race.str();
          }
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030SuppressedRegisterReturnPreservesTheNextConsumerHazard) {
  for (uint16_t op : {rdna2::kDsSwizzleB32, rdna2::kDsPermuteB32, rdna2::kDsBpermuteB32,
                      rdna2::kImageGetResinfoMimg, rdna2::kDsReadB64, rdna2::kDsAddRtnU64}) {
    const bool query = op == rdna2::kImageGetResinfoMimg;
    const bool memory = op == rdna2::kDsReadB64 || op == rdna2::kDsAddRtnU64;
    for (bool fits : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << "op=" << op << " fits=" << fits << " waited=" << waited);
        const uint8_t result_words = query || memory ? 2 : 1;
        const uint8_t dst = 16 - result_words + !fits;
        // A DS read produces v1. The probed instruction consumes v1 only if
        // its complete result fits. The following V_MOV always consumes v1.
        const auto producer = rdna2::build_ds(rdna2::kDsReadB32, {.vdst = 1});
        const auto candidate =
            query    ? rdna2::build_mimg(op, {.dim = 1, .dmask = 3, .vaddr = 1, .vdata = dst})
            : memory ? rdna2::build_ds(op, {.addr = 1, .data0 = 2, .vdst = dst})
                     : rdna2::build_ds(op, {.offset1 = 0x80,
                                            .addr = uint8_t(op == rdna2::kDsSwizzleB32),
                                            .data0 = 1,
                                            .vdst = dst});
        const auto consumer = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 257, .vdst = 3});
        const uint32_t code[] = {producer[0],  producer[1],  waited ? 0xbf8c0000u : SOPP_S_NOP,
                                 candidate[0], candidate[1], consumer[0],
                                 SOPP_S_ENDPGM};
        VmFixture fixture;
        ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna2", 1, 4, 64, 128, 256));
        PluginSinkConfig sink_config;
        auto &race = sink_config.emplace<StringSink>();
        auto group = std::make_shared<ExecutionPluginGroup>(std::move(sink_config));
        ASSERT_TRUE(group->add(std::make_unique<plugins::race_detector::RaceDetectorPlugin>()));
        fixture.soc_ptr->set_plugin_group(group);
        group->onInit();
        const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code), 104, 16, 0, 1024);
        test::AqlQueue queue(fixture.mem(), fixture.cp());
        queue.dispatch(kernel, 32, 32);
        testing::internal::CaptureStderr();
        fixture.engine->run();
        const auto diagnostic = testing::internal::GetCapturedStderr();
        EXPECT_EQ(fixture.cu()->memory_wait_diagnostic_count(), waited ? 0u : 1u) << diagnostic;
        if (waited) {
          EXPECT_EQ(race.str().find("RACE "), std::string::npos) << race.str();
        } else {
          const uint64_t consumer_pc =
              kernel + sizeof(amdhsa::kernel_descriptor_t) + (fits ? 3 : 5) * sizeof(uint32_t);
          EXPECT_NE(diagnostic.find(std::format("pc={:#x}: read of v1", consumer_pc)),
                    std::string::npos)
              << diagnostic;
          EXPECT_NE(race.str().find("type=VGPR access=read reg=1 "), std::string::npos)
              << race.str();
          EXPECT_NE(race.str().find(std::format("==>  {:#x}  ", consumer_pc)), std::string::npos)
              << race.str();
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030DsStoresUseTheIssuingWavesVgprZeroForUnallocatedWords) {
  for (uint32_t block : {16u, 256u}) {
    for (bool gds : {false, true}) {
      for (bool unallocated_address : {false, true}) {
        SCOPED_TRACE(testing::Message() << "block=" << block << " gds=" << gds
                                        << " unallocated_address=" << unallocated_address);
        // v0 is an aligned, unique address for every work-item in both waves.
        // v16 is either the neighboring physical wave slot or unallocated padding.
        const auto address =
            rdna2::build_vop2(rdna2::kVLshlrevB32Vop2, {.src0 = 131, .vsrc1 = 0, .vdst = 0});
        const auto store = rdna2::build_ds(
            rdna2::kDsWriteB64,
            {.gds = gds, .addr = uint8_t(unallocated_address ? 16 : 0), .data0 = 15});
        const auto load = rdna2::build_ds(rdna2::kDsReadB64, {.gds = gds, .addr = 0, .vdst = 4});
        const auto add = rdna2::build_ds(rdna2::kDsAddU32, {.gds = gds, .addr = 0, .data0 = 16});
        const auto load_sum =
            rdna2::build_ds(rdna2::kDsReadB32, {.gds = gds, .addr = 0, .vdst = 6});
        constexpr uint32_t sentinel = 0x76543210;
        constexpr uint32_t wait = 0xbf8c0000;
        const uint32_t code[] = {0xbefc03ff,  1024,                 // s_mov_b32 m0, 1024 (GDS size)
                                 address[0],  0x7e1e02ff, sentinel, // v_mov_b32 v15, sentinel
                                 store[0],    store[1],   wait,         load[0], load[1],
                                 wait,        add[0],     add[1],       wait,    load_sum[0],
                                 load_sum[1], wait,       SOPP_S_ENDPGM};
        VmFixture fixture;
        ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna2", 1, 2, 64, 128, block));
        auto *halts = fixture.capture_halts();
        const auto kernel = fixture.write_kernel(0x1000, code, sizeof(code), 104, 16, 0, 1024);
        test::AqlQueue queue(fixture.mem(), fixture.cp());
        queue.dispatch(kernel, 64, 64);
        fixture.engine->run();
        ASSERT_EQ(halts->snapshots().size(), 2u);
        for (const auto &wave : halts->snapshots()) {
          ASSERT_EQ(wave.num_vgprs, 16u);
          for (unsigned lane : {0u, 1u, 31u}) {
            const auto v0 = wave.vgpr(0, lane);
            EXPECT_EQ(wave.vgpr(4, lane), sentinel);
            EXPECT_EQ(wave.vgpr(5, lane), v0);
            EXPECT_EQ(wave.vgpr(6, lane), sentinel + v0);
          }
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030GwsReadsVgprZeroFromItsFirstActiveLaneForUnallocatedSource) {
  for (uint8_t source : {0, 16}) {
    SCOPED_TRACE(unsigned(source));
    const auto init = rdna2::build_ds(rdna2::kDsGwsInitDs, {.gds = 1, .addr = source});
    const auto consume = rdna2::build_ds(rdna2::kDsGwsSemaPDs, {.gds = 1});
    constexpr uint32_t wait = 0xbf8c0000;
    // Wave32 work-item IDs start in v0. Only lane 1 is active, so INIT
    // supplies one credit and P can retire without parking the wave.
    const uint32_t code[] = {0xbefe0382u, init[0],    init[1], wait,
                             consume[0],  consume[1], wait,    SOPP_S_ENDPGM};
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna2", 1, 1, 64, 128, 256));
    fixture.cu()->set_gws_wait_limit(64);
    auto *halts = fixture.capture_halts();
    const auto kernel = fixture.write_kernel(0x1000, code, sizeof(code), 104, 16);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.dispatch(kernel, 32, 32);
    fixture.engine->run();
    EXPECT_EQ(halts->snapshots().size(), 1u);
  }
}

TEST(Cdna2DispatchTest, DescriptorPartitionsOrdinaryAndAccumulatorRegisters) {
  using namespace rocjitsu::amdhsa;
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna2"));
  auto lifecycle = std::make_unique<CancellationLifecyclePlugin>();
  auto *observed = lifecycle.get();
  observed->on_launch = [](amdgpu::Wavefront &wave) {
    EXPECT_EQ(wave.num_vgprs(), 32u);
    EXPECT_TRUE(wave.unified_vgpr_range_is_allocated(22, 2));
    EXPECT_FALSE(wave.unified_vgpr_range_is_allocated(23, 2));
    EXPECT_TRUE(wave.unified_vgpr_range_is_allocated(256 + 6, 2));
    EXPECT_FALSE(wave.unified_vgpr_range_is_allocated(256 + 7, 2));
  };
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(lifecycle)));
  fixture.soc_ptr->set_plugin_group(group);
  const uint64_t kernel = fixture.write_kernel(0x1000, &SOPP_S_ENDPGM, sizeof(SOPP_S_ENDPGM),
                                               /*sgprs=*/104, /*vgprs=*/32);
  uint32_t rsrc3 = 0;
  RJ_AMDHSA_BITS_SET(rsrc3, COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET, 5); // 24 VGPRs, 8 AccVGPRs
  fixture.mem()->write32(kernel + offsetof(kernel_descriptor_t, compute_pgm_rsrc3), rsrc3);
  test::AqlQueue queue(fixture.mem(), fixture.cp());
  queue.dispatch(kernel, 64, 64);
  fixture.engine->run();
  EXPECT_EQ(observed->launches, 1u);
}

TEST(RdnaDispatchTest, DescriptorSelectsCoherentWaveWidthAndVgprGranule) {
  constexpr uint32_t kRdnaEndpgm = 0xBFB00000u;

  for (bool wave32 : {false, true}) {
    SCOPED_TRACE(wave32 ? "Wave32" : "Wave64");
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("rdna4", 1, 4, /*lds_size_kb=*/64,
                                               /*sgprs_per_wf=*/128,
                                               /*vgprs_per_wf=*/64));
    auto *snapshots = fixture.capture_halts();
    const uint32_t expected_wave_size = wave32 ? 32u : 64u;
    const uint32_t expected_vgprs = wave32 ? 8u : 4u;
    const uint64_t kernel_object = fixture.write_kernel(
        0x1000, &kRdnaEndpgm, sizeof(kRdnaEndpgm), /*sgprs=*/104, expected_vgprs,
        /*user_sgprs=*/2, /*group_segment_fixed_size=*/0, /*wgp_mode=*/false,
        /*enable_vgpr_workitem_id=*/0, /*extra_compute_pgm_rsrc1=*/0, wave32);
    rocjitsu::amdhsa::kernel_descriptor_t stored_descriptor{};
    fixture.mem()->read_block(kernel_object, {reinterpret_cast<uint8_t *>(&stored_descriptor),
                                              sizeof(stored_descriptor)});
    ASSERT_EQ(kernel_wavefront_size(fixture.cu()->arch(), stored_descriptor), expected_wave_size);
    test::AqlQueue queue(fixture.mem(), fixture.cp());
    queue.dispatch(kernel_object, /*workgroup_size=*/64, /*grid_size=*/64);

    fixture.engine->run();
    ASSERT_FALSE(snapshots->snapshots().empty());
    EXPECT_EQ(snapshots->snapshots().size(), wave32 ? 2u : 1u);
    for (const auto &snapshot : snapshots->snapshots()) {
      EXPECT_EQ(snapshot.wf_size, expected_wave_size);
      EXPECT_EQ(snapshot.num_vgprs, expected_vgprs);
    }
    if (!wave32) {
      EXPECT_EQ(snapshots->snapshots().front().vgpr(0, 43), 43u);
    }
  }
}

TEST(RdnaDispatchTest, WgpModeCombinesSiblingCuLdsCapacity) {
  constexpr uint32_t kPerCuLdsBytes = 64 * 1024;
  constexpr uint32_t kWgpLdsBytes = 2 * kPerCuLdsBytes;

  for (const char *arch : {"rdna1", "rdna2", "rdna3", "rdna3_5", "rdna4"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
    util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(f.cu()->arch());
    ASSERT_TRUE(maybe_endpgm.succeeded());
    const uint32_t code[] = {maybe_endpgm.value()};
    auto *snap = f.capture_halts();
    uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, kPerCuLdsBytes,
                                 /*wgp_mode=*/true);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 128, 64);

    f.engine->run();
    EXPECT_EQ(f.cu(0)->lds().size_bytes(), kPerCuLdsBytes);
    EXPECT_EQ(f.se()->spi().max_wgp_lds_bytes({}), kWgpLdsBytes);

    // A WGP-mode wave sees the combined sibling-CU LDS capacity (wave32 splits the
    // 64-thread workgroup into two waves; both see the same combined pool).
    ASSERT_GE(snap->snapshots().size(), 2u);
    for (const auto &wf : snap->snapshots()) {
      EXPECT_EQ(wf.lds_size_bytes, kWgpLdsBytes);
    }
  }
}

TEST(RdnaDispatchTest, Gfx1030LdsAllocReportsBothHalvesOfTheWgp) {
  const uint32_t code[] = {0xb904f806, 0xb9050206, 0xb9064306, SOPP_S_ENDPGM};
  for (uint32_t width : {32u, 64u}) {
    for (uint32_t bytes : {32u * 1024, 64u * 1024}) {
      SCOPED_TRACE(::testing::Message() << width << " lanes, " << bytes << " LDS bytes per group");
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(
          f.initialize("rdna2", 2, 1, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
      auto *halts = f.capture_halts();
      const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0, bytes,
                                             /*wgp_mode=*/true, 0, 0, width == 32);
      test::AqlQueue queue(f.mem(), f.cp());
      queue.dispatch(kernel, 2 * width, width);
      f.engine->run();
      const auto &waves = halts->snapshots();
      ASSERT_EQ(waves.size(), 2u);
      EXPECT_NE(waves[0].wg_id, waves[1].wg_id);
      for (const auto &wave : waves) {
        ASSERT_LT(wave.wg_id, 2u);
        EXPECT_EQ(wave.wf_size, width);
        EXPECT_EQ(wave.lds_size_bytes, 128u * 1024); // Both groups use the WGP backing.
        const uint32_t size = bytes / 256;
        const uint32_t base = wave.wg_id * size;
        EXPECT_EQ(wave.sgpr(4), (size << 12) | base); // Whole HW_REG_LDS_ALLOC.
        EXPECT_EQ(wave.sgpr(5), base >> 8);           // LDS_BASE[8].
        EXPECT_EQ(wave.sgpr(6), size);                // LDS_SIZE[20:12].
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx10AqlChecksEachWorkgroupsLdsLimit) {
  constexpr uint32_t limit = 64u * 1024u;
  for (const char *arch : {"rdna1", "rdna2"}) {
    for (bool wgp : {false, true}) {
      for (bool packet_requests_more : {false, true}) {
        for (uint32_t requested : {limit - 4, limit, limit + 4}) {
          SCOPED_TRACE(testing::Message() << arch << " WGP_MODE=" << wgp << " bytes=" << requested
                                          << " packet=" << packet_requests_more);
          VmFixture f;
          ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 2, 1, wgp ? 64 : 128, 128));
          auto *halts = f.capture_halts();
          auto end = build_s_endpgm(f.cu()->arch());
          ASSERT_TRUE(end.succeeded());
          const uint32_t code[] = {0xb9044306, end.value()}; // s_getreg_b32 s4, hwreg(6,12,9)
          const auto kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 8, 0,
                                             packet_requests_more ? 0 : requested, wgp);
          test::AqlQueue queue(f.mem(), f.cp());
          hsa_kernel_dispatch_packet_t packet{};
          packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
          packet.setup = 1;
          packet.workgroup_size_x = packet.grid_size_x = 32;
          packet.workgroup_size_y = packet.grid_size_y = 1;
          packet.workgroup_size_z = packet.grid_size_z = 1;
          packet.kernel_object = kernel;
          packet.group_segment_size = packet_requests_more ? requested : 0;
          queue.submit(packet);
          f.engine->run();
          EXPECT_EQ(f.cp()->queue_faulted_for_test(1, 0), requested > limit);
          ASSERT_EQ(halts->snapshots().size(), requested <= limit ? 1u : 0u);
          if (requested <= limit) {
            EXPECT_EQ(halts->snapshots()[0].sgpr(4), limit / 256);
          }
        }
      }
    }
  }
}

TEST(RdnaDispatchTest, Gfx10WgpRetainsTwoIndependent64KiBLdsReservations) {
  constexpr uint32_t limit = 64u * 1024u;
  for (const char *arch : {"rdna1", "rdna2"}) {
    SCOPED_TRACE(arch);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 2, 4, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
    auto &spi = f.se()->spi();
    amdgpu::DispatchEntry entry{};
    entry.dispatch_id = 1;
    entry.wgp_mode = true;
    entry.wfs_per_workgroup = 1;
    entry.group_segment_fixed_size = limit + 4;
    EXPECT_FALSE(spi.allocate_workgroup(entry, 0));
    entry.group_segment_fixed_size = limit;
    const auto first = spi.allocate_workgroup(entry, 0);
    const auto second = spi.allocate_workgroup(entry, 1);
    ASSERT_TRUE(first);
    ASSERT_TRUE(second);
    EXPECT_EQ(first->lds, second->lds);
    EXPECT_EQ(first->lds->size_bytes(), 2 * limit);
    EXPECT_EQ(first->lds_base, 0u);
    EXPECT_EQ(second->lds_base, limit);
    entry.group_segment_fixed_size = 1;
    EXPECT_FALSE(spi.allocate_workgroup(entry, 2));
    EXPECT_TRUE(spi.release_wgp_workgroup(entry.dispatch_id, 0));
    EXPECT_TRUE(spi.release_wgp_workgroup(entry.dispatch_id, 1));
  }
}

TEST(RdnaDispatchTest, Rdna2SiblingCUsReserveAlignedWorkgroupLdsWindows) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  auto &spi = f.se()->spi();
  amdgpu::DispatchEntry entry{};
  entry.dispatch_id = 1;
  entry.wgp_mode = true;
  entry.wfs_per_workgroup = 1;
  entry.group_segment_fixed_size = 1;
  const auto first = spi.allocate_workgroup(entry, 0);
  ASSERT_TRUE(first);
  EXPECT_EQ(first->lds_base, 0u);
  entry.group_segment_fixed_size = 1025;
  const auto second = spi.allocate_workgroup(entry, 1);
  ASSERT_TRUE(second);
  EXPECT_EQ(second->lds, first->lds);
  EXPECT_EQ(second->lds_base, 1024u);
  entry.group_segment_fixed_size = 1;
  const auto third = spi.allocate_workgroup(entry, 2);
  ASSERT_TRUE(third);
  EXPECT_EQ(third->lds_base, 3072u);
  for (uint32_t group = 0; group < 3; ++group) {
    EXPECT_TRUE(spi.release_wgp_workgroup(entry.dispatch_id, group));
  }
}

TEST(RdnaDispatchTest, Gfx115xRejectsWorkgroupAbove64KiBInWgpMode) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna3_5", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  const auto end = build_s_endpgm(f.cu()->arch());
  ASSERT_TRUE(end.succeeded());
  const uint32_t code[] = {end.value()};
  auto *snap = f.capture_halts();
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 64 * 1024 + 1,
                                         /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, 64, 64);
  f.engine->run();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_TRUE(snap->snapshots().empty());
}

TEST(RdnaDispatchTest, Rdna4RejectsWorkgroupAbove64KiBInWgpMode) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  const auto end = build_s_endpgm(f.cu()->arch());
  ASSERT_TRUE(end.succeeded());
  const uint32_t code[] = {end.value()};
  auto *snap = f.capture_halts();
  const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 64 * 1024 + 1,
                                         /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(kernel, 64, 64);
  f.engine->run();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_TRUE(snap->snapshots().empty());
}

TEST(RdnaDispatchTest, NestedXcdProcessorsRegisterOnlyTheirOwnShaderEngines) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(R"({
    "config_version": 1,
    "num_threads": 1, "vm": {"arch": "rdna4"},
    "topology": {"root": {"name": "soc", "type": "soc", "children": [
      {"name": "vram", "type": "gpu_memory"},
      {"name": "outer", "type": "xcd", "children": [
        {"name": "inner", "type": "xcd", "children": [
          {"name": "l2", "type": "l2_cache"},
          {"name": "cp", "type": "command_processor"},
          {"name": "se", "type": "shader_engine", "children": [
            {"name": "cu", "type": "compute_unit"}
          ]}
        ]},
        {"name": "l2", "type": "l2_cache"},
        {"name": "cp", "type": "command_processor"},
        {"name": "se", "type": "shader_engine", "children": [
          {"name": "cu", "type": "compute_unit"}
        ]}
      ]}
    ]}, "links": []}
  })",
                                                  loaded));
  ASSERT_EQ(loaded.build_result.xcds.size(), 2u);
  for (auto *xcd : loaded.build_result.xcds) {
    auto *cp = xcd->command_processor();
    ASSERT_NE(cp, nullptr);
    const auto &spis = amdgpu::CommandProcessorPlacementTestAccess::spis(*cp);
    ASSERT_EQ(spis.size(), 1u);
    EXPECT_EQ(spis.front(), &xcd->shader_engine(0)->spi());
    EXPECT_EQ(spis.front()->compute_units(), cp->compute_units());
  }
}

/// A shader engine outside an XCD, with GPUVM attached as a SoC would attach it.
/// The engine holds its own command processor and two compute units, directly
/// or in a WGP.
struct ShaderEngineOutsideAnXcd {
  /// Where the engine and its memory and L2 sit.
  enum class Layout : uint8_t {
    Root,           ///< The engine is the root and holds the memory and L2.
    L2BesideEngine, ///< A composite holds the memory, the L2 and the engine.
    L2InEngine,     ///< A composite holds only the engine, which holds the rest.
  };
  static constexpr std::array kLayouts{Layout::Root, Layout::L2BesideEngine, Layout::L2InEngine};

  static const char *name(Layout layout) {
    switch (layout) {
    case Layout::Root:
      return "Root";
    case Layout::L2BesideEngine:
      return "L2BesideEngine";
    case Layout::L2InEngine:
      return "L2InEngine";
    }
    return "?";
  }

  config::LoadedConfig loaded;
  amdgpu::GpuVm vm;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  std::shared_ptr<ExecutionPluginGroup> plugins;
  test::HaltSnapshotPlugin *halts = nullptr;
  amdgpu::ShaderEngine *se = nullptr;
  amdgpu::CommandProcessor *cp = nullptr;
  amdgpu::L2Cache *l2 = nullptr;
  amdgpu::GpuMemory *memory = nullptr;
  amdgpu::AddressSpaceHandle address_space;

  /// @param cus The two compute units' topology entries.
  /// @param gpu The VM's "gpu" object, if any.
  void initialize(std::string_view arch, Layout layout, bool declared_wgp,
                  const std::string &cus = R"({"name": "cu[0:2]", "type": "compute_unit"})",
                  std::string_view gpu = {}) {
    const std::string header = R"({"config_version": 1, "max_ticks": 10000, "num_threads": 1,
        "vm": {"arch": ")" + std::string(arch) +
                               "\"" + (gpu.empty() ? "" : ", \"gpu\": " + std::string(gpu)) +
                               R"(}, "topology": {"root": )";
    const std::string se_json =
        R"({"name": "se", "type": "shader_engine", "children": [)" +
        std::string(layout == Layout::L2BesideEngine ? ""
                                                     : R"({"name": "vram", "type": "gpu_memory"},
              {"name": "l2", "type": "l2_cache"},)") +
        R"({"name": "cp", "type": "command_processor"},)" +
        (declared_wgp ? R"({"name": "wgp0", "type": "wgp", "children": [)" + cus + "]}" : cus) +
        "]}";
    std::string json = header;
    switch (layout) {
    case Layout::Root:
      json += se_json;
      break;
    case Layout::L2BesideEngine:
      json += R"({"name": "gpu", "type": "composite", "children": [
              {"name": "vram", "type": "gpu_memory"},
              {"name": "l2", "type": "l2_cache"},)" +
              se_json + "]}";
      break;
    case Layout::L2InEngine:
      json += R"({"name": "gpu", "type": "composite", "children": [)" + se_json + "]}";
      break;
    }
    json += R"(, "links": []}})";
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *root = dynamic_cast<simdojo::CompositeComponent *>(loaded.build_result.root.get());
    ASSERT_NE(root, nullptr);
    se = dynamic_cast<amdgpu::ShaderEngine *>(layout == Layout::Root ? root
                                                                     : root->find_child("se"));
    ASSERT_NE(se, nullptr);
    cp = dynamic_cast<amdgpu::CommandProcessor *>(se->find_child("cp"));
    l2 = dynamic_cast<amdgpu::L2Cache *>(layout == Layout::L2BesideEngine ? root->find_child("l2")
                                                                          : se->find_child("l2"));
    ASSERT_NE(cp, nullptr);
    ASSERT_NE(l2, nullptr);
    // The compute units use the L2 beside their engine, or else the engine's
    // own, also inside a WGP.
    ASSERT_EQ(se->num_compute_units(), 2u);
    for (const auto *cu : se->compute_units()) {
      ASSERT_EQ(cu->l2(), l2) << cu->full_path();
      ASSERT_EQ(dynamic_cast<const amdgpu::WorkgroupProcessor *>(cu->parent()) != nullptr,
                declared_wgp);
    }
    memory = loaded.memory();
    address_space = vm.register_unrouted_address_space(
        0, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(),
        std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*memory), {}, true);
    ASSERT_TRUE(address_space);
    l2->set_legacy_maintenance_memory(memory);
    l2->set_legacy_maintenance_vm(&vm);
    l2->set_gpu_vm(&vm);
    cp->set_gpu_vm(&vm, address_space);
    plugins = test::make_halt_snapshot_group(&halts);
    cp->set_plugin_group(plugins);
    se->set_plugin_group(plugins);
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
    engine->topology().set_root(loaded.take_root());
    util::StringDiagnostic diagnostic;
    ASSERT_TRUE(engine->create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  }

  /// Run one PM4 submission of @p words, placed at @p ib, on a new DRM queue.
  void run_pm4(const std::vector<uint32_t> &words, uint64_t ib) {
    amdgpu::ComputeQueueConfig queue;
    queue.queue_id = 71;
    ASSERT_TRUE(cp->register_drm_queue(std::move(queue)));
    memory->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, ib);
    std::vector<bool> completions;
    amdgpu::Pm4Submission submission;
    submission.buffers.push_back({ib, uint32_t(words.size())});
    submission.complete = [&](bool ok) { completions.push_back(ok); };
    ASSERT_TRUE(cp->submit_pm4(71, 0, std::move(submission)));
    engine->run();
    EXPECT_EQ(completions, std::vector<bool>{true});
    EXPECT_FALSE(cp->queue_faulted_for_test(71, 0));
  }
};

/// Append a PM4 type-3 packet.
void append_pm4(std::vector<uint32_t> &words, amdgpu::Pm4Opcode opcode,
                std::initializer_list<uint32_t> payload) {
  words.push_back(0xc0000000 | ((payload.size() - 1) << 16) | (uint32_t(opcode) << 8));
  words.insert(words.end(), payload);
}

TEST(RdnaDispatchTest, ShaderEngineOutsideAnXcdRunsCuAndWgpModeWorkgroups) {
  using namespace rocjitsu::amdhsa;
  for (unsigned variant = 0; variant < 4 * ShaderEngineOutsideAnXcd::kLayouts.size(); ++variant) {
    const auto layout = ShaderEngineOutsideAnXcd::kLayouts[variant / 4];
    const bool declared_wgp = (variant & 2u) != 0;
    const bool wgp_mode = (variant & 1u) != 0;
    SCOPED_TRACE(declared_wgp);
    SCOPED_TRACE(ShaderEngineOutsideAnXcd::name(layout));
    SCOPED_TRACE(wgp_mode);
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", layout, declared_wgp));
    EXPECT_EQ(f.se->compute_units(), f.cp->compute_units());
    EXPECT_EQ(amdgpu::CommandProcessorPlacementTestAccess::spis(*f.cp),
              std::vector<amdgpu::ShaderProcessorInput *>{&f.se->spi()});

    constexpr uint64_t kKernel = 0x1000;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp_mode);
    const auto end = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(end.succeeded());
    const uint32_t code = end.value();
    f.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
    f.memory->load_image(reinterpret_cast<const uint8_t *>(&code), sizeof(code),
                         kKernel + sizeof(kd));
    test::AqlQueue queue(f.memory, f.cp);
    queue.dispatch(kKernel, 32, 32);
    f.engine->run();
    EXPECT_FALSE(f.cp->queue_faulted_for_test(1, 0));
    EXPECT_EQ(f.cp->dispatched_workgroups(), 1u);
    EXPECT_EQ(f.memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 1u);
  }
}

TEST(RdnaDispatchTest, ShaderEngineOutsideAnXcdUsesTheDeviceScratchSlotLimit) {
  // Each CU has 32 wave slots and the device gives each 4 scratch IDs, so the
  // second CU's range starts at 4 rather than 32.
  const std::string cus = R"({"name": "cu[0:2]", "type": "compute_unit", "config": [
      {"key": "num_wf_slots", "value": "32"}]})";
  for (unsigned variant = 0; variant < 2 * ShaderEngineOutsideAnXcd::kLayouts.size(); ++variant) {
    const auto layout = ShaderEngineOutsideAnXcd::kLayouts[variant / 2];
    const bool declared_wgp = (variant & 1u) != 0;
    SCOPED_TRACE(declared_wgp);
    SCOPED_TRACE(ShaderEngineOutsideAnXcd::name(layout));
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize("rdna4", layout, declared_wgp, cus,
                     R"({"device": {"num_sdma_engines": 0, "max_slots_scratch_cu": 4}})"));
    std::vector<uint32_t> bases;
    for (const auto *cu : f.se->compute_units()) {
      EXPECT_EQ(cu->num_wf_slots(), 32u);
      EXPECT_EQ(cu->scratch_slots_per_cu(), 4u);
      bases.push_back(cu->scratch_scoreboard_base());
    }
    EXPECT_EQ(bases, (std::vector<uint32_t>{0, 4}));
  }
}

TEST(RdnaDispatchTest, ShaderEngineOutsideAnXcdMaintainsItsL2ForCommandWrites) {
  constexpr uint64_t kCode = 0x8000, kIb = 0x4000, kValue = 0x7000;
  for (unsigned variant = 0; variant < 2 * ShaderEngineOutsideAnXcd::kLayouts.size(); ++variant) {
    const auto layout = ShaderEngineOutsideAnXcd::kLayouts[variant / 2];
    const bool declared_wgp = (variant & 1u) != 0;
    SCOPED_TRACE(declared_wgp);
    SCOPED_TRACE(ShaderEngineOutsideAnXcd::name(layout));
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", layout, declared_wgp));
    const uint32_t shader[] = {
        0xf4000080,
        0xfa000000, // s_load_dword s2, s[0:1], 0
        0xbf8cc07f, // s_waitcnt lgkmcnt(0)
        SOPP_S_ENDPGM,
    };
    f.memory->load_image(reinterpret_cast<const uint8_t *>(shader), sizeof(shader), kCode);
    f.memory->write32(kValue, 15);
    // Read the value through the L2, overwrite it with WRITE_DATA, and read it again.
    std::vector<uint32_t> words;
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 64, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc2, 2u << 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputeUserData0, uint32_t(kValue), 0});
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::WriteData, {5u << 8, uint32_t(kValue), 0, 99});
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1});
    ASSERT_NO_FATAL_FAILURE(f.run_pm4(words, kIb));
    ASSERT_EQ(f.halts->snapshots().size(), 2u);
    EXPECT_EQ(f.halts->snapshots()[0].sgpr(2), 15u);
    EXPECT_EQ(f.halts->snapshots()[1].sgpr(2), 99u);
  }
}

TEST(RdnaDispatchTest, ShaderEngineOutsideAnXcdSharesOneOrderedAppendCounter) {
  constexpr uint64_t kCode = 0x8000, kIb = 0x4000;
  for (unsigned variant = 0; variant < 2 * ShaderEngineOutsideAnXcd::kLayouts.size(); ++variant) {
    const auto layout = ShaderEngineOutsideAnXcd::kLayouts[variant / 2];
    const bool declared_wgp = (variant & 1u) != 0;
    SCOPED_TRACE(declared_wgp);
    SCOPED_TRACE(ShaderEngineOutsideAnXcd::name(layout));
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", layout, declared_wgp));
    const uint32_t shader[] = {
        0x93fcff02,    0x000c0006, // s_bfe_u32 m0, s2, {offset=6, width=12}
        0x7e020281,                // v_mov_b32 v1, 1
        0xd8fe0300,    0x02000001, // ds_ordered_count v2, v1 release, done, gds
        0xbf8cc07f,                // s_waitcnt lgkmcnt(0)
        SOPP_S_ENDPGM,
    };
    f.memory->load_image(reinterpret_cast<const uint8_t *>(shader), sizeof(shader), kCode);
    // Two one-wave workgroups take one ordered ID each. S1 = group X, S2 = group info.
    std::vector<uint32_t> words;
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 64, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmRsrc2, (1u << 1) | (1u << 7) | (1u << 10)});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeUserData0, 0});
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {2, 1, 1, 1 | (1u << 3) | (1u << 4)});
    ASSERT_NO_FATAL_FAILURE(f.run_pm4(words, kIb));
    const auto &waves = f.halts->snapshots();
    ASSERT_EQ(waves.size(), 2u);
    EXPECT_NE(waves[0].cu_id, waves[1].cu_id);
    for (const auto &wave : waves) {
      const uint32_t group = wave.sgpr(1);
      EXPECT_EQ((wave.sgpr(2) >> 6) & 0xfff, group);
      EXPECT_EQ(wave.vgpr(2, 0), group);
    }
    f.se->compute_unit(0)->gws_device().access_gds(
        rocjitsu::IsaFamily::Rdna2, 0,
        [](const amdgpu::Lds &gds) { EXPECT_EQ(gds.read32(0), 2u); });
  }
}

TEST(RdnaDispatchTest, CuModePm4LaunchOnAMixedWidthWgpFailsAtLaunch) {
  // The WGP's first CU has 128-VGPR blocks and its second 256-VGPR blocks.
  // CU-mode placement does not check register widths, so a CU-mode shader
  // that needs 184 VGPRs must fail at launch rather than run on the first CU.
  // A WGP-mode workgroup runs on the wide half.
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kCode = 0x8000, kIb = 0x4000;
  constexpr uint32_t kVgprs = 184;
  const auto cu = [](const std::string &name, uint32_t vgprs) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "sgprs_per_wf", "value": "128"},
        {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("}]})";
  };
  for (const bool wgp_mode : {false, true}) {
    SCOPED_TRACE(wgp_mode);
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", ShaderEngineOutsideAnXcd::Layout::Root, true,
                                         cu("cu0", 128) + ", " + cu("cu1", 256)));
    ASSERT_EQ(f.se->compute_unit(0)->vgpr_allocation_block_size(), 128u);
    ASSERT_EQ(f.se->compute_unit(1)->vgpr_allocation_block_size(), 256u);
    const auto end = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(end.succeeded());
    f.memory->write32(kCode, end.value());
    uint32_t rsrc1 = 0;
    // Wave32 VGPRs are allocated in granules of 8.
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, kVgprs / 8 - 1);
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp_mode);
    std::vector<uint32_t> words;
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc1, rsrc1, 0});
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1u | (1u << 15)});
    amdgpu::ComputeQueueConfig queue;
    queue.queue_id = 71;
    ASSERT_TRUE(f.cp->register_drm_queue(std::move(queue)));
    f.memory->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, kIb);
    std::vector<bool> completions;
    amdgpu::Pm4Submission submission;
    submission.buffers.push_back({kIb, uint32_t(words.size())});
    submission.complete = [&](bool ok) { completions.push_back(ok); };
    ASSERT_TRUE(f.cp->submit_pm4(71, 0, std::move(submission)));
    f.engine->run();
    EXPECT_EQ(completions, std::vector<bool>{wgp_mode});
    EXPECT_EQ(f.cp->queue_faulted_for_test(71, 0), !wgp_mode);
    if (wgp_mode) {
      ASSERT_EQ(f.halts->snapshots().size(), 1u);
      EXPECT_EQ(f.halts->snapshots()[0].cu_id, f.se->compute_unit(1)->id());
    } else {
      EXPECT_EQ(f.cp->dispatched_workgroups(), 0u);
      EXPECT_TRUE(f.halts->snapshots().empty());
    }
  }
}

TEST(RdnaDispatchTest, CuModeAqlSharedVgprsOnAMixedWidthWgpFailBeforeLaunch) {
  // The WGP's first CU has 128-VGPR blocks and its second 256-VGPR blocks.
  // CU-mode placement does not check register widths, so a CU-mode kernel
  // whose private and shared VGPRs exceed the first CU's block is rejected
  // before launch. A WGP-mode workgroup of two waves runs on the wide half.
  // Each wave writes its first shared VGPR, waits at a barrier for the other,
  // and reads it back, and neither wave's write reaches the other's VGPRs.
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kKernel = 0x1000;
  constexpr uint32_t kSharedVgprs = 8;
  const auto cu = [](const std::string &name, uint32_t vgprs) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("}]})";
  };
  for (const uint32_t private_vgprs : {128u, 136u}) {
    for (const bool wgp_mode : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << private_vgprs << " + " << kSharedVgprs << " VGPRs, WGP_MODE=" << wgp_mode);
      ShaderEngineOutsideAnXcd f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("rdna2", ShaderEngineOutsideAnXcd::Layout::Root, true,
                                           cu("cu0", 128) + ", " + cu("cu1", 256)));
      ASSERT_EQ(f.se->compute_unit(0)->vgpr_allocation_block_size(), 128u);
      ASSERT_EQ(f.se->compute_unit(1)->vgpr_allocation_block_size(), 256u);
      kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      // Wave64 VGPRs are allocated in granules of 4.
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                         private_vgprs / 4 - 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp_mode);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc3, COMPUTE_PGM_RSRC3_GFX10_PLUS_SHARED_VGPR_COUNT,
                         kSharedVgprs / 8);
      // The first shared VGPR follows the private ones.
      const uint8_t shared = static_cast<uint8_t>(private_vgprs);
      const auto set = rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = 128 + 7, .vdst = shared});
      const auto copy =
          rdna2::build_vop1(rdna2::kVMovB32Vop1, {.src0 = uint16_t(256 + shared), .vdst = 1});
      const auto barrier = rdna2::build_sopp(rdna2::kSBarrierSopp);
      const uint32_t code[] = {set[0], barrier[0], copy[0], SOPP_S_ENDPGM};
      f.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
      f.memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code),
                           kKernel + sizeof(kd));
      test::AqlQueue queue(f.memory, f.cp);
      queue.dispatch(kKernel, 128, 128);
      f.engine->run();
      EXPECT_EQ(f.cp->queue_faulted_for_test(1, 0), !wgp_mode);
      if (wgp_mode) {
        const auto &waves = f.halts->snapshots();
        ASSERT_EQ(waves.size(), 2u);
        uint32_t first_ids = 0;
        for (const auto &wave : waves) {
          EXPECT_EQ(wave.cu_id, f.se->compute_unit(1)->id());
          EXPECT_EQ(wave.num_vgprs, private_vgprs + kSharedVgprs);
          // v0 holds the work-item ID, so the wave's first ID is 0 or 64.
          const uint32_t first = wave.vgpr(0, 0);
          ASSERT_TRUE(first == 0 || first == 64) << first;
          first_ids |= 1u << (first / 64);
          for (unsigned lane = 0; lane < 64; ++lane) {
            EXPECT_EQ(wave.vgpr(0, lane), first + lane) << lane;
            EXPECT_EQ(wave.vgpr(1, lane), 7u) << lane;
          }
        }
        EXPECT_EQ(first_ids, 3u);
      } else {
        EXPECT_EQ(f.cp->dispatched_workgroups(), 0u);
        EXPECT_TRUE(f.halts->snapshots().empty());
      }
    }
  }
}

TEST(RdnaDispatchTest, WgpModePm4LaunchNeedsAnSgprBlockThatHoldsItsSgprs) {
  // Both CUs of the WGP have 64-SGPR blocks unless the second has 128, and
  // only the second has a VGPR block that holds 184 VGPRs. The shader's
  // implicit 106 SGPRs exceed every 64-SGPR block, so the WGP-mode launch
  // fails. With a 128-SGPR second CU, it runs there and returns s80 in v1.
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kCode = 0x8000, kIb = 0x4000;
  constexpr uint32_t kVgprs = 184;
  const auto cu = [](const std::string &name, uint32_t sgprs, uint32_t vgprs) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "sgprs_per_wf", "value": ")" +
           std::to_string(sgprs) + R"("},
        {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("}]})";
  };
  for (const uint32_t second_sgprs : {64u, 128u}) {
    SCOPED_TRACE(second_sgprs);
    const bool runs = second_sgprs == 128;
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", ShaderEngineOutsideAnXcd::Layout::Root, true,
                                         cu("cu0", 64, 128) + ", " + cu("cu1", second_sgprs, 256)));
    ASSERT_EQ(f.se->compute_unit(0)->sgpr_allocation_block_size(), 64u);
    ASSERT_EQ(f.se->compute_unit(1)->sgpr_allocation_block_size(), second_sgprs);
    ASSERT_EQ(f.se->compute_unit(1)->vgpr_allocation_block_size(), 256u);
    const auto end = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(end.succeeded());
    const auto set = rdna4::build_sop1(rdna4::kSMovB32Sop1, {.ssrc0 = 128 + 7, .sdst = 80});
    const auto wide = rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 80, .vdst = 180});
    const auto copy = rdna4::build_vop1(rdna4::kVMovB32Vop1, {.src0 = 256 + 180, .vdst = 1});
    const uint32_t code[] = {set[0], wide[0], copy[0], end.value()};
    f.memory->load_image(reinterpret_cast<const uint8_t *>(code), sizeof(code), kCode);
    uint32_t rsrc1 = 0;
    // Wave32 VGPRs are allocated in granules of 8.
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, kVgprs / 8 - 1);
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, 1);
    std::vector<uint32_t> words;
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc1, rsrc1, 0});
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1u | (1u << 15)});
    amdgpu::ComputeQueueConfig queue;
    queue.queue_id = 71;
    ASSERT_TRUE(f.cp->register_drm_queue(std::move(queue)));
    f.memory->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, kIb);
    std::vector<bool> completions;
    amdgpu::Pm4Submission submission;
    submission.buffers.push_back({kIb, uint32_t(words.size())});
    submission.complete = [&](bool ok) { completions.push_back(ok); };
    ASSERT_TRUE(f.cp->submit_pm4(71, 0, std::move(submission)));
    f.engine->run();
    EXPECT_EQ(completions, std::vector<bool>{runs});
    EXPECT_EQ(f.cp->queue_faulted_for_test(71, 0), !runs);
    if (runs) {
      ASSERT_EQ(f.halts->snapshots().size(), 1u);
      const auto &wave = f.halts->snapshots()[0];
      EXPECT_EQ(wave.cu_id, f.se->compute_unit(1)->id());
      for (unsigned lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(wave.vgpr(1, lane), 7u) << lane;
      }
    } else {
      EXPECT_EQ(f.cp->dispatched_workgroups(), 0u);
      EXPECT_TRUE(f.halts->snapshots().empty());
    }
  }
}

TEST(RdnaDispatchTest, WgpModePm4LaunchNeedsOneCuThatHoldsBothRegisterCounts) {
  // The WGP's first CU has 128-SGPR and 128-VGPR blocks, and its second
  // 64-SGPR and 256-VGPR blocks. The shader's implicit 106 SGPRs fit only the
  // first and its 184 VGPRs only the second, so neither runs its waves. The
  // launch fails before the CP accepts it, on a DRM queue and on a native
  // ring, whose read pointer stays at DISPATCH_DIRECT.
  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kCode = 0x8000, kIb = 0x4000, kReadPointer = 0x5000;
  constexpr uint32_t kQueue = 71;
  constexpr uint32_t kRingDwords = 32;
  const auto cu = [](const std::string &name, uint32_t sgprs, uint32_t vgprs) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "sgprs_per_wf", "value": ")" +
           std::to_string(sgprs) + R"("},
        {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("}]})";
  };
  for (const bool native : {false, true}) {
    SCOPED_TRACE(native ? "native ring" : "DRM queue");
    ShaderEngineOutsideAnXcd f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", ShaderEngineOutsideAnXcd::Layout::Root, true,
                                         cu("cu0", 128, 128) + ", " + cu("cu1", 64, 256)));
    const auto end = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(end.succeeded());
    const uint32_t code = end.value();
    f.memory->load_image(reinterpret_cast<const uint8_t *>(&code), sizeof(code), kCode);
    uint32_t rsrc1 = 0;
    // Wave32 VGPRs are allocated in granules of 8.
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 184 / 8 - 1);
    RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, 1);
    std::vector<uint32_t> words;
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputeNumThreadX, 32, 1, 1});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg,
               {amdgpu::kPm4ComputePgmLo, uint32_t(kCode >> 8), 0});
    append_pm4(words, amdgpu::Pm4Opcode::SetShReg, {amdgpu::kPm4ComputePgmRsrc1, rsrc1, 0});
    const auto dispatch = static_cast<uint32_t>(words.size());
    append_pm4(words, amdgpu::Pm4Opcode::DispatchDirect, {1, 1, 1, 1u | (1u << 15)});
    ASSERT_LE(words.size(), kRingDwords);
    f.memory->load_image(reinterpret_cast<const uint8_t *>(words.data()), words.size() * 4, kIb);
    std::vector<bool> completions;
    if (native) {
      f.memory->write32(kReadPointer, 0);
      const uint64_t registration =
          f.cp->register_queue({.address_space = f.address_space,
                                .queue_id = kQueue,
                                .ring_base_va = kIb,
                                .ring_size = kRingDwords * sizeof(uint32_t),
                                .read_ptr_va = kReadPointer,
                                .packet_format = amdgpu::QueuePacketFormat::Pm4});
      ASSERT_NE(registration, 0u);
      ASSERT_EQ(f.cp->notify_pm4_queue_doorbell(registration, words.size()),
                amdgpu::QueueSubmissionStatus::Accepted);
    } else {
      amdgpu::ComputeQueueConfig queue;
      queue.queue_id = kQueue;
      ASSERT_TRUE(f.cp->register_drm_queue(std::move(queue)));
      amdgpu::Pm4Submission submission;
      submission.buffers.push_back({kIb, uint32_t(words.size())});
      submission.complete = [&](bool ok) { completions.push_back(ok); };
      ASSERT_TRUE(f.cp->submit_pm4(kQueue, 0, std::move(submission)));
    }
    f.engine->run();
    EXPECT_TRUE(f.cp->queue_faulted_for_test(kQueue, 0));
    if (native) {
      EXPECT_EQ(f.memory->read32(kReadPointer), dispatch);
    } else {
      EXPECT_EQ(completions, std::vector<bool>{false});
    }
    EXPECT_EQ(f.cp->dispatched_count(), 0u);
    EXPECT_EQ(f.cp->dispatched_workgroups(), 0u);
    EXPECT_TRUE(f.halts->snapshots().empty());
  }
}

TEST(RdnaDispatchTest, WgpModeAqlDispatchNeedsOneCuThatHoldsBothRegisterCounts) {
  // The register split of the PM4 case above: no CU of the pair holds both
  // the 106 SGPRs and the 184 VGPRs, so admission faults the queue.
  using namespace rocjitsu::amdhsa;
  const auto cu = [](const std::string &name, uint32_t sgprs, uint32_t vgprs) {
    return R"({"name": ")" + name + R"(", "type": "compute_unit", "config": [
        {"key": "sgprs_per_wf", "value": ")" +
           std::to_string(sgprs) + R"("},
        {"key": "vgprs_per_wf", "value": ")" +
           std::to_string(vgprs) + R"("}]})";
  };
  ShaderEngineOutsideAnXcd f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", ShaderEngineOutsideAnXcd::Layout::Root, true,
                                       cu("cu0", 128, 128) + ", " + cu("cu1", 64, 256)));
  constexpr uint64_t kKernel = 0x1000;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     184 / 8 - 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, 1);
  const auto end = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(end.succeeded());
  const uint32_t code = end.value();
  f.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
  f.memory->load_image(reinterpret_cast<const uint8_t *>(&code), sizeof(code),
                       kKernel + sizeof(kd));
  test::AqlQueue queue(f.memory, f.cp);
  queue.dispatch(kKernel, 32, 32);
  f.engine->run();
  EXPECT_TRUE(f.cp->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp->dispatched_workgroups(), 0u);
  EXPECT_TRUE(f.halts->snapshots().empty());
}

TEST(RdnaDispatchTest, RetirementReleasesOnlyTheIssuingShaderEngine) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, 64, 128, 256, 2));
  amdgpu::DispatchEntry entry{};
  entry.dispatch_id = 7;
  entry.wgp_mode = true;
  entry.group_segment_fixed_size = 1024;
  auto &first = f.se(0)->spi();
  auto &second = f.se(1)->spi();
  // Identical reservation keys expose any attempt to find the issuer by scanning.
  ASSERT_TRUE(first.allocate_workgroup(entry, 0).has_value());
  auto placement = second.allocate_workgroup(entry, 0);
  ASSERT_TRUE(placement.has_value());
  auto *cu = placement->cu;
  auto *wave = cu->dispatch_wf(0, 0, 32, 8);
  ASSERT_NE(wave, nullptr);
  wave->set_dispatch_id(entry.dispatch_id);
  cu->begin_workgroup(entry.dispatch_id, 0, 1);
  cu->with_wave_state_locked([&] { wave->halt(); });

  EXPECT_FALSE(second.release_wgp_workgroup(entry.dispatch_id, 0));
  EXPECT_TRUE(first.release_wgp_workgroup(entry.dispatch_id, 0));
}

TEST(RdnaDispatchTest, ZeroLdsReservationKeepsWgpBackingUnmaterialized) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  amdgpu::DispatchEntry entry{};
  entry.dispatch_id = 1;
  entry.wgp_mode = true;
  entry.group_segment_fixed_size = 0;

  auto placement = f.se()->spi().allocate_workgroup(entry, /*global_wg_id=*/0);
  ASSERT_TRUE(placement.has_value());
  ASSERT_NE(placement->lds, nullptr);
  EXPECT_NE(placement->lds, &placement->cu->lds());
  EXPECT_EQ(placement->lds->materialized_size_bytes(), 0u);
  EXPECT_TRUE(f.se()->spi().release_wgp_workgroup(entry.dispatch_id, /*global_wg_id=*/0));
}

TEST(RdnaDispatchTest, WgpLdsContentsSurviveWorkgroupAllocationReuse) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  amdgpu::DispatchEntry entry{};
  entry.dispatch_id = 1;
  entry.wgp_mode = true;
  entry.group_segment_fixed_size = 64 * 1024;

  auto first = f.se()->spi().allocate_workgroup(entry, /*global_wg_id=*/0);
  ASSERT_TRUE(first.has_value());
  auto upper = f.se()->spi().allocate_workgroup(entry, /*global_wg_id=*/1);
  ASSERT_TRUE(upper.has_value());
  ASSERT_EQ(upper->lds, first->lds);
  ASSERT_EQ(upper->lds_base, 64u * 1024u);
  first->lds->write32(0, 0x12345678u);
  first->lds->write32(64 * 1024, 0x87654321u);
  ASSERT_TRUE(f.se()->spi().release_wgp_workgroup(entry.dispatch_id, /*global_wg_id=*/0));
  ASSERT_TRUE(f.se()->spi().release_wgp_workgroup(entry.dispatch_id, /*global_wg_id=*/1));

  entry.dispatch_id = 2;
  auto second = f.se()->spi().allocate_workgroup(entry, /*global_wg_id=*/0);
  ASSERT_TRUE(second.has_value());
  auto second_upper = f.se()->spi().allocate_workgroup(entry, /*global_wg_id=*/1);
  ASSERT_TRUE(second_upper.has_value());
  ASSERT_EQ(second_upper->lds_base, upper->lds_base);
  ASSERT_EQ(second->lds, first->lds);
  EXPECT_EQ(second->lds->read32(0), 0x12345678u);
  EXPECT_EQ(second->lds->read32(64 * 1024), 0x87654321u);
  EXPECT_TRUE(f.se()->spi().release_wgp_workgroup(entry.dispatch_id, /*global_wg_id=*/0));
  EXPECT_TRUE(f.se()->spi().release_wgp_workgroup(entry.dispatch_id, /*global_wg_id=*/1));
}

TEST(RdnaDispatchTest, DispatchFailureReclaimsUnlaunchedWgpReservations) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna1", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  test::AqlQueue queue(f.mem(), f.cp());
  auto &spi = f.se()->spi();

  amdgpu::DispatchEntry failed{};
  failed.kind = amdgpu::DispatchPacketKind::Kernel;
  failed.queue_id = 1;
  failed.dispatch_id = 19;
  failed.total_wgs = 2;
  failed.wgp_mode = true;
  failed.wfs_per_workgroup = 2;
  failed.group_segment_fixed_size = 32 * 1024;
  f.cp()->accept_fanout_shard(failed);
  f.cp()->drain_fanout_inbox_for_test();
  ASSERT_TRUE(f.cp()->has_dispatch_for_test(1, 0, failed.dispatch_id));

  // Reserve all paired-CU LDS without launching any waves. Interleave another
  // dispatch's reservation, which cancellation must leave intact.
  ASSERT_TRUE(spi.allocate_workgroup(failed, 0));
  amdgpu::DispatchEntry other = failed;
  other.queue_id = 2;
  other.dispatch_id = 20;
  other.group_segment_fixed_size = 64 * 1024;
  ASSERT_TRUE(spi.allocate_workgroup(other, 0));
  ASSERT_TRUE(spi.allocate_workgroup(failed, 1));
  EXPECT_TRUE(f.cu(0)->is_idle());
  EXPECT_TRUE(f.cu(1)->is_idle());

  f.cp()->notify_dispatch_failure(1, 0, failed.dispatch_id);
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_FALSE(f.cp()->has_dispatch_for_test(1, 0, failed.dispatch_id));

  amdgpu::DispatchEntry next = failed;
  next.dispatch_id = 21;
  next.group_segment_fixed_size = 64 * 1024;
  EXPECT_FALSE(spi.allocate_workgroup(next, 0));
  ASSERT_TRUE(spi.release_wgp_workgroup(other.dispatch_id, 0));
  ASSERT_TRUE(spi.allocate_workgroup(next, 0));
  ASSERT_TRUE(spi.allocate_workgroup(next, 1));
  EXPECT_FALSE(spi.allocate_workgroup(next, 2));
  EXPECT_TRUE(spi.release_wgp_workgroup(next.dispatch_id, 0));
  EXPECT_TRUE(spi.release_wgp_workgroup(next.dispatch_id, 1));
}

TEST(AqlDispatchTest, Cdna4AccumulatorOffsetBoundsReturningDsAtomics) {
  constexpr uint32_t code[] = {
      0xbefe0181,                // s_mov_b64 exec, 1
      0x7e000280,                // v_mov_b32 v0, 0
      0x7e020291,                // v_mov_b32 v1, 17
      0xd81a0000,    0x00000100, // ds_write_b32 v0, v1
      0xbf8cc07f,                // s_waitcnt lgkmcnt(0)
      0x7e02029d,                // v_mov_b32 v1, 29
      0xd3d94001,    0x18000101, // v_accvgpr_write_b32 a1, v1
      0xda5a0000,    0x1f000100, // ds_wrxchg_rtn_b32 a31, v0, a1
      0xbf8cc07f,                // s_waitcnt lgkmcnt(0)
      0xd86c0000,    0x02000000, // ds_read_b32 v2, v0
      0xbf8cc07f,                // s_waitcnt lgkmcnt(0)
      SOPP_S_ENDPGM,
  };
  for (uint32_t split : {32u, 56u}) {
    SCOPED_TRACE(split);
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1, 10));
    auto *snap = f.capture_halts();
    const uint64_t kernel = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 512);
    f.set_accum_offset(kernel, split);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(kernel, 64, 64);
    f.engine->run();
    ASSERT_EQ(snap->snapshots().size(), 1u);
    EXPECT_EQ(snap->snapshots().front().vgpr(2, 0), split == 32 ? 29u : 17u);
  }
}

TEST(AqlDispatchTest, InitializesModeFromComputePgmRsrc1) {
  using namespace rocjitsu::amdhsa;

  uint32_t rsrc1 = 0;
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FLOAT_ROUND_MODE_32, FLOAT_ROUND_MODE_ZERO);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FLOAT_ROUND_MODE_16_64,
                     FLOAT_ROUND_MODE_PLUS_INFINITY);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FLOAT_DENORM_MODE_32, FLOAT_DENORM_MODE_FLUSH_SRC);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FLOAT_DENORM_MODE_16_64,
                     FLOAT_DENORM_MODE_FLUSH_NONE);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_ENABLE_DX10_CLAMP, 1);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_ENABLE_IEEE_MODE, 1);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_DEBUG_MODE, 1);
  RJ_AMDHSA_BITS_SET(rsrc1, COMPUTE_PGM_RSRC1_FP16_OVFL, 1);

  const uint32_t common_mode =
      (FLOAT_ROUND_MODE_ZERO << 0) | (FLOAT_ROUND_MODE_PLUS_INFINITY << 2) |
      (FLOAT_DENORM_MODE_FLUSH_SRC << 4) | (FLOAT_DENORM_MODE_FLUSH_NONE << 6) |
      amdgpu::Wavefront::FP16_OVFL_BIT;

  struct ModeInitCase {
    const char *arch;
    uint32_t endpgm;
    uint32_t expected_mode;
  };

  constexpr uint32_t kGfx9Endpgm = SOPP_S_ENDPGM;
  constexpr uint32_t kGfx11Endpgm = 0xBFB00000u;
  const ModeInitCase cases[] = {
      {"cdna1", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"cdna2", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"cdna3", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"cdna4", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"rdna1", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"rdna2", kGfx9Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"rdna3", kGfx11Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"rdna3_5", kGfx11Endpgm, common_mode | (1u << 8) | (1u << 9) | (1u << 11)},
      {"rdna4", kGfx11Endpgm, common_mode},
      {"cdna5", kGfx11Endpgm, common_mode},
  };

  for (const ModeInitCase &mode_case : cases) {
    SCOPED_TRACE(mode_case.arch);
    const uint32_t code[] = {mode_case.endpgm};
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(
        f.initialize(mode_case.arch, 1, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
    auto *snap = f.capture_halts();
    uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 0,
                                 /*wgp_mode=*/false, /*enable_vgpr_workitem_id=*/0,
                                 /*extra_compute_pgm_rsrc1=*/rsrc1);
    test::AqlQueue queue(f.mem(), f.cp());
    queue.dispatch(ko, 64, 64);

    f.engine->run();
    ASSERT_GE(snap->snapshots().size(), 1u);
    for (const auto &wf : snap->snapshots()) {
      EXPECT_EQ(wf.mode_raw, mode_case.expected_mode);
    }
  }
}

TEST(AqlDispatchTest, AdmittedWavesShareTheDispatchVmSnapshot) {
  class SnapshotPlugin final : public ExecutionPlugin {
  public:
    SnapshotPlugin() : ExecutionPlugin("dispatch_vm_snapshot") {}

    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      const amdgpu::GpuVmAccess *access = wf.vm_access();
      if (dispatched == 0) {
        shared_access = access;
      }
      ++dispatched;
      all_share_access &= access != nullptr && access == shared_access;
    }

    uint32_t dispatched = 0;
    const amdgpu::GpuVmAccess *shared_access = nullptr;
    bool all_share_access = true;
  };

  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  const uint32_t code[] = {kCdna5Endpgm};
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5"));
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<SnapshotPlugin>();
  SnapshotPlugin *observed = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(group);

  const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(fixture.mem(), fixture.cp());
  queue.dispatch(kernel, /*grid_size=*/128, /*workgroup_size=*/64);
  fixture.engine->run();

  EXPECT_EQ(observed->dispatched, 4u);
  EXPECT_TRUE(observed->all_share_access);
}

TEST(AqlDispatchTest, InvalidatedAdmissionSnapshotRecapturesBeforeFirstFetch) {
  class InvalidateOnDispatch final : public ExecutionPlugin {
  public:
    InvalidateOnDispatch(amdgpu::GpuVm &gpu_vm, amdgpu::AddressSpaceHandle address_space)
        : ExecutionPlugin("invalidate_dispatch_vm_snapshot"), gpu_vm_(gpu_vm),
          address_space_(address_space) {}

    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &) override {
      if (!attempted_) {
        attempted_ = true;
        invalidated_ = gpu_vm_.invalidate(address_space_);
      }
    }

    bool attempted() const { return attempted_; }
    bool invalidated() const { return invalidated_; }

  private:
    amdgpu::GpuVm &gpu_vm_;
    amdgpu::AddressSpaceHandle address_space_;
    bool attempted_ = false;
    bool invalidated_ = false;
  };

  constexpr uint32_t kProcessId = 77;
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5"));
  auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem());
  const amdgpu::AddressSpaceHandle address_space = fixture.soc_ptr->gpu_vm().register_translated(
      kProcessId, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
  ASSERT_TRUE(address_space);

  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InvalidateOnDispatch>(fixture.soc_ptr->gpu_vm(), address_space);
  InvalidateOnDispatch *observed = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(group);

  const uint64_t kernel = fixture.write_kernel(0x1000, &kCdna5Endpgm, sizeof(kCdna5Endpgm));
  test::AqlQueue queue(fixture.mem(), fixture.cp(), test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/false,
                       /*queue_id=*/1, address_space, kProcessId);
  constexpr uint64_t kCompletionSignal = 0x3000;
  init_completion_signal(fixture.mem(), kCompletionSignal);
  queue.submit(make_dispatch_packet(kernel, kCompletionSignal, /*grid_size_x=*/32,
                                    /*workgroup_size_x=*/32));

  for (uint32_t step = 0; step < 100 && fixture.engine->step(); ++step) {
  }

  ASSERT_TRUE(observed->attempted());
  ASSERT_TRUE(observed->invalidated());
  EXPECT_TRUE(fixture.cu()->is_idle());
  EXPECT_EQ(completion_signal_value(fixture.mem(), kCompletionSignal), 0);
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(1, kProcessId));
}

TEST(AqlDispatchTest, InvalidationRefetchesInstructionsAlreadyInCache) {
  class InvalidateAfterFirstInstruction final : public ExecutionPlugin {
  public:
    InvalidateAfterFirstInstruction(amdgpu::GpuVm &gpu_vm, amdgpu::AddressSpaceHandle address_space,
                                    amdgpu::GpuMemory &memory, uint64_t next_pc)
        : ExecutionPlugin("invalidate_cached_dispatch_vm_snapshot"), gpu_vm_(gpu_vm),
          address_space_(address_space), memory_(memory), next_pc_(next_pc) {}

    void onAmdgpuAfterExecuteInstruction(uint64_t, const Instruction &,
                                         amdgpu::Wavefront &) override {
      ++instruction_count_;
      if (instruction_count_ == 1) {
        memory_.write32(next_pc_, 0xBFB00000u); // CDNA5 s_endpgm.
        invalidated_ = gpu_vm_.invalidate(address_space_);
      }
    }

    uint32_t instruction_count() const { return instruction_count_; }
    bool invalidated() const { return invalidated_; }

  private:
    amdgpu::GpuVm &gpu_vm_;
    amdgpu::AddressSpaceHandle address_space_;
    amdgpu::GpuMemory &memory_;
    uint64_t next_pc_ = 0;
    uint32_t instruction_count_ = 0;
    bool invalidated_ = false;
  };

  constexpr uint32_t kProcessId = 77;
  constexpr size_t kNopCount = 64;
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5"));
  auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem());
  const amdgpu::AddressSpaceHandle address_space = fixture.soc_ptr->gpu_vm().register_translated(
      kProcessId, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
  ASSERT_TRUE(address_space);

  std::vector<uint32_t> code(kNopCount, SOPP_S_NOP);
  code.push_back(kCdna5Endpgm);
  const uint64_t kernel = fixture.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
  const uint64_t entry_pc = kernel + sizeof(rocjitsu::amdhsa::kernel_descriptor_t);

  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InvalidateAfterFirstInstruction>(
      fixture.soc_ptr->gpu_vm(), address_space, *fixture.mem(), entry_pc + sizeof(uint32_t));
  InvalidateAfterFirstInstruction *observed = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(group);

  test::AqlQueue queue(fixture.mem(), fixture.cp(), test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/false,
                       /*queue_id=*/1, address_space, kProcessId);
  constexpr uint64_t kCompletionSignal = 0x3000;
  init_completion_signal(fixture.mem(), kCompletionSignal);
  queue.submit(make_dispatch_packet(kernel, kCompletionSignal, /*grid_size_x=*/32,
                                    /*workgroup_size_x=*/32));

  for (uint32_t step = 0; step < 100 && fixture.engine->step(); ++step) {
  }

  ASSERT_TRUE(observed->invalidated());
  EXPECT_EQ(observed->instruction_count(), 1u);
  EXPECT_TRUE(fixture.cu()->is_idle());
  EXPECT_EQ(completion_signal_value(fixture.mem(), kCompletionSignal), 0);
  EXPECT_FALSE(fixture.cp()->queue_faulted_for_test(1, kProcessId));
}

TEST(AqlDispatchTest, RevokedWaveSetupRecoversOnlyOnTheSameRoot) {
  using namespace rocjitsu::amdhsa;
  enum class RootChange : uint8_t { None, Invalidate, Replace };
  constexpr uint32_t kProcessId = 77;
  constexpr uint32_t kQueueId = 1;
  constexpr uint32_t kExceptionEvent = 19;
  constexpr uint64_t kKernargAddress = 0x2000;
  constexpr uint64_t kCompletionSignal = 0x3000;
  constexpr uint64_t kExceptionStatus = 0x4000;
  constexpr uint32_t kKernargValue = 0x12345678;

  class SetupObserver final : public ExecutionPlugin {
  public:
    explicit SetupObserver(std::function<void()> before_setup)
        : ExecutionPlugin("observe_revoked_setup"), before_setup_(std::move(before_setup)) {}

    void onAmdgpuDispatchExecutionBegin(uint32_t) override { before_setup_(); }

    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      ASSERT_NE(wf.vm_access(), nullptr);
      EXPECT_TRUE(wf.vm_access()->is_current());
      if (preloaded_values.empty()) {
        identity = wf.vm_access()->cache_identity();
      }
      EXPECT_EQ(wf.vm_access()->cache_identity(), identity);
      cu_ids.push_back(wf.cu().id());
      preloaded_values.push_back(wf.debug_read_sgpr(0));
      scratch_bases.push_back(wf.scratch_base());
    }

    uint64_t identity = 0;
    std::vector<simdojo::ComponentID> cu_ids;
    std::vector<uint32_t> preloaded_values;
    std::vector<uint64_t> scratch_bases;

  private:
    std::function<void()> before_setup_;
  };

  // Revoke before a kernarg preload, or between scratch's initial probe and
  // post-allocation validation. Neither setup path has executed guest code.
  // Invalidation may retry on the same root; replacement must fault before
  // wave dispatch or completion publication.
  for (bool scratch : {false, true}) {
    for (RootChange root_change : {RootChange::None, RootChange::Invalidate, RootChange::Replace}) {
      const bool invalidate = root_change != RootChange::None;
      const bool replace_root = root_change == RootChange::Replace;
      SCOPED_TRACE(testing::Message()
                   << "scratch=" << scratch << ", root_change=" << static_cast<int>(root_change));
      VmFixture fixture;
      // Retry a revoked preload with one wave on each CU to exercise replacement
      // of CU-local owners captured before the preload failed.
      const bool parallel_retry = !scratch && root_change == RootChange::Invalidate;
      ASSERT_NO_FATAL_FAILURE(
          fixture.initialize("cdna5", parallel_retry ? 2 : 1, parallel_retry ? 1 : 2));
      if (parallel_retry) {
        fixture.soc_ptr->set_dispatch_threads(2);
      }
      auto translator = std::make_shared<amdgpu::IdentityAddressSpaceTranslator>();
      auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem());
      uint32_t snapshot_faults = 0;
      const auto address_space = fixture.soc_ptr->gpu_vm().register_address_space(
          kProcessId, translator, physical,
          [&](uint64_t, amdgpu::VmAccessKind) { ++snapshot_faults; });
      ASSERT_TRUE(address_space);

      uint32_t invalidations = 0;
      const auto invalidate_once = [&] {
        if (invalidate && invalidations == 0) {
          ASSERT_TRUE(fixture.soc_ptr->gpu_vm().invalidate(address_space));
          if (replace_root) {
            ASSERT_TRUE(
                fixture.soc_ptr->gpu_vm().replace_translated(address_space, translator, physical));
          }
          ++invalidations;
        }
      };
      auto observer = std::make_unique<SetupObserver>([&] {
        if (!scratch) {
          invalidate_once();
        }
      });
      auto *observed = observer.get();
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      ASSERT_TRUE(group->add(std::move(observer)));
      fixture.soc_ptr->set_plugin_group(group);
      uint32_t allocations = 0;
      fixture.cp()->set_scratch_backing_allocator([&](uint32_t, uint64_t, size_t) {
        ++allocations;
        invalidate_once();
        return true;
      });

      const uint32_t code[] = {0xBFB00000u}; // CDNA5 s_endpgm.
      const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code), 104, 256, 1);
      if (scratch) {
        fixture.mem()->write32(kernel + offsetof(kernel_descriptor_t, private_segment_fixed_size),
                               4);
      } else {
        uint16_t preload = 0;
        RJ_AMDHSA_BITS_SET(preload, KERNARG_PRELOAD_SPEC_LENGTH, 1);
        fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&preload), sizeof(preload),
                                  kernel + offsetof(kernel_descriptor_t, kernarg_preload));
      }
      fixture.mem()->write32(kKernargAddress, kKernargValue);
      init_completion_signal(fixture.mem(), kCompletionSignal);
      fixture.mem()->write64(kExceptionStatus, 0);

      uint32_t exception_count = 0;
      amdgpu::InterruptSubscription owner([&](uint32_t process_id, uint32_t event_id) {
        EXPECT_EQ(process_id, kProcessId);
        if (event_id == 0) { // Polling kernel completion has no KFD event ID.
          return;
        }
        EXPECT_EQ(event_id, kExceptionEvent);
        ++exception_count;
        fixture.mem()->write64(kExceptionStatus, 0);
      });
      amdgpu::ComputeQueueConfig queue{};
      queue.address_space = address_space;
      queue.interrupt_sink = owner.sink();
      queue.process_id = kProcessId;
      queue.queue_id = kQueueId;
      queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
      queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
      queue.read_ptr_va = test::AqlQueue::DEFAULT_READ_PTR_ADDR;
      queue.write_ptr_va = test::AqlQueue::DEFAULT_WRITE_PTR_ADDR;
      queue.doorbell_va = test::AqlQueue::DEFAULT_DOORBELL_ADDR;
      queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
      queue.exception_status_va = kExceptionStatus;
      queue.exception_event_id = kExceptionEvent;
      queue.exception_event_sink = owner.sink();
      fixture.cp()->register_queue(queue);
      auto packet = make_dispatch_packet(kernel, kCompletionSignal, 64, parallel_retry ? 32 : 64);
      packet.kernarg_address = reinterpret_cast<void *>(kKernargAddress);
      fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                                queue.ring_base_va);
      fixture.mem()->write64(queue.read_ptr_va, 0);
      fixture.mem()->write64(queue.write_ptr_va, 1);
      fixture.mem()->write64(queue.doorbell_va, 1);
      fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());
      for (uint32_t step = 0; step < 1000 && fixture.engine->step(); ++step) {
      }

      EXPECT_EQ(invalidations, invalidate ? 1u : 0u);
      EXPECT_TRUE(fixture.cu()->is_idle());
      EXPECT_EQ(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId), replace_root);
      EXPECT_EQ(completion_signal_value(fixture.mem(), kCompletionSignal), replace_root ? 1 : 0);
      EXPECT_EQ(exception_count, 0u);
      EXPECT_EQ(snapshot_faults, 0u);
      EXPECT_EQ(observed->preloaded_values.size(), replace_root ? 0u : 2u);
      if (replace_root) {
        continue;
      }
      if (observed->preloaded_values.size() != 2) {
        continue;
      }
      if (parallel_retry) {
        EXPECT_NE(observed->cu_ids[0], observed->cu_ids[1]);
      }
      if (scratch) {
        EXPECT_GT(allocations, 0u);
        EXPECT_NE(observed->scratch_bases[0], 0u);
        EXPECT_NE(observed->scratch_bases[0], observed->scratch_bases[1]);
      } else {
        EXPECT_EQ(observed->preloaded_values,
                  (std::vector<uint32_t>{kKernargValue, kKernargValue}));
      }
    }
  }
}

TEST(AqlDispatchTest, RevokedInFlightLoadAbortsTheQueue) {
  constexpr uint32_t kProcessId = 77;
  constexpr uint32_t kQueueId = 1;
  constexpr uint32_t kExceptionEvent = 19;
  constexpr uint64_t kDataAddress = 0x2000;
  constexpr uint64_t kCompletionSignal = 0x3000;
  constexpr uint64_t kExceptionStatus = 0x4000;
  constexpr uint32_t kLoadedValue = 0x12345678;

  class DeferredDataTranslator final : public amdgpu::AddressSpaceTranslator {
  public:
    amdgpu::VmTranslationResult translate(uint64_t address, size_t size,
                                          amdgpu::VmAccessKind access) const override {
      if (address == kDataAddress && access == amdgpu::VmAccessKind::Read && deferred) {
        ++deferred_reads;
        return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .translation = {}};
      }
      return identity_.translate(address, size, access);
    }

    bool deferred = true;
    mutable uint32_t deferred_reads = 0;

  private:
    amdgpu::IdentityAddressSpaceTranslator identity_;
  };

  class InitializeLoad final : public ExecutionPlugin {
  public:
    InitializeLoad() : ExecutionPlugin("initialize_revoked_load") {}

    void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
      wf.set_exec(1);
      wf.debug_write_sgpr(0, kDataAddress);
      wf.debug_write_sgpr(1, 0);
      wf.debug_write_vgpr(0, 0, 0);
    }
  };

  // The control completes the same deferred load. Invalidation must instead
  // notify the queue owner, without publishing a successful kernel completion.
  // The revoked snapshot's reporter must not run, so a memory-violation status
  // would wait forever for its VM fault event; the queue gets a wave abort.
  for (bool invalidate : {false, true}) {
    SCOPED_TRACE(invalidate);
    VmFixture fixture;
    ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5"));
    auto translator = std::make_shared<DeferredDataTranslator>();
    auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem());
    uint32_t snapshot_faults = 0;
    const auto address_space = fixture.soc_ptr->gpu_vm().register_address_space(
        kProcessId, translator, physical,
        [&](uint64_t, amdgpu::VmAccessKind) { ++snapshot_faults; });
    ASSERT_TRUE(address_space);

    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::make_unique<InitializeLoad>()));
    fixture.soc_ptr->set_plugin_group(group);

    constexpr auto load = cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                               {.saddr = 0, .vdst = 1, .vaddr = 0, .ioffset = 0});
    constexpr auto wait = cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0});
    const uint32_t code[] = {load[0], load[1], load[2], wait[0], 0xBFB00000u};
    const uint64_t kernel = fixture.write_kernel(0x1000, code, sizeof(code));
    fixture.mem()->write32(kDataAddress, kLoadedValue);
    init_completion_signal(fixture.mem(), kCompletionSignal);
    fixture.mem()->write64(kExceptionStatus, 0);

    uint32_t exception_count = 0;
    uint64_t exception_status = 0;
    amdgpu::InterruptSubscription owner([&](uint32_t process_id, uint32_t event_id) {
      EXPECT_EQ(process_id, kProcessId);
      if (event_id == 0) { // Polling kernel completion has no KFD event ID.
        return;
      }
      EXPECT_EQ(event_id, kExceptionEvent);
      ++exception_count;
      exception_status = fixture.mem()->read64(kExceptionStatus);
      // Model ROCr acknowledging the queue's exception signal.
      fixture.mem()->write64(kExceptionStatus, 0);
    });
    amdgpu::ComputeQueueConfig queue{};
    queue.address_space = address_space;
    queue.interrupt_sink = owner.sink();
    queue.process_id = kProcessId;
    queue.queue_id = kQueueId;
    queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
    queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
    queue.read_ptr_va = test::AqlQueue::DEFAULT_READ_PTR_ADDR;
    queue.write_ptr_va = test::AqlQueue::DEFAULT_WRITE_PTR_ADDR;
    queue.doorbell_va = test::AqlQueue::DEFAULT_DOORBELL_ADDR;
    queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
    queue.exception_status_va = kExceptionStatus;
    queue.exception_event_id = kExceptionEvent;
    queue.exception_event_sink = owner.sink();
    fixture.cp()->register_queue(queue);
    const auto packet = make_dispatch_packet(kernel, kCompletionSignal, 32, 32);
    fixture.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                              queue.ring_base_va);
    fixture.mem()->write64(queue.read_ptr_va, 0);
    fixture.mem()->write64(queue.write_ptr_va, 1);
    fixture.mem()->write64(queue.doorbell_va, 1);
    fixture.engine->schedule_event_now(fixture.cp()->doorbell_event());

    for (uint32_t step = 0; step < 100 && translator->deferred_reads == 0; ++step) {
      ASSERT_TRUE(fixture.engine->step());
    }
    ASSERT_GT(translator->deferred_reads, 0u);
    ASSERT_EQ(fixture.cu()->wf(0)->state(), amdgpu::WfState::VM_RETRY);
    ASSERT_EQ(completion_signal_value(fixture.mem(), kCompletionSignal), 1);
    ASSERT_EQ(exception_count, 0u);

    if (invalidate) {
      ASSERT_TRUE(fixture.soc_ptr->gpu_vm().invalidate(address_space));
    }
    translator->deferred = false;
    for (uint32_t step = 0; step < 1000 && fixture.engine->step(); ++step) {
    }

    EXPECT_TRUE(fixture.cu()->is_idle());
    EXPECT_EQ(fixture.cp()->queue_faulted_for_test(kQueueId, kProcessId), invalidate);
    EXPECT_EQ(completion_signal_value(fixture.mem(), kCompletionSignal), invalidate ? 1 : 0);
    EXPECT_EQ(exception_count, invalidate ? 1u : 0u);
    EXPECT_EQ(exception_status, invalidate ? KFD_EC_MASK(EC_QUEUE_WAVE_ABORT) : 0);
    EXPECT_EQ(snapshot_faults, 0u);
  }
}

TEST(AqlDispatchTest, ConcurrentRootReplacementPreservesAdmittedDispatchSnapshot) {
  using namespace std::chrono_literals;

  class InstructionGate final : public ExecutionPlugin {
  public:
    InstructionGate() : ExecutionPlugin("dispatch_vm_replacement_gate") {}

    void onAmdgpuBeforeExecuteInstruction(uint64_t, const Instruction &,
                                          amdgpu::Wavefront &) override {
      instruction_count_.fetch_add(1, std::memory_order_relaxed);
      std::unique_lock lock(mutex_);
      if (released_) {
        return;
      }
      ++entered_;
      changed_.notify_all();
      changed_.wait(lock, [this] { return released_; });
    }

    bool wait_for_entries(size_t count, std::chrono::milliseconds timeout) {
      std::unique_lock lock(mutex_);
      return changed_.wait_for(lock, timeout, [&] { return entered_ >= count; });
    }

    void release() {
      std::lock_guard lock(mutex_);
      released_ = true;
      changed_.notify_all();
    }

    uint64_t instruction_count() const {
      return instruction_count_.load(std::memory_order_relaxed);
    }

  private:
    std::atomic<uint64_t> instruction_count_{0};
    std::mutex mutex_;
    std::condition_variable changed_;
    size_t entered_ = 0;
    bool released_ = false;
  };

  constexpr uint32_t kProcessId = 77;
  constexpr uint64_t kKernelObject = 0x1000;
  constexpr size_t kNopCount = 2048;
  constexpr uint32_t kCdna5Endpgm = 0xBFB00000u;
  VmFixture fixture;
  ASSERT_NO_FATAL_FAILURE(fixture.initialize("cdna5", /*num_cus=*/2, /*num_wf_slots=*/1));
  fixture.soc_ptr->set_dispatch_threads(2);
  ASSERT_EQ(fixture.cp()->dispatch_threads(), 2u);

  auto original_memory = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fixture.mem());
  const amdgpu::AddressSpaceHandle address_space = fixture.soc_ptr->gpu_vm().register_translated(
      kProcessId, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), original_memory);
  ASSERT_TRUE(address_space);

  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  auto plugin = std::make_unique<InstructionGate>();
  InstructionGate *gate = plugin.get();
  ASSERT_TRUE(group->add(std::move(plugin)));
  fixture.soc_ptr->set_plugin_group(group);

  std::vector<uint32_t> code(kNopCount, SOPP_S_NOP);
  code.push_back(kCdna5Endpgm);
  const uint64_t kernel =
      fixture.write_kernel(kKernelObject, code.data(), code.size() * sizeof(uint32_t));
  test::AqlQueue queue(fixture.mem(), fixture.cp(), test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/false,
                       /*queue_id=*/1, address_space, kProcessId);
  queue.dispatch(kernel, /*grid_size=*/64, /*workgroup_size=*/32);

  ASSERT_TRUE(fixture.engine->step()); // Admit both workgroups and schedule the pool batch.
  auto execution = std::async(std::launch::async, [&] { return fixture.engine->step(); });
  const bool both_waves_entered = gate->wait_for_entries(2, 2s);
  if (!both_waves_entered) {
    gate->release();
    (void)execution.get();
    FAIL() << "both pool workers did not reach instruction execution";
  }

  const uint64_t second_instruction =
      kernel + sizeof(rocjitsu::amdhsa::kernel_descriptor_t) + sizeof(uint32_t);
  auto replacement_a = std::make_shared<amdgpu::GpuMemory>("replacement_a");
  auto replacement_b = std::make_shared<amdgpu::GpuMemory>("replacement_b");
  replacement_a->write32(second_instruction, kCdna5Endpgm);
  replacement_b->write32(second_instruction, kCdna5Endpgm);
  auto access_a = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*replacement_a);
  auto access_b = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*replacement_b);
  auto translator = std::make_shared<amdgpu::IdentityAddressSpaceTranslator>();

  std::atomic<bool> stop_replacing{false};
  std::atomic<uint64_t> replacements{0};
  auto replacement = std::async(std::launch::async, [&] {
    bool all_succeeded = true;
    bool select_a = false;
    do {
      select_a = !select_a;
      all_succeeded &= fixture.soc_ptr->gpu_vm().replace_translated(address_space, translator,
                                                                    select_a ? access_a : access_b);
      replacements.fetch_add(1, std::memory_order_release);
    } while (!stop_replacing.load(std::memory_order_acquire));
    return all_succeeded;
  });

  const auto replacement_deadline = std::chrono::steady_clock::now() + 2s;
  while (replacements.load(std::memory_order_acquire) < 16 &&
         std::chrono::steady_clock::now() < replacement_deadline) {
    std::this_thread::yield();
  }
  const bool replacement_started = replacements.load(std::memory_order_acquire) >= 16;

  gate->release();
  const bool first_quantum_ran = execution.get();
  fixture.engine->run();
  stop_replacing.store(true, std::memory_order_release);
  const bool replacements_succeeded = replacement.get();

  ASSERT_TRUE(replacement_started);
  EXPECT_TRUE(replacements_succeeded);
  EXPECT_TRUE(first_quantum_ran);
  EXPECT_EQ(gate->instruction_count(), 2 * code.size());
  EXPECT_TRUE(fixture.cu(0)->is_idle());
  EXPECT_TRUE(fixture.cu(1)->is_idle());
}

TEST(RdnaDispatchTest, Gfx1250DoesNotEnableWgpMode) {
  const uint32_t code[] = {SOPP_S_ENDPGM};
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 128 * 1024,
                               /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64, 64);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

TEST(RdnaDispatchTest, LegacySpiQueueRejectsWgpMode) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2));
  amdgpu::DispatchEntry entry{};
  entry.wgp_mode = true;

  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(f.se()->spi().enqueue_wg(0, 0, &entry, diagnostic.emitter()).failed());
  EXPECT_EQ(diagnostic.message(), "legacy SPI queue path does not support WGP-mode workgroups");
  EXPECT_FALSE(f.se()->spi().has_pending());
  EXPECT_TRUE(f.cu(0)->is_idle());
  EXPECT_TRUE(f.cu(1)->is_idle());
}

TEST(RdnaDispatchTest, CuModeRejectsLdsRequestAboveOneCu) {
  const uint32_t code[] = {SOPP_S_ENDPGM};
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 64 * 1024 + 1,
                               /*wgp_mode=*/false);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64, 64);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

TEST(RdnaDispatchTest, WgpModeRejectsLdsRequestAboveSiblingPair) {
  const uint32_t code[] = {SOPP_S_ENDPGM};
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 2, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 128 * 1024 + 1,
                               /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64, 64);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

TEST(RdnaDispatchTest, WgpModeRequiresConfiguredSiblingCuPair) {
  const uint32_t code[] = {SOPP_S_ENDPGM};
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 1, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), 104, 64, 2, 0,
                               /*wgp_mode=*/true);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch(ko, 64, 64);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

TEST(RdnaDispatchTest, PackedTidHonorsRequestedComponents) {
  for (const std::string &arch :
       {std::string("rdna3"), std::string("rdna3_5"), std::string("rdna4")}) {
    for (uint32_t component_count = 0; component_count <= 2; ++component_count) {
      SCOPED_TRACE(arch + " component_count=" + std::to_string(component_count));
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch, 1, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
      util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(f.cu()->arch());
      ASSERT_TRUE(maybe_endpgm.succeeded());
      const uint32_t code[] = {maybe_endpgm.value()};
      auto *snap = f.capture_halts();
      uint64_t ko =
          f.write_kernel(0x1000, code, sizeof(code), 104, 32, 2, 0, false, component_count);

      test::AqlQueue queue(f.mem(), f.cp());
      hsa_kernel_dispatch_packet_t pkt{};
      pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      pkt.setup = 3;
      pkt.workgroup_size_x = 8;
      pkt.workgroup_size_y = 4;
      pkt.workgroup_size_z = 2;
      pkt.grid_size_x = 8;
      pkt.grid_size_y = 4;
      pkt.grid_size_z = 2;
      pkt.kernel_object = ko;
      queue.submit(pkt);
      step_until_halted(*f.engine, {f.cu()});

      ASSERT_EQ(snap->snapshots().size(), 2u);
      const auto *wf0 = snap->by_wf_id(0);
      const auto *wf1 = snap->by_wf_id(1);
      ASSERT_NE(wf0, nullptr);
      ASSERT_NE(wf1, nullptr);
      EXPECT_EQ(wf0->vgpr(0, 0), amdgpu::pack_workitem_id({0, 0, 0}, component_count));
      EXPECT_EQ(wf0->vgpr(0, 9), amdgpu::pack_workitem_id({1, 1, 0}, component_count));
      EXPECT_EQ(wf1->vgpr(0, 8), amdgpu::pack_workitem_id({0, 1, 1}, component_count));
      EXPECT_EQ(wf1->vgpr(0, 31), amdgpu::pack_workitem_id({7, 3, 1}, component_count));
    }
  }
}

TEST(RdnaDispatchTest, PackedTidAcrossRowsAndInactiveTail) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 1, 10, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  const auto endpgm = build_s_endpgm(f.cu()->arch());
  ASSERT_TRUE(endpgm.succeeded());
  const uint32_t code[] = {endpgm.value()};
  auto *snap = f.capture_halts();
  test::AqlQueue queue(f.mem(), f.cp());
  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 3;
  pkt.workgroup_size_x = pkt.grid_size_x = 19;
  pkt.workgroup_size_y = pkt.grid_size_y = 2;
  pkt.workgroup_size_z = pkt.grid_size_z = 2;
  pkt.kernel_object = f.write_kernel(0x1000, code, sizeof(code), 104, 32, 2, 0, false, 2);
  queue.submit(pkt);
  step_until_halted(*f.engine, {f.cu()});

  ASSERT_EQ(snap->snapshots().size(), 3u);
  for (uint32_t w = 0; w < 3; ++w) {
    const auto *wf = snap->by_wf_id(w);
    ASSERT_NE(wf, nullptr);
    EXPECT_EQ(wf->exec, w == 2 ? 0xfffu : UINT32_MAX);
    for (uint32_t lane = 0; lane < 32; ++lane) {
      const uint32_t flat = w * 32 + lane;
      EXPECT_EQ(wf->vgpr(0, lane),
                amdgpu::pack_workitem_id({flat % 19, flat / 19 % 2, flat / 38}, 2));
    }
  }
}

TEST(CdnaDispatchTest, Wave64PackedTidHonorsRequestedComponents) {
  const uint32_t code[] = {SOPP_S_ENDPGM};

  for (std::string_view arch : {"cdna2", "cdna3", "cdna4"}) {
    for (uint32_t component_count = 0; component_count <= 2; ++component_count) {
      SCOPED_TRACE(::testing::Message() << arch << " component_count=" << component_count);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize(arch));
      auto *snap = f.capture_halts();
      ASSERT_TRUE(f.cp()->packed_tid());
      uint64_t ko =
          f.write_kernel(0x1000, code, sizeof(code), 104, 256, 2, 0, false, component_count);

      test::AqlQueue queue(f.mem(), f.cp());
      hsa_kernel_dispatch_packet_t pkt{};
      pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      pkt.setup = 3;
      pkt.workgroup_size_x = 8;
      pkt.workgroup_size_y = 4;
      pkt.workgroup_size_z = 2;
      pkt.grid_size_x = 8;
      pkt.grid_size_y = 4;
      pkt.grid_size_z = 2;
      pkt.kernel_object = ko;
      queue.submit(pkt);
      step_until_halted(*f.engine, {f.cu()});

      ASSERT_EQ(snap->snapshots().size(), 1u);
      const auto *wf = &snap->snapshots().front();
      EXPECT_EQ(wf->wf_size, 64u);
      EXPECT_EQ(wf->vgpr(0, 40), amdgpu::pack_workitem_id({0, 1, 1}, component_count));
      EXPECT_EQ(wf->vgpr(0, 63), amdgpu::pack_workitem_id({7, 3, 1}, component_count));
    }
  }
}

TEST(CdnaDispatchTest, Wave64MasksMultidimensionalGridTailAcrossLane32) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3"));
  auto *snap = f.capture_halts();
  const uint32_t code[] = {SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  test::AqlQueue queue(f.mem(), f.cp());
  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 2;
  pkt.workgroup_size_x = 8;
  pkt.workgroup_size_y = 6;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = 5;
  pkt.grid_size_y = 5;
  pkt.grid_size_z = 1;
  pkt.kernel_object = ko;
  queue.submit(pkt);
  step_until_halted(*f.engine, {f.cu()});

  ASSERT_EQ(snap->snapshots().size(), 1u);
  const auto *wf = &snap->snapshots().front();
  EXPECT_EQ(wf->wf_size, 64u);
  // Five active X lanes in each of five Y rows. The final active row starts
  // at lane 32; lanes 40-47 are past grid_size_y, and lanes 48-63 map beyond
  // workgroup_size_z.
  EXPECT_EQ(wf->exec, 0x0000'001F'1F1F'1F1FULL);
}

TEST(CdnaDispatchTest, Cdna1UnpackedTidHonorsRequestedComponents) {
  const uint32_t code[] = {SOPP_S_ENDPGM};

  for (uint32_t component_count = 0; component_count <= 2; ++component_count) {
    SCOPED_TRACE("component_count=" + std::to_string(component_count));
    VmFixture f;
    ASSERT_NO_FATAL_FAILURE(f.initialize("cdna1"));
    auto *snap = f.capture_halts();
    ASSERT_FALSE(f.cp()->packed_tid());
    uint64_t ko =
        f.write_kernel(0x1000, code, sizeof(code), 104, 256, 2, 0, false, component_count);

    test::AqlQueue queue(f.mem(), f.cp());
    hsa_kernel_dispatch_packet_t pkt{};
    pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    pkt.setup = 3;
    pkt.workgroup_size_x = 8;
    pkt.workgroup_size_y = 4;
    pkt.workgroup_size_z = 2;
    pkt.grid_size_x = 8;
    pkt.grid_size_y = 4;
    pkt.grid_size_z = 2;
    pkt.kernel_object = ko;
    queue.submit(pkt);
    step_until_halted(*f.engine, {f.cu()});

    ASSERT_EQ(snap->snapshots().size(), 1u);
    const auto *wf = &snap->snapshots().front();
    EXPECT_EQ(wf->wf_size, 64u);
    EXPECT_EQ(wf->vgpr(0, 63), 7u);
    EXPECT_EQ(wf->vgpr(1, 63), component_count >= 1 ? 3u : 0u);
    EXPECT_EQ(wf->vgpr(2, 63), component_count >= 2 ? 1u : 0u);
  }
}

TEST(AqlDispatchTest, LiveDispatchRetainsItsPacketUntilCompletionAtWrappedIndices) {
  for (const bool replace_ring : {false, true}) {
    SCOPED_TRACE(replace_ring);
    for (const uint64_t index : {uint64_t{0}, uint64_t{63}, (uint64_t{1} << 32) + 63}) {
      SCOPED_TRACE(index);
      VmFixture f;
      ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", 1));
      std::vector<uint32_t> code(256, SOPP_S_NOP);
      code.push_back(SOPP_S_ENDPGM);
      const uint64_t kernel = f.write_kernel(0x1000, code.data(), code.size() * sizeof(uint32_t));
      test::AqlQueue queue(f.mem(), f.cp());
      const uint64_t address =
          test::AqlQueue::DEFAULT_RING_ADDR +
          (index % (test::AqlQueue::DEFAULT_RING_SIZE / amdgpu::kAqlPacketBytes)) *
              amdgpu::kAqlPacketBytes;
      const auto packet = make_dispatch_packet(kernel, 0);
      f.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet), address);
      f.mem()->write64(test::AqlQueue::DEFAULT_READ_PTR_ADDR, index);
      f.mem()->write64(test::AqlQueue::DEFAULT_WRITE_PTR_ADDR, index + 1);
      f.mem()->write64(test::AqlQueue::DEFAULT_DOORBELL_ADDR, index + 1);
      f.engine->schedule_event_now(f.cp()->doorbell_event());
      for (unsigned step = 0; step < 100 && f.cp()->dispatched_workgroups() == 0; ++step) {
        ASSERT_TRUE(f.engine->step());
      }
      ASSERT_EQ(f.cp()->dispatched_workgroups(), 1u);
      EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), index);
      bool resident = false;
      for (uint32_t slot = 0; slot < f.cu()->num_wf_slots(); ++slot) {
        auto *wave = f.cu()->wf(slot);
        if (!wave || wave->is_halted()) {
          continue;
        }
        resident = true;
        EXPECT_EQ(wave->queue_packet_id(),
                  index % (test::AqlQueue::DEFAULT_RING_SIZE / amdgpu::kAqlPacketBytes));
      }
      EXPECT_TRUE(resident);
      EXPECT_EQ(f.mem()->read32(address) & 0xFFu, HSA_PACKET_TYPE_KERNEL_DISPATCH);
      constexpr uint64_t replacement = 0xF0100000;
      constexpr uint32_t replacement_size = 2048;
      const uint64_t replacement_slot =
          replacement +
          (index % (replacement_size / amdgpu::kAqlPacketBytes)) * amdgpu::kAqlPacketBytes;
      if (replace_ring) {
        f.mem()->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                            replacement_slot);
        // A resident dispatch still owns its admitted ring backing. Scheduling
        // updates remain valid, but neither a base nor a size change may detach it.
        EXPECT_FALSE(f.cp()->update_queue(1, 0, replacement, replacement_size, 100));
        EXPECT_FALSE(
            f.cp()->update_queue(1, 0, test::AqlQueue::DEFAULT_RING_ADDR, replacement_size, 100));
        EXPECT_TRUE(f.cp()->update_queue(1, 0, test::AqlQueue::DEFAULT_RING_ADDR,
                                         test::AqlQueue::DEFAULT_RING_SIZE, 0));
        ASSERT_TRUE(f.cp()->update_queue(1, 0, test::AqlQueue::DEFAULT_RING_ADDR,
                                         test::AqlQueue::DEFAULT_RING_SIZE, 100));
      }
      f.engine->run();
      if (replace_ring) {
        EXPECT_EQ(f.mem()->read32(replacement_slot) & 0xFFu, HSA_PACKET_TYPE_KERNEL_DISPATCH);
      }
      EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), index + 1);
      EXPECT_EQ(f.mem()->read32(address) & 0xFFu, HSA_PACKET_TYPE_INVALID);
      if (replace_ring) {
        ASSERT_TRUE(f.cp()->update_queue(1, 0, replacement, replacement_size, 0));
        // Once retirement permits replacement, the old VA can be reused. A
        // subsequent CP pass must never revisit and invalidate its new occupant.
        constexpr uint32_t sentinel = 0xCAFEBABE;
        f.mem()->write32(address, sentinel);
        f.engine->run();
        EXPECT_EQ(f.mem()->read32(address), sentinel);
      }
    }
  }
}

TEST(AqlDispatchTest, HeaderClearBarrierUnblocksPriorPollingKernelBeforeLaterDispatch) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna4", /*num_cus=*/2));
  f.cp()->set_dispatch_threads(2);

  const uint32_t waiter_code[] = {
      0xC0060080u,
      0x00000008u, // s_load_dwordx2 s[2:3], s[0:1], 8
      0xBF8C0000u, // s_waitcnt 0
      0xBF128002u, // s_cmp_eq_u64 s[2:3], 0
      0xBF84FFFBu, // s_cbranch_scc0 -5
      SOPP_S_ENDPGM,
  };
  const uint32_t later_code[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  const uint64_t waiter = f.write_kernel(0x1000, waiter_code, sizeof(waiter_code));
  const uint64_t later = f.write_kernel(0x2000, later_code, sizeof(later_code));

  constexpr uint64_t barrier_signal = 0xF0022000;
  constexpr uint64_t waiter_signal = 0xF0022100;
  constexpr uint64_t later_signal = 0xF0022200;
  init_completion_signal(f.mem(), barrier_signal);
  init_completion_signal(f.mem(), waiter_signal);
  init_completion_signal(f.mem(), later_signal);

  auto waiter_packet = make_dispatch_packet(waiter, waiter_signal);
  waiter_packet.kernarg_address = reinterpret_cast<void *>(barrier_signal);
  hsa_kernel_dispatch_packet_t barrier{};
  barrier.header = HSA_PACKET_TYPE_BARRIER_AND;
  barrier.completion_signal.handle = barrier_signal;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(waiter_packet);
  queue.submit(barrier);
  queue.submit(make_dispatch_packet(later, later_signal));
  f.engine->run();

  EXPECT_EQ(completion_signal_value(f.mem(), barrier_signal), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), waiter_signal), 0);
  EXPECT_EQ(completion_signal_value(f.mem(), later_signal), 0);
}

TEST(ClusterDispatchTest, RejectsClusterThatCannotFitWithoutSpinning) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 1));

  const uint32_t code[] = {0xBFB00000u}; // s_endpgm
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch_clustered(ko, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u)
      << "a faulted dispatch retains its packet until queue teardown";
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
  EXPECT_FALSE(f.cu()->has_active_wfs());
  EXPECT_TRUE(f.cp()
                  ->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                        /*mcast_mask=*/0x3)
                  .empty());
}

TEST(ClusterDispatchTest, AccountsForPerWorkgroupLdsAlignmentWhenPlanningCluster) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", 1, 3, /*lds_size_kb=*/4));

  const uint32_t code[] = {0xBFB00000u}; // s_endpgm
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch_clustered(ko, /*cluster_count_x=*/1, /*cluster_size_x=*/3,
                           /*workgroup_size_x=*/32, /*kernarg_addr=*/0,
                           /*group_segment_size=*/1025);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u)
      << "a faulted dispatch retains its packet until queue teardown";
  EXPECT_EQ(f.cp()->dispatched_count(), 1u);
  EXPECT_FALSE(f.cu()->has_active_wfs());
}

TEST(ClusterDispatchTest, ParallelCdna5RetiresClusterAfterWorkersRejoin) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", /*num_cus=*/2, /*num_wf_slots=*/1,
                                       /*lds_size_kb=*/64,
                                       /*sgprs_per_wf=*/128));
  f.cp()->set_dispatch_threads(2);

  const uint32_t code[] = {0xBFB00000u}; // s_endpgm
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/128);
  test::AqlQueue queue(f.mem(), f.cp());
  queue.dispatch_clustered(ko, /*cluster_count_x=*/1, /*cluster_size_x=*/2,
                           /*workgroup_size_x=*/32);

  f.engine->run();
  EXPECT_FALSE(f.cu(0)->has_active_wfs());
  EXPECT_FALSE(f.cu(1)->has_active_wfs());
  EXPECT_TRUE(f.cp()
                  ->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                        /*mcast_mask=*/0x3)
                  .empty());
}

TEST(ClusterDispatchTest, CuMaskRestrictsEveryClusterWorkgroup) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna5", /*num_cus=*/4, /*num_wf_slots=*/1,
                                       /*lds_size_kb=*/64,
                                       /*sgprs_per_wf=*/128));
  const uint32_t code[] = {0xBFB00000u}; // s_endpgm
  const uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/128);
  constexpr uint64_t signal = 0x7000;
  f.mem()->write64(signal + 8, 1);
  test::AqlQueue queue(f.mem(), f.cp());
  amdgpu::QueueCuSelection selected(std::in_place);
  selected->push_back(f.cu(1));
  selected->push_back(f.cu(3));
  f.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, selected);

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 32;
  ext.workgroup_size_y = ext.workgroup_size_z = 1;
  ext.cluster_count_x = 3;
  ext.cluster_count_y = ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = ext.cluster_size_z = 1;
  ext.kernel_object = ko;
  ext.completion_signal.handle = signal;
  queue.submit(ext);

  f.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0,
                                 amdgpu::QueueCuSelection(std::in_place));
  (void)f.engine->step();
  EXPECT_EQ(f.mem()->read64(signal + 8), 1u);
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_workgroups(), 0u);
  f.cp()->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, selected);

  f.engine->run();
  EXPECT_EQ(f.mem()->read64(signal + 8), 0u);
  EXPECT_EQ(f.cp()->dispatched_workgroups(), 6u);
  for (uint32_t cu = 0; cu < 4; ++cu) {
    EXPECT_FALSE(f.cu(cu)->has_active_wfs());
    EXPECT_EQ(f.cu(cu)->cycle_count() > 0, cu == 1 || cu == 3) << "CU=" << cu;
  }
  EXPECT_TRUE(f.cp()
                  ->cluster_lds_targets(/*dispatch_id=*/1, /*wg_id=*/0,
                                        /*mcast_mask=*/0x3)
                  .empty());
}

TEST(ClusterDispatchTest, ReclaimsLdsBetweenClusterWaves) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 2, 1, /*lds_size_kb=*/1));

  const uint32_t code[] = {SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));
  constexpr uint64_t kSignal = 0x7000;
  constexpr uint32_t kSignalValueOffset = 8;
  f.mem()->write64(kSignal + kSignalValueOffset, 1);

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 32;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = 2;
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = 1;
  ext.cluster_size_z = 1;
  ext.group_segment_size = 769;
  ext.kernel_object = ko;
  ext.completion_signal.handle = kSignal;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(ext);

  f.engine->run();
  EXPECT_EQ(f.mem()->read64(kSignal + kSignalValueOffset), 0u);
  EXPECT_FALSE(f.cu(0)->has_active_wfs());
  EXPECT_FALSE(f.cu(1)->has_active_wfs());
}

TEST(ClusterDispatchTest, Rdna4ExtendedDispatchKeepsOrdinaryTtmpWorkgroupIds) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("rdna4", 1, 8, /*lds_size_kb=*/64, /*sgprs_per_wf=*/128));
  auto *snap = f.capture_halts();

  util::FailureOr<uint32_t> maybe_nop = build_s_nop(0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(maybe_nop.succeeded());
  util::FailureOr<uint32_t> maybe_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(maybe_endpgm.succeeded());
  const uint32_t code[] = {maybe_nop.value(), maybe_endpgm.value()};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code), /*sgprs=*/128);

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 3;
  ext.workgroup_size_x = 32;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = 1;
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = 2;
  ext.cluster_size_z = 2;
  ext.kernel_object = ko;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(ext);
  step_until_halted(*f.engine, {f.cu()});

  ASSERT_EQ(snap->snapshots().size(), 8u);
  std::array<bool, 8> seen{};
  for (const auto &wf : snap->snapshots()) {
    const uint32_t workgroup_id = wf.wg_id;
    ASSERT_LT(workgroup_id, seen.size());
    seen[workgroup_id] = true;

    const uint32_t workgroup_x = workgroup_id % 2;
    const uint32_t workgroup_y = (workgroup_id / 2) % 2;
    const uint32_t workgroup_z = workgroup_id / 4;
    EXPECT_EQ(wf.ttmp(6), 0u);
    EXPECT_EQ(wf.ttmp(7), (workgroup_z << 16) | workgroup_y);
    EXPECT_EQ(wf.ttmp(9), workgroup_x);
  }
  for (bool was_seen : seen) {
    EXPECT_TRUE(was_seen);
  }
}

TEST(ClusterDispatchTest, RejectsExtKernelDispatchWithZeroClusterShape) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 8));

  const uint32_t code[] = {SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 32;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = 0;
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = 1;
  ext.cluster_size_z = 1;
  ext.kernel_object = ko;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(ext);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

TEST(ClusterDispatchTest, RejectsExtKernelDispatchGridOverflow) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize("cdna3", 1, 8));

  const uint32_t code[] = {SOPP_S_ENDPGM};
  uint64_t ko = f.write_kernel(0x1000, code, sizeof(code));

  amdgpu::AmdExtKernelDispatchPacket ext{};
  ext.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  ext.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  ext.setup = 1;
  ext.workgroup_size_x = 64;
  ext.workgroup_size_y = 1;
  ext.workgroup_size_z = 1;
  ext.cluster_count_x = std::numeric_limits<uint32_t>::max();
  ext.cluster_count_y = 1;
  ext.cluster_count_z = 1;
  ext.cluster_size_x = 2;
  ext.cluster_size_y = 1;
  ext.cluster_size_z = 1;
  ext.kernel_object = ko;

  test::AqlQueue queue(f.mem(), f.cp());
  queue.submit(ext);

  (void)f.engine->step();
  EXPECT_TRUE(f.cp()->queue_faulted_for_test(1, 0));
  EXPECT_EQ(f.mem()->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), 0u);
  EXPECT_EQ(f.cp()->dispatched_count(), 0u);
}

} // namespace
