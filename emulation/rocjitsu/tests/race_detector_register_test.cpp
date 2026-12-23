// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "execution_plugin_test_util.h"
#include "rocjitsu/isa/arch/amdgpu/async_mma_policy.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna2/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3_5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;
using namespace rocjitsu::plugins::race_detector;
using namespace rocjitsu::test::execution_plugin;

struct Report {
  std::map<std::string, std::string> fields;
  std::string trace;
};

std::vector<Report> reports(const std::string &output) {
  std::vector<Report> result;
  for (size_t pos = 0; (pos = output.find("RACE ", pos)) != std::string::npos;) {
    const auto newline = output.find('\n', pos);
    const auto end = output.find("END_RACE\n", newline);
    EXPECT_NE(end, std::string::npos) << output;
    if (end == std::string::npos) {
      break;
    }
    Report report;
    std::istringstream header(output.substr(pos + 5, newline - pos - 5));
    for (std::string field; header >> field;) {
      const auto equals = field.find('=');
      EXPECT_NE(equals, std::string::npos) << field;
      report.fields.emplace(field.substr(0, equals), field.substr(equals + 1));
    }
    report.trace = output.substr(newline + 1, end - newline - 1);
    result.push_back(std::move(report));
    pos = end + 9;
  }
  return result;
}

class DispatchProbe final : public ExecutionPlugin {
public:
  DispatchProbe() : ExecutionPlugin("dispatch_probe") {}
  void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t, uint32_t, uint32_t,
                                   std::span<Wavefront *> waves) override {
    if (dispatch) {
      dispatch(waves);
    }
  }
  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &, Wavefront &) override {
    if (before) {
      before(pc);
    }
  }
  std::function<void(uint64_t)> before;
  std::function<void(std::span<Wavefront *>)> dispatch;
};

class DiagnosticHarness {
public:
  PluginFixture fixture;
  StringSink *sink = nullptr;
  DispatchProbe *probe = nullptr;
  void initialize(std::string_view arch = "cdna4") {
    ASSERT_NO_FATAL_FAILURE(
        fixture.initialize(2, arch, arch == "cdna4" ? 64 : 32, arch == "cdna4" ? 104 : 128));
    PluginSinkConfig sinks;
    sink = &sinks.emplace<StringSink>();
    fixture.plugin_group_ = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    ASSERT_TRUE(fixture.plugin_group_->add(std::make_unique<RaceDetectorPlugin>()));
    auto setup = std::make_unique<DispatchProbe>();
    probe = setup.get();
    ASSERT_TRUE(fixture.plugin_group_->add(std::move(setup)));
    fixture.soc->set_plugin_group(fixture.plugin_group_);
    fixture.plugin_group_->onInit();
  }

  void run(const std::vector<uint32_t> &code, uint32_t grid = 64, uint32_t workgroup = 64,
           uint32_t lds_bytes = 0) {
    const auto kernel = fixture.write_kernel(0x1000, code.data(), code.size(), 12, lds_bytes);
    test::AqlQueue queue(fixture.mem, fixture.cp());
    queue.dispatch(kernel, grid, workgroup);
    fixture.run_until_idle();
    ASSERT_TRUE(fixture.cu()->is_idle());
  }
};

class Program {
public:
  static constexpr uint64_t kEntry = 0x1000 + sizeof(amdhsa::kernel_descriptor_t);
  std::vector<uint32_t> words;

  uint64_t emit(std::span<const uint32_t> instruction) {
    const uint64_t pc = kEntry + words.size() * sizeof(uint32_t);
    words.insert(words.end(), instruction.begin(), instruction.end());
    return pc;
  }
  void exec(uint8_t mask) {
    emit(cdna4::build_sop1(cdna4::kSMovB64Sop1,
                           {.ssrc0 = static_cast<uint8_t>(128 + mask), .sdst = 126}));
  }
  void setup() {
    exec(4);
    emit(cdna4::build_sop1(cdna4::kSMovB32Sop1, {.ssrc0 = 255, .sdst = 0}));
    emit(std::array{0x2000u});
    emit(cdna4::build_sop1(cdna4::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 1}));
    emit(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 0, .vdst = 0}));
    emit(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 128, .vdst = 1}));
  }
  uint64_t global_load(uint8_t destination = 4) {
    return emit(cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                  {.seg = 2, .addr = 0, .saddr = 0x7f, .vdst = destination}));
  }
  uint64_t vector_read(uint8_t destination = 8) {
    return emit(cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 260, .vdst = destination}));
  }
  void end() { emit(cdna4::build_sopp(cdna4::kSEndpgmSopp)); }
};

TEST(RegisterHazardPluginTest, MfmaBroadcastChecksOnlySourceLanesReadByTheInstruction) {
  for (uint32_t lane : {8u, 40u}) {
    for (bool broadcast : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(std::format("lane={} broadcast={} waited={}", lane, broadcast, waited));
        Program program;
        const auto producer = program.emit(cdna4::build_flat(
            cdna4::kFlatLoadDwordFlat, {.seg = 2, .addr = 4, .saddr = 0x7f, .vdst = 16}));
        if (waited) {
          program.emit(cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0x0f70}));
        }
        // Only the load is masked; the MFMA executes with full EXEC.
        program.emit(cdna4::build_sop1(cdna4::kSMovB64Sop1, {.ssrc0 = 193, .sdst = 126}));
        const auto consumer = program.emit(
            cdna4::build_vop3p_mfma(cdna4::kVMfmaF324x4x116bF32Vop3pMfma,
                                    {.vdst = 64,
                                     .src0 = 256,
                                     .src1 = 272,
                                     .src2 = 128,
                                     .blgp = static_cast<uint8_t>(broadcast ? 4 : 0)}));
        program.emit(cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0x0f70}));
        program.end();

        DiagnosticHarness h;
        ASSERT_NO_FATAL_FAILURE(h.initialize());
        h.fixture.mem->write32(0x2000, std::bit_cast<uint32_t>(1.0f));
        h.probe->dispatch = [lane](std::span<Wavefront *> waves) {
          ASSERT_EQ(waves.size(), 1u);
          auto &wave = *waves.front();
          wave.set_exec(uint64_t{1} << lane);
          const RegisterAccess registers(wave);
          const auto base = wave.vgpr_alloc().base;
          for (uint32_t input_lane = 0; input_lane < wave.wf_size(); ++input_lane) {
            registers.write_vgpr(base, input_lane, std::bit_cast<uint32_t>(1.0f));
            registers.write_vgpr(base + 16, input_lane, std::bit_cast<uint32_t>(1.0f));
            registers.write_vgpr(base + 4, input_lane, 0x2000);
            registers.write_vgpr(base + 5, input_lane, 0);
          }
        };
        ASSERT_NO_FATAL_FAILURE(h.run(program.words));
        const auto output = reports(h.sink->str());
        // With BLGP=4, the MFMA reads B only from lanes 0-15.
        const bool hazard = !waited && (!broadcast || lane < 16);
        ASSERT_EQ(output.size(), hazard ? 1u : 0u) << h.sink->str();
        EXPECT_EQ(h.fixture.cu()->memory_wait_diagnostic_count(), hazard ? 1u : 0u);
        if (hazard) {
          const auto &fields = output.front().fields;
          EXPECT_EQ(fields.at("checker"), "core");
          EXPECT_EQ(fields.at("producer_pc"), std::format("{:#x}", producer));
          EXPECT_EQ(fields.at("consumer_pc"), std::format("{:#x}", consumer));
          EXPECT_EQ(fields.at("access"), "read");
          EXPECT_EQ(fields.at("type"), "VGPR");
          EXPECT_EQ(fields.at("reg"), "16");
          EXPECT_EQ(fields.at("lanes"), std::format("{:#x}", uint64_t{1} << lane));
          EXPECT_EQ(fields.at("counter"), "vmcnt");
          EXPECT_EQ(fields.at("required_wait"), "0");
        }
      }
    }
  }
}

class Gfx1250RegisterCapacityTest : public ::testing::Test {
protected:
  static constexpr int kCapacity = 63;
  static constexpr uint64_t kGlobalAddress = 0x8000;
  static constexpr uint64_t kSharedBase = 0x100000000;
  DiagnosticHarness harness;
  Program program;
  virtual bool legacy() const { return false; }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(harness.initialize(legacy() ? "cdna4" : "cdna5"));
    harness.fixture.mem->write32(kGlobalAddress, 0x12345678);
    harness.probe->dispatch = [&](std::span<Wavefront *> waves) {
      for (auto *wave : waves) {
        wave->set_exec(1);
        wave->set_apertures(kSharedBase, kSharedBase + 0xffff, 0, 0, true);
        auto *cu = harness.fixture.cu();
        for (uint32_t lane = 0; lane < 2; ++lane) {
          for (const auto &[reg, address] :
               {std::pair{16u, kGlobalAddress}, std::pair{18u, kSharedBase + 128},
                std::pair{20u, lane ? kSharedBase + 128 : kGlobalAddress}}) {
            cu->write_vgpr(wave->vgpr_alloc().base + reg, lane, uint32_t(address));
            cu->write_vgpr(wave->vgpr_alloc().base + reg + 1, lane, uint32_t(address >> 32));
          }
          cu->write_vgpr(wave->vgpr_alloc().base + 22, lane, 0);
          cu->write_vgpr(wave->vgpr_alloc().base + 24, lane, 0);
        }
        const uint32_t resource = wave->sgpr_alloc().base + 8;
        cu->write_sgpr(resource, kGlobalAddress);
        cu->write_sgpr(resource + 1, 0);
        cu->write_sgpr(resource + 2, 64);
        cu->write_sgpr(resource + 3, 0);
      }
    };
  }

  void exec(uint64_t mask) {
    if (legacy()) {
      program.emit(
          cdna4::build_sop1(cdna4::kSMovB64Sop1, {.ssrc0 = uint8_t(128 + mask), .sdst = 126}));
    } else {
      program.emit(
          cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = uint8_t(128 + mask), .sdst = 126}));
    }
  }

  void vmem_load(uint32_t vgpr, uint64_t mask = 1) {
    exec(mask);
    if (legacy()) {
      program.emit(cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                     {.seg = 2, .addr = 16, .saddr = 0x7f, .vdst = uint8_t(vgpr)}));
    } else {
      program.emit(
          cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                               {.saddr = kModernNullSelector, .vdst = uint8_t(vgpr), .vaddr = 16}));
    }
    exec(1);
  }

  void vmem_store() {
    program.emit(cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                      {.saddr = kModernNullSelector, .vsrc = 24, .vaddr = 16}));
  }

  enum class FlatRoute { Global, Lds, Mixed, NoActiveLanes };
  void flat_load(uint32_t vgpr, FlatRoute route) {
    exec(route == FlatRoute::NoActiveLanes ? 0 : route == FlatRoute::Mixed ? 3 : 1);
    const uint8_t address = route == FlatRoute::Lds ? 18 : route == FlatRoute::Mixed ? 20 : 16;
    program.emit(cdna5::build_vflat(
        cdna5::kFlatLoadB32Vflat,
        {.saddr = kModernNullSelector, .vdst = uint8_t(vgpr), .vaddr = address}));
    exec(1);
  }

  void buffer_load(uint32_t vgpr, uint32_t type, uint64_t mask = 1) {
    program.emit(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 255, .sdst = 11}));
    program.emit(std::array{type << 30});
    exec(mask);
    program.emit(
        cdna5::build_vbuffer(cdna5::kBufferLoadB32Vbuffer,
                             {.soffset = kModernNullSelector, .vdata = uint8_t(vgpr), .rsrc = 8}));
    exec(1);
  }

  void wait_loadcnt(uint16_t count) {
    program.emit(cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = count}));
  }
  void wait_dscnt(uint16_t count) {
    program.emit(cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = count}));
  }
  void global_inv(uint64_t mask = 1) {
    exec(mask);
    program.emit(cdna5::build_vglobal(cdna5::kGlobalInvVglobal));
    exec(1);
  }

  void check_repeated_load_wait() {
    const auto producer =
        legacy() ? program.emit(cdna4::build_flat(cdna4::kFlatLoadDwordFlat,
                                                  {.seg = 2, .addr = 16, .saddr = 0x7f, .vdst = 2}))
                 : program.emit(cdna5::build_vglobal(
                       cdna5::kGlobalLoadB32Vglobal,
                       {.saddr = kModernNullSelector, .vdst = 2, .vaddr = 16}));
    // Issue the same load once with EXEC=1 and again with EXEC=2.
    if (legacy()) {
      program.emit(
          cdna4::build_sop2(cdna4::kSLshlB32Sop2, {.ssrc0 = 126, .ssrc1 = 129, .sdst = 126}));
      program.emit(cdna4::build_sopc(cdna4::kSCmpEqU32Sopc, {.ssrc0 = 126, .ssrc1 = 130}));
    } else {
      program.emit(
          cdna5::build_sop2(cdna5::kSLshlB32Sop2, {.ssrc0 = 126, .ssrc1 = 129, .sdst = 126}));
      program.emit(cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 126, .ssrc1 = 130}));
    }
    const auto producer_word =
        static_cast<ptrdiff_t>((producer - Program::kEntry) / sizeof(uint32_t));
    const auto next_word = static_cast<ptrdiff_t>(program.words.size()) + 1;
    const auto offset = static_cast<uint16_t>(producer_word - next_word);
    if (legacy()) {
      program.emit(cdna4::build_sopp(cdna4::kSCbranchScc1Sopp, {.simm16 = offset}));
    } else {
      program.emit(cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = offset}));
    }
    ASSERT_TRUE(vgpr_read(2));
    const auto output = reports(harness.sink->str());
    ASSERT_EQ(output.size(), 1u) << harness.sink->str();
    const auto &report = output.front();
    const auto counter = legacy() ? "vmcnt" : "loadcnt";
    EXPECT_EQ(report.fields.at("producer_pc"), std::format("{:#x}", producer));
    EXPECT_EQ(report.fields.at("required_wait"), "0");
    EXPECT_EQ(report.fields.at("lanes"), "0x2");
    EXPECT_NE(report.trace.find(std::format("pending counters: {} <= 0.", counter)),
              std::string::npos)
        << report.trace;
    EXPECT_NE(
        report.trace.find(std::format("    v2: result at PC {:#x}, {} <= 1", producer, counter)),
        std::string::npos)
        << report.trace;
  }

  bool vgpr_read(uint32_t vgpr, uint8_t lanes_to_read = 3) {
    exec(lanes_to_read);
    const uint64_t consumer =
        legacy() ? program.emit(cdna4::build_vop1(cdna4::kVMovB32Vop1,
                                                  {.src0 = uint16_t(256 + vgpr), .vdst = 25}))
                 : program.emit(cdna5::build_vop1(cdna5::kVMovB32Vop1,
                                                  {.src0 = uint16_t(256 + vgpr), .vdst = 25}));
    if (legacy()) {
      program.emit(cdna4::build_sopp(cdna4::kSEndpgmSopp));
    } else {
      program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
    }
    const uint32_t lanes = legacy() ? 64 : 32;
    harness.run(program.words, lanes, lanes, 256);
    return std::ranges::any_of(reports(harness.sink->str()), [&](const Report &report) {
      return report.fields.at("consumer_pc") == std::format("{:#x}", consumer) &&
             report.fields.at("access") == "read";
    });
  }
};

class Gfx950RegisterCapacityTest : public Gfx1250RegisterCapacityTest {
protected:
  static constexpr int kVmcntCapacity = 63;
  static constexpr int kLgkmcntCapacity = 15;
  bool legacy() const override { return true; }
  void load(bool lds, uint32_t vgpr, uint64_t mask = 1) {
    if (!lds) {
      vmem_load(vgpr, mask);
      return;
    }
    exec(mask);
    program.emit(cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 22, .vdst = uint8_t(vgpr)}));
    exec(1);
  }
};

TEST_F(Gfx1250RegisterCapacityTest, FullLoadcntCompletesOldestLoad) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, LoadcntBelowCapacityKeepsOldestLoadPending) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, StorecntPressureDoesNotCompleteALoad) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity + 1; ++index) {
    vmem_store();
  }
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroLoadTakesALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  vmem_load(/*vgpr=*/2, /*exec=*/0);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroLoadBelowCapacityKeepsOldestLoadPending) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  vmem_load(/*vgpr=*/2, /*exec=*/0);
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroLoadHoldsALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  vmem_load(/*vgpr=*/2, /*exec=*/0);
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsExecZeroLoad) {
  vmem_load(/*vgpr=*/0);
  vmem_load(/*vgpr=*/2, /*exec=*/0);
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, FlatResolvedToGlobalAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  flat_load(/*vgpr=*/2, FlatRoute::Global);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, FlatResolvedToLdsAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  flat_load(/*vgpr=*/2, FlatRoute::Lds);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, FlatWithNoActiveLanesAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  flat_load(/*vgpr=*/2, FlatRoute::NoActiveLanes);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, FlatWithNoActiveLanesHoldsALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  flat_load(/*vgpr=*/2, FlatRoute::NoActiveLanes);
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, CapacityCountsLdsFlatSlot) {
  vmem_load(/*vgpr=*/0);
  flat_load(/*vgpr=*/2, FlatRoute::Lds);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsLdsFlatSlot) {
  vmem_load(/*vgpr=*/0);
  flat_load(/*vgpr=*/2, FlatRoute::Lds);
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitAllowingBothKeepsLoadPending) {
  vmem_load(/*vgpr=*/0);
  flat_load(/*vgpr=*/2, FlatRoute::Lds);
  wait_loadcnt(2);
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalFlatResultIsReadyAfterLoadcntWait) {
  flat_load(/*vgpr=*/2, FlatRoute::Global);
  wait_loadcnt(0);
  EXPECT_FALSE(vgpr_read(2));
}

TEST_F(Gfx1250RegisterCapacityTest, LdsFlatResultIsReadyAfterDscntWait) {
  flat_load(/*vgpr=*/2, FlatRoute::Lds);
  wait_dscnt(0);
  EXPECT_FALSE(vgpr_read(2));
}

TEST_F(Gfx1250RegisterCapacityTest, MixedFlatAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  flat_load(/*vgpr=*/2, FlatRoute::Mixed);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, MixedFlatReportsBothCountersForOneRegister) {
  flat_load(2, FlatRoute::Mixed);
  ASSERT_TRUE(vgpr_read(2));
  const auto output = reports(harness.sink->str());
  ASSERT_EQ(output.size(), 1u) << harness.sink->str();
  EXPECT_EQ(output[0].fields.at("registers"), "v2");
  EXPECT_NE(output[0].trace.find("pending counters: loadcnt <= 0, dscnt <= 0."), std::string::npos)
      << output[0].trace;
}

TEST_F(Gfx1250RegisterCapacityTest, SameProducerPcReportsTheStricterWaitAndItsLane) {
  check_repeated_load_wait();
}

TEST_F(Gfx950RegisterCapacityTest, SameProducerPcReportsTheStricterWaitAndItsLane) {
  check_repeated_load_wait();
}

TEST_F(Gfx1250RegisterCapacityTest, GroupedReadsKeepOverlappingRegisterWidths) {
  program.emit(cdna5::build_vglobal(cdna5::kGlobalLoadB64Vglobal,
                                    {.saddr = kModernNullSelector, .vdst = 2, .vaddr = 16}));
  const auto consumer = program.emit(
      cdna5::build_vop3(cdna5::kVLshlrevB64Vop3, {.vdst = 6, .src0 = 258, .src1 = 258}));
  program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
  ASSERT_NO_FATAL_FAILURE(harness.run(program.words, 32, 32));
  const auto output = reports(harness.sink->str());
  ASSERT_EQ(output.size(), 1u) << harness.sink->str();
  EXPECT_EQ(output[0].fields.at("consumer_pc"), std::format("{:#x}", consumer));
  EXPECT_EQ(output[0].fields.at("registers"), "v2,v[2:3]");
}

TEST_F(Gfx1250RegisterCapacityTest, SwapGroupsInterleavedReadsAndWrites) {
  vmem_load(2);
  vmem_load(3);
  program.emit(cdna5::build_vop1(cdna5::kVSwaprelB32Vop1, {.src0 = 258, .vdst = 3}));
  program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
  harness.run(program.words, 32, 32);
  const auto output = reports(harness.sink->str());
  ASSERT_EQ(output.size(), 2u) << harness.sink->str();
  EXPECT_EQ(output[0].fields.at("access"), "read");
  EXPECT_EQ(output[0].fields.at("registers"), "v2,v3");
  EXPECT_EQ(output[1].fields.at("access"), "write");
  EXPECT_EQ(output[1].fields.at("registers"), "v3,v2");
  for (const Report &report : output) {
    EXPECT_EQ(report.fields.at("reg"), "3");
    EXPECT_EQ(report.fields.at("required_wait"), "0");
    EXPECT_NE(report.trace.find("    v2: result at PC 0x1044, loadcnt <= 1\n"), std::string::npos)
        << report.trace;
  }
}

TEST_F(Gfx950RegisterCapacityTest, GroupsWaitsByCounter) {
  load(/*lds=*/false, 2);
  load(/*lds=*/true, 3);
  load(/*lds=*/false, 4);
  program.emit(cdna4::build_vop2(cdna4::kVAddF32Vop2, {.src0 = 258, .vsrc1 = 3, .vdst = 5}));
  program.emit(cdna4::build_sopp(cdna4::kSEndpgmSopp));
  harness.run(program.words, 64, 64, 256);
  const auto output = reports(harness.sink->str());
  ASSERT_EQ(output.size(), 1u) << harness.sink->str();
  EXPECT_NE(output[0].trace.find("pending counters: vmcnt <= 1, lgkmcnt <= 0.\n"
                                 "  The access also depends on:\n"
                                 "    v2: result at PC 0x1044, vmcnt <= 1\n"),
            std::string::npos)
      << output[0].trace;
}

TEST(RegisterHazardPluginTest, Gfx11ImageStoreGroupsCoordinateAndPayloadReads) {
  constexpr uint64_t texels = 0x8000;
  for (const auto *arch : {"rdna3", "rdna3_5"}) {
    for (const uint16_t wait : {2, 1, 0}) {
      SCOPED_TRACE(testing::Message() << arch << " vmcnt=" << wait);
      DiagnosticHarness harness;
      ASSERT_NO_FATAL_FAILURE(harness.initialize(arch));
      harness.fixture.mem->write32(texels, 0);
      harness.probe->dispatch = [&](std::span<Wavefront *> waves) {
        auto &wave = *waves.front();
        auto &cu = *harness.fixture.cu();
        const auto sb = wave.sgpr_alloc().base;
        const auto vb = wave.vgpr_alloc().base;
        cu.write_sgpr(sb, texels >> 8);
        cu.write_sgpr(sb + 1, (61u << 20) | (2u << 30)); // RGBA32_UINT, width 3
        cu.write_sgpr(sb + 2, 1u << 14);                 // height 2
        cu.write_sgpr(sb + 3, (9u << 28) | 4u | (5u << 3) | (6u << 6) | (7u << 9));
        cu.write_sgpr(sb + 4, 63); // 64-texel row pitch
        cu.write_vgpr(vb, 0, 0);
        cu.write_vgpr(vb + 1, 0, 0);
        cu.write_vgpr(vb + 9, 0, 0);
      };
      Program program;
      const auto load = [&](uint8_t reg) {
        program.emit(rdna3_5::build_mimg(rdna3_5::kImageLoadMimg,
                                         {.dim = 1, .unorm = 1, .dmask = 1, .vdata = reg}));
      };
      load(8);
      load(10);
      program.emit(rdna3_5::build_sopp(rdna3_5::kSWaitcntSopp,
                                       {.simm16 = static_cast<uint16_t>(0x3f7 | (wait << 10))}));
      const auto consumer = program.emit(rdna3_5::build_mimg(
          rdna3_5::kImageStoreMimg, {.dim = 1, .unorm = 1, .dmask = 1, .vaddr = 8, .vdata = 10}));
      program.emit(rdna3_5::build_sopp(rdna3_5::kSEndpgmSopp));
      ASSERT_NO_FATAL_FAILURE(harness.run(program.words, 1, 1));
      const auto output = reports(harness.sink->str());
      ASSERT_EQ(output.size(), wait ? 1u : 0u) << harness.sink->str();
      if (wait) {
        EXPECT_EQ(output[0].fields.at("consumer_pc"), std::format("{:#x}", consumer));
        EXPECT_EQ(output[0].fields.at("access"), "read");
        EXPECT_EQ(output[0].fields.at("registers"), wait == 2 ? "v8,v10" : "v10");
        EXPECT_NE(output[0].trace.find("pending counters: vmcnt <= 0."), std::string::npos)
            << output[0].trace;
      }
    }
  }
}

TEST(RegisterHazardPluginTest, Rdna2GroupsScalarDestinationAndImplicitExecWrite) {
  for (const bool wait_exp : {false, true}) {
    for (const bool wait_lgkm : {false, true}) {
      SCOPED_TRACE(testing::Message() << "wait_exp=" << wait_exp << " wait_lgkm=" << wait_lgkm);
      DiagnosticHarness harness;
      ASSERT_NO_FATAL_FAILURE(harness.initialize("rdna2"));
      harness.fixture.mem->write32(0x8000, 0);
      harness.probe->dispatch = [&](std::span<Wavefront *> waves) {
        auto &wave = *waves.front();
        auto &cu = *harness.fixture.cu();
        cu.write_sgpr(wave.sgpr_alloc().base, 0x8000);
        cu.write_sgpr(wave.sgpr_alloc().base + 1, 0);
        wave.set_m0(0);
        cu.write_vgpr(wave.vgpr_alloc().base + 8, 0, 1);
      };
      Program program;
      program.emit(rdna2::build_ds(rdna2::kDsGwsInitDs, {.gds = 1, .data0 = 8}));
      program.emit(rdna2::build_smem(rdna2::kSLoadDwordSmem, {.sdata = 8, .soffset = 0x7d}));
      const uint16_t threshold = 0xc00f | (wait_exp ? 0 : 7u << 4) | (wait_lgkm ? 0 : 63u << 8);
      program.emit(rdna2::build_sopp(rdna2::kSWaitcntSopp, {.simm16 = threshold}));
      const auto consumer =
          program.emit(rdna2::build_sop1(rdna2::kSAndSaveExecB64Sop1, {.ssrc0 = 193, .sdst = 8}));
      program.emit(rdna2::build_sopp(rdna2::kSEndpgmSopp));
      ASSERT_NO_FATAL_FAILURE(harness.run(program.words, 1, 1, 256));
      const auto output = reports(harness.sink->str());
      ASSERT_EQ(output.size(), wait_exp && wait_lgkm ? 0u : 1u) << harness.sink->str();
      if (!output.empty()) {
        EXPECT_EQ(output[0].fields.at("consumer_pc"), std::format("{:#x}", consumer));
        EXPECT_EQ(output[0].fields.at("access"), "write");
        EXPECT_EQ(output[0].fields.at("registers"), wait_lgkm  ? "exec"
                                                    : wait_exp ? "s8"
                                                               : "s8,exec");
        EXPECT_EQ(output[0].trace.find("lgkmcnt <= 0") != std::string::npos, !wait_lgkm)
            << output[0].trace;
        EXPECT_EQ(output[0].trace.find("expcnt <= 0") != std::string::npos, !wait_exp)
            << output[0].trace;
      }
    }
  }
}

TEST_F(Gfx1250RegisterCapacityTest, MixedFlatResultNeedsBothWaitsWhenReadingBothLanes) {
  flat_load(/*vgpr=*/2, FlatRoute::Mixed);
  wait_loadcnt(0);
  EXPECT_TRUE(vgpr_read(2));
}

TEST_F(Gfx1250RegisterCapacityTest, MixedFlatResultIsReadyAfterBothWaits) {
  flat_load(/*vgpr=*/2, FlatRoute::Mixed);
  wait_loadcnt(0);
  wait_dscnt(0);
  EXPECT_FALSE(vgpr_read(2));
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalInvAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  global_inv();
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalInvWithExecZeroAdvancesLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  global_inv(/*exec=*/0);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalInvBelowCapacityKeepsOldestLoadPending) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  global_inv();
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalInvHoldsALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  global_inv();
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsGlobalInv) {
  vmem_load(/*vgpr=*/0);
  global_inv();
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, BufferLoadFillsLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/0);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroBufferLoadFillsLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/0, /*exec=*/0);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsExecZeroBufferLoad) {
  vmem_load(/*vgpr=*/0);
  buffer_load(/*vgpr=*/2, /*type=*/0, /*exec=*/0);
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx950RegisterCapacityTest, MessageAdvancesLgkmcnt) {
  load(/*lds=*/true, /*vgpr=*/0);
  for (int index = 0; index < kLgkmcntCapacity - 1; ++index) {
    load(/*lds=*/true, /*vgpr=*/1);
  }
  program.emit(std::array{0xBF900000u}); // s_sendmsg 0.
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx950RegisterCapacityTest, LoadAdvancesVmcnt) {
  load(/*lds=*/false, /*vgpr=*/0);
  for (int index = 0; index < kVmcntCapacity - 1; ++index) {
    load(/*lds=*/false, /*vgpr=*/1);
  }
  load(/*lds=*/false, /*vgpr=*/2);
  EXPECT_FALSE(vgpr_read(0));
}

TEST(RegisterHazardPluginTest, Gfx950GlobalLoadCountsTowardDirectToLdsPartialWait) {
  for (uint16_t vmcnt : {1, 2}) {
    SCOPED_TRACE(vmcnt);
    Program program;
    program.setup();
    // Lane 2 writes byte 8 when M0 is zero. A younger global load takes the next VMCNT slot.
    program.emit(cdna4::build_sop1(cdna4::kSMovB32Sop1, {.ssrc0 = 128, .sdst = kLegacyM0Selector}));
    const uint64_t producer = program.emit(
        cdna4::build_flat(cdna4::kGlobalLoadLdsDwordFlat, {.seg = 2, .addr = 0, .saddr = 0x7f}));
    program.global_load();
    program.emit(
        cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = static_cast<uint16_t>(0x0f70 | vmcnt)}));
    // v1 is the zero high word of the global address in v[0:1].
    const uint64_t consumer =
        program.emit(cdna4::build_ds(cdna4::kDsReadB32Ds, {.offset0 = 8, .addr = 1, .vdst = 8}));
    program.end();

    DiagnosticHarness harness;
    ASSERT_NO_FATAL_FAILURE(harness.initialize("cdna4"));
    ASSERT_NO_FATAL_FAILURE(harness.run(program.words, 64, 64, /*lds_bytes=*/256));
    const auto output = reports(harness.sink->str());
    ASSERT_EQ(output.size(), vmcnt == 1 ? 0u : 1u) << harness.sink->str();
    if (vmcnt == 2) {
      const auto &report = output.front();
      EXPECT_EQ(report.fields.at("type"), "LDS");
      EXPECT_EQ(report.fields.at("access"), "read");
      EXPECT_EQ(report.fields.at("reg"), "8");
      EXPECT_EQ(report.fields.at("lane"), "2");
      EXPECT_NE(report.trace.find(std::format("Current access: read at PC {:#x}.", consumer)),
                std::string::npos)
          << report.trace;
      EXPECT_NE(report.trace.find(std::format("Conflict: load into LDS at PC {:#x},", producer)),
                std::string::npos)
          << report.trace;
    }
  }
}

TEST(RegisterHazardPluginTest, IssuerReportsExactFieldsAndWaitControls) {
  enum class Producer { Global, Lds, Sgpr, Ttmp };
  for (const auto producer : {Producer::Global, Producer::Lds, Producer::Sgpr, Producer::Ttmp}) {
    for (bool write : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(std::format("producer={} write={} waited={}", static_cast<int>(producer),
                                 write, waited));
        Program program;
        program.setup();
        const bool vector = producer == Producer::Global || producer == Producer::Lds;
        const uint8_t scalar = producer == Producer::Ttmp ? kTtmpSelectorFirst : 4;
        const uint64_t producer_pc =
            producer == Producer::Global ? program.global_load()
            : producer == Producer::Lds
                ? program.emit(cdna4::build_ds(cdna4::kDsReadB32Ds, {.addr = 0, .vdst = 4}))
                : program.emit(cdna4::build_smem(cdna4::kSLoadDwordSmem,
                                                 {.sbase = 0, .sdata = scalar, .imm = 1}));
        if (waited) {
          program.emit(cdna4::build_sopp(
              cdna4::kSWaitcntSopp,
              {.simm16 = static_cast<uint16_t>(producer == Producer::Global ? 0x0f70 : 0xc07f)}));
        }
        const uint64_t consumer_pc =
            vector ? program.emit(cdna4::build_vop1(
                         cdna4::kVMovB32Vop1, {.src0 = static_cast<uint16_t>(write ? 128 : 260),
                                               .vdst = static_cast<uint8_t>(write ? 4 : 8)}))
                   : program.emit(cdna4::build_sop1(
                         cdna4::kSMovB32Sop1, {.ssrc0 = static_cast<uint8_t>(write ? 128 : scalar),
                                               .sdst = static_cast<uint8_t>(write ? scalar : 8)}));
        program.end();
        DiagnosticHarness h;
        ASSERT_NO_FATAL_FAILURE(h.initialize());
        if (producer == Producer::Ttmp) {
          h.probe->dispatch = [](std::span<Wavefront *> waves) {
            // The load must be permitted to write TTMP before it can create a dependency.
            for (auto *wave : waves) {
              wave->set_in_trap_handler(true);
            }
          };
        }
        ASSERT_NO_FATAL_FAILURE(h.run(program.words));
        const auto output = reports(h.sink->str());
        ASSERT_EQ(output.size(), waited ? 0u : 1u) << h.sink->str();
        if (waited) {
          continue;
        }
        const auto &report = output.front();
        EXPECT_EQ(report.fields.at("producer_pc"), std::format("{:#x}", producer_pc));
        EXPECT_EQ(report.fields.at("consumer_pc"), std::format("{:#x}", consumer_pc));
        EXPECT_EQ(report.fields.at("access"), write ? "write" : "read");
        EXPECT_EQ(report.fields.at("type"), vector                       ? "VGPR"
                                            : producer == Producer::Ttmp ? "TTMP"
                                                                         : "SGPR");
        EXPECT_EQ(report.fields.at("lane"), vector ? "2" : "-1");
        EXPECT_EQ(report.fields.at("reg"), producer == Producer::Ttmp ? "0" : "4");
        EXPECT_EQ(report.fields.at("wave"), "0");
        EXPECT_EQ(report.fields.at("wg"), "0,0,0");
        EXPECT_EQ(report.fields.at("checker"), "core");
        EXPECT_NE(report.trace.find(std::format("{:#x}", producer_pc)), std::string::npos);
        EXPECT_NE(report.trace.find(std::format("{:#x}", consumer_pc)), std::string::npos);
        EXPECT_NE(report.trace.find(vector ? "v_mov_b32" : "s_mov_b32"), std::string::npos);
        EXPECT_EQ(report.fields.at("counter"), producer == Producer::Global ? "vmcnt" : "lgkmcnt");
        EXPECT_EQ(report.fields.at("required_wait"), "0");
        EXPECT_EQ(report.fields.at("width"), "1");
        EXPECT_EQ(report.fields.at("bytes"), "0xf");
        EXPECT_EQ(report.fields.at("lanes"), vector ? "0x4" : "0xffffffffffffffff");
      }
    }
  }
}

TEST(RegisterHazardPluginTest, ReadModifyWriteAndLaterUseDoNotRetireTheProducer) {
  for (bool waited : {false, true}) {
    Program program;
    program.setup();
    const auto producer = program.global_load();
    const auto rmw = program.vector_read(4);
    if (waited) {
      program.emit(cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0x0f70}));
    }
    const auto later = program.vector_read();
    program.end();
    DiagnosticHarness h;
    ASSERT_NO_FATAL_FAILURE(h.initialize());
    ASSERT_NO_FATAL_FAILURE(h.run(program.words));
    const auto output = reports(h.sink->str());
    ASSERT_EQ(output.size(), waited ? 2u : 3u) << h.sink->str();
    for (const auto &report : output) {
      EXPECT_EQ(report.fields.at("producer_pc"), std::format("{:#x}", producer));
    }
    EXPECT_EQ(output[0].fields.at("consumer_pc"), std::format("{:#x}", rmw));
    EXPECT_EQ(output[1].fields.at("consumer_pc"), std::format("{:#x}", rmw));
    EXPECT_EQ(output[0].fields.at("access"), "read");
    EXPECT_EQ(output[1].fields.at("access"), "write");
    if (!waited) {
      EXPECT_EQ(output[2].fields.at("consumer_pc"), std::format("{:#x}", later));
      EXPECT_EQ(output[2].fields.at("access"), "read");
    }
  }
}

TEST(RegisterHazardPluginTest, ReportIdentifiesSufficientPartialWaitAtAccess) {
  for (uint16_t vmcnt : {2, 3}) {
    SCOPED_TRACE(vmcnt);
    Program program;
    program.setup();
    const uint64_t producer_pc = program.global_load();
    program.global_load(5);
    program.global_load(6);
    program.emit(
        cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = static_cast<uint16_t>(0x0f70 | vmcnt)}));
    const uint64_t consumer_pc = program.vector_read();
    program.end();

    DiagnosticHarness harness;
    ASSERT_NO_FATAL_FAILURE(harness.initialize());
    ASSERT_NO_FATAL_FAILURE(harness.run(program.words));
    const auto output = reports(harness.sink->str());
    ASSERT_EQ(output.size(), vmcnt == 2 ? 0u : 1u) << harness.sink->str();
    if (!output.empty()) {
      EXPECT_EQ(output.front().fields.at("producer_pc"), std::format("{:#x}", producer_pc));
      EXPECT_EQ(output.front().fields.at("consumer_pc"), std::format("{:#x}", consumer_pc));
      EXPECT_EQ(output.front().fields.at("counter"), "vmcnt");
      EXPECT_EQ(output.front().fields.at("required_wait"), "2");
    }
  }
}

TEST(RegisterHazardPluginTest, CompletedDispatchReleasesOnlyItsOwnReportSites) {
  DiagnosticHarness harness;
  ASSERT_NO_FATAL_FAILURE(harness.initialize());
  auto &group = *harness.fixture.plugin_group_;
  auto *first = harness.fixture.cu()->dispatch_wf(0, 0x200, 104, 256);
  auto *other = harness.fixture.cu()->dispatch_wf(1, 0x200, 104, 256);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(other, nullptr);
  ASSERT_NE(first, other);
  const auto begin_dispatch = [&](Wavefront &wave, uint32_t id, const char *kernel) {
    KernelDispatchInfo info{};
    info.dispatch_id = id;
    info.kernel_name = kernel;
    group.onAmdgpuDispatchPacketProcessed(info);
    group.onAmdgpuDispatchExecutionBegin(id);
    wave.set_dispatch_id(id);
    std::array waves{&wave};
    group.onAmdgpuWorkgroupDispatched(id, 0, 256, 104, waves);
  };
  const RegisterHazardObservation finding{RegisterHazardObservation::Dependency::MemoryResult,
                                          0x100,
                                          0x200,
                                          {RegClass::VGPR, 2, 1},
                                          1,
                                          0xf,
                                          false,
                                          WaitCounterKind::Load,
                                          0,
                                          std::nullopt,
                                          std::nullopt};
  const auto observe = [&](Wavefront &wave) {
    group.onAmdgpuRegisterHazard(finding, wave);
    group.onAmdgpuAfterExecuteInstruction(wave.pc, Instruction("consumer", nullptr), wave);
  };
  begin_dispatch(*first, 1, "first");
  begin_dispatch(*other, 2, "other");
  observe(*first);
  observe(*other);
  group.onAmdgpuWavefrontHalted(*first);
  group.onAmdgpuDispatchExecutionEnd(1);
  begin_dispatch(*first, 1, "reused");
  observe(*other);
  observe(*first);
  const auto output = reports(harness.sink->str());
  ASSERT_EQ(output.size(), 3u) << harness.sink->str();
  EXPECT_EQ(output[0].fields.at("kernel"), "first");
  EXPECT_EQ(output[1].fields.at("kernel"), "other");
  EXPECT_EQ(output[2].fields.at("kernel"), "reused");
}

TEST(RegisterHazardPluginTest, SpecialRegisterResultsRequireTheirWait) {
  for (bool waited : {false, true}) {
    Program program;
    program.emit(
        cdna5::build_sop1(cdna5::kSSendmsgRtnB32Sop1, {.ssrc0 = 128, .sdst = kModernM0Selector}));
    if (waited) {
      program.emit(cdna5::build_sopp(cdna5::kSWaitKmcntSopp, {.simm16 = 0}));
    }
    program.emit(cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = kModernM0Selector, .sdst = 8}));
    program.emit(cdna5::build_sopp(cdna5::kSEndpgmSopp));
    DiagnosticHarness h;
    ASSERT_NO_FATAL_FAILURE(h.initialize("cdna5"));
    ASSERT_NO_FATAL_FAILURE(h.run(program.words, 32, 32));
    const auto output = reports(h.sink->str());
    ASSERT_EQ(output.size(), !waited ? 1u : 0u) << h.sink->str();
    if (!waited) {
      EXPECT_EQ(output[0].fields.at("type"), "M0");
      EXPECT_EQ(output[0].fields.at("lane"), "-1");
      EXPECT_EQ(output[0].fields.at("counter"), "kmcnt");
    }
  }
}

TEST(RegisterHazardPluginTest, MissingEvidenceKeepsFindingAndLogicalWaveContext) {
  DiagnosticHarness h;
  ASSERT_NO_FATAL_FAILURE(h.initialize());
  auto *cu = h.fixture.cu();
  ASSERT_NE(cu->dispatch_wf(0, 0, 104, 256), nullptr);
  auto *wave = cu->dispatch_wf(5, 0, 104, 256);
  ASSERT_NE(wave, nullptr);
  ASSERT_NE(wave->wf_id(), 0u);
  wave->set_dispatch_id(17);
  wave->set_wg_coord(2, 3, 4);
  std::array<Wavefront *, 1> waves{wave};
  h.fixture.plugin_group_->onAmdgpuWorkgroupDispatched(17, 5, 256, 104, waves);
  KernelDispatchInfo info{};
  info.dispatch_id = 17;
  info.kernel_name = "racy_kernel";
  info.kernel_symbol = "_Z11racy_kernelv";
  h.fixture.plugin_group_->onAmdgpuDispatchPacketProcessed(info);
  const RegisterHazardObservation hazard{RegisterHazardObservation::Dependency::MemoryResult,
                                         0x100,
                                         0x200,
                                         {RegClass::VGPR, 4, 2},
                                         0x40,
                                         0x6,
                                         false,
                                         WaitCounterKind::Load,
                                         0,
                                         std::nullopt,
                                         std::nullopt};
  h.fixture.plugin_group_->onAmdgpuRegisterHazard(hazard, *wave);
  h.fixture.plugin_group_->onAmdgpuAfterExecuteInstruction(wave->pc,
                                                           Instruction("consumer", nullptr), *wave);
  const auto output = reports(h.sink->str());
  ASSERT_EQ(output.size(), 1u);
  EXPECT_EQ(output[0].fields.at("kernel"), "racy_kernel");
  EXPECT_EQ(output[0].fields.at("symbol"), "_Z11racy_kernelv");
  EXPECT_EQ(output[0].fields.at("dispatch"), "17");
  EXPECT_EQ(output[0].fields.at("wave"), "0");
  EXPECT_EQ(output[0].fields.at("lane"), "6");
  EXPECT_EQ(output[0].fields.at("wg"), "2,3,4");
  EXPECT_EQ(output[0].fields.at("width"), "2");
  EXPECT_EQ(output[0].fields.at("bytes"), "0x6");
  EXPECT_NE(output[0].trace.find("0x100  (encoding unavailable)"), std::string::npos);
  EXPECT_NE(output[0].trace.find("0x200  (encoding unavailable)"), std::string::npos);
}

TEST(RegisterHazardPluginTest, OneInstructionsHazardsFormOneReportNamedByTheStrictestWait) {
  DiagnosticHarness h;
  ASSERT_NO_FATAL_FAILURE(h.initialize());
  auto *wave = h.fixture.cu()->dispatch_wf(0, 0x200, 104, 256);
  ASSERT_NE(wave, nullptr);
  std::array<Wavefront *, 1> waves{wave};
  h.fixture.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 256, 104, waves);
  const auto hazard = [&](uint64_t producer, uint16_t reg, uint32_t required) {
    h.fixture.plugin_group_->onAmdgpuRegisterHazard(
        {RegisterHazardObservation::Dependency::MemoryResult, producer, 0x200,
         RegisterRef{RegClass::VGPR, reg, 2}, 1, 0xf, false, WaitCounterKind::Load, required,
         std::nullopt, std::nullopt},
        *wave);
  };
  hazard(0x100, 4, 2);
  hazard(0x108, 6, 0);
  hazard(0x104, 8, 1);
  hazard(0x108, 6, 0);
  // Reports wait until the instruction finishes; halting the wave finishes it.
  EXPECT_TRUE(reports(h.sink->str()).empty());
  h.fixture.plugin_group_->onAmdgpuWavefrontHalted(*wave);
  const auto output = reports(h.sink->str());
  ASSERT_EQ(output.size(), 1u) << h.sink->str();
  EXPECT_EQ(output[0].fields.at("reg"), "6");
  EXPECT_EQ(output[0].fields.at("required_wait"), "0");
  EXPECT_EQ(output[0].fields.at("producer_pc"), "0x108");
  EXPECT_EQ(output[0].fields.at("registers"), "v[4:5],v[6:7],v[8:9]");
  EXPECT_NE(output[0].trace.find("  The access also depends on:\n"
                                 "    v[4:5]: result at PC 0x100, vmcnt <= 2\n"
                                 "    v[8:9]: result at PC 0x104, vmcnt <= 1\n"),
            std::string::npos)
      << output[0].trace;
}

TEST(RegisterHazardPluginTest, GroupedReportsNameSpecialRegisters) {
  DiagnosticHarness h;
  ASSERT_NO_FATAL_FAILURE(h.initialize());
  auto *wave = h.fixture.cu()->dispatch_wf(0, 0x200, 104, 256);
  ASSERT_NE(wave, nullptr);
  std::array<Wavefront *, 1> waves{wave};
  h.fixture.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 256, 104, waves);
  const auto hazard = [&](RegisterRef reg, uint32_t required) {
    h.fixture.plugin_group_->onAmdgpuRegisterHazard(
        {RegisterHazardObservation::Dependency::MemoryResult, 0x100, 0x200, reg, 1, 0xf, false,
         WaitCounterKind::Load, required, std::nullopt, std::nullopt},
        *wave);
  };
  hazard(RegisterRef{RegClass::VGPR, 4, 2}, 0);
  hazard(RegisterRef{RegClass::EXEC, 0, 2}, 1);
  hazard(RegisterRef{RegClass::M0, 0, 1}, 1);
  h.fixture.plugin_group_->onAmdgpuWavefrontHalted(*wave);
  const auto output = reports(h.sink->str());
  ASSERT_EQ(output.size(), 1u) << h.sink->str();
  EXPECT_EQ(output[0].fields.at("registers"), "v[4:5],exec,m0");
  EXPECT_NE(output[0].trace.find("    exec: result at PC 0x100, vmcnt <= 1\n"), std::string::npos)
      << output[0].trace;
}

TEST(RegisterHazardPluginTest, FailedDisassemblyDoesNotSuppressAnotherObservation) {
  DiagnosticHarness harness;
  ASSERT_NO_FATAL_FAILURE(harness.initialize("cdna5"));
  auto *wave = harness.fixture.cu()->dispatch_wf(0, 0x200, 128, 256, 32);
  ASSERT_NE(wave, nullptr);
  std::array waves{wave};
  harness.fixture.plugin_group_->onAmdgpuWorkgroupDispatched(0, 0, 256, 128, waves);
  const auto load = cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal);
  RegisterHazardObservation hazard{RegisterHazardObservation::Dependency::MemoryResult,
                                   0x100,
                                   0x200,
                                   {RegClass::VGPR, 4, 1},
                                   1,
                                   0xf,
                                   false,
                                   WaitCounterKind::Load,
                                   0,
                                   InstructionSnapshot{0x100, std::span(load).first(1)},
                                   std::nullopt};
  harness.fixture.plugin_group_->onAmdgpuRegisterHazard(hazard, *wave);
  harness.fixture.plugin_group_->onAmdgpuAfterExecuteInstruction(
      wave->pc, Instruction("consumer", nullptr), *wave);
  EXPECT_EQ(wave->instruction_execution_error(), InstructionExecutionError::PluginFailure);
  EXPECT_TRUE(reports(harness.sink->str()).empty());
  wave->clear_instruction_execution_error();
  hazard.producer_instruction.emplace(0x100, load);
  harness.fixture.plugin_group_->onAmdgpuRegisterHazard(hazard, *wave);
  harness.fixture.plugin_group_->onAmdgpuAfterExecuteInstruction(
      wave->pc, Instruction("consumer", nullptr), *wave);
  EXPECT_EQ(reports(harness.sink->str()).size(), 1u);
}

TEST_F(Gfx1250RegisterCapacityTest, GlobalLaneOfMixedFlatResultIsReadyAfterLoadWait) {
  flat_load(2, FlatRoute::Mixed);
  wait_loadcnt(0);
  EXPECT_FALSE(vgpr_read(2, 1));
}

TEST_F(Gfx1250RegisterCapacityTest, LdsLaneOfMixedFlatResultIsPendingAfterLoadWait) {
  flat_load(2, FlatRoute::Mixed);
  wait_loadcnt(0);
  EXPECT_TRUE(vgpr_read(2, 2));
}

TEST_F(Gfx1250RegisterCapacityTest, TypeMismatchedBufferLoadFillsLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/2);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroTypeMismatchedBufferLoadFillsLoadcnt) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 1; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/2, /*exec=*/0);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsTypeMismatchedExecZeroBufferLoad) {
  vmem_load(/*vgpr=*/0);
  buffer_load(/*vgpr=*/2, /*type=*/2, /*exec=*/0);
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, TypeMismatchedBufferLoadHoldsALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/2);
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, ExecZeroTypeMismatchedBufferLoadHoldsALoadcntSlot) {
  vmem_load(/*vgpr=*/0);
  for (int index = 0; index < kCapacity - 2; ++index) {
    vmem_load(/*vgpr=*/1);
  }
  buffer_load(/*vgpr=*/2, /*type=*/2, /*exec=*/0);
  vmem_load(/*vgpr=*/1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, PartialLoadcntWaitCountsTypeMismatchedBufferLoad) {
  vmem_load(/*vgpr=*/0);
  buffer_load(/*vgpr=*/2, /*type=*/2);
  wait_loadcnt(1);
  EXPECT_FALSE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest,
       PartialLoadcntWaitAllowingTypeMismatchedLoadKeepsOldestPending) {
  vmem_load(/*vgpr=*/0);
  buffer_load(/*vgpr=*/2, /*type=*/2);
  wait_loadcnt(2);
  EXPECT_TRUE(vgpr_read(0));
}

TEST_F(Gfx1250RegisterCapacityTest, TypeMismatchedBufferLoadHasNoRegisterResult) {
  buffer_load(/*vgpr=*/2, /*type=*/2);
  EXPECT_FALSE(vgpr_read(2));
}

TEST(RegisterHazardPluginTest, DebuggerReadsDoNotReportOrRetirePendingLoads) {
  for (bool scalar : {false, true}) {
    SCOPED_TRACE(scalar);
    Program program;
    program.setup();
    const auto producer = scalar ? program.emit(cdna4::build_smem(
                                       cdna4::kSLoadDwordSmem, {.sbase = 0, .sdata = 4, .imm = 1}))
                                 : program.global_load();
    const auto inspect = program.emit(cdna4::build_sopp(cdna4::kSNopSopp));
    const auto consumer =
        scalar ? program.emit(cdna4::build_sop1(cdna4::kSMovB32Sop1, {.ssrc0 = 4, .sdst = 8}))
               : program.vector_read();
    program.end();
    DiagnosticHarness h;
    ASSERT_NO_FATAL_FAILURE(h.initialize());
    const uint32_t value = 42;
    h.fixture.mem->load_image(reinterpret_cast<const uint8_t *>(&value), sizeof(value), 0x2000);
    Wavefront *wave = nullptr;
    h.probe->dispatch = [&](std::span<Wavefront *> waves) {
      ASSERT_EQ(waves.size(), 1u);
      wave = waves.front();
    };
    bool inspected = false;
    h.probe->before = [&](uint64_t pc) {
      if (pc != inspect) {
        return;
      }
      ASSERT_NE(wave, nullptr);
      auto &state = wave->ensure_memory_wait_scoreboard();
      ASSERT_EQ(state.events().size(), 1u);
      EXPECT_TRUE(reports(h.sink->str()).empty());
      const auto saved_pc = wave->pc;
      for (uint64_t inspection_pc : {producer, inspect}) {
        wave->pc = inspection_pc;
        EXPECT_EQ(scalar ? wave->debug_read_sgpr(4) : wave->debug_read_vgpr(4, 2), value);
        EXPECT_TRUE(reports(h.sink->str()).empty());
        EXPECT_EQ(state.events().size(), 1u);
        EXPECT_EQ(state.outstanding(scalar ? WaitCounterKind::Ds : WaitCounterKind::Load), 1u);
      }
      wave->pc = saved_pc;
      inspected = true;
    };
    ASSERT_NO_FATAL_FAILURE(h.run(program.words));
    EXPECT_TRUE(inspected);
    const auto output = reports(h.sink->str());
    ASSERT_EQ(output.size(), 1u) << h.sink->str();
    EXPECT_EQ(output.front().fields.at("producer_pc"), std::format("{:#x}", producer));
    EXPECT_EQ(output.front().fields.at("consumer_pc"), std::format("{:#x}", consumer));
  }
}

} // namespace
