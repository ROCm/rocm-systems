// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cdna5_sim_test_common.h"
#include "rocjitsu/vm/plugins/race_detector/plugin.h"

namespace {

using namespace rocjitsu;
using namespace rocjitsu::test::cdna5;
using plugins::race_detector::RaceDetectorPlugin;
using Code = std::vector<uint32_t>;

constexpr uint32_t kData = 0x20000;
constexpr uint8_t kSe = 1;
constexpr auto kNop = cdna5::build_sopp(cdna5::kSNopSopp)[0];
constexpr auto kSignal = cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 195})[0];
constexpr auto kWait = cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xfffd})[0];
constexpr auto kLocalSignal = cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 193})[0];
constexpr auto kLocalWait = cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xffff})[0];
constexpr auto kDrainStore = cdna5::build_sopp(cdna5::kSWaitStorecntSopp)[0];
constexpr auto kDrainLoad = cdna5::build_sopp(cdna5::kSWaitLoadcntSopp)[0];
constexpr auto kStore = cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                             {.saddr = 0, .scope = kSe, .vsrc = 5, .vaddr = 1});
constexpr auto kLoad =
    cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = 8, .vaddr = 1});
constexpr auto kInvalidate = cdna5::build_vglobal(cdna5::kGlobalInvVglobal, {.scope = kSe});

// SCC selects the first path. The second falls through to the caller's end.
Code choose(const Code &first, const Code &second) {
  Code code;
  append_instruction(code, cdna5::build_sopp(cdna5::kSCbranchScc0Sopp,
                                             {.simm16 = static_cast<uint16_t>(first.size() + 1)}));
  code.insert(code.end(), first.begin(), first.end());
  code.push_back(S_ENDPGM_GFX12);
  code.insert(code.end(), second.begin(), second.end());
  return code;
}

Code by_wave(const Code &leader, const Code &follower) {
  Code code;
  append_instruction(code, cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 4, .ssrc1 = 128}));
  const auto paths = choose(leader, follower);
  code.insert(code.end(), paths.begin(), paths.end());
  return code;
}

struct Launch {
  unsigned waves = 1;
  unsigned workers = 1;
  unsigned quantum = 1;
  unsigned clusters = 1;
  const char *config = R"({"global_max_records":128})";
};

class Gfx1250GlobalRaceTest : public ::testing::Test {
protected:
  void run(const Code &rank0, const Code &rank1, Launch launch = {}) {
    // Each wave accesses the same 32 dwords. Preserve the first work-item
    // ID in s4 to distinguish the leader from the follower at halt.
    Code code;
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 255, .sdst = 0}));
    code.push_back(kData);
    append_instruction(code, cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 128, .sdst = 1}));
    append_instruction(code,
                       cdna5::build_vop1(cdna5::kVReadfirstlaneB32Vop1, {.src0 = 256, .vdst = 4}));
    append_instruction(
        code, cdna5::build_vop2(cdna5::kVAndB32Vop2, {.src0 = 159, .vsrc1 = 0, .vdst = 1}));
    append_instruction(
        code, cdna5::build_vop2(cdna5::kVLshlrevB32Vop2, {.src0 = 130, .vsrc1 = 1, .vdst = 1}));
    append_instruction(code, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 150, .vdst = 5}));
    // TTMP6 bit zero selects the rank in a two-workgroup cluster.
    append_instruction(code,
                       cdna5::build_sopc(cdna5::kSBitcmp0B32Sopc, {.ssrc0 = 114, .ssrc1 = 128}));
    const auto paths = choose(rank0, rank1);
    code.insert(code.end(), paths.begin(), paths.end());
    code.push_back(S_ENDPGM_GFX12);

    Gfx1250Sim sim;
    ASSERT_NO_FATAL_FAILURE(sim.initialize());
    sim.cp()->set_dispatch_threads(launch.workers);
    for (auto *cu : sim.cp()->compute_units()) {
      cu->set_functional_quantum(launch.quantum);
    }
    PluginSinkConfig sinks;
    const auto &sink = sinks.emplace<StringSink>();
    sim.plugin_group = std::make_shared<ExecutionPluginGroup>(std::move(sinks));
    auto snapshots = std::make_unique<test::HaltSnapshotPlugin>();
    sim.snapshot = snapshots.get();
    ASSERT_TRUE(sim.plugin_group->add(std::move(snapshots)));
    auto detector = std::make_unique<RaceDetectorPlugin>();
    ASSERT_TRUE(detector->initialize(launch.config).succeeded());
    ASSERT_TRUE(sim.plugin_group->add(std::move(detector)));
    sim.soc->set_plugin_group(sim.plugin_group);
    sim.plugin_group->onInit();
    const auto kernel = sim.write_kernel(0x10000, code.data(), code.size());
    for (unsigned lane = 0; lane < 32; ++lane) {
      sim.memory->write32(kData + 4 * lane, 11);
    }
    test::AqlQueue queue(sim.memory, sim.cp());
    queue.dispatch_clustered(kernel, launch.clusters, 2, launch.waves * 32, 0, 512);
    step_until_xcd_halted(sim);
    report = sink.str();
    const auto &results = sim.snapshot->snapshots();
    ASSERT_EQ(results.size(), launch.clusters * launch.waves * 2);
    const auto *writer = sim.snapshot->by_wg_id(0);
    const auto *reader = sim.snapshot->by_wg_id(1);
    ASSERT_NE(writer, nullptr);
    ASSERT_NE(reader, nullptr);
    EXPECT_NE(writer->cu_id, reader->cu_id);
    const auto consumer = std::ranges::find_if(results, [launch](const auto &wave) {
      return wave.wg_id == launch.clusters * 2 - 1 && wave.sgpr(4) == (launch.waves - 1) * 32;
    });
    ASSERT_NE(consumer, results.end());
    for (unsigned lane = 0; lane < 32; ++lane) {
      loaded[lane] = consumer->vgpr(8, lane);
      preload[lane] = consumer->vgpr(9, lane);
    }
  }

  void expectReport(std::string_view kind, uint64_t address = kData) const {
    if (kind.empty()) {
      EXPECT_EQ(report.find("RACE "), std::string::npos) << report;
      return;
    }
    EXPECT_NE(report.find("type=GLOBAL "), std::string::npos) << report;
    EXPECT_NE(report.find(" reg=-1 "), std::string::npos) << report;
    EXPECT_NE(report.find(std::format(" conflict={} address={:#x} ", kind, address)),
              std::string::npos)
        << report;
    EXPECT_EQ(report.find("RACE "), report.rfind("RACE ")) << report;
  }

  std::string report;
  std::array<uint32_t, 32> loaded{}, preload{};
};

TEST_F(Gfx1250GlobalRaceTest, NoBarrierReportsBothOrdersAfterTheOtherGroupHalts) {
  for (bool readFirst : {false, true}) {
    SCOPED_TRACE(readFirst);
    Code writer, reader;
    (readFirst ? writer : reader).resize(40, kNop);
    append_instruction(writer, kStore);
    writer.push_back(kDrainStore);
    append_instruction(reader, kLoad);
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader));
    expectReport(readFirst ? "WAR" : "RAW");
    EXPECT_NE(report.find(readFirst ? "producer_wg=1 " : "producer_wg=0 "), std::string::npos)
        << report;
    const auto first = report.find("==>");
    const auto second = report.rfind("==>");
    ASSERT_NE(first, std::string::npos) << report;
    ASSERT_LT(first, second) << report;
    const auto producer = report.substr(first, report.find('\n', first) - first);
    const auto consumer = report.substr(second, report.find('\n', second) - second);
    EXPECT_NE(producer.find(readFirst ? "global_load_b32" : "global_store_b32"), std::string::npos);
    EXPECT_NE(consumer.find(readFirst ? "global_store_b32" : "global_load_b32"), std::string::npos);
    EXPECT_NE(producer.find(readFirst ? "workgroup 1" : "workgroup 0"), std::string::npos);
    EXPECT_NE(consumer.find(readFirst ? "workgroup 0" : "workgroup 1"), std::string::npos);
    EXPECT_EQ(report.find("before trace window"), std::string::npos) << report;
    for (auto value : loaded) {
      EXPECT_EQ(value, readFirst ? 11u : 22u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, ExitingGroupReleasesOnlyIfItsSignalCountedAtCompletion) {
  // Deliberately omit A's wait. With two workers, A can halt before the
  // CP drains the queued completion. If B signals a quantum later, the CP
  // has already withdrawn A's signal and B completes the round alone.
  for (bool delayed : {false, true}) {
    SCOPED_TRACE(delayed);
    Code writer, reader(delayed ? 128 : 0, kNop);
    append_instruction(writer, kStore);
    writer.insert(writer.end(), {kDrainStore, kSignal});
    reader.insert(reader.end(), {kSignal, kWait});
    append_instruction(reader, kInvalidate);
    append_instruction(reader, kLoad);
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader, {.workers = 2, .quantum = 64}));
    expectReport(delayed ? "RAW" : "");
    for (auto value : loaded) {
      EXPECT_EQ(value, 22u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, StoreDrainMustPrecedeCountedSignal) {
  Code writer, reader(32, kNop);
  append_instruction(writer, kStore);
  writer.insert(writer.end(), {kSignal, kDrainStore, kWait});
  reader.insert(reader.end(), {kSignal, kWait});
  append_instruction(reader, kInvalidate);
  append_instruction(reader, kLoad);
  reader.push_back(kDrainLoad);
  ASSERT_NO_FATAL_FAILURE(run(writer, reader));
  expectReport("RAW");
  for (auto value : loaded) {
    EXPECT_EQ(value, 22u);
  }
}

TEST_F(Gfx1250GlobalRaceTest, PartialWaitReleasesOnlyTheOldestStore) {
  constexpr auto otherStore =
      cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                           {.saddr = 0, .scope = kSe, .vsrc = 5, .vaddr = 1, .ioffset = 128});
  for (bool oldest : {true, false}) {
    SCOPED_TRACE(oldest);
    Code writer;
    append_instruction(writer, oldest ? kStore : otherStore);
    append_instruction(writer, oldest ? otherStore : kStore);
    writer.push_back(cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 1})[0]);
    writer.insert(writer.end(), {kSignal, kDrainStore, kWait});
    Code reader(32, kNop);
    reader.insert(reader.end(), {kSignal, kWait});
    append_instruction(reader, kInvalidate);
    append_instruction(reader, kLoad);
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader));
    expectReport(oldest ? "" : "RAW");
    for (auto value : loaded) {
      EXPECT_EQ(value, 22u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, FreshValueOnAColdLoadDoesNotProveVisibility) {
  Code writer;
  append_instruction(writer, kStore);
  writer.insert(writer.end(), {kDrainStore, kSignal, kWait});
  // WBINV includes an invalidate only for caches below its scope.
  enum class Acquire { None, WbInvCu, WbInvSe };
  for (auto acquire : {Acquire::None, Acquire::WbInvCu, Acquire::WbInvSe}) {
    SCOPED_TRACE(static_cast<int>(acquire));
    Code reader{kSignal, kWait};
    if (acquire != Acquire::None) {
      const uint8_t scope = acquire == Acquire::WbInvSe ? kSe : 0;
      append_instruction(reader,
                         cdna5::build_vglobal(cdna5::kGlobalWbinvVglobal, {.scope = scope}));
    }
    append_instruction(reader, kLoad);
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader));
    expectReport(acquire == Acquire::WbInvSe ? "" : "VISIBILITY");
    for (auto value : loaded) {
      EXPECT_EQ(value, 22u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, LocalOverwriteNeedsVisibilityOnlyForTheUntouchedBytes) {
  Code writer;
  append_instruction(writer, kStore);
  writer.insert(writer.end(), {kDrainStore, kSignal, kWait});
  for (bool halfStore : {false, true}) {
    for (bool halfRead : {false, true}) {
      SCOPED_TRACE(halfStore);
      SCOPED_TRACE(halfRead);
      // B overwrites A's 22 with 33 in each dword, then reads its own
      // store. Only B16 followed by B32 still reads any of A's bytes.
      Code reader{kSignal, kWait};
      append_instruction(reader, cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = 161, .vdst = 5}));
      const auto store = halfStore ? cdna5::kGlobalStoreB16Vglobal : cdna5::kGlobalStoreB32Vglobal;
      const auto load = halfRead ? cdna5::kGlobalLoadU16Vglobal : cdna5::kGlobalLoadB32Vglobal;
      append_instruction(reader, cdna5::build_vglobal(store, {.saddr = 0, .vsrc = 5, .vaddr = 1}));
      reader.push_back(kDrainStore);
      append_instruction(reader, cdna5::build_vglobal(load, {.saddr = 0, .vdst = 8, .vaddr = 1}));
      reader.push_back(kDrainLoad);
      ASSERT_NO_FATAL_FAILURE(run(writer, reader));
      expectReport(halfStore && !halfRead ? "VISIBILITY" : "", kData + 2);
      for (auto value : loaded) {
        EXPECT_EQ(value, 33u);
      }
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, WaitAcquiresOnlyTheRoundThatSetItsBit) {
  for (bool both : {false, true}) {
    SCOPED_TRACE(both);
    Code writer{kSignal, kWait};
    append_instruction(writer, kStore);
    writer.insert(writer.end(), {kDrainStore, kSignal, kWait});
    Code reader{kSignal};
    if (both) {
      reader.push_back(kWait);
    }
    reader.insert(reader.end(), 32, kNop);
    reader.insert(reader.end(), {kSignal, kWait});
    append_instruction(reader, kInvalidate);
    append_instruction(reader, kLoad);
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader));
    expectReport(both ? "" : "RAW");
    for (auto value : loaded) {
      EXPECT_EQ(value, 22u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, WarmLoadNeedsVisibilityAfterTheHandoff) {
  enum class Acquire { None, Cu, Early, Se, ScopedLoad };
  for (auto acquire :
       {Acquire::None, Acquire::Cu, Acquire::Early, Acquire::Se, Acquire::ScopedLoad}) {
    SCOPED_TRACE(static_cast<int>(acquire));
    // B reads 11 before A overwrites it. Both sides consume both rounds.
    Code writer{kSignal, kWait};
    append_instruction(writer, kStore);
    writer.insert(writer.end(), {kDrainStore, kSignal, kWait});
    Code reader;
    append_instruction(reader, cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                                    {.saddr = 0, .vdst = 9, .vaddr = 1}));
    reader.insert(reader.end(), {kDrainLoad, kSignal, kWait});
    if (acquire == Acquire::Early) {
      append_instruction(reader, kInvalidate);
    }
    reader.insert(reader.end(), 32, kNop);
    reader.insert(reader.end(), {kSignal, kWait});
    if (acquire == Acquire::Se) {
      append_instruction(reader, kInvalidate);
    } else if (acquire == Acquire::Cu) {
      append_instruction(reader, cdna5::build_vglobal(cdna5::kGlobalInvVglobal));
    }
    // An invalidate is ordered with the following load without a separate wait.
    const uint8_t scope = acquire == Acquire::ScopedLoad ? kSe : 0;
    append_instruction(reader,
                       cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal,
                                            {.saddr = 0, .vdst = 8, .scope = scope, .vaddr = 1}));
    reader.push_back(kDrainLoad);
    ASSERT_NO_FATAL_FAILURE(run(writer, reader));
    const bool visible = acquire == Acquire::Se || acquire == Acquire::ScopedLoad;
    expectReport(visible ? "" : "VISIBILITY");
    for (unsigned lane = 0; lane < 32; ++lane) {
      EXPECT_EQ(preload[lane], 11u);
      EXPECT_EQ(loaded[lane], visible || acquire == Acquire::Early ? 22u : 11u);
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, BothWorkgroupHandoffsAreNeeded) {
  enum class Missing { None, ProducerWait, RelayWait, ConsumerWait };
  for (auto missing :
       {Missing::None, Missing::ProducerWait, Missing::RelayWait, Missing::ConsumerWait}) {
    for (bool readerFirst : {false, true}) {
      SCOPED_TRACE(static_cast<int>(missing));
      SCOPED_TRACE(readerFirst);
      Code writer, relay;
      (readerFirst ? writer : relay).resize(64, kNop);
      append_instruction(writer, kStore);
      writer.insert(writer.end(), {kDrainStore, kLocalSignal, kLocalWait, kWait});
      const Code signaller = missing == Missing::ProducerWait
                                 ? Code{kLocalSignal, kSignal, kLocalWait, kWait}
                                 : Code{kLocalSignal, kLocalWait, kSignal, kWait};
      relay.push_back(kSignal);
      if (missing != Missing::RelayWait) {
        relay.push_back(kWait);
      }
      relay.push_back(kLocalSignal);
      if (missing == Missing::RelayWait) {
        relay.push_back(kWait);
      }
      relay.push_back(kLocalWait);
      Code reader{kLocalSignal};
      if (!readerFirst && missing == Missing::ConsumerWait) {
        reader.insert(reader.end(), 64, kNop);
      }
      if (missing != Missing::ConsumerWait) {
        reader.push_back(kLocalWait);
      }
      append_instruction(reader, kInvalidate);
      append_instruction(reader, kLoad);
      reader.push_back(kDrainLoad);
      if (missing == Missing::ConsumerWait) {
        reader.push_back(kLocalWait);
      }
      // The reader's own cluster wait is too late to order this load.
      reader.push_back(kWait);
      ASSERT_NO_FATAL_FAILURE(
          run(by_wave(writer, signaller), by_wave(relay, reader), {.waves = 2}));
      if (missing == Missing::None) {
        expectReport("");
        for (auto value : loaded) {
          EXPECT_EQ(value, 22u);
        }
      } else {
        expectReport(readerFirst ? "WAR" : "RAW");
        for (auto value : loaded) {
          EXPECT_EQ(value, readerFirst ? 11u : 22u);
        }
      }
    }
  }
}

TEST_F(Gfx1250GlobalRaceTest, ParallelStoresRequireOrderingButNoInvalidate) {
  for (bool ordered : {true, false}) {
    SCOPED_TRACE(ordered);
    Code writer, peer;
    append_instruction(writer, kStore);
    writer.push_back(kDrainStore);
    if (ordered) {
      writer.insert(writer.end(), {kSignal, kWait});
      peer.insert(peer.end(), {kSignal, kWait});
    }
    append_instruction(peer, kStore);
    peer.push_back(kDrainStore);
    ASSERT_NO_FATAL_FAILURE(run(writer, peer, {.workers = 2}));
    expectReport(ordered ? "" : "WAW");
  }
}

TEST_F(Gfx1250GlobalRaceTest, EqualRanksAndGenerationsInDifferentClustersDoNotOrder) {
  // TTMP9 holds the cluster X coordinate. Both clusters complete round zero.
  // Only WG0 writes and only WG3 reads. WG3 acquired WG2's first epoch.
  const auto byCluster = [](const Code &first, const Code &second) {
    Code code;
    append_instruction(code,
                       cdna5::build_sopc(cdna5::kSCmpEqU32Sopc, {.ssrc0 = 117, .ssrc1 = 128}));
    const auto paths = choose(first, second);
    code.insert(code.end(), paths.begin(), paths.end());
    return code;
  };
  const Code sync{kSignal, kWait};
  Code writer, reader(64, kNop);
  append_instruction(writer, kStore);
  writer.insert(writer.end(), {kDrainStore, kSignal, kWait});
  reader.insert(reader.end(), {kSignal, kWait});
  append_instruction(reader, kInvalidate);
  append_instruction(reader, kLoad);
  reader.push_back(kDrainLoad);
  ASSERT_NO_FATAL_FAILURE(run(byCluster(writer, sync), byCluster(sync, reader), {.clusters = 2}));
  expectReport("RAW");
  EXPECT_NE(report.find(" producer_wg=0 "), std::string::npos) << report;
  EXPECT_NE(report.find(" wg=3,0,0 "), std::string::npos) << report;
}

TEST_F(Gfx1250GlobalRaceTest, FullHistoryStillChecksRetainedBytes) {
  Code writer, reader(48, kNop);
  append_instruction(writer, kStore);
  append_instruction(writer,
                     cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal,
                                          {.saddr = 0, .vsrc = 5, .vaddr = 1, .ioffset = 128}));
  writer.push_back(kDrainStore);
  append_instruction(reader, kLoad);
  reader.push_back(kDrainLoad);
  ASSERT_NO_FATAL_FAILURE(run(writer, reader, {.config = R"({"global_max_records":2})"}));
  expectReport("RAW");
  EXPECT_NE(report.find("incomplete global coverage"), std::string::npos) << report;
  EXPECT_EQ(report.find("incomplete global coverage"), report.rfind("incomplete global coverage"));
  ASSERT_NO_FATAL_FAILURE(run(writer, reader, {.config = "{}"}));
  expectReport("");
  EXPECT_EQ(report.find("incomplete global coverage"), std::string::npos);
}

TEST(Gfx1250GlobalRaceConfigTest, RejectsInvalidBudgets) {
  for (const char *value : {"-1", "1.5", "true", "4294967296"}) {
    RaceDetectorPlugin plugin;
    const auto config = std::format(R"({{"global_max_records":{}}})", value);
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(plugin.initialize(config.c_str(), diagnostic.emitter()).failed()) << config;
    EXPECT_NE(diagnostic.message().find("global_max_records"), std::string::npos);
  }
}

} // namespace
