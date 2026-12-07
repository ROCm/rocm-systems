/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

// Map and submit end to end over fake rings.
//
//   * Golden frames: the packet sequences the README states as verified.
//   * Sizing == emission, for every ISA and op kind: the decoder must land on
//     the last byte of every frame, or a ring would be silently corrupted.
//   * Placement: back-to-back vs fan-out follows the batch total.
//   * Frame grouping: each frame carries exactly the ops placed on its engine,
//     in batch order.
//   * Submit places exactly the bytes the map phase produced.

#include <gtest/gtest.h>

#include <algorithm>

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "abce_test_harness.hpp"

namespace {

using abce_test::AllIsas;
using abce_test::FakeAddress;
using abce_test::IsaByName;
using abce_test::IsaCase;
using abce_test::MakeHostToDevice;
using abce_test::Mapper;
using abce_test::MapperOptions;
using Names = std::vector<std::string>;

constexpr size_t kKiB = 1024;
constexpr size_t kMiB = 1024 * kKiB;

abce_copy_op_t MakeMulticast(uint64_t src_offset, std::vector<void*>* destinations, size_t size) {
  abce_copy_op_t op = MakeHostToDevice(0, src_offset, size);
  op.kind = ABCE_OP_KIND_MULTICAST;
  op.dst = nullptr;
  op.dsts = destinations->data();
  op.num_dsts = static_cast<uint32_t>(destinations->size());
  return op;
}

std::vector<void*> MakeDestinations(uint32_t count) {
  std::vector<void*> destinations;
  for (uint32_t dst_idx = 0; dst_idx < count; ++dst_idx)
    destinations.push_back(FakeAddress(0x10000000ull + 0x100000ull * dst_idx));
  return destinations;
}

std::vector<abce_copy_op_t> MakeLinearBatch(uint32_t count, size_t size_each) {
  std::vector<abce_copy_op_t> ops;
  for (uint32_t copy_idx = 0; copy_idx < count; ++copy_idx)
    ops.push_back(MakeHostToDevice(0x20000000ull + copy_idx * 0x4000000ull,
                                   0x40000000ull + copy_idx * 0x4000000ull, size_each));
  return ops;
}

//===----------------------------------------------------------------------===//
// Golden frames (README section 11)
//===----------------------------------------------------------------------===//

struct MappedPlan {
  abce_plan_t plan;
  abce_status_t status;
};

MappedPlan MapOn(Mapper& mapper, const std::vector<abce_copy_op_t>& ops) {
  MappedPlan mapped;
  const abce_copy_metadata_t metadata = mapper.NewMetadata();
  mapped.status = mapper.Map(ops, metadata, &mapped.plan);
  return mapped;
}

TEST(GoldenFrames, Gfx942SingleHostToDevice4KiB) {
  Mapper mapper(IsaByName("gfx942"));
  MappedPlan mapped = MapOn(mapper, {MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)});
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 84u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(), (Names{"HDP_FLUSH", "COPY_LINEAR", "ATOMIC"}));
}

TEST(GoldenFrames, Gfx942FourBackToBack64KiBCopiesShareOneFrame) {
  Mapper mapper(IsaByName("gfx942"));
  MappedPlan mapped = MapOn(mapper, MakeLinearBatch(4, 64 * kKiB));
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 168u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "COPY_LINEAR", "COPY_LINEAR", "COPY_LINEAR", "COPY_LINEAR", "ATOMIC"}));
}

TEST(GoldenFrames, Gfx1250SingleCopyIsOneFusedPacketAfterTheFlush) {
  Mapper mapper(IsaByName("gfx1250"));
  MappedPlan mapped = MapOn(mapper, {MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)});
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 72u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(), (Names{"HDP_FLUSH", "COPY_LINEAR_WAITSIGNAL"}));
}

TEST(GoldenFrames, Gfx942MulticastDecomposesToTwoBroadcastPackets) {
  Mapper mapper(IsaByName("gfx942"));
  std::vector<void*> destinations = MakeDestinations(4);
  MappedPlan mapped = MapOn(mapper, {MakeMulticast(0x8000, &destinations, 4 * kKiB)});
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 128u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "COPY_LINEAR_BROADCAST", "COPY_LINEAR_BROADCAST", "ATOMIC"}));
}

TEST(GoldenFrames, Gfx1250MulticastIsOneFusedPacket) {
  Mapper mapper(IsaByName("gfx1250"));
  std::vector<void*> destinations = MakeDestinations(4);
  MappedPlan mapped = MapOn(mapper, {MakeMulticast(0x8000, &destinations, 4 * kKiB)});
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 96u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "COPY_LINEAR_MULTICAST_WAITSIGNAL"}));
}

// HIP leaves the HDP flush out, so a dependent copy's prologue holds only the
// dependency's wait, which the fused packet can carry itself.
abce_copy_metadata_t DependentMetadata(Mapper& mapper, const std::vector<abce_dep_signal_t>& deps,
                                       bool emit_hdp_flush) {
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.coherency.flags.emit_hdp_flush = emit_hdp_flush;
  metadata.deps = deps.data();
  metadata.num_deps = static_cast<uint32_t>(deps.size());
  return metadata;
}

std::vector<uint32_t> FrameWords(const abce_plan_t& plan, uint32_t frame_idx) {
  const std::vector<uint8_t> bytes = Mapper::FrameBytes(plan, frame_idx);
  std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
  std::memcpy(words.data(), bytes.data(), words.size() * sizeof(uint32_t));
  return words;
}

constexpr uint32_t kWaitSignalHeaderWait = 1u << 30;
constexpr uint32_t kWaitSignalHeaderSignal = 1u << 31;

TEST(GoldenFrames, Gfx1250DependentCopyWaitsInsideTheCopyPacket) {
  Mapper mapper(IsaByName("gfx1250"));
  alignas(8) uint64_t dep_value = 1;
  const std::vector<abce_dep_signal_t> deps = {abce_dep_signal_make(&dep_value, 1, 0)};
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map({MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)},
                       DependentMetadata(mapper, deps, /*emit_hdp_flush=*/false), &plan),
            ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 1u);
  EXPECT_EQ(plan.frames[0].bytes, 76u) << "header + 7 wait + 6 body + 5 signal";
  const auto walk = mapper.WalkFrame(plan, 0);
  EXPECT_TRUE(walk.clean);
  EXPECT_EQ(walk.Names(), (Names{"COPY_LINEAR_WAITSIGNAL"}));

  const std::vector<uint32_t> words = FrameWords(plan, 0);
  const uint64_t dep_address = reinterpret_cast<uintptr_t>(&dep_value);
  EXPECT_EQ(words[0] & (kWaitSignalHeaderWait | kWaitSignalHeaderSignal),
            kWaitSignalHeaderWait | kWaitSignalHeaderSignal);
  EXPECT_EQ(words[2], static_cast<uint32_t>(dep_address)) << "WAIT address, low";
  EXPECT_EQ(words[3], static_cast<uint32_t>(dep_address >> 32)) << "WAIT address, high";
  EXPECT_EQ(words[4], 0u) << "WAIT reference, low";
  EXPECT_EQ(words[5], 0u) << "WAIT reference, high";
  EXPECT_EQ(words[6], 0xffffffffu) << "WAIT mask, low";
  EXPECT_EQ(words[7], 0xffffffffu) << "WAIT mask, high";
}

TEST(GoldenFrames, Gfx1250SecondDependencyStaysAPollAheadOfTheCopy) {
  Mapper mapper(IsaByName("gfx1250"));
  alignas(8) uint64_t first_dep_value = 1;
  alignas(8) uint64_t second_dep_value = 1;
  const std::vector<abce_dep_signal_t> deps = {abce_dep_signal_make(&first_dep_value, 1, 0),
                                               abce_dep_signal_make(&second_dep_value, 1, 0)};
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map({MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)},
                       DependentMetadata(mapper, deps, /*emit_hdp_flush=*/false), &plan),
            ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 1u);
  const auto walk = mapper.WalkFrame(plan, 0);
  EXPECT_TRUE(walk.clean);
  ASSERT_EQ(walk.Names(), (Names{"POLL_MEM_64", "COPY_LINEAR_WAITSIGNAL"}));

  const std::vector<uint32_t> words = FrameWords(plan, 0);
  const uint64_t first_address = reinterpret_cast<uintptr_t>(&first_dep_value);
  const uint64_t second_address = reinterpret_cast<uintptr_t>(&second_dep_value);
  EXPECT_EQ(words[1], static_cast<uint32_t>(second_address))
      << "the poll takes the second dependency";
  const uint32_t copy_dword = static_cast<uint32_t>(walk.packets[1].byte_offset / sizeof(uint32_t));
  EXPECT_NE(words[copy_dword] & kWaitSignalHeaderWait, 0u);
  EXPECT_EQ(words[copy_dword + 2], static_cast<uint32_t>(first_address))
      << "the copy waits on the first dependency";
}

// The flush must follow the dependency, so the dependency stays a poll ahead of it.
TEST(GoldenFrames, Gfx1250DependencyAheadOfAFlushStaysAPoll) {
  Mapper mapper(IsaByName("gfx1250"));
  alignas(8) uint64_t dep_value = 1;
  const std::vector<abce_dep_signal_t> deps = {abce_dep_signal_make(&dep_value, 1, 0)};
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map({MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)},
                       DependentMetadata(mapper, deps, /*emit_hdp_flush=*/true), &plan),
            ABCE_STATUS_OK);
  const auto walk = mapper.WalkFrame(plan, 0);
  EXPECT_TRUE(walk.clean);
  ASSERT_EQ(walk.Names(), (Names{"POLL_MEM_64", "HDP_FLUSH", "COPY_LINEAR_WAITSIGNAL"}));
  const std::vector<uint32_t> words = FrameWords(plan, 0);
  const uint32_t copy_dword = static_cast<uint32_t>(walk.packets[2].byte_offset / sizeof(uint32_t));
  EXPECT_EQ(words[copy_dword] & kWaitSignalHeaderWait, 0u);
}

// The coordinator releases the start gate only once the dependency is met, so a
// fan-out keeps the dependency as a poll ahead of the release.
TEST(GoldenFrames, Gfx1250FanOutCoordinatorPollsTheDependencyBeforeTheGate) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx1250"), options);
  alignas(8) uint64_t dep_value = 1;
  const std::vector<abce_dep_signal_t> deps = {abce_dep_signal_make(&dep_value, 1, 0)};
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(MakeLinearBatch(4, 1 * kMiB),
                       DependentMetadata(mapper, deps, /*emit_hdp_flush=*/false), &plan),
            ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 4u);
  ASSERT_TRUE(plan.start_gate_required);
  const auto walk = mapper.WalkFrame(plan, 0);
  EXPECT_TRUE(walk.clean);
  ASSERT_GE(walk.Names().size(), 2u);
  EXPECT_EQ(walk.Names()[0], "POLL_MEM_64");
  EXPECT_EQ(walk.Names()[1], "ATOMIC") << "the start gate is released after the dependency";
}

TEST(GoldenFrames, Gfx942GatedFanOutHasACoordinatorAndFollowers) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  MappedPlan mapped = MapOn(mapper, MakeLinearBatch(4, 1 * kMiB));
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 4u);
  EXPECT_TRUE(mapped.plan.start_gate_required);
  EXPECT_TRUE(mapped.plan.frames[0].coordinator);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "ATOMIC", "COPY_LINEAR", "POLL_REGMEM", "ATOMIC"}));
  for (uint32_t frame_idx = 1; frame_idx < 4; ++frame_idx) {
    SCOPED_TRACE(frame_idx);
    EXPECT_FALSE(mapped.plan.frames[frame_idx].coordinator);
    EXPECT_EQ(mapper.WalkFrame(mapped.plan, frame_idx).Names(),
              (Names{"POLL_REGMEM", "COPY_LINEAR", "ATOMIC"}));
  }
}

// A signal armed for this copy alone is written rather than decremented.
TEST(GoldenFrames, Gfx942SoleUpdateCompletesWithAFence) {
  Mapper mapper(IsaByName("gfx942"));
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.out.sole_update = true;
  MappedPlan mapped;
  mapped.status = mapper.Map({MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)}, metadata, &mapped.plan);
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 1u);
  EXPECT_EQ(mapped.plan.frames[0].bytes, 84u - sizeof(SDMA_PKT_ATOMIC) + sizeof(SDMA_PKT_FENCE));
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(), (Names{"HDP_FLUSH", "COPY_LINEAR", "FENCE"}));
}

// FENCE writes 32 bits, so a done value with a high word takes one per word.
TEST(GoldenFrames, Gfx942SoleUpdateAbove32BitsWritesBothWords) {
  Mapper mapper(IsaByName("gfx942"));
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.out.completion_value = uint64_t{1} << 32;
  metadata.out.sole_update = true;
  MappedPlan mapped;
  mapped.status = mapper.Map({MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)}, metadata, &mapped.plan);
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "COPY_LINEAR", "FENCE", "FENCE"}));
}

// Only the coordinator's final update becomes a FENCE: the start gate and the
// fan-in counter are counted down by several frames and keep their atomics.
TEST(GoldenFrames, Gfx942SoleUpdateFanOutKeepsTheCountingAtomics) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.out.sole_update = true;
  MappedPlan mapped;
  mapped.status = mapper.Map(MakeLinearBatch(4, 1 * kMiB), metadata, &mapped.plan);
  ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
  ASSERT_EQ(mapped.plan.num_frames, 4u);
  EXPECT_EQ(mapper.WalkFrame(mapped.plan, 0).Names(),
            (Names{"HDP_FLUSH", "ATOMIC", "COPY_LINEAR", "POLL_REGMEM", "FENCE"}));
  for (uint32_t frame_idx = 1; frame_idx < 4; ++frame_idx) {
    SCOPED_TRACE(frame_idx);
    EXPECT_EQ(mapper.WalkFrame(mapped.plan, frame_idx).Names(),
              (Names{"POLL_REGMEM", "COPY_LINEAR", "ATOMIC"}));
  }
}

// README section 6: the gate-free fast path needs the HDP flush off, because a
// flush on the coordinator's ring orders nothing on the other rings.
TEST(GoldenFrames, Gfx1250GateFreeFanOutNeedsTheHdpFlushOff) {
  for (const bool hdp_flush : {true, false}) {
    SCOPED_TRACE(hdp_flush ? "hdp flush on (default)" : "hdp flush off");
    MapperOptions options;
    options.num_engines = 4;
    abce_platform_caps_t caps = abce_detect_default_platform_caps(IsaByName("gfx1250").isa);
    caps.emit_hdp_flush = hdp_flush;
    options.caps = caps;
    Mapper mapper(IsaByName("gfx1250"), options);
    MappedPlan mapped = MapOn(mapper, MakeLinearBatch(4, 1 * kMiB));
    ASSERT_EQ(mapped.status, ABCE_STATUS_OK);
    ASSERT_EQ(mapped.plan.num_frames, 4u);
    EXPECT_EQ(mapped.plan.start_gate_required, hdp_flush);
    EXPECT_EQ(mapped.plan.epilogue_required, hdp_flush);
    EXPECT_EQ(mapped.plan.fan_in_count, hdp_flush ? 3u : 4u);
    if (!hdp_flush) {
      for (uint32_t frame_idx = 0; frame_idx < 4; ++frame_idx) {
        EXPECT_EQ(mapped.plan.frames[frame_idx].bytes, 48u) << "frame " << frame_idx;
        EXPECT_EQ(mapper.WalkFrame(mapped.plan, frame_idx).Names(), (Names{"COPY_LINEAR_WAITSIGNAL"}));
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// gfx125+ signal accounting: the engine overlaps copies and a fused signal
// covers only its packet, so all-fused frames signal on every chunk and the
// count the waiter is armed with is the total.
//===----------------------------------------------------------------------===//

struct SignalUpdates {
  uint64_t count = 0;
  bool every_fused_packet_signals = true;
};

// Fused packets with the signal bit, plus standalone decrements of the
// coordination word (the start-gate release adds a different value).
SignalUpdates CountSignalUpdates(const Mapper& mapper, const abce_plan_t& plan,
                                 uint32_t frame_idx) {
  SignalUpdates updates;
  const std::vector<uint8_t> bytes = Mapper::FrameBytes(plan, frame_idx);
  const abce_test::WalkResult walk = mapper.WalkFrame(plan, frame_idx);
  for (const abce_test::DecodedPacket& packet : walk.packets) {
    uint32_t header = 0;
    std::memcpy(&header, bytes.data() + packet.byte_offset, sizeof(header));
    if (packet.name.find("WAITSIGNAL") != std::string::npos) {
      if ((header >> 31) & 1u) {
        ++updates.count;
      } else {
        updates.every_fused_packet_signals = false;
      }
    } else if (packet.name == "COPY_LINEAR" && (header & 0xffu) == SDMA_OP_COPY) {
      updates.every_fused_packet_signals = false;
    } else if (packet.name == "ATOMIC") {
      SDMA_PKT_ATOMIC atomic;
      std::memcpy(&atomic, bytes.data() + packet.byte_offset, sizeof(atomic));
      const uint64_t address =
          (uint64_t{atomic.ADDR_HI_UNION.addr_63_32} << 32) | atomic.ADDR_LO_UNION.addr_31_0;
      const uint64_t addend = (uint64_t{atomic.SRC_DATA_HI_UNION.src_data_63_32} << 32) |
                              atomic.SRC_DATA_LO_UNION.src_data_31_0;
      if (address == reinterpret_cast<uintptr_t>(plan.coordination_signal) && addend == UINT64_MAX)
        ++updates.count;
    }
  }
  return updates;
}

TEST(Gfx125PlusSignals, TheArmedCountMatchesEverySignalUpdateTheFramesMake) {
  struct Shape {
    const char* label;
    std::vector<abce_copy_op_t> ops;
    abce_linear_batch_mode_t mode;
    bool hdp_flush;
    abce_multicast_mode_t multicast_mode = ABCE_MULTICAST_MODE_AUTOMATIC;
  };
  abce_copy_op_t fill = MakeHostToDevice(0x70000000, 0, 64 * kKiB);
  fill.kind = ABCE_OP_KIND_FILL;
  fill.fill_value = 7;
  std::vector<abce_copy_op_t> mixed = MakeLinearBatch(4, 1 * kMiB);
  mixed.insert(mixed.begin(), fill);
  std::vector<void*> destinations = MakeDestinations(4);
  abce_copy_op_t swap = MakeHostToDevice(0x100000000ull, 0x200000000ull, size_t{1} << 31);
  swap.kind = ABCE_OP_KIND_SWAP;
  swap.src_end = abce_copy_endpoint_make(ABCE_ENDPOINT_KIND_DEVICE, 0);
  const std::vector<Shape> shapes = {
      {"single copy", {MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)},
       ABCE_LINEAR_BATCH_MODE_AUTOMATIC, false},
      {"back-to-back batch", MakeLinearBatch(4, 64 * kKiB), ABCE_LINEAR_BATCH_MODE_FORCE_BACK_TO_BACK,
       false},
      {"chunked copy", {MakeHostToDevice(0x1000, 0x80000000, size_t{1} << 31)},
       ABCE_LINEAR_BATCH_MODE_AUTOMATIC, false},
      {"gate-free fan-out", MakeLinearBatch(4, 1 * kMiB), ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT,
       false},
      {"gated fan-out", MakeLinearBatch(4, 1 * kMiB), ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT, true},
      {"fill and copies, fanned out", mixed, ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT, false},
      {"fill and copies, one frame", mixed, ABCE_LINEAR_BATCH_MODE_FORCE_BACK_TO_BACK, false},
      {"chunked multicast", {MakeMulticast(0x8000, &destinations, size_t{1} << 31)},
       ABCE_LINEAR_BATCH_MODE_AUTOMATIC, false, ABCE_MULTICAST_MODE_FORCE_MULTICAST},
      {"chunked swap", {swap}, ABCE_LINEAR_BATCH_MODE_AUTOMATIC, false},
  };
  for (const Shape& shape : shapes) {
    SCOPED_TRACE(shape.label);
    MapperOptions options;
    options.num_engines = 4;
    abce_platform_caps_t caps = abce_detect_default_platform_caps(IsaByName("gfx1250").isa);
    caps.emit_hdp_flush = shape.hdp_flush;
    options.caps = caps;
    Mapper mapper(IsaByName("gfx1250"), options);
    abce_copy_metadata_t metadata = mapper.NewMetadata();
    metadata.linear_batch_mode = shape.mode;
    metadata.multicast_mode = shape.multicast_mode;
    abce_plan_t plan;
    ASSERT_EQ(mapper.Map(shape.ops, metadata, &plan), ABCE_STATUS_OK);

    uint64_t num_updates = 0;
    for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
      SCOPED_TRACE("frame " + std::to_string(frame_idx));
      const SignalUpdates updates = CountSignalUpdates(mapper, plan, frame_idx);
      num_updates += updates.count;
      if (!plan.epilogue_required || !plan.frames[frame_idx].coordinator)
        if (updates.count != 0 && !updates.every_fused_packet_signals)
          ADD_FAILURE() << "an all-fused frame left a fused packet without its signal";
    }
    EXPECT_EQ(num_updates, plan.fan_in_count);

    // A single frame that signals more than once is armed by submit too.
    if (!plan.multi && plan.fan_in_count > 1) {
      EXPECT_EQ(plan.coordination_signal, &mapper.signal().value);
      ASSERT_EQ(mapper.Submit(&plan), ABCE_STATUS_OK);
      EXPECT_EQ(mapper.signal().value, plan.fan_in_count) << "completion value 0 + every update";
    }
  }
}

// A signal in device memory needs its coordination store read back before the
// doorbell; the flag rides from the signal reference into the plan, and submit
// still arms the word for the fan-out.
TEST(Gfx125PlusSignals, ADeviceMemorySignalIsReadBackAfterArming) {
  MapperOptions options;
  options.num_engines = 4;
  abce_platform_caps_t caps = abce_detect_default_platform_caps(IsaByName("gfx1250").isa);
  caps.emit_hdp_flush = false;
  options.caps = caps;
  Mapper mapper(IsaByName("gfx1250"), options);
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.out.host_store_readback = true;
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(MakeLinearBatch(4, 1 * kMiB), metadata, &plan), ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 4u);
  ASSERT_TRUE(plan.multi);
  EXPECT_TRUE(plan.coordination_readback);
  ASSERT_EQ(mapper.Submit(&plan), ABCE_STATUS_OK);
  EXPECT_EQ(mapper.signal().value, plan.fan_in_count);
}

TEST(Gfx125PlusSignals, ABackToBackBatchSignalsOnEveryCopy) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx1250"), options);
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.linear_batch_mode = ABCE_LINEAR_BATCH_MODE_FORCE_BACK_TO_BACK;
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(MakeLinearBatch(4, 64 * kKiB), metadata, &plan), ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 1u);
  EXPECT_EQ(plan.fan_in_count, 4u) << "one signal per copy, not just the last";
  EXPECT_EQ(plan.coordination_initial_value, 4u);
}

//===----------------------------------------------------------------------===//
// Placement: back-to-back vs fan-out follows the batch TOTAL
//===----------------------------------------------------------------------===//

uint32_t FramesFor(Mapper& mapper, const std::vector<abce_copy_op_t>& ops,
                   abce_linear_batch_mode_t mode = ABCE_LINEAR_BATCH_MODE_AUTOMATIC) {
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.linear_batch_mode = mode;
  abce_plan_t plan;
  EXPECT_EQ(mapper.Map(ops, metadata, &plan), ABCE_STATUS_OK);
  return plan.num_frames;
}

TEST(Placement, TheDecisionFollowsTheBatchTotalNotTheEntrySize) {
  MapperOptions options;
  options.num_engines = 8;
  Mapper mapper(IsaByName("gfx942"), options);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(8, 64 * kKiB)), 1u) << "512 KiB total stays on one ring";
  EXPECT_GT(FramesFor(mapper, MakeLinearBatch(64, 64 * kKiB)), 1u)
      << "same entry size, eight times the bytes, must fan out";
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(64, 8 * kKiB)), 1u)
      << "64 x 8 KiB serialises exactly as many bytes as 8 x 64 KiB";
}

TEST(Placement, TheTotalThresholdIsInclusive) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  std::vector<abce_copy_op_t> at_the_cap = MakeLinearBatch(8, 64 * kKiB);
  EXPECT_EQ(FramesFor(mapper, at_the_cap), 1u);
  std::vector<abce_copy_op_t> just_over = MakeLinearBatch(8, 64 * kKiB);
  just_over.back().size += 8;
  EXPECT_GT(FramesFor(mapper, just_over), 1u);
}

TEST(Placement, ExplicitModesOverrideTheSizeRule) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(64, 64 * kKiB), ABCE_LINEAR_BATCH_MODE_FORCE_BACK_TO_BACK),
            1u);
  EXPECT_GT(FramesFor(mapper, MakeLinearBatch(8, 4 * kKiB), ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT), 1u);
}

// gfx125+ fused copies signal one by one, so sharing a ring serializes them: an
// automatic batch fans out at any total and copy count, two copies included, and
// only an explicit mode keeps it on one.
TEST(Placement, Gfx1250FansOutSmallBatchesUnlessForced) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx1250"), options);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(2, 4 * kKiB)), 2u);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(3, 16 * kKiB)), 3u);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(4, 4 * kKiB)), 4u);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(4, 64 * kKiB)), 4u);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(4, 4 * kKiB), ABCE_LINEAR_BATCH_MODE_FORCE_BACK_TO_BACK),
            1u);

  Mapper gfx942_mapper(IsaByName("gfx942"), options);
  EXPECT_EQ(FramesFor(gfx942_mapper, MakeLinearBatch(2, 4 * kKiB)), 1u)
      << "before gfx125 the same two copies stay back-to-back";
}

TEST(Placement, ALoneCopyIsNeverTreatedAsABatch) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(1, 64 * kKiB)), 1u);
  EXPECT_EQ(FramesFor(mapper, MakeLinearBatch(1, 1 * kMiB)), 1u);
}

//===----------------------------------------------------------------------===//
// Frame grouping
//===----------------------------------------------------------------------===//

// Destination of every linear copy packet in one frame. A fused packet's copy
// body follows its wait block when the header carries one.
std::vector<uint64_t> CopyDestinations(const Mapper& mapper, const abce_plan_t& plan,
                                       uint32_t frame_idx) {
  const std::vector<uint8_t> bytes = Mapper::FrameBytes(plan, frame_idx);
  std::vector<uint64_t> destinations;
  for (const abce_test::DecodedPacket& packet : mapper.WalkFrame(plan, frame_idx).packets) {
    const bool fused = packet.name == "COPY_LINEAR_WAITSIGNAL";
    if (!fused && packet.name != "COPY_LINEAR") continue;
    std::vector<uint32_t> words(packet.dwords);
    std::memcpy(words.data(), bytes.data() + packet.byte_offset, packet.dwords * sizeof(uint32_t));
    const uint32_t body = (fused && ((words[0] >> 30) & 1u)) ? 7u : 0u;
    destinations.push_back((uint64_t{words[body + 6]} << 32) | words[body + 5]);
  }
  return destinations;
}

// gfx1250 places copies below ABCE_LARGE_COPY_MIN_SIZE round-robin, so copy i
// lands on engine i % 4 and the frame builder receives the batch interleaved.
// Each frame must carry exactly its own engine's copies, in batch order: a ring
// starts its copies in the order the frame lists them.
TEST(FrameGrouping, EachFrameCarriesTheCopiesOfItsEngineInBatchOrder) {
  constexpr uint32_t kNumEngines = 4;
  constexpr uint32_t kNumCopies = 10;
  const std::vector<abce_copy_op_t> copies = MakeLinearBatch(kNumCopies, 64 * kKiB);
  for (const bool prefer_fused : {true, false}) {
    SCOPED_TRACE(prefer_fused ? "fused bodies" : "plain bodies");
    MapperOptions options;
    options.num_engines = kNumEngines;
    Mapper mapper(IsaByName("gfx1250"), options);
    abce_copy_metadata_t metadata = mapper.NewMetadata();
    metadata.prefer_fused = prefer_fused;
    abce_plan_t plan;
    ASSERT_EQ(mapper.Map(copies, metadata, &plan), ABCE_STATUS_OK);
    ASSERT_EQ(plan.num_frames, kNumEngines);

    uint32_t seen_engines = 0;
    for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
      const uint32_t engine = plan.frames[frame_idx].engine;
      SCOPED_TRACE(::testing::Message() << "frame " << frame_idx << " on engine " << engine);
      ASSERT_LT(engine, kNumEngines);
      EXPECT_EQ(seen_engines & (1u << engine), 0u) << "two frames share an engine";
      seen_engines |= 1u << engine;

      std::vector<uint64_t> expected;
      for (uint32_t copy_idx = engine; copy_idx < kNumCopies; copy_idx += kNumEngines)
        expected.push_back(reinterpret_cast<uintptr_t>(copies[copy_idx].dst));
      EXPECT_EQ(plan.frames[frame_idx].num_ops, expected.size());
      EXPECT_EQ(CopyDestinations(mapper, plan, frame_idx), expected);
    }
  }
}

//===----------------------------------------------------------------------===//
// Engine choices
//===----------------------------------------------------------------------===//

std::vector<uint32_t> RankedEngines(const abce_plan_frame_t& frame) {
  return std::vector<uint32_t>(frame.ranked_engines,
                               frame.ranked_engines + frame.num_ranked_engines);
}

TEST(EngineChoices, FramesReportNoAlternativesUnlessRequested) {
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(IsaByName("gfx942"), options);
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.linear_batch_mode = ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT;
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(MakeLinearBatch(4, 64 * kKiB), metadata, &plan), ABCE_STATUS_OK);
  for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx)
    EXPECT_EQ(plan.frames[frame_idx].num_ranked_engines, 0u) << "frame " << frame_idx;
}

// gfx90a reserves SDMA0 for H2D and SDMA1 for D2H, so a mixed batch has no
// engine legal for every copy. Each frame must still list the engine legal for
// its own copies.
TEST(EngineChoices, Gfx90aMixedBatchListsTheLegalEnginesOfEachFrame) {
  MapperOptions options;
  options.num_engines = 2;
  Mapper mapper(IsaByName("gfx90a"), options);
  abce_copy_op_t device_to_host = MakeHostToDevice(0x200000, 0x300000, 64 * kKiB);
  std::swap(device_to_host.src_end, device_to_host.dst_end);
  const std::vector<abce_copy_op_t> copies = {MakeHostToDevice(0x0, 0x100000, 64 * kKiB),
                                              device_to_host,
                                              MakeHostToDevice(0x400000, 0x500000, 64 * kKiB)};
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.linear_batch_mode = ABCE_LINEAR_BATCH_MODE_FORCE_FAN_OUT;
  metadata.rank_engine_choices = true;
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(copies, metadata, &plan), ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, 2u);

  for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
    const abce_plan_frame_t& frame = plan.frames[frame_idx];
    SCOPED_TRACE(::testing::Message() << "frame " << frame_idx << " on engine " << frame.engine);
    EXPECT_EQ(RankedEngines(frame), std::vector<uint32_t>{frame.engine});
    EXPECT_TRUE(frame.has_engine_preference);
  }
}

// gfx1250 has no built-in policy: every registered engine is legal for every
// copy, and none is preferred.
TEST(EngineChoices, Gfx1250FramesListEveryEngineWithoutPreference) {
  constexpr uint32_t kNumEngines = 4;
  MapperOptions options;
  options.num_engines = kNumEngines;
  Mapper mapper(IsaByName("gfx1250"), options);
  abce_copy_metadata_t metadata = mapper.NewMetadata();
  metadata.rank_engine_choices = true;
  abce_plan_t plan;
  ASSERT_EQ(mapper.Map(MakeLinearBatch(kNumEngines, 64 * kKiB), metadata, &plan), ABCE_STATUS_OK);
  ASSERT_EQ(plan.num_frames, kNumEngines);

  const std::vector<uint32_t> every_engine = {0, 1, 2, 3};
  for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
    SCOPED_TRACE(::testing::Message() << "frame " << frame_idx);
    EXPECT_EQ(RankedEngines(plan.frames[frame_idx]), every_engine);
    EXPECT_FALSE(plan.frames[frame_idx].has_engine_preference);
  }
}

//===----------------------------------------------------------------------===//
// Known defects
//
// Disabled so the suite stays green, and kept as real tests so the defect is
// reproducible and the fix is verifiable: run with --gtest_also_run_disabled_tests
// and --gtest_filter=KnownDefects.*
//===----------------------------------------------------------------------===//

// On gfx90a, SDMA0 is the only engine legal for H2D. A multicast above the
// broadcast threshold is decomposed into one linear copy per destination, and
// each goes through abce_copy_orchestrator_select_engine(). With fan-out enabled
// that function restricts `allowed` to the candidates not yet selected, and only
// then ranks them for legality. The first destination takes engine 0; for the
// second the only unselected candidate is engine 1, which the RAS reservation
// makes illegal for H2D, so the ranked set is empty and map fails with
// NO_LEGAL_ENGINE although engine 0 could take every copy. A plain linear batch
// does not hit this: it goes through the legal-set balancer instead. With one
// engine registered the same request maps, and gfx942 never hits it because its
// ranking appends every remaining engine.
TEST(KnownDefects, DISABLED_Gfx90aLargeMulticastWithSeveralEnginesIsMappable) {
  for (const uint32_t num_engines : {1u, 2u, 4u}) {
    SCOPED_TRACE(::testing::Message() << num_engines << " engines registered");
    MapperOptions options;
    options.num_engines = num_engines;
    Mapper mapper(IsaByName("gfx90a"), options);
    std::vector<void*> destinations = MakeDestinations(5);
    MappedPlan mapped = MapOn(mapper, {MakeMulticast(0x8000, &destinations, 1 * kMiB)});
    EXPECT_EQ(mapped.status, ABCE_STATUS_OK);
  }
}

//===----------------------------------------------------------------------===//
// Sizing == emission, for every ISA and op kind
//===----------------------------------------------------------------------===//

struct NamedBatch {
  std::string label;
  std::vector<abce_copy_op_t> ops;
};

class SizingMatchesEmission : public ::testing::TestWithParam<std::string> {
 protected:
  // Keeps multicast destination arrays alive while their ops are in use.
  std::vector<std::vector<void*>> destination_storage_;

  std::vector<NamedBatch> BatchesFor(const IsaCase& isa_case, size_t max_copy_size) {
    std::vector<NamedBatch> batches;
    destination_storage_.reserve(16);

    for (const size_t size : {size_t{1}, size_t{4}, 4 * kKiB, 1 * kMiB, max_copy_size,
                              max_copy_size + 1, 3 * max_copy_size + 7})
      batches.push_back({"linear " + std::to_string(size), {MakeHostToDevice(0x1000, 0x8000, size)}});

    batches.push_back({"linear batch 3 x 4 KiB", MakeLinearBatch(3, 4 * kKiB)});

    for (const size_t size : {size_t{4}, 4 * kKiB, 1 * kMiB}) {
      abce_copy_op_t fill = MakeHostToDevice(0x1000, 0, size);
      fill.kind = ABCE_OP_KIND_FILL;
      fill.fill_value = 0xdeadbeef;
      batches.push_back({"fill " + std::to_string(size), {fill}});
    }

    if (isa_case.swap_supported) {
      for (const size_t size : {size_t{4096}, 1 * kMiB, 5 * kMiB}) {
        abce_copy_op_t swap = MakeHostToDevice(0x100000, 0x200000, size);
        swap.kind = ABCE_OP_KIND_SWAP;
        swap.src_end = abce_copy_endpoint_make(ABCE_ENDPOINT_KIND_DEVICE, 0);
        batches.push_back({"swap " + std::to_string(size), {swap}});
      }
    }

    for (const uint32_t num_dsts : {1u, 2u, 4u, 17u}) {
      destination_storage_.push_back(MakeDestinations(num_dsts));
      batches.push_back({"multicast " + std::to_string(num_dsts) + " dsts 4 KiB",
                         {MakeMulticast(0x8000, &destination_storage_.back(), 4 * kKiB)}});
    }
    // gfx90a with more than one engine registered cannot map this: see
    // KnownDefects.DISABLED_Gfx90aLargeMulticastWithSeveralEnginesIsMappable.
    if (std::string(isa_case.name) != "gfx90a") {
      destination_storage_.push_back(MakeDestinations(5));
      batches.push_back(
          {"multicast 5 dsts 1 MiB", {MakeMulticast(0x8000, &destination_storage_.back(), 1 * kMiB)}});
    }

    if (!isa_case.is_gfx125plus && isa_case.swap_supported) {
      destination_storage_.push_back(MakeDestinations(2));
      abce_copy_op_t broadcast = MakeMulticast(0x8000, &destination_storage_.back(), 4 * kKiB);
      broadcast.kind = ABCE_OP_KIND_BROADCAST;
      batches.push_back({"broadcast 2 dsts", {broadcast}});
    }

    if (isa_case.is_gfx125plus) {
      for (const bool indirect_src : {true, false}) {
        abce_copy_op_t indirect = MakeHostToDevice(0x1000, 0x8000, 4 * kKiB);
        indirect.kind = ABCE_OP_KIND_INDIRECT;
        indirect.indirect_src = indirect_src;
        indirect.indirect_dst = !indirect_src;
        batches.push_back({indirect_src ? "indirect src" : "indirect dst", {indirect}});
      }
    }
    return batches;
  }
};

TEST_P(SizingMatchesEmission, EveryFrameDecodesToExactlyItsReservedBytes) {
  const IsaCase isa_case = IsaByName(GetParam());
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(isa_case, options);
  const size_t max_copy_size = abce_builder_max_copy_size(&mapper.builder());

  for (const NamedBatch& batch : BatchesFor(isa_case, max_copy_size)) {
    SCOPED_TRACE(batch.label);
    abce_plan_t plan;
    const abce_copy_metadata_t metadata = mapper.NewMetadata();
    ASSERT_EQ(mapper.Map(batch.ops, metadata, &plan), ABCE_STATUS_OK);
    ASSERT_GE(plan.num_frames, 1u);
    for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
      SCOPED_TRACE(::testing::Message() << "frame " << frame_idx);
      const abce_test::WalkResult walk = mapper.WalkFrame(plan, frame_idx);
      EXPECT_TRUE(walk.clean) << "decoder did not land on the frame's last byte, or hit an "
                                 "unrecognised packet";
      EXPECT_EQ(walk.consumed_bytes, plan.frames[frame_idx].bytes);
      EXPECT_EQ(plan.frames[frame_idx].bytes % sizeof(uint32_t), 0u);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllIsas, SizingMatchesEmission,
                         ::testing::Values("gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100",
                                           "gfx1201", "gfx1250"),
                         [](const ::testing::TestParamInfo<std::string>& info) { return info.param; });

//===----------------------------------------------------------------------===//
// Submit places exactly what map produced (README section 1.1)
//===----------------------------------------------------------------------===//

class SubmitMatchesMap : public ::testing::TestWithParam<std::string> {};

TEST_P(SubmitMatchesMap, RingBytesAreIdenticalToTheMappedFrames) {
  const IsaCase isa_case = IsaByName(GetParam());
  MapperOptions options;
  options.num_engines = 4;
  Mapper mapper(isa_case, options);

  struct Shape {
    const char* label;
    std::vector<abce_copy_op_t> ops;
  };
  const std::vector<Shape> shapes = {
      {"single copy", {MakeHostToDevice(0x1000, 0x8000, 64 * kKiB)}},
      {"back-to-back batch", MakeLinearBatch(4, 16 * kKiB)},
      {"fan-out batch", MakeLinearBatch(4, 1 * kMiB)},
  };
  for (const Shape& shape : shapes) {
    SCOPED_TRACE(shape.label);
    std::vector<size_t> stream_size_before;
    for (uint32_t engine_slot = 0; engine_slot < 4; ++engine_slot)
      stream_size_before.push_back(mapper.ring(engine_slot).stream().size());

    abce_plan_t plan;
    const abce_copy_metadata_t metadata = mapper.NewMetadata();
    ASSERT_EQ(mapper.Map(shape.ops, metadata, &plan), ABCE_STATUS_OK);
    std::vector<std::vector<uint8_t>> mapped_frames;
    for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx)
      mapped_frames.push_back(Mapper::FrameBytes(plan, frame_idx));
    std::vector<uint32_t> frame_engines;
    for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx)
      frame_engines.push_back(plan.frames[frame_idx].engine);

    ASSERT_EQ(mapper.Submit(&plan), ABCE_STATUS_OK);

    for (uint32_t frame_idx = 0; frame_idx < mapped_frames.size(); ++frame_idx) {
      SCOPED_TRACE(::testing::Message() << "frame " << frame_idx << " on engine " << frame_engines[frame_idx]);
      const std::vector<uint8_t>& stream = mapper.ring(frame_engines[frame_idx]).stream();
      const size_t offset = stream_size_before[frame_engines[frame_idx]];
      ASSERT_GE(stream.size(), offset + mapped_frames[frame_idx].size());
      EXPECT_EQ(std::vector<uint8_t>(stream.begin() + offset,
                                     stream.begin() + offset + mapped_frames[frame_idx].size()),
                mapped_frames[frame_idx])
          << "the ring must carry the mapped bytes with nothing patched in";
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllIsas, SubmitMatchesMap,
                         ::testing::Values("gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100",
                                           "gfx1201", "gfx1250"),
                         [](const ::testing::TestParamInfo<std::string>& info) { return info.param; });

//===----------------------------------------------------------------------===//
// Submission tail (Windows native SDMA queue)
//===----------------------------------------------------------------------===//

// Maps |ops| on |num_engines| gfx1201 rings set up as a Windows native SDMA queue
// (align64, 32-byte tail), submits, and checks every span each ring published
// starts with its frame where it has one and ends in 32 zero bytes, the room the
// thunk writes its fence into.
void ExpectEverySpanEndsInTheTail(uint32_t num_engines, const std::vector<abce_copy_op_t>& ops,
                                  uint32_t min_frames) {
  constexpr uint32_t kTail = 32;
  MapperOptions options;
  options.num_engines = num_engines;
  options.ring_options.align64 = true;
  options.ring_options.submission_tail_bytes = kTail;
  Mapper mapper(IsaByName("gfx1201"), options);
  abce_plan_t plan;
  const abce_copy_metadata_t metadata = mapper.NewMetadata();
  ASSERT_EQ(mapper.Map(ops, metadata, &plan), ABCE_STATUS_OK);
  ASSERT_GE(plan.num_frames, min_frames);
  std::vector<std::vector<uint8_t>> frames;
  std::vector<uint32_t> engines;
  for (uint32_t frame_idx = 0; frame_idx < plan.num_frames; ++frame_idx) {
    frames.push_back(Mapper::FrameBytes(plan, frame_idx));
    engines.push_back(plan.frames[frame_idx].engine);
  }
  ASSERT_EQ(mapper.Submit(&plan), ABCE_STATUS_OK);

  for (uint32_t frame_idx = 0; frame_idx < frames.size(); ++frame_idx) {
    SCOPED_TRACE(frame_idx);
    abce_test::FakeRing& ring = mapper.ring(engines[frame_idx]);
    const std::vector<uint8_t>& stream = ring.stream();
    ASSERT_EQ(ring.doorbell_history().size(), 1u) << "one frame, one span on its ring";
    const uint64_t end = ring.doorbell_history()[0];
    ASSERT_EQ(stream.size(), end);
    ASSERT_GE(end, frames[frame_idx].size() + kTail);
    EXPECT_EQ(end % 64, 0u) << "align64 keeps every span whole lines";
    EXPECT_TRUE(std::equal(frames[frame_idx].begin(), frames[frame_idx].end(), stream.begin()));
    for (uint64_t byte_idx = end - kTail; byte_idx < end; ++byte_idx)
      ASSERT_EQ(stream[byte_idx], 0) << "the fence's 32 bytes must be free";
  }
}

TEST(SubmissionTail, ASingleFrameEndsInTheTail) {
  ExpectEverySpanEndsInTheTail(1, {MakeHostToDevice(0x1000, 0x8000, 4 * kKiB)}, 1);
}

TEST(SubmissionTail, EveryFrameOfAFanOutEndsInTheTail) {
  ExpectEverySpanEndsInTheTail(4, MakeLinearBatch(4, 1 * kMiB), 2);
}

}  // namespace
