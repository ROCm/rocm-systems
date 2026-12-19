// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"
#include "rocjitsu/vm/amdgpu/sdma/packet_format.h"

#include "util/bit.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace rocjitsu::amdgpu {
namespace {

enum class SdmaPacketExecutionOutcome {
  Complete,
  NeedInput,
  Unavailable,
  Faulted,
  CacheMaintenanceFailed,
  Malformed,
};

struct SdmaPacketExecutionResult {
  SdmaPacketExecutionOutcome outcome = SdmaPacketExecutionOutcome::Malformed;
  std::size_t packet_dwords = 0;
  std::size_t required_dwords = 0;
  bool operation_committed = false;
  bool completion_published = false;
  bool retire_packet = false;
  std::optional<uint32_t> malformed_header = std::nullopt;
};

constexpr uint8_t kOpNop = 0;
constexpr uint8_t kOpCopy = 1;
constexpr uint8_t kOpWrite = 2;
constexpr uint8_t kOpIndirect = 4;
constexpr uint8_t kOpFence = 5;
constexpr uint8_t kOpTrap = 6;
constexpr uint8_t kOpPollRegmem = 8;
constexpr uint8_t kOpConditionalExecute = 9;
constexpr uint8_t kOpAtomic = 10;
constexpr uint8_t kOpConstantFill = 11;
constexpr uint8_t kOpPtePde = 12;
constexpr uint8_t kOpTimestamp = 13;
constexpr uint8_t kOpRegisterWrite = 14;
constexpr uint8_t kOpGcr = 17;
constexpr uint8_t kOpHdpFlush = 0x26;

constexpr uint8_t kSubopLinear = 0;
constexpr uint8_t kSubopLinearRect = 4;
constexpr uint8_t kSubopLinearSwap = 9;
constexpr uint8_t kSubopLargeSubWindow = 36;
constexpr uint8_t kSubopFence64 = 2;
constexpr uint8_t kSubopPollMemory64 = 5;
constexpr uint8_t kAtomicAdd32 = 15;
constexpr uint8_t kAtomicAdd64 = 47;
constexpr uint8_t kSignalAdd64 = 0x6f;
constexpr uint8_t kSignalSub64 = 0x70;

constexpr std::size_t kTransferBytes = 4096;
constexpr std::size_t kSwapSteps = 4;
constexpr std::size_t kCopyLinearDwords = 7;
constexpr std::size_t kCopyBroadcastDwords = 9;
constexpr std::size_t kCopyLinearRectDwords = 13;
constexpr std::size_t kCopyLargeSubWindowDwords = 20;
constexpr std::size_t kFenceDwords = 4;
constexpr std::size_t kFence64Dwords = 5;
constexpr std::size_t kTrapDwords = 2;
constexpr std::size_t kPollDwords = 6;
constexpr std::size_t kPoll64Dwords = 8;
constexpr std::size_t kAtomicDwords = 8;
constexpr std::size_t kFillDwords = 5;
constexpr std::size_t kPtePdeGenerateDwords = 10;
constexpr uint8_t kFillSizeDword = 2;
constexpr std::size_t kTimestampDwords = 3;
constexpr std::size_t kIndirectDwords = 6;
constexpr std::size_t kConditionalDwords = 5;
constexpr std::size_t kRegisterWriteDwords = 3;
constexpr std::size_t kWaitDwords = 7;
constexpr std::size_t kCopyBodyDwords = 6;
constexpr std::size_t kSignalDwords = 5;

uint64_t join(uint32_t low, uint32_t high) {
  return static_cast<uint64_t>(low) | (static_cast<uint64_t>(high) << 32);
}

bool compare(uint32_t function, uint64_t value, uint64_t reference) {
  switch (function) {
  case 0:
    return true;
  case 1:
    return value < reference;
  case 2:
    return value <= reference;
  case 3:
    return value == reference;
  case 4:
    return value != reference;
  case 5:
    return value >= reference;
  case 6:
    return value > reference;
  default:
    return true;
  }
}

bool valid_range(uint64_t address, uint64_t size) {
  return size != 0 && size - 1 <= std::numeric_limits<uint64_t>::max() - address;
}

SdmaPacketExecutionOutcome map_outcome(VmAccessOutcome outcome) {
  switch (outcome) {
  case VmAccessOutcome::Complete:
    return SdmaPacketExecutionOutcome::Complete;
  case VmAccessOutcome::Unavailable:
    return SdmaPacketExecutionOutcome::Unavailable;
  case VmAccessOutcome::Faulted:
    return SdmaPacketExecutionOutcome::Faulted;
  case VmAccessOutcome::Malformed:
    return SdmaPacketExecutionOutcome::Malformed;
  case VmAccessOutcome::Revoked:
    return SdmaPacketExecutionOutcome::Faulted;
  }
  return SdmaPacketExecutionOutcome::Malformed;
}

} // namespace

class SdmaPacketContinuation::Impl {
public:
  enum class Kind {
    Nop,
    Copy,
    Fence,
    Trap,
    Poll,
    Atomic,
    Fill,
    GeneratePtes,
    Timestamp,
    Gcr,
    HdpFlush,
    HdpPoll,
    Write,
    Indirect,
    Conditional,
    RegisterWrite,
  };

  class Frame {
  public:
    std::vector<uint32_t> words;
    std::size_t at = 0;
    bool root = false;
  };

  class Operation {
  public:
    Kind kind = Kind::Nop;
    std::size_t dwords = 0;
    std::size_t skip_dwords = 0;
    uint32_t phase = 0;
    uint32_t function = 0;
    uint32_t value32 = 0;
    uint32_t mask32 = 0;
    uint32_t fill_size = 0;
    uint64_t address = 0;
    uint64_t source = 0;
    uint64_t reference = 0;
    uint64_t mask = 0;
    uint64_t value = 0;
    uint64_t increment = 0;
    uint64_t count = 0;
    uint64_t completed = 0;
    std::array<uint64_t, 2> destinations{};
    std::size_t destination_count = 0;
    std::size_t destination_index = 0;
    std::size_t swap_step = 0;
    std::size_t io_progress = 0;
    VmTransferToken transfer_token;
    std::size_t chunk_size = 0;
    std::array<std::byte, kTransferBytes> scratch{};
    std::vector<std::byte> payload;
    std::vector<std::byte> indirect;
    bool wait_enabled = false;
    bool signal_enabled = false;
    uint64_t signal_address = 0;
    std::optional<uint64_t> signal_addend;
    bool cas_expected_valid = false;
    uint64_t cas_expected = 0;
    bool completes_signal = false;
    bool timestamp_captured = false;
    bool retire_on_fault = false;
    bool rectangular = false;
    bool swapping = false;
    uint64_t rect_row_bytes = 0;
    uint64_t rect_rows = 0;
    uint64_t src_pitch = 0;
    uint64_t dst_pitch = 0;
    uint64_t src_slice = 0;
    uint64_t dst_slice = 0;
    uint64_t mailbox = 0;
    uint32_t event_id = 0;
    std::array<std::byte, sizeof(uint64_t)> mailbox_bytes{};
    std::array<std::byte, sizeof(uint32_t)> event_bytes{};
    std::size_t mailbox_read_progress = 0;
    std::size_t event_read_progress = 0;
  };

  void clear() {
    frames.clear();
    operation.reset();
    root_dwords = 0;
    operation_committed = false;
    committed_prefix = false;
    completion_published = false;
    retire_packet = false;
    pending = false;
  }

  // Fault retirement covers the entire root packet, including finished children.
  bool has_committed_effects() const { return committed_prefix || operation_committed; }

  bool committed_prefix = false;
  std::vector<Frame> frames;
  std::optional<Operation> operation;
  std::size_t root_dwords = 0;
  bool operation_committed = false;
  bool completion_published = false;
  bool retire_packet = false;
  bool pending = false;
};

class SdmaPacketProcessor::Impl {
public:
  explicit Impl(SdmaPacketDialect dialect, SdmaPacketCallbacks callbacks)
      : format_(sdma_packet_format(dialect)), callbacks_(std::move(callbacks)) {
    if (callbacks_.acquire_cache_maintenance) {
      data_maintenance_ = [this] {
        auto acquired =
            callbacks_.acquire_cache_maintenance(SdmaCacheOperation::WritebackInvalidate);
        if (acquired.failed()) {
          data_maintenance_failed_ = true;
        }
        return acquired;
      };
    }
    if (callbacks_.admit_memory_ingress) {
      data_ingress_ = [this](uint64_t address, std::size_t size, VmAccessKind access) {
        return admit_memory_ingress(address, size, access);
      };
    }
    if (callbacks_.admit_private_uc_gtt_copy_source) {
      copy_source_ = [this](uint64_t address, std::size_t size) {
        return callbacks_.admit_private_uc_gtt_copy_source(*access_, address, size);
      };
    }
  }

  using State = SdmaPacketContinuation::Impl;
  using Kind = State::Kind;
  using Frame = State::Frame;
  using Operation = State::Operation;

  struct PacketExtent {
    SdmaPacketExecutionOutcome outcome = SdmaPacketExecutionOutcome::Malformed;
    std::size_t dwords = 0;
  };

  SdmaPacketExecutionResult process(std::span<const uint32_t> words, const GpuVmAccess &access,
                                    State &state) {
    if (state_ != nullptr) {
      return {};
    }
    state_ = &state;
    access_ = &access;
    data_maintenance_failed_ = false;
    struct Invocation {
      Impl &owner;
      ~Invocation() {
        owner.access_ = nullptr;
        owner.state_ = nullptr;
      }
    } invocation{*this};

    if (state_->pending) {
      return run();
    }

    const PacketExtent extent = packet_extent(words);
    if (extent.outcome != SdmaPacketExecutionOutcome::Complete) {
      return {.outcome = extent.outcome,
              .packet_dwords = extent.dwords,
              .required_dwords =
                  extent.outcome == SdmaPacketExecutionOutcome::NeedInput ? extent.dwords : 0,
              .malformed_header =
                  extent.outcome == SdmaPacketExecutionOutcome::Malformed && !words.empty()
                      ? std::optional(words.front())
                      : std::nullopt};
    }
    clear();
    state_->frames.push_back(
        {.words = std::vector<uint32_t>(words.begin(), words.begin() + extent.dwords),
         .at = 0,
         .root = true});
    state_->pending = true;
    return run();
  }

  void clear() {
    if (state_ != nullptr) {
      state_->clear();
    }
  }

  void clear(State &state) noexcept { state.clear(); }

private:
  SdmaPacketExecutionOutcome map_data_outcome(VmAccessOutcome outcome) {
    if (data_maintenance_failed_) {
      return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
    }
    return map_outcome(outcome);
  }

  SdmaPacketExecutionResult result(SdmaPacketExecutionOutcome outcome) const {
    std::optional<uint32_t> malformed_header = std::nullopt;
    if (outcome == SdmaPacketExecutionOutcome::Malformed && !state_->frames.empty()) {
      const Frame &frame = state_->frames.back();
      if (frame.at < frame.words.size()) {
        malformed_header = word(frame, 0);
      }
    }
    return {.outcome = outcome,
            .packet_dwords = state_->root_dwords,
            .operation_committed = state_->has_committed_effects(),
            .completion_published = state_->completion_published,
            .retire_packet = state_->retire_packet,
            .malformed_header = malformed_header};
  }

  SdmaPacketExecutionResult finish(SdmaPacketExecutionOutcome outcome) {
    if (outcome == SdmaPacketExecutionOutcome::Complete) {
      state_->completion_published = true;
      state_->retire_packet = true;
    } else if (outcome == SdmaPacketExecutionOutcome::CacheMaintenanceFailed &&
               state_->has_committed_effects()) {
      // Maintenance failures are terminal too: never replay a committed prefix.
      state_->retire_packet = true;
    } else if ((outcome == SdmaPacketExecutionOutcome::Faulted ||
                outcome == SdmaPacketExecutionOutcome::Malformed) &&
               (state_->has_committed_effects() ||
                (state_->operation && state_->operation->retire_on_fault))) {
      // Never expose an already-committed prefix for replay. Copy data faults
      // also preserve the established CP policy of retiring the failed copy.
      state_->retire_packet = true;
    }
    const SdmaPacketExecutionResult final = result(outcome);
    clear();
    return final;
  }

  bool has(const Frame &frame, std::size_t count) const {
    return frame.at <= frame.words.size() && count <= frame.words.size() - frame.at;
  }

  uint32_t word(const Frame &frame, std::size_t offset) const {
    return frame.words[frame.at + offset];
  }

  PacketExtent packet_extent(std::span<const uint32_t> words) const {
    const auto need = [&](std::size_t dwords) {
      return PacketExtent{.outcome = words.size() < dwords ? SdmaPacketExecutionOutcome::NeedInput
                                                           : SdmaPacketExecutionOutcome::Complete,
                          .dwords = dwords};
    };
    if (words.empty()) {
      return need(1);
    }

    const uint32_t header = words.front();
    const uint8_t opcode = header & 0xff;
    const uint8_t subopcode = (header >> 8) & 0xff;
    switch (opcode) {
    case kOpNop:
      return need(((header >> 16) & 0x3fff) + 1);
    case kOpCopy: {
      constexpr uint8_t kSubopLinearBroadcast = 16;
      if (subopcode == kSubopLinearRect) {
        return need(kCopyLinearRectDwords);
      }
      if (subopcode == kSubopLargeSubWindow) {
        return format_.large_sub_window ? need(kCopyLargeSubWindowDwords) : PacketExtent{};
      }
      if (subopcode == kSubopLinearSwap) {
        if (!format_.swap) {
          return {};
        }
      } else if (subopcode != kSubopLinear && subopcode != kSubopLinearBroadcast) {
        return {};
      }
      if (format_.copy_wait_signal && (header & ((1u << 30) | (1u << 31))) != 0) {
        const std::size_t copy_base = 1 + ((header & (1u << 30)) != 0 ? kWaitDwords : 0);
        const std::size_t signal_base = copy_base + kCopyBodyDwords;
        return need(signal_base + ((header & (1u << 31)) != 0 ? kSignalDwords : 0));
      }
      const bool broadcast =
          subopcode != kSubopLinearSwap &&
          (subopcode == kSubopLinearBroadcast || (header & format_.broadcast_mask) != 0);
      return need(broadcast ? kCopyBroadcastDwords : kCopyLinearDwords);
    }
    case kOpFence:
      return need(format_.fence_poll64 && subopcode == kSubopFence64 ? kFence64Dwords
                                                                     : kFenceDwords);
    case kOpTrap:
      return need(kTrapDwords);
    case kOpPollRegmem:
      return need(format_.fence_poll64 && subopcode == kSubopPollMemory64 ? kPoll64Dwords
                                                                          : kPollDwords);
    case kOpAtomic: {
      const uint32_t operation = header >> 25;
      const bool plain_add32 = operation == kAtomicAdd32 && util::bits(header, 8, 24) == 0;
      return operation == kAtomicAdd64 || plain_add32 ? need(kAtomicDwords) : PacketExtent{};
    }
    case kOpConstantFill:
      return need(kFillDwords);
    case kOpPtePde:
      return format_.generate_ptes && subopcode == 0 ? need(kPtePdeGenerateDwords) : PacketExtent{};
    case kOpTimestamp:
      return need(kTimestampDwords);
    case kOpRegisterWrite:
      return need(kRegisterWriteDwords);
    case kOpGcr:
      return need(format_.gcr.dwords);
    case kOpHdpFlush:
      return need(1);
    case kOpWrite: {
      if (subopcode != kSubopLinear) {
        return {};
      }
      if (words.size() < 4) {
        return need(4);
      }
      const std::size_t count = (words[3] & 0x000fffff) + std::size_t{1};
      if (count > std::numeric_limits<std::size_t>::max() - 4) {
        return {};
      }
      return need(4 + count);
    }
    case kOpIndirect:
      return need(kIndirectDwords);
    case kOpConditionalExecute:
      return need(kConditionalDwords);
    default:
      return {};
    }
  }

  bool valid_swap(const Frame &frame, const Operation &operation, std::size_t copy_base,
                  std::size_t signal_base) const {
    const SdmaSwapLayout &layout = *format_.swap;
    if ((word(frame, 0) & ~layout.header_mask) != 0 ||
        (word(frame, copy_base) & ~0x3fffffffu) != 0 ||
        (word(frame, copy_base + 1) & ~layout.parameter_mask) != 0 ||
        operation.source % layout.alignment != 0 ||
        operation.destinations[0] % layout.alignment != 0) {
      return false;
    }
    // Partially overlapping ranges cannot be exchanged independently.
    const uint64_t address_a = operation.source;
    const uint64_t address_b = operation.destinations[0];
    if (address_a != address_b &&
        (address_a < address_b ? address_b - address_a : address_a - address_b) < operation.count) {
      util::Logger::warn(std::format("unsupported partially overlapping SDMA swap operands: "
                                     "address_a={:#x} address_b={:#x} bytes={}",
                                     address_a, address_b, operation.count));
      return false;
    }
    if (operation.wait_enabled &&
        ((word(frame, 1) & ~0x007c0007u) != 0 || operation.function > 6 ||
         (word(frame, 2) & 7u) != 0 || !valid_range(operation.address, sizeof(uint64_t)))) {
      return false;
    }
    if (operation.signal_enabled && ((word(frame, signal_base) & ~0x007c007fu) != 0 ||
                                     (word(frame, signal_base) & 0x7f) != kSignalSub64 ||
                                     (word(frame, signal_base + 1) & 7u) != 0 ||
                                     !valid_range(operation.signal_address, sizeof(uint64_t)))) {
      return false;
    }
    return true;
  }

  SdmaPacketExecutionOutcome decode(Frame &frame) {
    if (!has(frame, 1)) {
      return SdmaPacketExecutionOutcome::Malformed;
    }

    const PacketExtent extent =
        packet_extent(std::span<const uint32_t>(frame.words).subspan(frame.at));
    if (extent.outcome != SdmaPacketExecutionOutcome::Complete) {
      return SdmaPacketExecutionOutcome::Malformed;
    }

    Operation operation;
    operation.dwords = extent.dwords;
    const uint32_t header = word(frame, 0);
    const uint8_t opcode = header & 0xff;
    const uint8_t subopcode = (header >> 8) & 0xff;

    switch (opcode) {
    case kOpNop:
      operation.kind = Kind::Nop;
      break;
    case kOpCopy: {
      operation.kind = Kind::Copy;
      constexpr uint8_t kSubopLinearBroadcast = 16;
      if (subopcode == kSubopLinearRect || subopcode == kSubopLargeSubWindow) {
        if (!decode_linear_rect(frame, operation, subopcode == kSubopLargeSubWindow)) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
        break;
      }
      operation.swapping = subopcode == kSubopLinearSwap;
      if (subopcode != kSubopLinear && subopcode != kSubopLinearBroadcast && !operation.swapping) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      if (format_.copy_wait_signal && (header & ((1u << 30) | (1u << 31))) != 0) {
        operation.wait_enabled = (header & (1u << 30)) != 0;
        operation.signal_enabled = (header & (1u << 31)) != 0;
        const std::size_t copy_base = 1 + (operation.wait_enabled ? kWaitDwords : 0);
        const std::size_t signal_base = copy_base + kCopyBodyDwords;
        if (operation.wait_enabled) {
          operation.function = word(frame, 1) & 0x7;
          operation.address = join(word(frame, 2) & ~0x7u, word(frame, 3));
          operation.reference = join(word(frame, 4), word(frame, 5));
          operation.mask = join(word(frame, 6), word(frame, 7));
        }
        operation.count = (word(frame, copy_base) & 0x3fffffff) + uint64_t{1};
        operation.source = join(word(frame, copy_base + 2), word(frame, copy_base + 3));
        operation.destinations[0] = join(word(frame, copy_base + 4), word(frame, copy_base + 5));
        operation.destination_count = 1;
        if (!valid_range(operation.source, operation.count) ||
            !valid_range(operation.destinations[0], operation.count)) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
        if (operation.signal_enabled) {
          const uint32_t signal_op = word(frame, signal_base) & 0x7f;
          operation.signal_address =
              join(word(frame, signal_base + 1) & ~0x7u, word(frame, signal_base + 2));
          const uint64_t data = join(word(frame, signal_base + 3), word(frame, signal_base + 4));
          if (signal_op == kSignalSub64 && operation.signal_address > 0x1000) {
            operation.signal_addend = uint64_t{0} - data;
            operation.completes_signal = true;
          } else if (format_.linear_signal_add && subopcode == kSubopLinear &&
                     signal_op == kSignalAdd64) {
            operation.signal_addend = data;
          }
        }
        if (operation.swapping && !valid_swap(frame, operation, copy_base, signal_base)) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
        break;
      }
      const bool broadcast = !operation.swapping && (subopcode == kSubopLinearBroadcast ||
                                                     (header & format_.broadcast_mask) != 0);
      const uint32_t count_mask = broadcast ? 0x003fffff : format_.linear_count_mask;
      operation.count = (word(frame, 1) & count_mask) + uint64_t{1};
      operation.source = join(word(frame, 3), word(frame, 4));
      operation.destinations[0] = join(word(frame, 5), word(frame, 6));
      operation.destination_count = broadcast ? 2 : 1;
      if (broadcast) {
        operation.destinations[1] = join(word(frame, 7), word(frame, 8));
      }
      if (!valid_range(operation.source, operation.count) ||
          !valid_range(operation.destinations[0], operation.count) ||
          (broadcast && !valid_range(operation.destinations[1], operation.count))) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      if (operation.swapping && !valid_swap(frame, operation, 1, 0)) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      break;
    }
    case kOpFence:
      operation.kind = Kind::Fence;
      if (format_.fence_poll64 && subopcode == kSubopFence64) {
        operation.address = join(word(frame, 1) & ~0x7u, word(frame, 2));
        operation.value = join(word(frame, 3), word(frame, 4));
        operation.count = sizeof(uint64_t);
      } else {
        operation.address = join(word(frame, 1), word(frame, 2));
        operation.value = word(frame, 3);
        operation.count = sizeof(uint32_t);
      }
      break;
    case kOpTrap:
      operation.kind = Kind::Trap;
      operation.value32 = word(frame, 1) & 0x0fffffff;
      break;
    case kOpPollRegmem:
      operation.kind = Kind::Poll;
      if (format_.hdp_poll) {
        const auto packet = std::span(frame.words).subspan(frame.at, extent.dwords);
        const auto hdp = format_.hdp_poll(packet, callbacks_.hdp_registers);
        if (hdp == SdmaHdpPoll::Malformed) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
        if (hdp == SdmaHdpPoll::Flush) {
          operation.kind = Kind::HdpPoll;
          break;
        }
      }
      if (format_.fence_poll64 && subopcode == kSubopPollMemory64) {
        operation.function = (header >> 28) & 0x7;
        operation.address = join(word(frame, 1) & ~0x7u, word(frame, 2));
        operation.reference = join(word(frame, 3), word(frame, 4));
        operation.mask = join(word(frame, 5), word(frame, 6));
        operation.count = sizeof(uint64_t);
        operation.value32 = 1;
      } else {
        operation.function = (header >> 28) & 0x7;
        operation.address = join(word(frame, 1), word(frame, 2));
        operation.reference = word(frame, 3);
        operation.mask = word(frame, 4);
        operation.count = sizeof(uint32_t);
        operation.value32 = (header >> 31) & 1;
      }
      break;
    case kOpAtomic:
      operation.kind = Kind::Atomic;
      operation.address = join(word(frame, 1), word(frame, 2));
      if ((header >> 25) == kAtomicAdd32) {
        operation.count = sizeof(uint32_t);
        operation.value = word(frame, 3);
      } else {
        operation.count = sizeof(uint64_t);
        operation.value = join(word(frame, 3), word(frame, 4));
        operation.completes_signal =
            static_cast<int64_t>(operation.value) < 0 && callbacks_.deliver_interrupt;
      }
      break;
    case kOpConstantFill:
      operation.kind = Kind::Fill;
      operation.address = join(word(frame, 1), word(frame, 2));
      operation.value32 = word(frame, 3);
      operation.fill_size = (header >> 30) & 0x3;
      operation.count = (word(frame, 4) & 0x3fffffff) + uint64_t{1};
      // The count names the first byte of the final dword, so include the
      // remaining three bytes of that element.
      if (operation.fill_size == kFillSizeDword) {
        operation.count = (operation.count + 3) & ~uint64_t{3};
      }
      break;
    case kOpPtePde:
      operation.kind = Kind::GeneratePtes;
      operation.address = join(word(frame, 1), word(frame, 2));
      operation.mask = join(word(frame, 3), word(frame, 4));
      operation.value = join(word(frame, 5), word(frame, 6));
      operation.increment = join(word(frame, 7), word(frame, 8));
      operation.count = ((word(frame, 9) & 0x7ffff) + uint64_t{1}) * sizeof(uint64_t);
      if (!valid_range(operation.address, operation.count)) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      break;
    case kOpTimestamp:
      operation.kind = Kind::Timestamp;
      operation.address = join(word(frame, 1), word(frame, 2));
      break;
    case kOpGcr:
      operation.kind = Kind::Gcr;
      operation.value32 = word(frame, format_.gcr.control);
      break;
    case kOpHdpFlush:
      operation.kind = Kind::HdpFlush;
      break;
    case kOpWrite: {
      operation.kind = Kind::Write;
      const std::size_t count = (word(frame, 3) & 0x000fffff) + std::size_t{1};
      if (count > std::numeric_limits<std::size_t>::max() / 4) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      operation.address = join(word(frame, 1), word(frame, 2));
      operation.count = count * sizeof(uint32_t);
      if (!valid_range(operation.address, operation.count)) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      operation.payload.resize(static_cast<std::size_t>(operation.count));
      std::memcpy(operation.payload.data(), &frame.words[frame.at + 4], operation.payload.size());
      break;
    }
    case kOpIndirect: {
      operation.kind = Kind::Indirect;
      const std::size_t count = word(frame, 3) & 0x000fffff;
      if (count > std::numeric_limits<std::size_t>::max() / sizeof(uint32_t)) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      operation.address = join(word(frame, 1), word(frame, 2));
      operation.indirect.resize(count * sizeof(uint32_t));
      if (!operation.indirect.empty() &&
          !valid_range(operation.address, operation.indirect.size())) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      break;
    }
    case kOpConditionalExecute:
      operation.kind = Kind::Conditional;
      operation.address = join(word(frame, 1), word(frame, 2));
      operation.reference = word(frame, 3);
      operation.skip_dwords = word(frame, 4) & 0x3fff;
      break;
    case kOpRegisterWrite:
      operation.kind = Kind::RegisterWrite;
      operation.address = word(frame, 1);
      if (format_.register_byte_offset) {
        const auto offset = format_.register_byte_offset(header, word(frame, 1));
        if (!offset) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
        operation.address = *offset;
      }
      operation.value32 = word(frame, 2);
      break;
    default:
      return SdmaPacketExecutionOutcome::Malformed;
    }

    if (!has(frame, operation.dwords)) {
      return SdmaPacketExecutionOutcome::Malformed;
    }
    if (frame.root) {
      state_->root_dwords = operation.dwords;
      // COND_EXE controls the dwords following its five-dword header. Keep the
      // available root stream until its predicate determines whether those
      // dwords execute as later packets or retire as one skipped region.
      if (operation.kind != Kind::Conditional) {
        frame.words.resize(frame.at + operation.dwords);
      }
    }
    state_->operation.emplace(std::move(operation));
    return SdmaPacketExecutionOutcome::Complete;
  }

  // KFD routes ordinary peer reads through the fabric. Only a local
  // counter can use read ingress or carry HSA signal metadata. Let atomic
  // preflight report any denied operand at its own address.
  bool local_counter(uint64_t address, std::size_t size) const {
    return !access_->info().legacy_cache_compatible ||
           access_->classify_data_route(address, size, VmAccessKind::Read,
                                        /*report_fault=*/false) == VmDataRoute::Local;
  }

  MemoryIngressAdmission admit_memory_ingress(uint64_t address, std::size_t size,
                                              VmAccessKind access) const {
    if (!callbacks_.admit_memory_ingress) {
      return {};
    }
    // KFD alias ingress can return Unavailable for both a closed gate and
    // an unsupported peer route. Check the atomic operand before entering
    // that gate so a permanent denial cannot stall the ring indefinitely.
    if (access == VmAccessKind::Atomic && access_->info().legacy_cache_compatible) {
      const VmAccessOutcome outcome = access_->probe_atomic_load(address, size);
      if (outcome != VmAccessOutcome::Complete) {
        return {.outcome = outcome, .permit = {}};
      }
    }
    const std::array spans{MemoryIngressSpan{address, size, access}};
    return callbacks_.admit_memory_ingress(*access_, spans);
  }

  util::FailureOr<CacheMaintenanceResult> acquire_write_cache_maintenance() const {
    if (callbacks_.acquire_cache_maintenance) {
      return callbacks_.acquire_cache_maintenance(SdmaCacheOperation::WritebackInvalidate);
    }
    return CacheMaintenanceResult{};
  }

  SdmaPacketExecutionOutcome atomic_fetch_add(Operation &operation, uint64_t address,
                                              uint32_t width, uint64_t amount) {
    if (!operation.cas_expected_valid) {
      const AtomicLoadResult loaded = access_->atomic_load(address, width);
      if (loaded.outcome != VmAccessOutcome::Complete) {
        return map_outcome(loaded.outcome);
      }
      operation.cas_expected = loaded.value;
      operation.cas_expected_valid = true;
    }
    for (;;) {
      const uint64_t sum = operation.cas_expected + amount;
      const AtomicCompareExchangeResult exchanged =
          access_->compare_exchange(address, width, operation.cas_expected,
                                    width == sizeof(uint32_t) ? static_cast<uint32_t>(sum) : sum);
      if (exchanged.outcome != VmAccessOutcome::Complete) {
        return map_outcome(exchanged.outcome);
      }
      if (exchanged.exchanged) {
        operation.cas_expected_valid = false;
        state_->operation_committed = true;
        return SdmaPacketExecutionOutcome::Complete;
      }
      operation.cas_expected = exchanged.observed;
    }
  }

  // Normalize the packed rectangle and the byte-oriented large sub-window into
  // the same resumable copy. Pitches and extents encode value minus one.
  bool decode_linear_rect(const Frame &frame, Operation &operation, bool large) {
    const auto &rect = format_.rect;
    const uint32_t element = util::bits(word(frame, 0), 29, 31);
    if (large) {
      // Support the plain byte layout only. Slice pitches have 48 bits.
      if ((word(frame, 0) >> 16) != 0 || (word(frame, 8) >> 16) != 0 ||
          (word(frame, 16) >> 16) != 0) {
        return false;
      }
    } else if (element > 4 || (word(frame, 12) & rect.endian_mask) != 0) {
      return false;
    }
    const uint64_t element_bytes = uint64_t{1} << element;

    struct Operand {
      uint64_t base;
      uint32_t x;
      uint32_t y;
      uint32_t z;
      uint64_t pitch;
      uint64_t slice;
    };
    const auto operand = [&](std::size_t at) -> Operand {
      const uint64_t base = join(word(frame, at), word(frame, at + 1));
      if (large) {
        return {.base = base,
                .x = word(frame, at + 2),
                .y = word(frame, at + 3),
                .z = word(frame, at + 4),
                .pitch = word(frame, at + 5) + uint64_t{1},
                .slice = join(word(frame, at + 6), word(frame, at + 7)) + 1};
      }
      const uint64_t pitch = util::bits(word(frame, at + 3), rect.pitch_first, 31);
      const uint64_t slice = word(frame, at + 4) & rect.slice_mask;
      return {.base = base,
              .x = util::bits(word(frame, at + 2), 0, rect.xy_last),
              .y = util::bits(word(frame, at + 2), 16, 16 + rect.xy_last),
              .z = util::bits(word(frame, at + 3), 0, rect.z_last),
              .pitch = (pitch + 1) * element_bytes,
              .slice = (slice + 1) * element_bytes};
    };
    const Operand src = operand(1);
    const Operand dst = operand(large ? 9 : 6);
    const uint64_t rect_x =
        (large ? word(frame, 17) : util::bits(word(frame, 11), 0, rect.xy_last)) + uint64_t{1};
    const uint64_t rect_y =
        (large ? word(frame, 18) : util::bits(word(frame, 11), 16, 16 + rect.xy_last)) +
        uint64_t{1};
    const uint64_t rect_z =
        (large ? word(frame, 19) : util::bits(word(frame, 12), 0, rect.z_last)) + uint64_t{1};
    const uint64_t row_bytes = rect_x * element_bytes;
    const std::optional<uint64_t> row_count = util::checked_mul(rect_y, rect_z);
    if (!row_count) {
      return false;
    }
    const std::optional<uint64_t> total_bytes = util::checked_mul(row_bytes, *row_count);
    if (!total_bytes) {
      return false;
    }

    const auto origin_address = [&](const Operand &op) -> std::optional<uint64_t> {
      const std::optional<uint64_t> x_bytes = util::checked_mul(uint64_t{op.x}, element_bytes);
      const std::optional<uint64_t> y_bytes = util::checked_mul(uint64_t{op.y}, op.pitch);
      const std::optional<uint64_t> z_bytes = util::checked_mul(uint64_t{op.z}, op.slice);
      if (!x_bytes || !y_bytes || !z_bytes) {
        return std::nullopt;
      }
      std::optional<uint64_t> address = util::checked_add(*x_bytes, *y_bytes);
      if (address) {
        address = util::checked_add(*address, *z_bytes);
      }
      if (address) {
        address = util::checked_add(op.base, *address);
      }
      const std::optional<uint64_t> y_span = util::checked_mul(rect_y - 1, op.pitch);
      const std::optional<uint64_t> z_span = util::checked_mul(rect_z - 1, op.slice);
      if (!address || !y_span || !z_span) {
        return std::nullopt;
      }
      std::optional<uint64_t> span = util::checked_add(*y_span, *z_span);
      if (span) {
        span = util::checked_add(*span, row_bytes);
      }
      if (!span || !valid_range(*address, *span)) {
        return std::nullopt;
      }
      return address;
    };

    const std::optional<uint64_t> source = origin_address(src);
    const std::optional<uint64_t> destination = origin_address(dst);
    if (!source || !destination) {
      return false;
    }

    operation.rectangular = true;
    operation.source = *source;
    operation.destinations[0] = *destination;
    operation.destination_count = 1;
    operation.count = *total_bytes;
    operation.rect_row_bytes = row_bytes;
    operation.rect_rows = rect_y;
    operation.src_pitch = src.pitch;
    operation.dst_pitch = dst.pitch;
    operation.src_slice = src.slice;
    operation.dst_slice = dst.slice;
    return true;
  }

  static uint64_t rectangular_address(uint64_t base, uint64_t pitch, uint64_t slice,
                                      uint64_t row_bytes, uint64_t rows, uint64_t completed) {
    const uint64_t row = completed / row_bytes;
    const uint64_t column = completed % row_bytes;
    const uint64_t z = row / rows;
    const uint64_t y = row % rows;
    return base + y * pitch + z * slice + column;
  }

  SdmaPacketExecutionOutcome execute_copy(Operation &operation) {
    if (operation.phase == 0) {
      if (operation.wait_enabled && operation.address > 0x1000) {
        MemoryIngressAdmission admitted =
            admit_memory_ingress(operation.address, sizeof(uint64_t), VmAccessKind::Read);
        if (admitted.outcome != VmAccessOutcome::Complete) {
          return map_outcome(admitted.outcome);
        }
        const VmAccessOutcome outcome =
            access_->read(operation.address, std::span(operation.scratch).first(sizeof(uint64_t)),
                          operation.io_progress);
        if (outcome != VmAccessOutcome::Complete) {
          return map_outcome(outcome);
        }
        uint64_t value = 0;
        std::memcpy(&value, operation.scratch.data(), sizeof(value));
        operation.io_progress = 0;
        if (!compare(operation.function, value & operation.mask, operation.reference)) {
          return SdmaPacketExecutionOutcome::Unavailable;
        }
      }
      operation.phase = 1;
    }
    if (operation.phase == 1) {
      if (operation.signal_addend) {
        MemoryIngressAdmission admitted =
            admit_memory_ingress(operation.signal_address, sizeof(uint64_t), VmAccessKind::Atomic);
        if (admitted.outcome != VmAccessOutcome::Complete) {
          return map_outcome(admitted.outcome);
        }
        const AtomicLoadResult loaded =
            access_->atomic_load(operation.signal_address, sizeof(uint64_t));
        if (loaded.outcome != VmAccessOutcome::Complete) {
          return map_outcome(loaded.outcome);
        }
        operation.cas_expected = loaded.value;
        operation.cas_expected_valid = true;
      }
      operation.phase = 2;
    }
    if (operation.phase == 2) {
      operation.retire_on_fault = true;
      operation.phase = 3;
    }
    while (operation.phase == 3 && operation.completed < operation.count) {
      if (operation.chunk_size == 0) {
        uint64_t room = operation.count - operation.completed;
        if (operation.rectangular) {
          const uint64_t column = operation.completed % operation.rect_row_bytes;
          room = std::min(room, operation.rect_row_bytes - column);
        }
        operation.chunk_size = static_cast<std::size_t>(std::min<uint64_t>(kTransferBytes, room));
        if (operation.swapping) {
          operation.payload.resize(operation.chunk_size);
        }
      }
      if (operation.swapping) {
        const SdmaPacketExecutionOutcome outcome = execute_swap_chunk(operation);
        if (outcome != SdmaPacketExecutionOutcome::Complete) {
          return outcome;
        }
        operation.completed += operation.chunk_size;
        operation.chunk_size = 0;
        operation.swap_step = 0;
        continue;
      }
      const auto address_at = [&](uint64_t base, uint64_t pitch, uint64_t slice) {
        if (!operation.rectangular) {
          return base + operation.completed;
        }
        return rectangular_address(base, pitch, slice, operation.rect_row_bytes,
                                   operation.rect_rows, operation.completed);
      };
      if (operation.destination_index == 0) {
        const VmAccessOutcome read =
            access_->read(address_at(operation.source, operation.src_pitch, operation.src_slice),
                          std::span(operation.scratch).first(operation.chunk_size),
                          operation.io_progress, operation.transfer_token, VmAccessKind::Read, true,
                          data_maintenance_, data_ingress_, copy_source_);
        if (read != VmAccessOutcome::Complete) {
          return map_data_outcome(read);
        }
        operation.io_progress = 0;
        operation.destination_index = 1;
      }
      while (operation.destination_index <= operation.destination_count) {
        const uint64_t destination =
            operation.rectangular
                ? address_at(operation.destinations[0], operation.dst_pitch, operation.dst_slice)
                : operation.destinations[operation.destination_index - 1] + operation.completed;
        const VmAccessOutcome write = access_->write(
            destination, std::span<const std::byte>(operation.scratch).first(operation.chunk_size),
            operation.io_progress, operation.transfer_token, true, data_maintenance_,
            data_ingress_);
        if (operation.io_progress != 0) {
          state_->operation_committed = true;
        }
        if (write != VmAccessOutcome::Complete) {
          return map_data_outcome(write);
        }
        state_->operation_committed = true;
        operation.io_progress = 0;
        ++operation.destination_index;
      }
      operation.completed += operation.chunk_size;
      operation.chunk_size = 0;
      operation.destination_index = 0;
    }
    operation.phase = 4;
    if (operation.signal_addend) {
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.signal_address, sizeof(uint64_t), VmAccessKind::Atomic);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      [[maybe_unused]] auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      const SdmaPacketExecutionOutcome outcome = atomic_fetch_add(
          operation, operation.signal_address, sizeof(uint64_t), *operation.signal_addend);
      if (outcome != SdmaPacketExecutionOutcome::Complete) {
        return outcome;
      }
      if (operation.completes_signal && callbacks_.signal_completed) {
        callbacks_.signal_completed();
      }
    }
    return SdmaPacketExecutionOutcome::Complete;
  }

  SdmaPacketExecutionOutcome execute_swap_chunk(Operation &operation) {
    // Retain both original chunks and each physical-span cursor across retries.
    // Reading either operand after the first write would lose its original bytes.
    while (operation.swap_step < kSwapSteps) {
      const std::size_t step = operation.swap_step;
      const uint64_t address =
          (step % 2 == 0 ? operation.source : operation.destinations[0]) + operation.completed;
      VmAccessOutcome outcome;
      if (step < 2) {
        const std::span<std::byte> bytes =
            step == 0 ? std::span(operation.scratch).first(operation.chunk_size)
                      : std::span(operation.payload);
        outcome = access_->read(address, bytes, operation.io_progress, operation.transfer_token,
                                VmAccessKind::Read, true, data_maintenance_, data_ingress_,
                                step == 0 ? copy_source_ : VmPrivateUcGttCopySource{});
      } else {
        const std::span<const std::byte> bytes =
            step == 2 ? std::span<const std::byte>(operation.payload)
                      : std::span<const std::byte>(operation.scratch).first(operation.chunk_size);
        outcome = access_->write(address, bytes, operation.io_progress, operation.transfer_token,
                                 true, data_maintenance_, data_ingress_);
        if (operation.io_progress != 0) {
          state_->operation_committed = true;
        }
      }
      if (outcome != VmAccessOutcome::Complete) {
        return map_data_outcome(outcome);
      }
      operation.io_progress = 0;
      ++operation.swap_step;
    }
    return SdmaPacketExecutionOutcome::Complete;
  }

  void prepare_fill_chunk(Operation &operation) const {
    if (operation.kind == Kind::GeneratePtes) {
      static_assert(kTransferBytes % sizeof(uint64_t) == 0);
      uint64_t address =
          operation.value + operation.increment * (operation.completed / sizeof(uint64_t));
      for (std::size_t offset = 0; offset < operation.chunk_size; offset += sizeof(uint64_t)) {
        const uint64_t entry = address | operation.mask;
        std::memcpy(operation.scratch.data() + offset, &entry, sizeof(entry));
        address += operation.increment;
      }
      return;
    }
    const auto pattern = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(operation.value32);
    for (std::size_t index = 0; index < operation.chunk_size; ++index) {
      operation.scratch[index] = format_.fill_repeats_dword || operation.fill_size == kFillSizeDword
                                     ? pattern[(operation.completed + index) % pattern.size()]
                                     : pattern[0];
    }
  }

  SdmaPacketExecutionOutcome execute_fill(Operation &operation) {
    while (operation.completed < operation.count) {
      if (operation.chunk_size == 0) {
        operation.chunk_size = static_cast<std::size_t>(
            std::min<uint64_t>(kTransferBytes, operation.count - operation.completed));
        prepare_fill_chunk(operation);
      }
      const VmAccessOutcome outcome = access_->write(
          operation.address + operation.completed,
          std::span<const std::byte>(operation.scratch).first(operation.chunk_size),
          operation.io_progress, operation.transfer_token, true, data_maintenance_, data_ingress_);
      if (operation.io_progress != 0) {
        state_->operation_committed = true;
      }
      if (outcome != VmAccessOutcome::Complete) {
        return map_data_outcome(outcome);
      }
      state_->operation_committed = true;
      operation.completed += operation.chunk_size;
      operation.chunk_size = 0;
      operation.io_progress = 0;
    }
    return SdmaPacketExecutionOutcome::Complete;
  }

  SdmaPacketExecutionOutcome execute_write(Operation &operation) {
    const VmAccessOutcome outcome =
        access_->write(operation.address, operation.payload, operation.io_progress,
                       operation.transfer_token, true, data_maintenance_, data_ingress_);
    if (operation.io_progress != 0) {
      state_->operation_committed = true;
    }
    if (outcome != VmAccessOutcome::Complete) {
      return map_data_outcome(outcome);
    }
    state_->operation_committed = true;
    return SdmaPacketExecutionOutcome::Complete;
  }

  SdmaPacketExecutionOutcome execute_atomic(Operation &operation) {
    // Preserve the established CP behavior for the reserved low-address range.
    // In particular, do not derive signal metadata below address zero.
    if (operation.address <= 0x1000) {
      return SdmaPacketExecutionOutcome::Complete;
    }
    const uint64_t signal_base = operation.address - sizeof(uint64_t);
    if (operation.phase == 0 &&
        (!operation.completes_signal || !local_counter(operation.address, operation.count))) {
      operation.phase = 2;
    }
    if (operation.phase == 0 && !access_->info().legacy_cache_compatible &&
        !operation.cas_expected_valid) {
      // A System PTE can map guest RAM or a peer BAR. Only the admitted PCI
      // atomic knows which backing supplied the word. Reuse it for the CAS.
      const auto width = static_cast<uint32_t>(operation.count);
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.address, width, VmAccessKind::Atomic);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      const AtomicLoadResult loaded = access_->atomic_load(operation.address, width);
      if (loaded.outcome != VmAccessOutcome::Complete) {
        return map_outcome(loaded.outcome);
      }
      operation.cas_expected = loaded.value;
      operation.cas_expected_valid = true;
      if (loaded.peer) {
        operation.phase = 2;
      }
    }
    if (operation.phase == 0) {
      MemoryIngressAdmission admitted =
          admit_memory_ingress(signal_base + 16, sizeof(uint64_t), VmAccessKind::Read);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      VmAccessOutcome outcome =
          access_->read(signal_base + 16, operation.mailbox_bytes, operation.mailbox_read_progress);
      if (outcome != VmAccessOutcome::Complete) {
        return map_outcome(outcome);
      }
      std::memcpy(&operation.mailbox, operation.mailbox_bytes.data(), sizeof(operation.mailbox));
      operation.phase = 1;
    }
    if (operation.phase == 1) {
      MemoryIngressAdmission admitted =
          admit_memory_ingress(signal_base + 24, sizeof(uint32_t), VmAccessKind::Read);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      VmAccessOutcome outcome =
          access_->read(signal_base + 24, operation.event_bytes, operation.event_read_progress);
      if (outcome != VmAccessOutcome::Complete) {
        return map_outcome(outcome);
      }
      std::memcpy(&operation.event_id, operation.event_bytes.data(), sizeof(operation.event_id));
      operation.phase = 2;
    }
    if (operation.phase == 2) {
      const auto width = static_cast<uint32_t>(operation.count);
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.address, width, VmAccessKind::Atomic);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      [[maybe_unused]] auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      const SdmaPacketExecutionOutcome outcome =
          atomic_fetch_add(operation, operation.address, width, operation.value);
      if (outcome != SdmaPacketExecutionOutcome::Complete) {
        return outcome;
      }
      operation.phase = 3;
    }
    if (operation.completes_signal && operation.phase == 3 && operation.mailbox != 0) {
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.mailbox, sizeof(uint64_t), VmAccessKind::Write);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      [[maybe_unused]] auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      const VmAccessOutcome outcome =
          access_->atomic_store(operation.mailbox, sizeof(uint64_t), operation.event_id);
      if (outcome != VmAccessOutcome::Complete) {
        return map_outcome(outcome);
      }
      operation.phase = 4;
    } else if (operation.phase == 3) {
      operation.phase = 4;
    }
    if (operation.completes_signal && operation.phase == 4) {
      if (operation.event_id != 0) {
        const VmAccessOutcome outcome = callbacks_.deliver_interrupt(operation.event_id);
        if (outcome != VmAccessOutcome::Complete) {
          return map_outcome(outcome);
        }
      }
      if (callbacks_.signal_completed) {
        callbacks_.signal_completed();
      }
    }
    state_->completion_published = true;
    return SdmaPacketExecutionOutcome::Complete;
  }

  SdmaPacketExecutionOutcome execute(Operation &operation, Frame &frame) {
    switch (operation.kind) {
    case Kind::Nop:
    case Kind::HdpFlush:
      return SdmaPacketExecutionOutcome::Complete;
    case Kind::HdpPoll: {
      // A coherent host completes the request synchronously once device
      // cache maintenance is visible. A busy device retries the whole poll.
      auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      state_->operation_committed = true;
      return SdmaPacketExecutionOutcome::Complete;
    }
    case Kind::Copy:
      return execute_copy(operation);
    case Kind::Fence: {
      MemoryIngressAdmission admitted = admit_memory_ingress(
          operation.address, static_cast<std::size_t>(operation.count), VmAccessKind::Write);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      [[maybe_unused]] auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      std::memcpy(operation.scratch.data(), &operation.value,
                  static_cast<std::size_t>(operation.count));
      const VmAccessOutcome outcome = access_->write(
          operation.address, std::span<const std::byte>(operation.scratch).first(operation.count),
          operation.io_progress);
      if (operation.io_progress != 0) {
        state_->operation_committed = true;
      }
      return map_outcome(outcome);
    }
    case Kind::Trap: {
      if (!callbacks_.deliver_interrupt) {
        return SdmaPacketExecutionOutcome::Faulted;
      }
      const VmAccessOutcome outcome = callbacks_.deliver_interrupt(operation.value32);
      if (outcome == VmAccessOutcome::Complete) {
        state_->operation_committed = true;
        state_->completion_published = true;
      }
      return map_outcome(outcome);
    }
    case Kind::Poll: {
      uint64_t value = 0;
      if (operation.value32 != 0) {
        const auto kind = local_counter(operation.address, operation.count) ? VmAccessKind::Read
                                                                            : VmAccessKind::Atomic;
        MemoryIngressAdmission admitted =
            admit_memory_ingress(operation.address, operation.count, kind);
        if (admitted.outcome != VmAccessOutcome::Complete) {
          return map_outcome(admitted.outcome);
        }
        const AtomicLoadResult loaded = access_->atomic_load(operation.address, operation.count);
        if (loaded.outcome != VmAccessOutcome::Complete) {
          return map_outcome(loaded.outcome);
        }
        value = loaded.value;
      } else {
        if (!callbacks_.read_register) {
          return SdmaPacketExecutionOutcome::Complete;
        }
        const SdmaPacketRegisterReadResult loaded =
            callbacks_.read_register(static_cast<uint32_t>(operation.address));
        if (loaded.outcome != VmAccessOutcome::Complete) {
          return map_outcome(loaded.outcome);
        }
        value = loaded.value;
      }
      return compare(operation.function, value & operation.mask,
                     operation.reference & operation.mask)
                 ? SdmaPacketExecutionOutcome::Complete
                 : SdmaPacketExecutionOutcome::Unavailable;
    }
    case Kind::Atomic:
      return execute_atomic(operation);
    case Kind::Fill:
    case Kind::GeneratePtes:
      return execute_fill(operation);
    case Kind::Timestamp: {
      if (operation.address <= 0x1000) {
        return SdmaPacketExecutionOutcome::Complete;
      }
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.address, sizeof(uint64_t), VmAccessKind::Write);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      [[maybe_unused]] auto cache_lease = acquire_write_cache_maintenance();
      if (cache_lease.failed()) {
        return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
      }
      if (cache_lease.value().outcome == CacheMaintenanceOutcome::Retry) {
        return SdmaPacketExecutionOutcome::Unavailable;
      }
      if (!operation.timestamp_captured) {
        operation.value = callbacks_.timestamp ? callbacks_.timestamp() : 0;
        operation.timestamp_captured = true;
      }
      std::memcpy(operation.scratch.data(), &operation.value, sizeof(operation.value));
      const VmAccessOutcome outcome = access_->write(
          operation.address, std::span<const std::byte>(operation.scratch).first(sizeof(uint64_t)),
          operation.io_progress);
      if (operation.io_progress != 0) {
        state_->operation_committed = true;
      }
      return map_outcome(outcome);
    }
    case Kind::Gcr: {
      if ((operation.value32 & format_.gcr.writeback) != 0) {
        if (callbacks_.acquire_cache_maintenance) {
          util::FailureOr<CacheMaintenanceResult> lease =
              callbacks_.acquire_cache_maintenance(SdmaCacheOperation::WritebackInvalidate);
          if (lease.failed()) {
            return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
          }
          if (lease.value().outcome == CacheMaintenanceOutcome::Retry) {
            return SdmaPacketExecutionOutcome::Unavailable;
          }
          state_->operation_committed = true;
        }
      } else if ((operation.value32 & format_.gcr.invalidate) != 0) {
        if (callbacks_.acquire_cache_maintenance) {
          util::FailureOr<CacheMaintenanceResult> lease =
              callbacks_.acquire_cache_maintenance(SdmaCacheOperation::Invalidate);
          if (lease.failed()) {
            return SdmaPacketExecutionOutcome::CacheMaintenanceFailed;
          }
          if (lease.value().outcome == CacheMaintenanceOutcome::Retry) {
            return SdmaPacketExecutionOutcome::Unavailable;
          }
          state_->operation_committed = true;
        }
      }
      return SdmaPacketExecutionOutcome::Complete;
    }
    case Kind::Write:
      return execute_write(operation);
    case Kind::Indirect: {
      if (state_->frames.size() > kMaxIndirectDepth) {
        return SdmaPacketExecutionOutcome::Malformed;
      }
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.address, operation.indirect.size(), VmAccessKind::Read);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      const VmAccessOutcome outcome =
          access_->read(operation.address, operation.indirect, operation.io_progress);
      if (outcome != VmAccessOutcome::Complete) {
        return map_outcome(outcome);
      }
      std::vector<uint32_t> words(operation.indirect.size() / sizeof(uint32_t));
      if (!operation.indirect.empty()) {
        std::memcpy(words.data(), operation.indirect.data(), operation.indirect.size());
      }
      frame.at += operation.dwords;
      state_->operation.reset();
      state_->frames.push_back({.words = std::move(words), .at = 0, .root = false});
      return SdmaPacketExecutionOutcome::Complete;
    }
    case Kind::Conditional: {
      MemoryIngressAdmission admitted =
          admit_memory_ingress(operation.address, sizeof(uint32_t), VmAccessKind::Read);
      if (admitted.outcome != VmAccessOutcome::Complete) {
        return map_outcome(admitted.outcome);
      }
      const VmAccessOutcome outcome =
          access_->read(operation.address, std::span(operation.scratch).first(sizeof(uint32_t)),
                        operation.io_progress);
      if (outcome != VmAccessOutcome::Complete) {
        return map_outcome(outcome);
      }
      uint32_t value = 0;
      std::memcpy(&value, operation.scratch.data(), sizeof(value));
      if (value != operation.reference) {
        const std::size_t next = frame.at + operation.dwords;
        if (frame.root) {
          if (operation.skip_dwords > std::numeric_limits<std::size_t>::max() - operation.dwords) {
            return SdmaPacketExecutionOutcome::Malformed;
          }
          state_->root_dwords = operation.dwords + operation.skip_dwords;
          // The ring owns the skipped commands and validates the reported
          // retirement extent. Its continuation retains only the COND_EXE packet.
          operation.skip_dwords = 0;
        } else if (next > frame.words.size() || operation.skip_dwords > frame.words.size() - next) {
          return SdmaPacketExecutionOutcome::Malformed;
        }
      } else {
        operation.skip_dwords = 0;
      }
      return SdmaPacketExecutionOutcome::Complete;
    }
    case Kind::RegisterWrite: {
      if (!callbacks_.write_register) {
        return SdmaPacketExecutionOutcome::Faulted;
      }
      const VmAccessOutcome outcome =
          callbacks_.write_register(static_cast<uint32_t>(operation.address), operation.value32);
      if (outcome == VmAccessOutcome::Complete) {
        state_->operation_committed = true;
      }
      return map_outcome(outcome);
    }
    }
    return SdmaPacketExecutionOutcome::Malformed;
  }

  SdmaPacketExecutionResult run() {
    while (!state_->frames.empty()) {
      Frame &frame = state_->frames.back();
      if (frame.at == frame.words.size()) {
        const bool root = frame.root;
        state_->frames.pop_back();
        if (root) {
          return finish(SdmaPacketExecutionOutcome::Complete);
        }
        continue;
      }
      if (frame.at > frame.words.size()) {
        return finish(SdmaPacketExecutionOutcome::Malformed);
      }
      // An INDIRECT fetch can span disable. Check each nested packet
      // before interpreting command bytes from a retired binding.
      if (!frame.root && callbacks_.ring_stop.stop_requested()) {
        return result(SdmaPacketExecutionOutcome::Unavailable);
      }
      if (!state_->operation) {
        const SdmaPacketExecutionOutcome decoded = decode(frame);
        if (decoded != SdmaPacketExecutionOutcome::Complete) {
          return finish(decoded);
        }
      }
      Operation *operation = &*state_->operation;
      const std::size_t dwords = operation->dwords;
      const Kind kind = operation->kind;
      const SdmaPacketExecutionOutcome outcome = execute(*operation, frame);
      if (outcome == SdmaPacketExecutionOutcome::Unavailable) {
        return result(outcome);
      }
      if (outcome != SdmaPacketExecutionOutcome::Complete) {
        return finish(outcome);
      }
      if (kind == Kind::Indirect) {
        continue;
      }
      frame.at += dwords + operation->skip_dwords;
      state_->committed_prefix |= state_->operation_committed;
      state_->operation_committed = false;
      state_->operation.reset();
    }
    return finish(SdmaPacketExecutionOutcome::Complete);
  }

  const SdmaPacketFormat &format_;
  SdmaPacketCallbacks callbacks_;
  VmTransferMaintenance data_maintenance_;
  bool data_maintenance_failed_ = false;
  VmTransferIngress data_ingress_;
  VmPrivateUcGttCopySource copy_source_;
  State *state_ = nullptr;
  const GpuVmAccess *access_ = nullptr;
};

SdmaPacketContinuation::SdmaPacketContinuation() : impl_(std::make_unique<Impl>()) {}

SdmaPacketContinuation::~SdmaPacketContinuation() = default;

SdmaPacketContinuation::SdmaPacketContinuation(SdmaPacketContinuation &&other) noexcept = default;

SdmaPacketContinuation &
SdmaPacketContinuation::operator=(SdmaPacketContinuation &&other) noexcept = default;

bool SdmaPacketContinuation::pending() const noexcept { return impl_ != nullptr && impl_->pending; }

bool SdmaPacketContinuation::has_partial_effects() const noexcept {
  return pending() && impl_->operation_committed;
}

bool SdmaPacketContinuation::waiting_on_root_poll() const noexcept {
  return pending() && impl_->frames.size() == 1 && impl_->operation &&
         impl_->operation->kind == Impl::Kind::Poll && !impl_->has_committed_effects();
}

SdmaPacketProcessor::SdmaPacketProcessor(SdmaPacketDialect dialect, SdmaPacketCallbacks callbacks)
    : impl_(std::make_unique<Impl>(dialect, std::move(callbacks))) {}

SdmaPacketProcessor::~SdmaPacketProcessor() = default;

SdmaPacketProcessor::SdmaPacketProcessor(SdmaPacketProcessor &&other) noexcept = default;

SdmaPacketProcessor &SdmaPacketProcessor::operator=(SdmaPacketProcessor &&other) noexcept = default;

namespace {

SdmaPacketProcessResult public_result(const SdmaPacketExecutionResult &result) {
  return {
      .packet = {.status = result.outcome == SdmaPacketExecutionOutcome::Complete
                               ? PacketProcessStatus::Complete
                           : result.outcome == SdmaPacketExecutionOutcome::NeedInput
                               ? PacketProcessStatus::NeedInput
                           : result.outcome == SdmaPacketExecutionOutcome::Unavailable
                               ? PacketProcessStatus::Blocked
                           : (result.outcome == SdmaPacketExecutionOutcome::Faulted ||
                              result.outcome == SdmaPacketExecutionOutcome::CacheMaintenanceFailed)
                               ? PacketProcessStatus::Faulted
                               : PacketProcessStatus::Malformed,
                 .retirement =
                     result.retire_packet ? PacketRetirement::Retire : PacketRetirement::Hold,
                 .retirement_bytes = result.packet_dwords * sizeof(uint32_t),
                 .required_bytes = result.required_dwords * sizeof(uint32_t)},
      .operation_committed = result.operation_committed,
      .completion_published = result.completion_published,
      .malformed_header = result.malformed_header};
}

} // namespace

SdmaPacketProcessResult SdmaPacketProcessor::process(Request request) {
  const SdmaPacketExecutionResult result =
      impl_ != nullptr && request.continuation.impl_ != nullptr
          ? impl_->process(request.available_dwords, request.access, *request.continuation.impl_)
          : SdmaPacketExecutionResult{};
  return public_result(result);
}

void SdmaPacketProcessor::reset(SdmaPacketContinuation &continuation) noexcept {
  if (impl_ != nullptr && continuation.impl_ != nullptr) {
    impl_->clear(*continuation.impl_);
  }
}

} // namespace rocjitsu::amdgpu
