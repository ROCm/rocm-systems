// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_processor.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/isa/arch/amdgpu/shared/buffer_address.h"
#include "rocjitsu/vm/amdgpu/atomic_op.h"
#include "rocjitsu/vm/amdgpu/circular_ring_reader.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_clear_state.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

namespace rocjitsu::amdgpu {

std::optional<uint64_t> normalize_pm4_producer_cursor(uint64_t producer_cursor,
                                                      uint64_t reference_cursor,
                                                      uint64_t ring_dwords) noexcept {
  if (ring_dwords == 0) {
    return std::nullopt;
  }
  if (producer_cursor >= reference_cursor && producer_cursor - reference_cursor <= ring_dwords) {
    return producer_cursor;
  }
  if (producer_cursor >= ring_dwords) {
    return std::nullopt;
  }

  const uint64_t epoch = reference_cursor - reference_cursor % ring_dwords;
  if (producer_cursor > std::numeric_limits<uint64_t>::max() - epoch) {
    return std::nullopt;
  }
  uint64_t normalized = epoch + producer_cursor;
  if (normalized < reference_cursor) {
    if (normalized > std::numeric_limits<uint64_t>::max() - ring_dwords) {
      return std::nullopt;
    }
    normalized += ring_dwords;
  }
  if (normalized - reference_cursor > ring_dwords) {
    return std::nullopt;
  }
  return normalized;
}

void process_pm4_packets(ComputeQueueRecord &queue, GpuVm *gpu_vm,
                         const Pm4ExecutionContext &context) {
  if (queue.faulted || queue.command_retry_pending) {
    return;
  }
  queue.at_preemptable_wait = false;
  auto &state = queue.commands;
  if (state.submissions.empty()) {
    return;
  }
  if (state.submissions.front().failure->failed.load(std::memory_order_acquire)) {
    context.fault_queue();
    return;
  }
  if (!queue.dispatches.entries.empty()) {
    return;
  }
  const auto execute_packets = [&]() -> util::Result {
    const auto fail = [](std::string_view message) {
      util::Logger::warn("PM4 queue failed: ", message);
      return util::Result::failure();
    };
    const auto flush_caches = [&]() -> util::Result {
      if (context.flush_caches() != VmAccessOutcome::Complete) {
        return fail("PM4 cache flush failed");
      }
      return util::Result::success();
    };
    if (!queue.command_access) {
      queue.command_access = gpu_vm->snapshot_pinned(queue.address_space);
    }
    const auto &access = queue.command_access;
    const auto retire_root_packet = [&](uint64_t cursor, uint32_t ring_bytes) {
      if (!ring_bytes) {
        return VmAccessOutcome::Complete;
      }
      // Nested IBs never advance the root ring. The journal retains the
      // stream's snapshot until this packet's writeback is durable.
      queue.read_pointer_journal.retire(cursor, cursor % (ring_bytes / 4), *access);
      return queue.publish_pm4_read_pointer();
    };
    // Bound one event's packet work, including IB chains.
    const uint32_t packet_budget = queue.submission_queue ? 4096 : 256;
    for (uint32_t budget = 0; budget < packet_budget && !state.submissions.empty(); ++budget) {
      if (!access) {
        return fail("PM4 queue has no GPU address space");
      }
      // A snapshot captured before GART publication can never become ready.
      if (!access->info().ready) {
        queue.command_access.reset();
        context.retry();
        return util::Result::success();
      }
      // A committed root packet must publish before another packet can execute.
      const auto published = queue.publish_pm4_read_pointer();
      if (published == VmAccessOutcome::Unavailable) {
        context.retry();
        return util::Result::success();
      }
      if (published != VmAccessOutcome::Complete) {
        queue.publication_faulted = true;
        return fail("PM4 read pointer publication failed");
      }
      auto &submission = state.submissions.front();
      if (submission.data_transfer) {
        auto &transfer = *submission.data_transfer;
        const auto outcome = transfer.resume(*access);
        if (outcome == VmAccessOutcome::Unavailable) {
          context.retry();
          return util::Result::success();
        }
        if (outcome != VmAccessOutcome::Complete) {
          return fail(transfer.failure_message());
        }
        const uint64_t cursor = transfer.root_cursor;
        const uint32_t ring_bytes = transfer.root_ring_bytes;
        // The data effect is complete even if cursor publication must retry.
        submission.data_transfer.reset();
        const auto retired = retire_root_packet(cursor, ring_bytes);
        if (retired == VmAccessOutcome::Unavailable) {
          context.retry();
          return util::Result::success();
        }
        if (retired != VmAccessOutcome::Complete) {
          queue.publication_faulted = true;
          return fail("PM4 read pointer publication failed");
        }
        continue;
      }
      if (submission.ready) {
        util::StringDiagnostic diagnostic;
        util::FailureOr<bool> ready = submission.ready(diagnostic.emitter());
        if (ready.failed()) {
          return fail(diagnostic.message());
        }
        if (!ready.value()) {
          context.retry();
          return util::Result::success();
        }
      }
      if (submission.buffers.empty()) {
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        if (submission.complete) {
          submission.complete(true);
        }
        // Completion can release an earlier queue in this same service pass.
        context.wake();
        state.submissions.pop_front();
        queue.command_access.reset();
        if (!state.submissions.empty()) {
          queue.command_access = gpu_vm->snapshot_pinned(queue.address_space);
        }
        continue;
      }
      auto &ib = submission.buffers.front();
      if (ib.reset_gds_wave_id) {
        if (context.arch != rocjitsu::IsaFamily::Rdna1 &&
            context.arch != rocjitsu::IsaFamily::Rdna2) {
          return fail("unsupported GDS wave ID reset on this target");
        }
        // GFX10's KMD emits this reset only on a compute ring.
        if (!submission.graphics_engine) {
          if (!context.reset_gds_wave_id) {
            return fail("missing GDS wave ID reset service");
          }
          context.reset_gds_wave_id();
        }
        ib.reset_gds_wave_id = false;
      }
      if (!ib.dwords) {
        submission.buffers.pop_front();
        continue;
      }
      // Validate the entire remaining extent once, including conditional skips.
      // Packet counts are at most 16385 dwords, bounding the payload allocation.
      if (ib.address > UINT64_MAX - uint64_t{ib.dwords} * 4) {
        return fail("PM4 command buffer extent overflows its address");
      }
      const auto read_commands = [&](uint64_t offset, std::span<std::byte> bytes) {
        return ib.ring_bytes
                   ? CircularRingReader(ib.ring_base, ib.ring_bytes).read(*access, offset, bytes)
                   : access->read(offset, bytes);
      };
      uint32_t header = 0;
      auto outcome =
          read_commands(ib.address, {reinterpret_cast<std::byte *>(&header), sizeof(header)});
      if (outcome == VmAccessOutcome::Unavailable) {
        context.retry();
        return util::Result::success();
      }
      if (outcome != VmAccessOutcome::Complete) {
        return fail("unmapped PM4 command buffer");
      }
      const uint32_t type = header >> 30;
      const uint32_t count = type == 2 || header == 0xffff1000 ? 1 : ((header >> 16) & 0x3fff) + 2;
      if (count > ib.dwords || (type != 2 && type != 3)) {
        return fail("invalid PM4 packet size or type");
      }
      std::vector<uint32_t> words(count - 1);
      if (!words.empty()) {
        outcome = read_commands(ib.address + 4,
                                {reinterpret_cast<std::byte *>(words.data()), words.size() * 4});
        if (outcome == VmAccessOutcome::Unavailable) {
          context.retry();
          return util::Result::success();
        }
        if (outcome != VmAccessOutcome::Complete) {
          return fail("unmapped PM4 packet payload");
        }
      }
      ib.address += count * 4;
      ib.dwords -= count;
      // Save root retirement before an IB command replaces the front frame.
      const uint32_t root_ring_bytes = ib.ring_bytes;
      uint64_t root_cursor = ib.address / 4;
      const auto skip_commands = [&](uint32_t dwords) {
        ib.address += uint64_t{dwords} * 4;
        ib.dwords -= dwords;
        root_cursor = ib.address / 4;
      };
      const auto require = [&](size_t size) -> util::Result {
        if (words.size() != size) {
          return fail(std::format("PM4 opcode {:#x} expects {} payload words, got {}",
                                  (header >> 8) & 0xff, size, words.size()));
        }
        return util::Result::success();
      };
      const auto address = [&](size_t index) {
        return uint64_t{words[index]} | (uint64_t{words[index + 1]} << 32);
      };
      const auto read_registers = [&](uint32_t dword_offset, std::span<uint32_t> registers) {
        const uint64_t base = address(0);
        uint64_t source = base + uint64_t{dword_offset} * sizeof(uint32_t);
        auto bytes = std::as_writable_bytes(registers);
        // Native rings use raw VAs. Indexed loads can also supply a full VA.
        if (!queue.submission_queue || (base >> 48) != 0) {
          return access->read(source, bytes);
        }

        // DRM maps the two halves of a 48-bit packet address in separate VA ranges.
        constexpr uint64_t high_half = uint64_t{1} << 47;
        if (source + bytes.size() > 2 * high_half) {
          return VmAccessOutcome::Faulted;
        }
        if (source < high_half && bytes.size() > high_half - source) {
          const size_t low_bytes = high_half - source;
          const auto outcome = access->read(source, bytes.first(low_bytes));
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
          source = high_half;
          bytes = bytes.subspan(low_bytes);
        }
        return access->read(addr_calc::buffer_virtual_address(source), bytes);
      };
      const uint32_t opcode =
          type == 2 || header == 0xffff1000 ? uint32_t(Pm4Opcode::Nop) : (header >> 8) & 0xff;
      util::Logger::vm([&](auto &os) {
        os << "PM4 packet " << std::hex << opcode << " payload:";
        for (uint32_t word : words) {
          os << ' ' << word;
        }
      });
      if ((header & 1) && !state.predicate_pass) {
        continue;
      }
      switch (static_cast<Pm4Opcode>(opcode)) {
      case Pm4Opcode::InvalidateTlbs: {
        auto *kiq = queue.packet_callbacks.kernel_interface;
        const auto pasid = kiq ? kiq->packets.invalidate_pasid(words) : std::nullopt;
        if (!pasid) {
          return fail("unsupported INVALIDATE_TLBS request");
        }
        if (!context.flush_all_caches || context.flush_all_caches() != VmAccessOutcome::Complete) {
          return fail("KIQ cache flush failed");
        }
        if (!kiq->invalidate_tlbs(*pasid)) {
          return fail("failed to invalidate process address space");
        }
        break;
      }
      case Pm4Opcode::SetResources:
        if (!queue.packet_callbacks.kernel_interface ||
            !queue.packet_callbacks.kernel_interface->packets.accepts_resources(words)) {
          return fail("unsupported SET_RESOURCES request");
        }
        break;
      case Pm4Opcode::Nop:
        break;
      case Pm4Opcode::PredExec: {
        if (require(1).failed()) {
          return util::Result::failure();
        }
        if ((context.arch != rocjitsu::IsaFamily::Cdna3 &&
             context.arch != rocjitsu::IsaFamily::Cdna4 &&
             context.arch != rocjitsu::IsaFamily::Cdna5) ||
            (words[0] & 0x00ffc000) || context.xcc_id >= 8) {
          return fail("unsupported PRED_EXEC control or target");
        }
        const uint32_t skip = words[0] & 0x3fff;
        if (skip > ib.dwords) {
          return fail("PRED_EXEC exceeds its indirect buffer");
        }
        if (!(words[0] & (1u << (24 + context.xcc_id)))) {
          skip_commands(skip);
        }
        break;
      }
      case Pm4Opcode::ContextControl:
      case Pm4Opcode::PfpSyncMe:
        if (!submission.graphics_engine) {
          return fail("graphics state packet on compute engine");
        }
        // The single CP retires preceding work before these packets.
        if (require(opcode == uint32_t(Pm4Opcode::ContextControl) ? 2 : 1).failed()) {
          return util::Result::failure();
        }
        break;
      case Pm4Opcode::ClearState: {
        if (require(1).failed()) {
          return util::Result::failure();
        }
        const uint32_t command = words[0];
        const bool reset = command == 0 || command == 3;
        const bool push = command == 1 || command == 3;
        const bool gfx10 = context.arch == IsaFamily::Rdna1 || context.arch == IsaFamily::Rdna2;
        const bool gfx11 = context.arch == IsaFamily::Rdna3 || context.arch == IsaFamily::Rdna3_5;
        if (!submission.graphics_engine || command > 3 || (reset && !gfx10 && !gfx11)) {
          return fail("unsupported CLEAR_STATE mode or engine");
        }
        if (push) {
          if (state.saved_context_registers) {
            return fail("nested CLEAR_STATE push is unsupported");
          }
          state.saved_context_registers =
              std::make_unique<ComputeCommandState::ContextRegisters>(state.context_registers);
        }
        if (command == 2) {
          if (!state.saved_context_registers) {
            return fail("CLEAR_STATE pop without a saved context");
          }
          state.context_registers = *state.saved_context_registers;
          state.saved_context_registers.reset();
        } else if (reset) {
          reset_context_registers(state.context_registers, gfx10);
        }
        break;
      }
      case Pm4Opcode::CondExec: {
        if (require(4).failed()) {
          return util::Result::failure();
        }
        if ((words[0] & 3) || words[2] || (words[3] & ~0x3fffu) || words[3] > ib.dwords) {
          return fail("invalid COND_EXEC address, control, or extent");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        uint32_t value = 0;
        if (access->read(address(0), {reinterpret_cast<std::byte *>(&value), sizeof(value)}) !=
            VmAccessOutcome::Complete) {
          return fail("PM4 COND_EXEC read failed");
        }
        if (!value) {
          skip_commands(words[3]);
        }
        break;
      }
      case Pm4Opcode::SetPredication: {
        if (require(3).failed()) {
          return util::Result::failure();
        }
        const uint32_t operation = (words[0] >> 16) & 7;
        // Boolean predicates use the common GFX9+ packet layout.
        // Query accumulation and its CONTINUE/HINT controls are not modeled.
        if (!submission.graphics_engine || (words[0] & ~0x70100u) ||
            (operation != 0 && operation != 3 && operation != 4)) {
          return fail("unsupported SET_PREDICATION control");
        }
        state.predicate_pass = true;
        if (operation) {
          const size_t bytes = operation == 4 ? 4 : 8;
          if (address(1) % bytes) {
            return fail("unaligned SET_PREDICATION address");
          }
          if (flush_caches().failed()) {
            return util::Result::failure();
          }
          uint64_t value = 0;
          if (access->read(address(1), {reinterpret_cast<std::byte *>(&value), bytes}) !=
              VmAccessOutcome::Complete) {
            return fail("PM4 SET_PREDICATION read failed");
          }
          state.predicate_pass = (value != 0) == bool(words[0] & (1u << 8));
        }
        break;
      }
      case Pm4Opcode::SetBase:
        if (require(3).failed()) {
          return util::Result::failure();
        }
        if (!submission.graphics_engine || words[0] != 1) {
          return fail("unsupported SET_BASE index");
        }
        state.indirect_base = address(1);
        break;
      case Pm4Opcode::WriteData: {
        if (words.size() < 4) {
          return fail("invalid WRITE_DATA payload");
        }
        const uint32_t destination = (words[0] >> 8) & 15;
        if (destination == 0 && queue.packet_callbacks.kernel_interface) {
          if (words.size() != 4 || words[0] != (1u << 16) || words[2] != 0 ||
              !queue.packet_callbacks.kernel_interface->write_register(words[1], words[3])) {
            return fail("unsupported kernel WRITE_DATA register");
          }
          break;
        }
        if ((destination != 1 && destination != 2 && destination != 5) || (words[0] & (1u << 16))) {
          return fail("unsupported WRITE_DATA destination");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        const auto bytes = std::as_bytes(std::span(words).subspan(3));
        submission.data_transfer.emplace(
            std::nullopt, address(1), std::vector<std::byte>(bytes.begin(), bytes.end()),
            root_cursor, root_ring_bytes, nullptr, "PM4 WRITE_DATA failed");
        break;
      }
      case Pm4Opcode::AtomicMem: {
        if (require(8).failed()) {
          return util::Result::failure();
        }
        // GFX9+ ME/MEC share the integer TC operations. Cache policy does not
        // change their values. Loop-until-compare commands require CP retry
        // state and are rejected rather than executed as a single pass.
        if ((words[0] & ~0x0600007fu) || (words[7] & ~0x1fffu)) {
          return fail("unsupported ATOMIC_MEM control");
        }
        const uint32_t operation = words[0] & 0x1f;
        const uint32_t width = (words[0] & 0x20) ? 8 : 4;
        if ((operation != 7 && operation != 8 && (operation < 15 || operation > 25)) ||
            address(1) % width) {
          return fail("unsupported ATOMIC_MEM operation or alignment");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        // TC opcodes are shared by the ME and MEC. Reuse shader-memory atomic
        // arithmetic after decoding the packet's operation and operand order.
        static constexpr AtomicOp tc_operations[] = {AtomicOp::ADD,  AtomicOp::SUB,  AtomicOp::SMIN,
                                                     AtomicOp::UMIN, AtomicOp::SMAX, AtomicOp::UMAX,
                                                     AtomicOp::AND,  AtomicOp::OR,   AtomicOp::XOR,
                                                     AtomicOp::INC,  AtomicOp::DEC};
        const AtomicOp atomic = operation == 7   ? AtomicOp::SWAP
                                : operation == 8 ? AtomicOp::CMPSWAP
                                                 : tc_operations[operation - 15];
        const auto mutate = [&]<typename T>() {
          return access->atomic_modify(address(1), sizeof(T), [&](std::span<std::byte> bytes) {
            atomic_update<T>(bytes.data(), [&](T value) {
              return apply_int_atomic(atomic, value, static_cast<T>(address(3)),
                                      static_cast<T>(address(5)))
                  .value();
            });
          });
        };
        const auto outcome = width == 8 ? mutate.template operator()<uint64_t>()
                                        : mutate.template operator()<uint32_t>();
        if (outcome != VmAccessOutcome::Complete) {
          return fail("PM4 ATOMIC_MEM access failed");
        }
        break;
      }
      case Pm4Opcode::ReleaseMem: {
        if (require(7).failed()) {
          return util::Result::failure();
        }
        const uint32_t interrupt = (words[1] >> 24) & 7;
        if (interrupt > 4) {
          return fail("unsupported RELEASE_MEM conditional interrupt");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        const uint32_t selection = words[1] >> 29;
        uint64_t value = address(4);
        if (selection == 3) {
          value = context.timestamp ? context.timestamp() : gpu_timestamp(context.arch);
        } else if (selection != 0 && selection != 1 && selection != 2) {
          return fail("unsupported RELEASE_MEM data source");
        }
        const size_t bytes = selection == 0 ? 0 : selection == 1 ? 4 : 8;
        if (bytes && access->write(address(2), {reinterpret_cast<const std::byte *>(&value),
                                                bytes}) != VmAccessOutcome::Complete) {
          return fail("PM4 RELEASE_MEM failed");
        }
        // Publish before waking the host; later packets may wait for its reply.
        if (interrupt == 1 || interrupt == 2 || interrupt == 4) {
          queue.interrupt_sink.deliver(queue.process_id, words[6]);
        }
        break;
      }
      case Pm4Opcode::CopyData: {
        if (require(5).failed()) {
          return util::Result::failure();
        }
        const uint32_t source = words[0] & 15, destination = (words[0] >> 8) & 15;
        const size_t bytes = (words[0] & (1u << 16)) ? 8 : 4;
        if (destination != 1 && destination != 2 && destination != 5) {
          return fail("unsupported COPY_DATA destination");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        uint64_t value = 0;
        if (source == 0) {
          if (!submission.graphics_engine || words[2] || words[1] > 0x3ffff) {
            return fail("unsupported COPY_DATA register source");
          }
          for (uint32_t i = 0; i < bytes / 4; ++i) {
            const uint32_t reg = words[1] + i;
            uint32_t data;
            if (reg >= 0x2c00 && reg < 0x3000) {
              data = state.sh_registers[reg - 0x2c00];
            } else if (reg >= 0xa000 && reg < 0xc000) {
              data = state.context_registers[reg - 0xa000];
            } else if (reg >= 0xc000 && reg < 0x10000) {
              data = state.uconfig_registers[reg - 0xc000];
            } else {
              return fail("COPY_DATA register outside modeled apertures");
            }
            value |= uint64_t{data} << (32 * i);
          }
        } else if (source == 5) {
          value = address(1);
        } else if (source == 9) {
          value = context.timestamp ? context.timestamp() : gpu_timestamp(context.arch);
        } else if (source != 1 && source != 2) {
          return fail("unsupported COPY_DATA source");
        }
        std::vector<std::byte> data(bytes);
        std::memcpy(data.data(), &value, bytes);
        submission.data_transfer.emplace(
            source == 1 || source == 2 ? std::optional<uint64_t>(address(1)) : std::nullopt,
            address(3), std::move(data), root_cursor, root_ring_bytes, "PM4 COPY_DATA read failed",
            "PM4 COPY_DATA write failed");
        break;
      }
      case Pm4Opcode::WaitRegMem: {
        if (require(6).failed()) {
          return util::Result::failure();
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        uint32_t value = 0;
        const uint32_t space = (words[0] >> 4) & 3;
        const uint32_t operation = (words[0] >> 6) & 3;
        if (space == 0 && operation == 1 &&
            (context.arch == rocjitsu::IsaFamily::Rdna3 ||
             context.arch == rocjitsu::IsaFamily::Rdna3_5 ||
             context.arch == rocjitsu::IsaFamily::Cdna3 ||
             context.arch == rocjitsu::IsaFamily::Cdna4 ||
             context.arch == rocjitsu::IsaFamily::Rdna4) &&
            words[1] == 0xe26 && words[2] == 0xe27) {
          // NBIO 4.3/7.9/7.11 and NBIF 6.3 share this HDP_FLUSH_REQ/DONE pair.
          // WR_WAIT_WR_REG requests host-data
          // visibility and waits for the same engine bits in the done register.
          // Host mappings are coherent; the synchronous cache flush above
          // completes the modeled request before its acknowledgement.
          value = words[3];
        } else if (space == 0 && operation == 0 && words[2] == 0 &&
                   queue.packet_callbacks.kernel_interface) {
          if (!queue.packet_callbacks.kernel_interface->read_register(words[1], value)) {
            return fail("unsupported kernel WAIT_REG_MEM register");
          }
        } else if (space == 1 && (operation == 0 || operation == 3)) {
          const auto loaded =
              access->read(address(1), {reinterpret_cast<std::byte *>(&value), sizeof(value)});
          if (loaded == VmAccessOutcome::Unavailable) {
            ib.address -= count * 4;
            ib.dwords += count;
            context.retry();
            return util::Result::success();
          }
          if (loaded != VmAccessOutcome::Complete) {
            return fail("PM4 WAIT_REG_MEM read failed");
          }
        } else {
          return fail("unsupported WAIT_REG_MEM register space or operation");
        }
        value &= words[4];
        uint32_t reference = words[3] & words[4];
        bool ready;
        switch (words[0] & 7) {
        case 0:
          ready = true;
          break;
        case 1:
          ready = value < reference;
          break;
        case 2:
          ready = value <= reference;
          break;
        case 3:
          ready = value == reference;
          break;
        case 4:
          ready = value != reference;
          break;
        case 5:
          ready = value >= reference;
          break;
        case 6:
          ready = value > reference;
          break;
        default:
          return fail("invalid WAIT_REG_MEM comparison");
        }
        if (!ready) {
          ib.address -= count * 4;
          ib.dwords += count;
          // Only a native ring frame can resume from the published RPTR.
          // A chained IB may also have depth zero, but has no ring_bytes.
          queue.at_preemptable_wait = queue.packet_callbacks.ring_checkpoint && ib.ring_bytes &&
                                      space == 1 && operation == 3;
          context.retry();
          return util::Result::success();
        }
        break;
      }
      case Pm4Opcode::LoadUconfigReg:
      case Pm4Opcode::LoadShReg:
      case Pm4Opcode::LoadContextReg: {
        if (words.size() < 4 || words.size() % 2 || (words[0] & 3) || (words[1] & 0xffff0000u)) {
          return fail("invalid shadow register load payload");
        }
        if (opcode != uint32_t(Pm4Opcode::LoadShReg) && !submission.graphics_engine) {
          return fail("graphics register load on compute engine");
        }
        const std::span<uint32_t> registers = opcode == uint32_t(Pm4Opcode::LoadUconfigReg)
                                                  ? std::span<uint32_t>(state.uconfig_registers)
                                              : opcode == uint32_t(Pm4Opcode::LoadShReg)
                                                  ? std::span<uint32_t>(state.sh_registers)
                                                  : std::span<uint32_t>(state.context_registers);
        for (size_t i = 2; i < words.size(); i += 2) {
          const uint32_t first = words[i], count = words[i + 1];
          if (!count || (count & ~0x3fffu) || first >= registers.size() ||
              count > registers.size() - first) {
            return fail("invalid shadow register load range");
          }
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        for (size_t i = 2; i < words.size(); i += 2) {
          const uint32_t first = words[i], count = words[i + 1];
          // Shadow storage is indexed by the register offset, not packed by
          // the order of the ranges in this packet.
          if (read_registers(first, registers.subspan(first, count)) != VmAccessOutcome::Complete) {
            return fail("PM4 shadow register load read failed");
          }
        }
        break;
      }
      case Pm4Opcode::LoadShRegIndex:
      case Pm4Opcode::LoadContextRegIndex: {
        if (require(4).failed()) {
          return util::Result::failure();
        }
        if (opcode == uint32_t(Pm4Opcode::LoadContextRegIndex) && !submission.graphics_engine) {
          return fail("graphics register load on compute engine");
        }
        const uint32_t first = words[2], count = words[3];
        const std::span<uint32_t> registers = opcode == uint32_t(Pm4Opcode::LoadShRegIndex)
                                                  ? std::span<uint32_t>(state.sh_registers)
                                                  : std::span<uint32_t>(state.context_registers);
        // Direct-address mode, contiguous values (no register/value pairs).
        if ((words[0] & 3) || !count || first >= registers.size() ||
            count > registers.size() - first) {
          return fail("unsupported register load range or mode");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        if (read_registers(0, registers.subspan(first, count)) != VmAccessOutcome::Complete) {
          return fail("PM4 register load read failed");
        }
        break;
      }
      case Pm4Opcode::SetShReg:
      case Pm4Opcode::SetShRegIndex: {
        if (words.size() < 2) {
          return fail("invalid shader register payload");
        }
        const uint32_t index = words[0] >> 28;
        const uint32_t first = words[0] & 0xffff;
        const bool interleave = submission.graphics_engine && index == 2 && first == 0x22f &&
                                words.size() == 2 && context.arch != rocjitsu::IsaFamily::Invalid &&
                                context.arch == rocjitsu::IsaFamily::Rdna4;
        // Index 3 applies the KMD CU mask to RSRC3/4. CU affinity does not
        // change functional shader results; retain the programmed resources.
        // GFX12 index 2 updates the dispatch-interleave shadow. Scheduling
        // interleave likewise does not change register values or shader results.
        if ((words[0] & 0x0fff0000) ||
            (index &&
             (opcode != uint32_t(Pm4Opcode::SetShRegIndex) || (index != 3 && !interleave))) ||
            first >= state.sh_registers.size() ||
            words.size() - 1 > state.sh_registers.size() - first) {
          return fail("invalid shader register range or index");
        }
        std::copy(words.begin() + 1, words.end(), state.sh_registers.begin() + first);
        break;
      }
      case Pm4Opcode::ContextRegRmw:
        if (require(3).failed()) {
          return util::Result::failure();
        }
        if (!submission.graphics_engine || words[0] >= state.context_registers.size()) {
          return fail("invalid CONTEXT_REG_RMW register or engine");
        }
        state.context_registers[words[0]] =
            (state.context_registers[words[0]] & ~words[1]) | (words[2] & words[1]);
        break;
      case Pm4Opcode::PrimeUtcl2:
        if (require(4).failed()) {
          return util::Result::failure();
        }
        // PAL also sets the PFP engine selector on compute queues, where the
        // hardware ignores it. Retain the same accepted control bits there.
        if ((words[0] & ~0x4000000fu) || (words[1] & 0xfffu) || (words[3] & ~0x3fffu) ||
            address(1) > UINT64_MAX - (uint64_t{words[3]} << 12)) {
          return fail("invalid PRIME_UTCL2 control or range");
        }
        // Translation prefetch has no data result. Address translation already
        // completes synchronously when an instruction accesses memory.
        break;
      case Pm4Opcode::SetShRegPairs: // SET_SH_REG_PAIRS
        if (words.size() % 2) {
          return fail("invalid SET_SH_REG_PAIRS payload");
        }
        for (size_t i = 0; i < words.size(); i += 2) {
          if (words[i] >= state.sh_registers.size()) {
            return fail("invalid SET_SH_REG_PAIRS register");
          }
          state.sh_registers[words[i]] = words[i + 1];
        }
        break;
      case Pm4Opcode::SetContextReg:
      case Pm4Opcode::SetContextRegPairs:
      case Pm4Opcode::SetContextRegPairsPacked:
      case Pm4Opcode::SetUconfigReg:
      case Pm4Opcode::SetUconfigRegIndex:
      case Pm4Opcode::SetUconfigRegPairs: {
        if (opcode == uint32_t(Pm4Opcode::SetUconfigReg)) {
          if (!queue.packet_callbacks.write_uconfig_register && !queue.submission_queue) {
            return fail("SET_UCONFIG_REG requires a register write callback");
          }
          if (queue.packet_callbacks.write_uconfig_register) {
            if (words.size() != 2 || (words[0] & ~0xffffu)) {
              return fail("invalid SET_UCONFIG_REG payload");
            }
            const auto result =
                queue.packet_callbacks.write_uconfig_register(0xc000 + words[0], words[1]);
            if (result == Pm4RegisterWriteStatus::Blocked) {
              ib.address -= count * 4;
              ib.dwords += count;
              context.retry();
              return util::Result::success();
            }
            if (result != Pm4RegisterWriteStatus::Complete) {
              return fail("SET_UCONFIG_REG write rejected");
            }
          }
        }
        if (opcode == uint32_t(Pm4Opcode::SetUconfigRegPairs) && !queue.submission_queue) {
          return fail("SET_UCONFIG_REG_PAIRS is unsupported on a native ring");
        }
        const bool context = opcode == uint32_t(Pm4Opcode::SetContextReg) ||
                             opcode == uint32_t(Pm4Opcode::SetContextRegPairs) ||
                             opcode == uint32_t(Pm4Opcode::SetContextRegPairsPacked);
        if (context && !submission.graphics_engine) {
          return fail("graphics state packet on compute engine");
        }
        std::span<uint32_t> registers = context ? std::span<uint32_t>(state.context_registers)
                                                : std::span<uint32_t>(state.uconfig_registers);
        const auto write = [&](uint32_t reg, uint32_t value) -> util::Result {
          if (reg >= registers.size()) {
            return fail("graphics register outside aperture");
          }
          registers[reg] = value;
          return util::Result::success();
        };
        if (opcode == uint32_t(Pm4Opcode::SetContextRegPairsPacked)) {
          if (words.empty() || words[0] == 0 || (words[0] & 1) ||
              uint64_t{words[0]} / 2 * 3 + 1 != words.size()) {
            return fail("invalid packed graphics register payload");
          }
          for (size_t i = 1; i < words.size(); i += 3) {
            if (write(words[i] & 0xffff, words[i + 1]).failed() ||
                write(words[i] >> 16, words[i + 2]).failed()) {
              return util::Result::failure();
            }
          }
        } else if (opcode == uint32_t(Pm4Opcode::SetContextRegPairs) ||
                   opcode == uint32_t(Pm4Opcode::SetUconfigRegPairs)) {
          if (words.empty() || words.size() % 2) {
            return fail("invalid graphics register pairs");
          }
          for (size_t i = 0; i < words.size(); i += 2) {
            if (write(words[i], words[i + 1]).failed()) {
              return util::Result::failure();
            }
          }
        } else {
          if (words.size() < 2) {
            return fail("invalid graphics register payload");
          }
          const uint32_t index = words[0] >> 28;
          const uint32_t first = words[0] & 0xffff;
          if ((words[0] & 0x0fff0000) || (index && (context || index > 4))) {
            return fail(std::format("unsupported graphics register index {:#x}", words[0]));
          }
          for (size_t i = 1; i < words.size(); ++i) {
            if (write(first + i - 1, words[i]).failed()) {
              return util::Result::failure();
            }
          }
        }
        break;
      }
      case Pm4Opcode::AcquireMem: // ACQUIRE_MEM: earlier dispatches and DMA are already retired.
        // GFX9 carries CP_COHER_CNTL in ordinal 2 and ends with POLL_INTERVAL.
        // Later generations append a GCR control word.
        if (require((context.arch == rocjitsu::IsaFamily::Cdna1 ||
                     context.arch == rocjitsu::IsaFamily::Cdna2 ||
                     context.arch == rocjitsu::IsaFamily::Cdna3 ||
                     context.arch == rocjitsu::IsaFamily::Cdna4)
                        ? 6
                        : 7)
                .failed()) {
          return util::Result::failure();
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        break;
      case Pm4Opcode::EventWrite: {
        const uint32_t event = words[0] & 0x3f;
        const uint32_t event_index = (words[0] >> 8) & 15;
        if (event == 15 && event_index >= 8 && event_index <= 11) {
          if (require(3).failed()) {
            return util::Result::failure();
          }
          const bool supports_streamout_query = context.arch != rocjitsu::IsaFamily::Invalid &&
                                                (context.arch == rocjitsu::IsaFamily::Rdna3 ||
                                                 context.arch == rocjitsu::IsaFamily::Rdna3_5);
          if (!submission.graphics_engine || !supports_streamout_query ||
              words[0] != (15 | (event_index << 8)) || (words[1] & 7)) {
            return fail("unsupported PM4 streamout query event");
          }
          if (flush_caches().failed()) {
            return util::Result::failure();
          }
          // Compute execution has no streamout counter producer. Return valid
          // zero samples until graphics supplies the counters.
          constexpr uint64_t kSampleValid = uint64_t{1} << 63;
          constexpr std::array<uint64_t, 2> values{kSampleValid, kSampleValid};
          if (access->write(address(1), std::as_bytes(std::span{values})) !=
              VmAccessOutcome::Complete) {
            return fail("PM4 streamout query write failed");
          }
          break;
        }
        if (submission.graphics_engine && event == 56) {
          // PIXEL_PIPE_STAT_CONTROL configures graphics counters, not a memory write.
          if (require(3).failed()) {
            return util::Result::failure();
          }
          break;
        }
        if (require(1).failed()) {
          return util::Result::failure();
        }
        // Counter START/STOP events also configure compute counters. SQ_NON_EVENT
        // drains graphics pipeline messages without writing a sampled result.
        if (event != 7 && event != 23 && event != 24 && event != 25 && event != 26 &&
            !(submission.graphics_engine &&
              (event == 15 || event == 16 || event == 36 || event == 38 || event == 44 ||
               event == 46 || event == 49))) {
          return fail(std::format("unsupported PM4 EVENT_WRITE event {}", event));
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        break;
      }
      case Pm4Opcode::StreamoutStatsQuery: {
        if (require(5).failed()) {
          return util::Result::failure();
        }
        if (!submission.graphics_engine || context.arch == rocjitsu::IsaFamily::Invalid ||
            context.arch != rocjitsu::IsaFamily::Rdna4 || (words[0] & 7) || (words[3] & 7) ||
            words[2] > 3 || address(0) > UINT64_MAX - 79) {
          return fail("unsupported PM4 streamout statistics query");
        }
        // GFX12 shaders maintain four needed/written counter pairs in ordinary memory,
        // following four dwords of streamout buffer offsets.
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        std::array<uint64_t, 2> values{};
        if (access->read(address(0) + 16 + 16 * words[2],
                         std::as_writable_bytes(std::span{values})) != VmAccessOutcome::Complete) {
          return fail("PM4 streamout query read failed");
        }
        for (auto &value : values) {
          value |= uint64_t{1} << 63;
        }
        if (access->write(address(3), std::as_bytes(std::span{values})) !=
            VmAccessOutcome::Complete) {
          return fail("PM4 streamout query write failed");
        }
        break;
      }
      case Pm4Opcode::DmaData: {
        if (require(6).failed()) {
          return util::Result::failure();
        }
        const uint32_t src_select = (words[0] >> 29) & 3;
        const uint32_t dst_select = (words[0] >> 20) & 3;
        const uint32_t bytes = words[5] & 0x3ffffff;
        if (!bytes || dst_select == 2) { // DMA drain or prefetch only.
          break;
        }
        if (dst_select != 0 && dst_select != 3) {
          return fail("unsupported PM4 DMA destination");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        if (src_select != 0 && src_select != 2 && src_select != 3) {
          return fail("unsupported PM4 DMA source");
        }
        std::vector<std::byte> data(bytes);
        if (src_select == 2) {
          for (uint32_t i = 0; i < bytes; ++i) {
            data[i] = static_cast<std::byte>(words[1] >> ((i % 4) * 8));
          }
        }
        const char *failure = src_select == 2 ? "PM4 DMA fill failed" : "PM4 DMA copy failed";
        submission.data_transfer.emplace(
            src_select == 2 ? std::nullopt : std::optional<uint64_t>(address(1)), address(3),
            std::move(data), root_cursor, root_ring_bytes, failure, failure);
        break;
      }
      case Pm4Opcode::IndirectBuffer: {
        if (require(3).failed()) {
          return util::Result::failure();
        }
        const bool chained = words[2] & (1u << 20);
        const uint32_t dwords = words[2] & 0xfffff;
        if (words[0] & 3) {
          return fail("unsupported PM4 indirect buffer swap function");
        }
        if (address(0) > UINT64_MAX - uint64_t{dwords} * 4) {
          return fail("invalid PM4 indirect buffer address or extent");
        }
        const uint32_t depth = ib.depth + (chained ? 0 : 1);
        if (++submission.indirect_expansions > Pm4Submission::kMaxIndirectExpansions ||
            depth >= Pm4Submission::kMaxIndirectDepth) {
          return fail("PM4 indirect buffer expansion or depth limit exceeded");
        }
        // CHAIN jumps at the current IB level; a non-chained IB returns here.
        // Other root IBs supplied by the same CS remain queued behind this one.
        if (words[2] & (1u << 20)) {
          submission.buffers.pop_front();
        }
        submission.buffers.push_front({address(0), dwords, depth});
        break;
      }
      case Pm4Opcode::DispatchDirectInterleaved:
        if (!submission.graphics_engine || context.arch == rocjitsu::IsaFamily::Invalid ||
            context.arch != rocjitsu::IsaFamily::Rdna4) {
          return fail("interleaved dispatch requires a GFX12 graphics queue");
        }
        [[fallthrough]];
      case Pm4Opcode::DispatchDirect: {
        if (require(4).failed()) {
          return util::Result::failure();
        }
        util::StringDiagnostic diagnostic;
        if (context.dispatch({words[0], words[1], words[2], words[3]}, diagnostic.emitter())
                .failed()) {
          return fail(diagnostic.message());
        }
        break;
      }
      case Pm4Opcode::DispatchIndirectInterleaved:
        if (!submission.graphics_engine || context.arch == rocjitsu::IsaFamily::Invalid ||
            context.arch != rocjitsu::IsaFamily::Rdna4) {
          return fail("interleaved dispatch requires a GFX12 graphics queue");
        }
        [[fallthrough]];
      case Pm4Opcode::DispatchIndirect: {
        if (require(submission.graphics_engine ? 2 : 3).failed()) {
          return util::Result::failure();
        }
        if (submission.graphics_engine && state.indirect_base > UINT64_MAX - words[0]) {
          return fail("PM4 DISPATCH_INDIRECT argument address overflows");
        }
        const uint64_t arguments =
            submission.graphics_engine ? state.indirect_base + words[0] : address(0);
        if (arguments > UINT64_MAX - 11) {
          return fail("PM4 DISPATCH_INDIRECT argument extent overflows");
        }
        if (flush_caches().failed()) {
          return util::Result::failure();
        }
        std::array<uint32_t, 4> dimensions{0, 0, 0, words.back()};
        if (access->read(arguments, {reinterpret_cast<std::byte *>(dimensions.data()), 12}) !=
            VmAccessOutcome::Complete) {
          return fail("PM4 DISPATCH_INDIRECT read failed");
        }
        util::StringDiagnostic diagnostic;
        if (context.dispatch(dimensions, diagnostic.emitter()).failed()) {
          return fail(diagnostic.message());
        }
        break;
      }
      default:
        return fail(std::format("unsupported PM4 opcode {:#x}", opcode));
      }
      if (submission.data_transfer) {
        continue;
      }
      if (root_ring_bytes) {
        const auto published = retire_root_packet(root_cursor, root_ring_bytes);
        if (published == VmAccessOutcome::Unavailable) {
          context.retry();
          return util::Result::success();
        }
        if (published != VmAccessOutcome::Complete) {
          queue.publication_faulted = true;
          return fail("PM4 read pointer publication failed");
        }
      }
      if (!queue.dispatches.entries.empty()) {
        return util::Result::success();
      }
    }
    if (!state.submissions.empty()) {
      // Yielding the packet budget is runnable work, not an external wait.
      context.wake();
      context.retry();
    }
    return util::Result::success();
  };
  if (execute_packets().failed()) {
    context.fault_queue();
  }
}

} // namespace rocjitsu::amdgpu
