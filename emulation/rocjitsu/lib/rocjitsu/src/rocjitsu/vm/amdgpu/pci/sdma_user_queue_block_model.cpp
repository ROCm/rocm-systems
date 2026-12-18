// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/sdma_user_queue_block_model.h"

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/sdma_block_model.h"
#include "rocjitsu/vm/soc.h"
#include "util/log.h"

#include <algorithm>
#include <format>
#include <utility>

namespace rocjitsu {
namespace {

constexpr uint32_t kQueueIdBase = 0xfffd0000;

} // namespace

SdmaUserQueueBlockModel::SdmaUserQueueBlockModel(IpRegisterWindow registers,
                                                 const SdmaUserQueueRegisterLayout &layout)
    : IpBlockModel("SDMA user rings", std::move(registers)), layout_(layout),
      slots_(layout.engines * layout.queues_per_engine) {}

void SdmaUserQueueBlockModel::attach(SoC *soc, AtHubBlockModel *hub,
                                     std::shared_ptr<amdgpu::QueueBindingFactory> factory) {
  soc_ = soc;
  hub_ = hub;
  factory_ = std::move(factory);
}

std::vector<RegisterClaim> SdmaUserQueueBlockModel::claims() const {
  std::vector<RegisterClaim> result;
  for (uint32_t index = 0; index < slots_.size(); ++index) {
    const uint32_t base = layout_.bank(index);
    for (const uint32_t reg : layout_.ring.registers()) {
      result.push_back({0, base + reg, 1});
    }
    result.push_back({0, base + amdgpu::SdmaRingLayout::kWrite, 2});
    result.push_back({0, base + layout_.status, 1});
  }
  return result;
}

bool SdmaUserQueueBlockModel::reset() {
  if (!teardown_queues()) {
    return false;
  }
  bool defined = true;
  for (uint32_t index = 0; index < slots_.size(); ++index) {
    const uint32_t base = layout_.bank(index);
    for (const uint32_t reg : layout_.ring.registers()) {
      defined &= registers_.define(0, base + reg, 0);
    }
    defined &= registers_.define(0, base + amdgpu::SdmaRingLayout::kWrite, 0);
    defined &= registers_.define(0, base + amdgpu::SdmaRingLayout::kWrite + 1, 0);
    defined &= registers_.define_read_only(0, base + layout_.status, layout_.idle);
  }
  return defined;
}

std::function<void()> SdmaUserQueueBlockModel::begin_register_write(uint64_t byte_offset,
                                                                    uint32_t value,
                                                                    PciMemoryAccess &) {
  for (uint32_t index = 0; index < slots_.size(); ++index) {
    const uint32_t base = layout_.bank(index);
    if (registers_.resolve(0, base + layout_.ring.doorbell) == byte_offset) {
      const std::lock_guard lock(slots_mutex_);
      Slot &slot = slots_[index];
      if (slot.phase == Phase::Idle && (value & (1u << 28))) {
        slot.doorbell = registers_.read(0, base + layout_.ring.doorbell_offset) &
                        amdgpu::kQueueDoorbellOffsetMask;
      } else if (!(value & (1u << 28))) {
        slot.doorbell.reset();
        slot.pending_producer = 0;
      }
      return {};
    }
    if (registers_.resolve(0, base) != byte_offset) {
      continue;
    }
    const std::lock_guard lock(slots_mutex_);
    Slot &slot = slots_[index];
    const auto read = [&](uint32_t reg) {
      return reg == amdgpu::SdmaRingLayout::kControl ? value : registers_.read(0, base + reg);
    };
    const amdgpu::SdmaRing ring = amdgpu::decode_sdma_ring(layout_.ring, read);
    // KFD also sets RB_ENABLE after destroy, with the doorbell disabled.
    if (!ring.active) {
      slot.doorbell.reset();
      slot.pending_producer = 0;
      if (slot.phase == Phase::Idle || slot.phase == Phase::Retiring) {
        return {};
      }
      slot.phase = Phase::Retiring;
      return [this, index, generation = slot.generation] { retire(index, generation); };
    }
    if (slot.phase != Phase::Idle) {
      return {};
    }
    const Config config{.vmid = (value >> layout_.vmid_shift) & layout_.vmid_mask,
                        .ring = ring,
                        .producer = amdgpu::read_queue_pair(read, amdgpu::SdmaRingLayout::kWrite)};
    slot.doorbell = ring.doorbell_offset;
    slot.phase = Phase::Binding;
    (void)registers_.write(0, base + layout_.status, 0);
    return
        [this, index, generation = ++slot.generation, config] { bind(index, generation, config); };
  }
  return {};
}

void SdmaUserQueueBlockModel::bind(uint32_t index, uint64_t generation, Config config) {
  const std::lock_guard binding_lock(binding_mutex_);
  Slot &slot = slots_[index];
  {
    const std::lock_guard lock(slots_mutex_);
    if (slot.generation != generation || slot.phase != Phase::Binding) {
      return;
    }
  }
  amdgpu::QueueHandle handle{};
  const amdgpu::SdmaRing &ring = config.ring;
  if (soc_ && hub_ && factory_ && config.vmid && ring.size_bytes && ring.base_address &&
      ring.read_pointer_address) {
    const auto binding = hub_->bind_queue(config.vmid);
    if (binding.address_space) {
      // The slow bind/retire completions serialize the saved queue identity.
      const QueueIdentity identity{binding.address_space, ring.doorbell_offset, ring.base_address,
                                   ring.read_pointer_address, ring.size_bytes};
      const bool restore =
          identity == slot.identity && slot.preemption.consumer_cursor == ring.read_pointer;
      handle = soc_->queue_registry().register_queue({
          .identity = {.address_space = binding.address_space,
                       .interrupt_sink = hub_->interrupt_sink(),
                       .process_id = config.vmid,
                       .process_identity_kind = amdgpu::ProcessIdentityKind::Vmid,
                       .queue_id = kQueueIdBase | index},
          .ring = {.base_address = ring.base_address,
                   .size_bytes = ring.size_bytes,
                   .consumer_pointer_address = ring.read_pointer_address},
          .doorbell = {.offset = ring.doorbell_offset},
          .binding_factory = factory_,
          .initial_consumer_cursor = ring.read_pointer,
          .initially_terminal = restore && slot.preemption.terminal,
          .pending_conditional_bytes = restore ? slot.preemption.pending_conditional_bytes : 0,
          .engine_id = index / layout_.queues_per_engine,
          .type = amdgpu::QueueType::Sdma,
          .packet_format = amdgpu::QueuePacketFormat::Sdma,
      });
      if (handle) {
        slot.identity = identity;
        slot.preemption = {};
      }
    }
  }
  {
    const std::lock_guard lock(slots_mutex_);
    slot.handle = handle;
    if (slot.phase == Phase::Retiring) {
      return;
    }
    if (!handle) {
      slot.doorbell.reset();
      slot.pending_producer = 0;
      slot.phase = Phase::Idle;
      (void)registers_.write(0, layout_.bank(index) + layout_.status, layout_.idle);
      util::Logger::warn(std::format("{}: rejected SDMA user ring {} VMID {}", registers_.owner(),
                                     index, config.vmid));
      return;
    }
    slot.phase = Phase::Active;
    const uint64_t producer = std::max(config.producer, std::exchange(slot.pending_producer, 0));
    if (producer != ring.read_pointer) {
      (void)soc_->queue_registry().submit_producer(handle, producer);
    }
  }
  util::Logger::vm([&](auto &os) {
    os << std::format("{}: SDMA{} RLC{} VMID {} base={:#x} rptr={:#x} doorbell={:#x}",
                      registers_.owner(), index / layout_.queues_per_engine,
                      index % layout_.queues_per_engine, config.vmid, ring.base_address,
                      ring.read_pointer_address, ring.doorbell_offset);
  });
}

void SdmaUserQueueBlockModel::publish_cursor(uint32_t index, uint64_t cursor) {
  write_sdma_read_pointer(registers_, layout_.bank(index), cursor);
}

void SdmaUserQueueBlockModel::retire(uint32_t index, uint64_t generation) {
  const std::lock_guard binding_lock(binding_mutex_);
  Slot &slot = slots_[index];
  amdgpu::QueueHandle handle;
  {
    const std::lock_guard lock(slots_mutex_);
    if (slot.generation != generation || slot.phase != Phase::Retiring) {
      return;
    }
    handle = slot.handle;
  }
  if (handle) {
    auto &registry = soc_->queue_registry();
    auto result = registry.unregister_queue(handle, amdgpu::QueueCloseMode::Preempt);
    // A packet waiting for an owner effect retains its VM. Its progress
    // notification retries retirement once the scheduler reaches a boundary.
    if (result.status == amdgpu::QueueCloseStatus::Busy) {
      return;
    }
    if (result.status == amdgpu::QueueCloseStatus::Faulted) {
      result = registry.unregister_queue(handle, amdgpu::QueueCloseMode::ForceCancel);
    }
    if (!result && result.found) {
      return;
    }
    // Capture the scheduler's quiescent state even if its last progress
    // notification has not reached the PCI inbox yet.
    slot.preemption = result.preemption;
    if (result.preemption.consumer_cursor) {
      publish_cursor(index, *result.preemption.consumer_cursor);
    }
  }
  const std::lock_guard lock(slots_mutex_);
  slot.handle = {};
  slot.phase = Phase::Idle;
  (void)registers_.write(0, layout_.bank(index) + layout_.status, layout_.idle);
}

std::optional<amdgpu::QueueHandle> SdmaUserQueueBlockModel::capture_doorbell(uint64_t offset,
                                                                             uint64_t value,
                                                                             std::size_t width,
                                                                             bool gpu_issuer) {
  if (width != 4 && width != 8) {
    return amdgpu::QueueHandle{};
  }
  const std::lock_guard lock(slots_mutex_);
  for (Slot &slot : slots_) {
    if (slot.doorbell != offset) {
      continue;
    }
    if (slot.phase == Phase::Active) {
      return slot.handle;
    }
    if (slot.phase == Phase::Idle || slot.phase == Phase::Binding) {
      if (gpu_issuer) {
        // A GPU store can retry. Keep the BAR bytes and the producer unchanged
        // until the target queue is ready to accept this transaction.
        return std::nullopt;
      }
      // KFD enables the doorbell before sampling WPTR and setting RB_ENABLE.
      slot.pending_producer = std::max(slot.pending_producer, value);
    }
  }
  return amdgpu::QueueHandle{};
}

DoorbellDisposition SdmaUserQueueBlockModel::submit_doorbell(amdgpu::QueueHandle handle,
                                                             uint64_t offset, uint64_t value,
                                                             std::size_t width) {
  if (!handle || (width != 4 && width != 8)) {
    return DoorbellDisposition::Ignored;
  }
  const std::lock_guard lock(slots_mutex_);
  for (const Slot &slot : slots_) {
    if (slot.phase == Phase::Active && slot.doorbell == offset && slot.handle == handle) {
      // Explicit SDMA submission only signals the scheduler. Fence admission
      // under the same lock that closes the slot before preemption.
      const auto result = soc_->queue_registry().submit_producer(handle, value);
      return result.found ? amdgpu::doorbell_disposition(result.status)
                          : DoorbellDisposition::Ignored;
    }
  }
  return DoorbellDisposition::Ignored;
}

uint8_t SdmaUserQueueBlockModel::ring_id(uint32_t queue_id) const {
  return static_cast<uint8_t>(layout_.first_ring_id +
                              (queue_id - kQueueIdBase) % layout_.queues_per_engine);
}

std::optional<uint64_t> SdmaUserQueueBlockModel::binding_generation(uint32_t queue_id) const {
  const uint32_t index = queue_id - kQueueIdBase;
  if (index >= slots_.size()) {
    return std::nullopt;
  }
  const std::lock_guard lock(slots_mutex_);
  return slots_[index].generation;
}

void SdmaUserQueueBlockModel::update_progress(uint32_t queue_id, uint64_t generation,
                                              uint64_t cursor) {
  const uint32_t index = queue_id - kQueueIdBase;
  {
    const std::lock_guard lock(slots_mutex_);
    if (index >= slots_.size() || slots_[index].generation != generation) {
      return;
    }
    if (slots_[index].phase == Phase::Active) {
      publish_cursor(index, cursor);
      return;
    }
    if (slots_[index].phase != Phase::Retiring) {
      return;
    }
  }
  retire(index, generation);
}

bool SdmaUserQueueBlockModel::teardown_queues() {
  // The device has closed frontend admission and waited for completions.
  const std::lock_guard binding_lock(binding_mutex_);
  bool complete = true;
  for (Slot &slot : slots_) {
    amdgpu::QueueHandle handle;
    {
      const std::lock_guard lock(slots_mutex_);
      slot.phase = Phase::Retiring;
      handle = slot.handle;
    }
    if (handle) {
      const auto result =
          soc_->queue_registry().unregister_queue(handle, amdgpu::QueueCloseMode::ForceCancel);
      if (!result && result.found) {
        complete = false;
        continue;
      }
    }
    const std::lock_guard lock(slots_mutex_);
    slot = {};
  }
  return complete;
}

} // namespace rocjitsu
