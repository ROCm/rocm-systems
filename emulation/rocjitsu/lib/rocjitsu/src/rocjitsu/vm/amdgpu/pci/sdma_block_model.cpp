// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/sdma_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/register_layouts.h"

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/sdma_queue_binding_factory.h"
#include "rocjitsu/vm/soc.h"

#include "util/log.h"

#include <algorithm>
#include <format>
#include <utility>

namespace rocjitsu {

namespace {

constexpr uint32_t kSdmaSegment = 0;
constexpr uint32_t kSdmaControlSegment = 1;

} // namespace

void write_sdma_read_pointer(IpRegisterWindow &registers, uint32_t control, uint64_t cursor) {
  const uint32_t low = control + amdgpu::SdmaRingLayout::kRead;
  (void)registers.write(kSdmaSegment, low, static_cast<uint32_t>(cursor));
  (void)registers.write(kSdmaSegment, low + 1, static_cast<uint32_t>(cursor >> 32));
}

SdmaBlockModel::SdmaBlockModel(IpRegisterWindow registers, const SdmaRegisterLayout &layout)
    : IpBlockModel("the SDMA engine", std::move(registers)), layout_(layout) {}

std::unique_ptr<SdmaBlockModel> SdmaBlockModel::create(const SdmaRegisterLayout &layout,
                                                       const IpBlock &block,
                                                       const IpDiscoverySpec &discovery,
                                                       IpRegisterWindow registers) {
  if (layout.separate_engine_instances) {
    // The two register banks are addressed by the published instance
    // bases on this IP. Refuse a discovery record that disagrees with the
    // bank spacing this two-engine model will service.
    const IpBlock *second = IpBlockIndex(discovery).find(IpHardwareId::Sdma0, 1);
    if (!second || !second->is(IpHardwareId::Sdma0, block.major, block.minor, block.revision) ||
        block.register_bases.empty() || second->register_bases.empty() ||
        second->register_bases.front() !=
            uint64_t{block.register_bases.front()} + layout.engine_stride) {
      util::Logger::warn(std::format("{}: invalid SDMA {}.{}.{} instance layout", registers.owner(),
                                     block.major, block.minor, block.revision));
      return nullptr;
    }
  }
  return std::unique_ptr<SdmaBlockModel>(new SdmaBlockModel(std::move(registers), layout));
}

std::vector<RegisterClaim> SdmaBlockModel::claims() const {
  std::vector<RegisterClaim> claimed;
  for (const uint32_t offset : {0u, layout_.engine_stride}) {
    claimed.push_back(
        {.segment_index = kSdmaSegment, .first_dword = layout_.status + offset, .count = 1});
    for (const uint32_t reg : layout_.queue_registers()) {
      claimed.push_back({.segment_index = kSdmaSegment, .first_dword = reg + offset, .count = 1});
    }
  }
  if (!layout_.cache) {
    return claimed;
  }
  for (const uint32_t offset : {0u, layout_.cache->engine_stride}) {
    claimed.push_back({.segment_index = kSdmaControlSegment,
                       .first_dword = layout_.cache->operation + offset,
                       .count = 1});
  }
  return claimed;
}

std::optional<InterruptEntry> SdmaBlockModel::trap(uint32_t engine, uint8_t vmid, uint16_t pasid,
                                                   uint32_t context) const {
  if (engine >= layout_.traps.size()) {
    return std::nullopt;
  }
  auto entry = layout_.traps[engine];
  entry.vmid = vmid;
  entry.pasid = pasid;
  entry.data[0] = context;
  return entry;
}

bool SdmaBlockModel::reset() {
  teardown_queues();
  for (auto &generation : ring_generations_) {
    generation.store(0);
  }

  bool defined = true;
  for (const uint32_t offset : {0u, layout_.engine_stride}) {
    defined =
        registers_.define_read_only(kSdmaSegment, layout_.status + offset, layout_.status_reset) &&
        defined;
    for (const uint32_t reg : layout_.queue_registers()) {
      defined = registers_.define(kSdmaSegment, reg + offset, 0) && defined;
    }
  }
  if (!layout_.cache) {
    return defined;
  }
  for (const uint32_t offset : {0u, layout_.cache->engine_stride}) {
    defined = registers_.define(kSdmaControlSegment, layout_.cache->operation + offset,
                                layout_.cache->primed) &&
              defined;
  }
  return defined;
}

void SdmaBlockModel::teardown_queues() {
  if (soc_ != nullptr) {
    for (std::optional<Queue> &queue : register_queues_) {
      if (queue && queue->queue_handle) {
        (void)soc_->queue_registry().unregister_queue(queue->queue_handle,
                                                      amdgpu::QueueCloseMode::ForceCancel);
      }
    }
  }
  for (std::optional<Queue> &queue : register_queues_) {
    queue.reset();
  }
}

std::optional<uint32_t> SdmaBlockModel::observe_ring_control(uint64_t byte_offset) {
  for (uint32_t engine = 0; engine < ring_generations_.size(); ++engine) {
    const uint32_t reg = layout_.control + (engine * layout_.engine_stride);
    if (registers_.resolve(kSdmaSegment, reg) != byte_offset) {
      continue;
    }
    const bool enabled =
        (registers_.read(kSdmaSegment, reg) & amdgpu::SdmaRingLayout::kEnable) != 0;
    // Even generations denote a disabled ring, odd ones an enabled ring.
    // Repeated control writes that preserve RB_ENABLE leave the binding intact.
    const uint64_t generation = ring_generations_[engine].load();
    if (enabled != ((generation & 1u) != 0)) {
      ring_generations_[engine].store(generation + 1);
      if (!enabled) {
        return engine;
      }
    }
    break;
  }
  return std::nullopt;
}

amdgpu::QueueHandle SdmaBlockModel::ring_handle(uint32_t engine) const {
  const auto &ring = register_queues_[engine];
  return ring ? ring->queue_handle : amdgpu::QueueHandle{};
}

void SdmaBlockModel::finish_disable(uint32_t engine, amdgpu::QueueHandle handle) {
  if (ring_handle(engine) == handle) {
    register_queues_[engine].reset();
  }
}

std::optional<uint64_t> SdmaBlockModel::bound_ring_generation(uint32_t engine) const {
  if (engine >= register_queues_.size() || !register_queues_[engine]) {
    return std::nullopt;
  }
  return register_queues_[engine]->generation;
}

SdmaBlockModel::Queue SdmaBlockModel::configured_queue(uint32_t engine) const {
  const uint32_t offset = engine * layout_.engine_stride;
  Queue queue;
  queue.ring = amdgpu::decode_sdma_ring(layout_.ring, [&](uint32_t reg) {
    return registers_.read(kSdmaSegment, layout_.control + offset + reg);
  });
  queue.register_offset = offset;
  queue.engine = engine;
  queue.address_space =
      soc_ != nullptr ? soc_->gpu_vm().gart_address_space() : amdgpu::AddressSpaceHandle{};
  queue.initial_read_pointer = queue.ring.read_pointer;
  queue.generation = ring_generations_[engine].load();
  return queue;
}

amdgpu::QueueSubmissionStatus SdmaBlockModel::process_queue(Queue &queue, uint64_t write_pointer) {
  if (!queue.ring.active || queue.faulted || queue.ring.base_address == 0 ||
      queue.ring.size_bytes == 0 || !queue.address_space || soc_ == nullptr ||
      queue_binding_factory_ == nullptr) {
    return amdgpu::QueueSubmissionStatus::Faulted;
  }

  if (!queue.queue_handle) {
    queue.queue_handle = soc_->queue_registry().register_queue({
        .identity = {.address_space = queue.address_space,
                     .process_id = queue.process_id,
                     .queue_id = 0xffff0000u | queue.engine},
        .ring = {.base_address = queue.ring.base_address,
                 .size_bytes = queue.ring.size_bytes,
                 .consumer_pointer_address = queue.ring.read_pointer_address},
        .doorbell = {.offset = queue.ring.doorbell_offset},
        .binding_factory = queue_binding_factory_,
        .initial_consumer_cursor = queue.initial_read_pointer,
        .engine_id = queue.engine,
        .type = amdgpu::QueueType::Sdma,
        .packet_format = amdgpu::QueuePacketFormat::Sdma,
    });
    if (!queue.queue_handle) {
      return amdgpu::QueueSubmissionStatus::Faulted;
    }
  }

  const amdgpu::QueueSubmissionResult result =
      soc_->queue_registry().submit_producer(queue.queue_handle, write_pointer);
  if (!result.found || result.status == amdgpu::QueueSubmissionStatus::Faulted) {
    queue.faulted = true;
    util::Logger::warn(std::format("{}: SDMA{} queue stopped at cursor {:#x}", registers_.owner(),
                                   queue.engine, queue.ring.read_pointer));
  }
  return result.status;
}

void SdmaBlockModel::update_queue_progress(uint32_t engine, uint64_t generation,
                                           uint64_t consumer_cursor, bool terminal) {
  if (engine >= register_queues_.size() || !register_queues_[engine]) {
    return;
  }
  Queue &queue = *register_queues_[engine];
  if (!queue.queue_handle || queue.generation != generation ||
      ring_generations_[engine].load() != generation) {
    return;
  }
  queue.ring.read_pointer = std::max(queue.ring.read_pointer, consumer_cursor);
  write_sdma_read_pointer(registers_, layout_.control + queue.register_offset,
                          queue.ring.read_pointer);
  if (terminal && !queue.faulted) {
    queue.faulted = true;
    util::Logger::warn(std::format("{}: SDMA{} queue stopped at cursor {:#x}", registers_.owner(),
                                   queue.engine, queue.ring.read_pointer));
  }
}

DoorbellDisposition SdmaBlockModel::submit_doorbell(uint64_t byte_offset, uint64_t write_pointer,
                                                    std::size_t width,
                                                    const std::array<uint64_t, 2> &generations) {
  if (width != sizeof(uint32_t) && width != sizeof(uint64_t)) {
    return DoorbellDisposition::Ignored;
  }
  for (uint32_t engine = 0; engine < register_queues_.size(); ++engine) {
    Queue configured = configured_queue(engine);
    if (!configured.ring.active || configured.ring.doorbell_offset != byte_offset ||
        (configured.generation & 1u) == 0 || configured.generation != generations[engine]) {
      continue;
    }

    std::optional<Queue> &runtime = register_queues_[engine];
    if (runtime && runtime->generation != configured.generation) {
      if (runtime->queue_handle) {
        // The disable completion owns this binding. Retry against the
        // original notification's generation after it has drained.
        return DoorbellDisposition::Retry;
      }
      runtime.reset();
    }
    bool replace = !runtime;
    if (runtime) {
      replace = runtime->ring.base_address != configured.ring.base_address ||
                runtime->ring.read_pointer_address != configured.ring.read_pointer_address ||
                runtime->ring.size_bytes != configured.ring.size_bytes ||
                runtime->ring.doorbell_offset != configured.ring.doorbell_offset ||
                runtime->address_space != configured.address_space;
    }
    if (replace && runtime && runtime->queue_handle) {
      runtime->faulted = true;
      return DoorbellDisposition::Faulted;
    }
    if (replace) {
      runtime.emplace(std::move(configured));
    } else {
      runtime->ring.active = configured.ring.active;
    }

    switch (process_queue(*runtime, write_pointer)) {
    case amdgpu::QueueSubmissionStatus::Accepted:
      return DoorbellDisposition::Complete;
    case amdgpu::QueueSubmissionStatus::Retry:
      return DoorbellDisposition::Retry;
    case amdgpu::QueueSubmissionStatus::Faulted:
      return DoorbellDisposition::Faulted;
    }
  }
  return DoorbellDisposition::Ignored;
}

} // namespace rocjitsu
