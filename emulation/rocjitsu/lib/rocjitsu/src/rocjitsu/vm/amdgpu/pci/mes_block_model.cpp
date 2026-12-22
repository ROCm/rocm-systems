// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/mes_block_model.h"

#include "rocjitsu/vm/amdgpu/mes/mes_engine.h"
#include "rocjitsu/vm/amdgpu/pci/graphics_block_model.h"
#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vm/amdgpu/queue_registers.h"
#include "simdojo/components/pci_device.h"

#include <utility>

namespace rocjitsu {

MesBlockModel::MesBlockModel(IpRegisterWindow registers, MesRegisterLayout layout)
    : IpBlockModel("the MES kernel queue", std::move(registers)), layout_(layout) {}

std::vector<RegisterClaim> MesBlockModel::claims() const {
  return {layout_.writable.begin(), layout_.writable.end()};
}

bool MesBlockModel::attach_engine(
    amdgpu::MesEngine &engine,
    std::shared_ptr<amdgpu::SdmaQueueBindingFactory> sdma_queue_binding_factory,
    amdgpu::InterruptSink interrupt_sink,
    std::function<amdgpu::InterruptSubscription()> make_vm_fault_subscription) {
  if (engine_ != nullptr) {
    return engine_ == &engine;
  }
  amdgpu::MesFrontendCallbacks callbacks(
      [this](uint64_t register_dword, uint32_t value) {
        return write_gc_scratch_register(registers_, register_dword, value);
      },
      [this](uint64_t read_pointer, uint64_t write_pointer) {
        update_kernel_queue_pointers(read_pointer, write_pointer);
      },
      [](uint32_t offset, amdgpu::QueuePacketFormat) {
        return amdgpu::QueueDoorbellBinding{.mode = amdgpu::QueueDoorbellMode::Explicit,
                                            .offset = offset};
      },
      std::move(make_vm_fault_subscription));
  if (!engine.attach_frontend(registers_.owner(), std::move(sdma_queue_binding_factory),
                              std::move(interrupt_sink), std::move(callbacks))) {
    return false;
  }
  engine_ = &engine;
  return true;
}

bool MesBlockModel::detach_engine() {
  if (engine_ == nullptr) {
    return true;
  }
  if (!engine_->detach_frontend()) {
    return false;
  }
  engine_ = nullptr;
  return true;
}

bool MesBlockModel::teardown_queues() { return engine_ == nullptr || engine_->teardown_queues(); }

bool MesBlockModel::reset() {
  if (engine_ != nullptr && !engine_->reset()) {
    return false;
  }
  bool defined = true;
  for (const RegisterClaim &range : layout_.writable) {
    for (uint32_t offset = 0; offset < range.count; ++offset) {
      defined = registers_.define(range.segment_index, range.first_dword + offset, 0) && defined;
    }
  }
  return defined;
}

amdgpu::ComputeHqd MesBlockModel::kernel_queue() const {
  return amdgpu::decode_compute_hqd([this](uint32_t reg) {
    return registers_.read(layout_.queue_segment, layout_.queue_active + reg);
  });
}

void MesBlockModel::update_kernel_queue_pointers(uint64_t read_pointer, uint64_t write_pointer) {
  (void)registers_.write(layout_.queue_segment, layout_.read_pointer,
                         static_cast<uint32_t>(read_pointer));
  (void)registers_.write(layout_.queue_segment, layout_.write_pointer_low,
                         static_cast<uint32_t>(write_pointer));
  (void)registers_.write(layout_.queue_segment, layout_.write_pointer_low + 1,
                         static_cast<uint32_t>(write_pointer >> 32));
}

DoorbellDisposition MesBlockModel::observe_doorbell_write(uint64_t byte_offset,
                                                          uint64_t write_pointer, std::size_t width,
                                                          PciMemoryAccess &memory) {
  if (width != sizeof(uint32_t) && width != sizeof(uint64_t)) {
    return DoorbellDisposition::Ignored;
  }
  if (engine_ == nullptr) {
    return DoorbellDisposition::Faulted;
  }

  const std::shared_ptr<simdojo::PciTransportSession> session = memory.capture_transport_session();
  amdgpu::MesDoorbellContext context(
      [&memory] { return std::make_shared<PciPhysicalMemoryAccess>(memory); },
      reinterpret_cast<uintptr_t>(session.get()), session != nullptr ? session->generation() : 0);
  return engine_->notify_doorbell(byte_offset, write_pointer, kernel_queue(), context);
}

} // namespace rocjitsu
