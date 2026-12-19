// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/at_hub_block_model.h"

#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "util/log.h"

#include <algorithm>
#include <bit>
#include <format>
#include <memory>
#include <utility>

namespace rocjitsu {
AtHubBlockModel::AtHubBlockModel(IpRegisterWindow registers, const AtHubRegisterLayout &layout)
    : IpBlockModel("direct address translation hub", std::move(registers)), layout_(layout),
      contexts_(std::bit_width(layout.vmid_status_mask)), programmed_(contexts_.size()) {}

std::vector<RegisterClaim> AtHubBlockModel::claims() const {
  return {{0, layout_.status, 1}, {0, layout_.mapping, static_cast<uint32_t>(contexts_.size())}};
}

void AtHubBlockModel::attach(amdgpu::GpuVm *vm, PciMemoryAccess *memory,
                             amdgpu::InterruptSink sink) {
  vm_ = vm;
  memory_ = memory;
  sink_ = std::move(sink);
}

bool AtHubBlockModel::reset() {
  if (!teardown()) {
    return false;
  }
  std::ranges::fill(programmed_, ProgrammedContext{});
  status_ = 0;
  for (uint32_t vmid = 0; vmid < contexts_.size(); ++vmid) {
    if (!registers_.define(0, layout_.mapping + vmid, 0)) {
      return false;
    }
  }
  return registers_.define(0, layout_.status, 0);
}

std::function<void()> AtHubBlockModel::begin_register_write(uint64_t offset, uint32_t value,
                                                            PciMemoryAccess &) {
  if (registers_.resolve(0, layout_.status) == offset) {
    std::lock_guard lock(status_mutex_);
    status_ &= ~value;
    (void)registers_.write(0, layout_.status, status_);
    return {};
  }
  const auto first = registers_.resolve(0, layout_.mapping);
  if (!first || offset < *first || offset - *first >= contexts_.size() * 4) {
    return {};
  }
  const uint32_t vmid = static_cast<uint32_t>((offset - *first) / 4);
  const uint16_t pasid = (value & layout_.valid) ? static_cast<uint16_t>(value) : 0;
  std::lock_guard lock(status_mutex_);
  status_ &= ~(1u << vmid);
  (void)registers_.write(0, layout_.status, status_);
  (void)registers_.write(0, layout_.mapping + vmid, value);
  programmed_[vmid].pasid = pasid;
  return [this, vmid, pasid, revision = ++programmed_[vmid].mapping_revision] {
    map(vmid, pasid, revision);
  };
}

void AtHubBlockModel::map(uint32_t vmid, uint16_t pasid, uint64_t revision) {
  std::lock_guard lock(mutex_);
  (void)map_locked(vmid, pasid, revision);
}

bool AtHubBlockModel::map_locked(uint32_t vmid, uint16_t pasid, uint64_t revision) {
  {
    std::lock_guard status_lock(status_mutex_);
    if (programmed_[vmid].mapping_revision != revision) {
      return false;
    }
  }
  auto &context = contexts_[vmid];
  if (context.applied_mapping == revision) {
    return true;
  }
  if (pasid != context.binding.pasid) {
    // A live queue must never be retargeted to another process by a
    // mapping write. Do not acknowledge a change while it pins the root.
    if (context.binding.address_space &&
        !vm_->unregister_address_space(context.binding.address_space)) {
      std::lock_guard status_lock(status_mutex_);
      if (programmed_[vmid].mapping_revision == revision) {
        programmed_[vmid].pasid = context.binding.pasid;
        context.applied_mapping = ++programmed_[vmid].mapping_revision;
        (void)registers_.write(0, layout_.mapping + vmid, layout_.valid | context.binding.pasid);
      }
      util::Logger::warn(std::format("{}: VMID {} is still in use", registers_.owner(), vmid));
      return false;
    }
    context = {};
    context.binding.pasid = pasid;
  }
  std::lock_guard status_lock(status_mutex_);
  if (programmed_[vmid].mapping_revision != revision) {
    return false;
  }
  context.applied_mapping = revision;
  status_ |= 1u << vmid;
  (void)registers_.write(0, layout_.status, status_);
  return true;
}

void AtHubBlockModel::stage_root(uint32_t vmid, uint64_t root) {
  std::lock_guard lock(status_mutex_);
  if (vmid > 0 && vmid < contexts_.size()) {
    programmed_[vmid].root = root;
  }
}

std::vector<AtHubBlockModel::Flush> AtHubBlockModel::capture_flush(uint32_t vmids,
                                                                   std::optional<uint16_t> pasid) {
  std::lock_guard lock(status_mutex_);
  std::vector<Flush> selected;
  const uint64_t sequence = ++flush_sequence_;
  for (uint32_t vmid = 1; vmid < programmed_.size(); ++vmid) {
    const auto &programmed = programmed_[vmid];
    if ((vmids & (1u << vmid)) && (!pasid || programmed.pasid == *pasid)) {
      selected.push_back(
          {vmid, programmed.pasid, programmed.root, programmed.mapping_revision, sequence});
    }
  }
  return selected;
}

bool AtHubBlockModel::publish_locked(const Flush &flush) {
  const auto [vmid, pasid, root, mapping_revision, sequence] = flush;
  auto &context = contexts_[vmid];
  if (!map_locked(vmid, pasid, mapping_revision)) {
    return false;
  }
  if (sequence < context.last_flush) {
    // A newer successful flush of this mapping and root also covers the
    // older engine. Reinstalling its snapshot would undo a newer root.
    return context.last_flushed_root == root;
  }
  context.last_flush = sequence;
  const bool completed = publish_root_locked(vmid, root);
  context.last_flushed_root = completed ? std::optional(root) : std::nullopt;
  return completed;
}

bool AtHubBlockModel::publish_root_locked(uint32_t vmid, uint64_t root) {
  auto &context = contexts_[vmid];
  const auto pasid = context.binding.pasid;
  auto &handle = context.binding.address_space;
  // A flush can precede the first queue, or follow the last unmap.
  if (!pasid || (!root && !handle)) {
    return true;
  }
  if (!root || !vm_ || !memory_) {
    return false;
  }
  if (handle && root == context.published_root) {
    return vm_->invalidate(handle, amdgpu::GpuVm::Invalidation::ProcessTlbFlush);
  }
  auto physical = std::make_shared<PciPhysicalMemoryAccess>(*memory_);
  if (!handle) {
    handle = vm_->register_unrouted_gfx_address_space(
        vmid, root, std::move(physical),
        [sink = sink_, vmid](uint64_t address, amdgpu::VmAccessKind access) {
          sink.report_vm_fault(vmid, address, access);
        });
    if (!handle) {
      return false;
    }
  } else if (!vm_->replace_gfx_address_space_root(handle, root, std::move(physical))) {
    return false;
  }
  context.published_root = root;
  util::Logger::vm([&](auto &os) {
    os << std::format("{}: published VMID {} PASID {} root={:#x}", registers_.owner(), vmid, pasid,
                      root);
  });
  return true;
}

bool AtHubBlockModel::invalidate(const Flush &flush) {
  std::lock_guard lock(mutex_);
  return publish_locked(flush);
}

bool AtHubBlockModel::invalidate_pasid(uint16_t pasid) {
  const auto selected = capture_flush(layout_.vmid_status_mask, pasid);
  std::lock_guard lock(mutex_);
  for (const auto &flush : selected) {
    if (!publish_locked(flush)) {
      return false;
    }
  }
  return true;
}

AtHubBlockModel::Binding AtHubBlockModel::binding(uint32_t vmid) const {
  std::lock_guard lock(mutex_);
  return vmid < contexts_.size() ? contexts_[vmid].binding : Binding{};
}

AtHubBlockModel::Binding AtHubBlockModel::bind_queue(uint32_t vmid) {
  if (!vmid || vmid >= contexts_.size()) {
    return {};
  }
  const auto selected = capture_flush(1u << vmid);
  const auto &flush = selected.front();
  std::lock_guard lock(mutex_);
  if (!map_locked(vmid, flush.pasid, flush.mapping_revision)) {
    return {};
  }
  const auto &binding = contexts_[vmid].binding;
  if (!binding.address_space && !publish_locked(flush)) {
    return {};
  }
  return binding;
}

bool AtHubBlockModel::teardown() {
  std::lock_guard lock(mutex_);
  bool complete = true;
  for (auto &context : contexts_) {
    if (context.binding.address_space &&
        !vm_->unregister_address_space(context.binding.address_space)) {
      complete = false;
    } else {
      context = {};
    }
  }
  return complete;
}

} // namespace rocjitsu
