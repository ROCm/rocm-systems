// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/nbif_hdp_block_model.h"

#include "rocjitsu/vm/soc.h"

namespace rocjitsu {
NbifHdpBlockModel::NbifHdpBlockModel(IpRegisterWindow registers, uint32_t flush_dword)
    : IpBlockModel("the NBIF HDP remap", registers.absolute_remap()), flush_dword_(flush_dword) {}

std::vector<RegisterClaim> NbifHdpBlockModel::claims() const {
  return {{.segment_index = 0, .first_dword = flush_dword_, .count = 1}};
}

bool NbifHdpBlockModel::reset() {
  completed_flushes_.store(0, std::memory_order_release);
  return registers_.define(0, flush_dword_, 0);
}

void NbifHdpBlockModel::observe_register_write(uint64_t byte_offset, PciMemoryAccess &) {
  if (registers_.resolve(0, flush_dword_) != byte_offset) {
    return;
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (soc_ != nullptr) {
    soc_->cache_coherence()->publish_local_backing_change();
  }
  completed_flushes_.fetch_add(1, std::memory_order_release);
}

} // namespace rocjitsu
