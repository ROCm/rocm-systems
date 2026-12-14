// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "rocjitsu/kmd/kmd_device_ops.h"
#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"
#include "rocjitsu/vm/soc.h"

namespace rocjitsu::kmd {
namespace {
class FunctionalKmdDeviceOps final : public KmdDeviceOps {
public:
  explicit FunctionalKmdDeviceOps(SoC &soc) : KmdDeviceOps({.debugging = true}), soc_(soc) {}
  KmdQueuePrepareStatus prepare_queue(const amdgpu::QueueRegistrationRequest &request,
                                      const KmdQueueProperties &, uint32_t ordinal,
                                      KmdQueuePlan &plan) override {
    if (request.type == amdgpu::QueueType::Sdma) {
      plan.binding_factory = request.binding_factory;
      plan.sdma_engine_id = request.engine_id;
      return plan.binding_factory ? KmdQueuePrepareStatus::Ready : KmdQueuePrepareStatus::Invalid;
    }
    auto *cp = soc_.assign_queue_owner_cp(ordinal);
    if (!cp) {
      return KmdQueuePrepareStatus::NoDevice;
    }
    plan.binding_factory = amdgpu::make_compute_queue_binding_factory(*cp, {}, soc_.xcds());
    plan.xcc_id = soc_.queue_xcd_id(ordinal);
    plan.xcd_fanout = request.packet_format == amdgpu::QueuePacketFormat::Aql;
    return KmdQueuePrepareStatus::Ready;
  }

private:
  SoC &soc_;
};
} // namespace
std::shared_ptr<KmdDeviceOps> make_functional_kmd_device_ops(SoC &soc) {
  return std::make_shared<FunctionalKmdDeviceOps>(soc);
}
} // namespace rocjitsu::kmd
