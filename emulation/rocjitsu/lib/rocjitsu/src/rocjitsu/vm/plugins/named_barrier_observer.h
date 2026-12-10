// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once
#include <memory>
#include <span>

namespace rocjitsu {
struct NamedBarrierPlan;
namespace amdgpu {
class Wavefront;
}
class NamedBarrierObserver {
public:
  virtual ~NamedBarrierObserver() = default;
  virtual void onNamedBarrierPlan(const std::shared_ptr<const NamedBarrierPlan> &plan,
                                  std::span<amdgpu::Wavefront *> waves) = 0;
  // A joined wave has left. Publish its progress before this LEAVE can wake a waiter.
  virtual void onNamedBarrierLeave(const amdgpu::Wavefront &wave, unsigned id) = 0;
};
} // namespace rocjitsu
