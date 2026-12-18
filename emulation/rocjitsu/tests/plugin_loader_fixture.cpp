// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/plugins/plugin_exports.h"

#include <cstdio>
#include <cstdlib>
#include <format>

#ifndef PLUGIN_FIXTURE_NAME
#error "PLUGIN_FIXTURE_NAME must be defined"
#endif

namespace {

void trace(const char *event) {
  const char *path = std::getenv("ROCJITSU_PLUGIN_TEST_TRACE");
  if (!path) {
    return;
  }
  if (FILE *file = std::fopen(path, "a")) {
    std::fprintf(file, "%s:%s\n", PLUGIN_FIXTURE_NAME, event);
    std::fclose(file);
  }
}

class BoundaryPlugin final : public rocjitsu::ExecutionPlugin {
public:
  BoundaryPlugin()
      : ExecutionPlugin("boundary"),
        long_shutdown_(std::getenv("ROCJITSU_PLUGIN_TEST_LONG_SHUTDOWN") != nullptr) {
    trace("create");
  }
  ~BoundaryPlugin() override {
    trace("destroy");
    sink().write("boundary:destroy\n");
  }

  void onShutdown() override {
    trace("shutdown");
    sink().write(long_shutdown_ ? "boundary:shutdown with a longer outgoing record\n"
                                : "boundary:shutdown\n");
  }

  void onInit() override {
    trace("init");
    sink().write("boundary:init\n");
  }

private:
  bool long_shutdown_;
};

#ifdef PLUGIN_FIXTURE_HAZARDS
class HazardProbe final : public rocjitsu::ExecutionPlugin,
                          public rocjitsu::AmdgpuRegisterHazardObserver {
public:
  HazardProbe() : ExecutionPlugin("hazards") {}
  bool supports_async_instructions() const override { return true; }

  void onAmdgpuRegisterHazard(const rocjitsu::amdgpu::RegisterHazardObservation &hazard,
                              const rocjitsu::amdgpu::Wavefront &wave) override {
    const auto &wg = wave.wg_coord();
    // The side-by-side corpus comparison uses issue/access PCs and per-wave register coverage.
    sink().write(std::format("{} {:#x} {:#x} {} {} {} {:#x} {:#x} {} {} {} {} {} {}\n",
                             wave.dispatch_id(), hazard.producer_pc, hazard.consumer_pc,
                             static_cast<unsigned>(hazard.reg.cls), hazard.reg.index, hazard.write,
                             hazard.lane_mask, hazard.byte_mask, hazard.required_wait, wg[0], wg[1],
                             wg[2], hazard.reg.width, wave.wave_in_group()));
  }
};
#endif

__attribute__((destructor)) void on_unload() { trace("unload"); }

} // namespace

extern "C" ROCJITSU_PLUGIN_EXPORT const rocjitsu::PluginMetadata *rocjitsu_plugin_metadata() {
  trace("metadata");
  static const rocjitsu::PluginMetadata metadata{PLUGIN_FIXTURE_NAME, "{}"};
  return &metadata;
}

extern "C" ROCJITSU_PLUGIN_EXPORT rocjitsu::PluginHandle rocjitsu_plugin_create(const char *) {
#ifdef PLUGIN_FIXTURE_HAZARDS
  return new HazardProbe();
#else
  return new BoundaryPlugin();
#endif
}

#ifndef PLUGIN_FIXTURE_MISSING_DESTROY
extern "C" ROCJITSU_PLUGIN_EXPORT void rocjitsu_plugin_destroy(rocjitsu::PluginHandle handle) {
  delete static_cast<rocjitsu::ExecutionPlugin *>(handle);
}
#endif
