// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/config/topology_provider.h"
#include "simdojo/sim/simulation.h"

#include <chrono>
#include <fstream>
#include <string>
#include <thread>

namespace rocjitsu::config {
namespace {

/// Record the order of frontend drain and engine shutdown across process exit.
class ShutdownProbe final : public simdojo::Component {
public:
  ShutdownProbe(const ComponentRequest &request, const std::string &path)
      : Component(request.name), path_(path), fail_(request.settings.contains("fail")),
        delay_(request.settings.contains("delay")) {}

  void startup() override {
    if (fail_) {
      engine()->request_exit("shutdown probe failure", 1);
    }
  }
  void drain() const {
    if (delay_) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::ofstream(path_, std::ios::app) << "drain\n";
  }
  void shutdown() override { std::ofstream(path_, std::ios::app) << "shutdown\n"; }

private:
  const std::string path_;
  const bool fail_;
  const bool delay_;
};

ComponentResult make_probe(const ComponentRequest &request, util::DiagnosticEmitter diagnostic) {
  const auto path = request.settings.find("path");
  if (path == request.settings.end()) {
    return diagnostic.emit() << "shutdown probe requires a path";
  }
  return std::make_unique<ShutdownProbe>(request, path->second);
}

} // namespace

TopologyProvider linked_topology_provider() {
  static constexpr ComponentFactory factories[] = {{"test_shutdown_probe", make_probe}};
  return {factories, nullptr, [](const simdojo::Topology &topology) {
            for (auto *component : topology.collect_all_components()) {
              if (auto *probe = dynamic_cast<ShutdownProbe *>(component)) {
                probe->drain();
              }
            }
          }};
}

} // namespace rocjitsu::config
