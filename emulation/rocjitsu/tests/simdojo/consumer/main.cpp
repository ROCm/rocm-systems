// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "simdojo/sim/functional.h"
#include "simdojo/sim/simulation.h"

#include <memory>

class Model final : public simdojo::Functional<simdojo::CompositeComponent> {
public:
  Model() : Functional("model") {}
  bool advance(simdojo::Tick) override { return ++steps < 3; }
  unsigned steps = 0;
};

int main() {
  simdojo::SimulationEngine engine({.num_threads = 1});
  auto model = std::make_unique<Model>();
  const auto *observed = model.get();
  engine.topology().set_root(std::move(model));
  if (engine.create().failed())
    return 1;
  engine.run();
  return observed->steps == 3 ? 0 : 1;
}
