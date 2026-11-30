// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "header_only_model.h"

#include "simdojo/sim/functional.h"

namespace simdojo_test {
namespace {
using Output = simdojo::TypedPort<ProbePacket, simdojo::PortDirection::OUT>;

class Sender final : public simdojo::Functional<simdojo::Component> {
public:
  Sender() : Functional("sender"), output_(add_port(std::make_unique<Output>("out", 0, this))) {}

  bool advance(simdojo::Tick) override {
    output_->send(std::make_unique<ProbePacket>());
    return false;
  }

private:
  Output *output_;
};
} // namespace

std::unique_ptr<simdojo::Component> make_sender() { return std::make_unique<Sender>(); }
} // namespace simdojo_test
