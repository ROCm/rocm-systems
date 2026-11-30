// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "simdojo/sim/message.h"

#include <memory>
#include <string_view>

namespace simdojo {
class Component;
}

namespace simdojo_test {
struct ProbePacket : simdojo::Message {
  static constexpr std::string_view protocol_name = "test.probe";
};

std::unique_ptr<simdojo::Component> make_sender();
} // namespace simdojo_test
