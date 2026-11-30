// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "header_only_model.h"

#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

namespace simdojo_test {
namespace {
using Input = simdojo::TypedPort<ProbePacket, simdojo::PortDirection::IN>;

TEST(SimdojoHeaderOnlyTest, FunctionalLinkDeliversBeforeSendReturns) {
  auto sender = make_sender();
  simdojo::Component receiver("receiver");
  Input input("in", 1, &receiver);
  simdojo::Port *output = sender->find_port(0);
  ASSERT_NE(output, nullptr);
  ASSERT_TRUE(simdojo::compatible_ports(*output, input));
  simdojo::Link link(0, output, &input, 3);
  link.set_exec_mode(simdojo::ExecMode::FUNCTIONAL);
  input.set_link(&link);
  output->set_link(&link);
  bool delivered = false;
  input.set_handler([&](simdojo::Tick, ProbePacket &packet) {
    EXPECT_EQ(packet.header().dst_port, 1u);
    delivered = true;
  });
  output->send(std::make_unique<ProbePacket>());
  EXPECT_TRUE(delivered);
}

TEST(SimdojoHeaderOnlyTest, ClockedLinkDeliversAcrossPartitions) {
  simdojo::SimulationEngine engine({.num_threads = 2});
  auto root = std::make_unique<simdojo::CompositeComponent>("root");
  auto *sender = root->add_child(make_sender());
  auto *receiver = root->add_child(std::make_unique<simdojo::Component>("receiver"));
  auto *input = receiver->add_port(std::make_unique<Input>("in", 1, receiver));
  simdojo::Tick received = simdojo::TICK_MAX;
  input->set_handler([&](simdojo::Tick tick, ProbePacket &) { received = tick; });

  auto &topology = engine.topology();
  topology.set_root(std::move(root));
  ASSERT_NE(topology.add_link(sender->find_port(0), input, 3), nullptr);
  ASSERT_TRUE(topology
                  .partition_manual(2,
                                    [receiver](simdojo::Component *component) {
                                      return simdojo::PartitionID{component == receiver};
                                    })
                  .succeeded());
  ASSERT_TRUE(engine.create().succeeded());
  engine.run();
  EXPECT_EQ(received, 4u); // Functional schedules its first event at tick 1.
}
} // namespace
} // namespace simdojo_test
