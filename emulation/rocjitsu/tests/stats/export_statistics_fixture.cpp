// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/stats/statistics.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <utility>

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: export_statistics_fixture OUTPUT_DIRECTORY\n";
    return 2;
  }
  rocjitsu::StatisticsConfig config{
      .enabled = true,
      .include = {"cache.*", "precision.*", "memory.*", "host.*"},
      .scopes = {rocjitsu::StatisticsScopeKind::Dispatch, rocjitsu::StatisticsScopeKind::Component},
      .directory = argv[1],
      .max_dispatch_scopes = 1};
  util::StringDiagnostic diagnostic;
  auto created = rocjitsu::StatisticsSession::create(config, "fixture \"node\"\n", "functional",
                                                     diagnostic.emitter());
  if (created.failed()) {
    std::cerr << diagnostic.message() << '\n';
    return 1;
  }
  auto session = std::move(created).value();
  session->value.register_gpu(0);
  session->value.register_gpu(1);
  auto first = session->value.scope("gpu0.l2 \"cache\"\n", 0);
  auto second = session->value.scope("gpu1.l2", 1);
  if (!first || !second) {
    return 1;
  }
  first->value.set_attribute("target", "gfx1250");
  first->value.set_attribute("note", "comma, quote\" and newline\n");
  auto requests = first->value.counter("cache.requests", "requests", "Observed read requests");
  auto peer_requests =
      second->value.counter("cache.requests", "requests", "Observed read requests");
  auto above_double =
      first->value.counter("precision.above_double", "items", "Exact integer witness");
  auto maximum = first->value.counter("precision.max_u64", "items", "Largest exact counter value");
  auto overflow = first->value.counter("precision.overflow", "items", "Saturated counter witness");
  auto pending =
      first->value.sampled_value("memory.pending", "instructions", "Signed current-value witness");
  constexpr std::array bounds{4., 16.};
  auto sizes =
      first->value.histogram("memory.request_bytes", "bytes", "Observed request sizes", bounds);
  auto duration = first->value.sample_summary("host.dispatch.duration", "seconds",
                                              "Recorded host intervals", "host_wall_time");
  auto empty = first->value.sample_summary("host.empty_duration", "seconds",
                                           "No recorded intervals", "host_wall_time");
  if (!requests || !peer_requests || !above_double || !maximum || !overflow || !pending || !sizes ||
      !duration || !empty) {
    return 1;
  }

  requests->value.add(6);
  {
    auto reset = session->value.observe_reset(0, rocjitsu::StatisticsReset::Kind::FunctionLevel);
    reset.complete();
  }
  requests->value.add(2);
  peer_requests->value.add(13);
  above_double->value.add((uint64_t{1} << 53) + 1);
  maximum->value.add(std::numeric_limits<uint64_t>::max());
  overflow->value.add(std::numeric_limits<uint64_t>::max());
  overflow->value.increment();
  pending->value.set(5);
  pending->value.add(-8);
  for (double value : {1., 4., 5., 16., 17.}) {
    sizes->value.observe(value);
  }
  for (double value : {0.125, 0.25, 0.375}) {
    duration->value.observe(value);
  }
  { auto failed = session->value.observe_reset(1, rocjitsu::StatisticsReset::Kind::Bus); }
  {
    auto reset = session->value.observe_reset(1, rocjitsu::StatisticsReset::Kind::LostConnection);
    reset.complete();
  }
  if (!session->value.scope("dispatch0", 0, rocjitsu::StatisticsScopeKind::Dispatch) ||
      session->value.scope("dispatch1", 0, rocjitsu::StatisticsScopeKind::Dispatch)) {
    return 1;
  }
  session->value.mark_run_complete();
  session->value.finish();
  std::error_code error;
  const auto bytes = std::filesystem::file_size(session->value.output_path(), error);
  return error || bytes == 0 ? 1 : 0;
}
