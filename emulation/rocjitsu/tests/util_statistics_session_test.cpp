// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "util/statistics.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

static_assert(sizeof(stats::CounterHandle) == sizeof(void *));
static_assert(sizeof(stats::ScopeHandle) == sizeof(void *));
static_assert(sizeof(stats::SessionHandle) == sizeof(void *));
static_assert(!std::is_default_constructible_v<stats::Session::ConstructionKey>);
static_assert(!std::is_constructible_v<stats::Session, const stats::Config &>);
static_assert(std::is_const_v<
              std::remove_reference_t<decltype((std::declval<stats::ConfigHandle>()->value))>>);

class StatisticsSessionTest : public testing::Test {
protected:
  void SetUp() override {
    directory_ = std::filesystem::temp_directory_path() /
                 ("util-statistics-session-test-" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  }
  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(directory_, error);
  }
  std::filesystem::path directory_;
};

TEST_F(StatisticsSessionTest, ConcurrentCountersAndRetainedHandlesOwnTheirStorage) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  stats::SessionHandle session = std::move(result).value();
  auto scope = session->value.scope("worker-0", "worker");
  auto counter = scope->value.counter("cache.hits", "requests", "Demand hits");
  std::vector<std::thread> threads;
  for (unsigned index = 0; index != 4; ++index) {
    threads.emplace_back([counter] {
      for (unsigned increment = 0; increment != 1000; ++increment) {
        counter->value.increment();
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }
  EXPECT_EQ(counter->value.value(), 4000u);
  session->value.finish(true);
  session.reset();
  scope.reset();
  counter->value.increment();
  EXPECT_EQ(counter->value.value(), 4001u);
}

TEST_F(StatisticsSessionTest, CounterAndSampledValueOverflowIsExplicit) {
  stats::RegisteredCounter counter("count", "items", "", "model");
  counter.add(std::numeric_limits<uint64_t>::max());
  EXPECT_FALSE(counter.overflowed());
  counter.increment();
  EXPECT_EQ(counter.value(), std::numeric_limits<uint64_t>::max());
  EXPECT_TRUE(counter.overflowed());
  stats::RegisteredSampledValue sampled_value("pending", "items", "", "model");
  sampled_value.set(std::numeric_limits<int64_t>::min());
  sampled_value.add(-1);
  EXPECT_EQ(sampled_value.value(), std::numeric_limits<int64_t>::min());
  std::ostringstream output;
  sampled_value.write_sample(output, "worker-0");
  EXPECT_NE(output.str().find("\"overflow\":true"), std::string::npos);
}

TEST_F(StatisticsSessionTest, EveryMetricHandleSurvivesRegistryGrowthAndOwnerDestruction) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  stats::SessionHandle session = std::move(result).value();
  stats::ScopeHandle scope = session->value.scope("scope", "scope");
  stats::CounterHandle counter = scope->value.counter("count", "items", "Count");
  stats::SampledValueHandle current = scope->value.sampled_value("current", "items", "Current");
  constexpr std::array bounds{4., 16.};
  stats::HistogramHandle histogram = scope->value.histogram("sizes", "bytes", "Sizes", bounds);
  stats::SampleSummaryHandle summary = scope->value.sample_summary("duration", "seconds", "Time");
  ASSERT_TRUE(counter && current && histogram && summary);

  for (unsigned index = 0; index < 64; ++index) {
    ASSERT_TRUE(scope->value.counter("extra" + std::to_string(index), "items", "Extra"));
  }
  EXPECT_EQ(scope->value.counter("count", "items", "Count"), counter);
  EXPECT_EQ(scope->value.sampled_value("current", "items", "Current"), current);
  EXPECT_EQ(scope->value.histogram("sizes", "bytes", "Sizes", bounds), histogram);
  EXPECT_EQ(scope->value.sample_summary("duration", "seconds", "Time"), summary);
  // Each concrete registry alternative must reject a request for another type.
  EXPECT_FALSE(scope->value.sample_summary("count", "items", "Count"));
  EXPECT_FALSE(scope->value.counter("current", "items", "Current"));
  EXPECT_FALSE(scope->value.sampled_value("sizes", "bytes", "Sizes"));
  EXPECT_FALSE(scope->value.histogram("duration", "seconds", "Time", bounds));

  session.reset();
  // Scope retains its immutable config independently of the destroyed session.
  EXPECT_EQ(scope->value.counter("count", "items", "Count"), counter);
  scope.reset();
  EXPECT_EQ(counter->ref_count(), 1u);
  EXPECT_EQ(current->ref_count(), 1u);
  EXPECT_EQ(histogram->ref_count(), 1u);
  EXPECT_EQ(summary->ref_count(), 1u);
  counter->value.add(7);
  current->value.set(-3);
  histogram->value.observe(5);
  summary->value.observe(2);
  EXPECT_EQ(counter->value.value(), 7u);
  EXPECT_EQ(current->value.value(), -3);
  std::ostringstream output;
  histogram->value.write_sample(output, "scope");
  summary->value.write_sample(output, "scope");
  EXPECT_NE(output.str().find("\"upper_bound\":16,\"count\":\"1\""), std::string::npos);
  EXPECT_NE(output.str().find("\"metric_id\":\"scope:duration.sum\",\"value\":2"),
            std::string::npos);
}

TEST_F(StatisticsSessionTest, ConcurrentRegistrationsShareEachConcreteMetric) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  const stats::ScopeHandle scope = result.value()->value.scope("scope", "scope");
  constexpr std::array bounds{4., 16.};
  std::vector<std::thread> threads;
  for (unsigned worker = 0; worker < 4; ++worker) {
    threads.emplace_back([scope, bounds] {
      for (unsigned iteration = 0; iteration < 256; ++iteration) {
        const stats::CounterHandle counter = scope->value.counter("count", "items", "Count");
        const stats::SampledValueHandle current =
            scope->value.sampled_value("current", "items", "Current");
        const stats::HistogramHandle histogram =
            scope->value.histogram("sizes", "bytes", "Sizes", bounds);
        const stats::SampleSummaryHandle summary =
            scope->value.sample_summary("duration", "seconds", "Time");
        ASSERT_TRUE(counter && current && histogram && summary);
        counter->value.increment();
        current->value.add(1);
        histogram->value.observe(2);
        summary->value.observe(3);
      }
    });
  }
  for (std::thread &thread : threads) {
    thread.join();
  }
  EXPECT_FALSE(scope->value.registration_failed());
  EXPECT_EQ(scope->value.counter("count", "items", "Count")->value.value(), 1024u);
  EXPECT_EQ(scope->value.sampled_value("current", "items", "Current")->value.value(), 1024);
  std::ostringstream output;
  scope->value.write_samples(output);
  for (std::string_view name : {"sizes", "duration"}) {
    EXPECT_NE(
        output.str().find("\"metric_id\":\"0:" + std::string(name) + ".count\",\"value\":\"1024\""),
        std::string::npos);
  }
}

TEST_F(StatisticsSessionTest, UnsetSampledValueIsUnavailableUntilAnExplicitUpdate) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto scope = result.value()->value.scope("worker-0", "worker");
  auto unset = scope->value.sampled_value("unset", "operations", "Unobserved queue");
  auto zero = scope->value.sampled_value("zero", "operations", "Empty queue");
  auto added = scope->value.sampled_value("added", "operations", "Updated queue");
  ASSERT_TRUE(unset);
  ASSERT_TRUE(zero);
  ASSERT_TRUE(added);
  zero->value.set(0);
  added->value.add(0);
  result.value()->value.finish(true);
  std::ifstream file(result.value()->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(file), {}};
  EXPECT_NE(output.find("\"metric_id\":\"0:unset\",\"value\":null,"
                        "\"availability\":\"unavailable\""),
            std::string::npos);
  for (std::string_view name : {"zero", "added"}) {
    EXPECT_NE(output.find("\"metric_id\":\"0:" + std::string(name) +
                          "\",\"value\":\"0\",\"overflow\":false"),
              std::string::npos);
  }
}

TEST_F(StatisticsSessionTest, HistogramCountOverflowDoesNotInvalidateExactBuckets) {
  constexpr std::array bounds{0.};
  util::FailureOr<stats::Histogram> lower = stats::Histogram::create(bounds);
  util::FailureOr<stats::Histogram> upper = stats::Histogram::create(bounds);
  ASSERT_TRUE(lower.succeeded());
  ASSERT_TRUE(upper.succeeded());
  lower.value().record(0);
  upper.value().record(1);
  for (unsigned iteration = 0; iteration < 63; ++iteration) {
    ASSERT_TRUE(lower.value().merge(lower.value()).succeeded());
    ASSERT_TRUE(upper.value().merge(upper.value()).succeeded());
  }
  ASSERT_TRUE(lower.value().merge(upper.value()).succeeded());
  stats::RegisteredHistogram histogram("sizes", "bytes", "", "model", std::move(lower).value());
  std::ostringstream output;
  histogram.write_sample(output, "worker-0");
  EXPECT_NE(output.str().find("\"metric_id\":\"worker-0:sizes.count\","
                              "\"value\":\"18446744073709551615\",\"overflow\":true"),
            std::string::npos);
  for (std::string_view bound : {"0", "null"}) {
    EXPECT_NE(output.str().find("\"upper_bound\":" + std::string(bound) +
                                ",\"count\":\"9223372036854775808\",\"overflow\":false"),
              std::string::npos);
  }
  EXPECT_NE(output.str().find("\"metric_id\":\"worker-0:sizes.sum\","
                              "\"value\":null,\"availability\":\"unavailable\""),
            std::string::npos);
}

TEST_F(StatisticsSessionTest, FiltersAreAppliedBeforeMetricAllocation) {
  stats::Config config{
      .enabled = true, .include = {"cache.*", "memory.pending"}, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto scope = result.value()->value.scope("worker-0", "worker");
  EXPECT_TRUE(scope->value.counter("cache.hits", "requests", ""));
  EXPECT_TRUE(scope->value.sampled_value("memory.pending", "operations", ""));
  EXPECT_FALSE(scope->value.counter("execution.instructions", "instructions", ""));
  EXPECT_FALSE(scope->value.counter("memory.pending.extra", "operations", ""));
  EXPECT_EQ(result.value()->value.scope("worker-0", "worker"), scope);
  EXPECT_NE(result.value()->value.scope("worker-1", "worker"), scope);
  EXPECT_EQ(result.value()->value.find_scope("worker-0"), scope);
  EXPECT_FALSE(result.value()->value.find_scope("unregistered"));
}

TEST_F(StatisticsSessionTest, ExportPreservesIntegerPrecisionHistogramBoundariesAndPartialStatus) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto session = std::move(result).value();
  auto scope = session->value.scope("worker-0", "worker");
  scope->value.counter("cache.hits", "requests", "Demand hits")->value.add((uint64_t{1} << 53) + 1);
  constexpr std::array<double, 2> bounds{4, 16};
  auto histogram = scope->value.histogram("memory.request_bytes", "bytes", "Request size", bounds);
  for (double value : {1.0, 4.0, 5.0, 16.0, 17.0}) {
    histogram->value.observe(value);
  }
  session->value.finish(false);
  session->value.finish(false);
  std::ifstream file(session->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  EXPECT_NE(output.find("\"value\":\"9007199254740993\""), std::string::npos);
  EXPECT_NE(output.find("\"upper_bound\":4,\"count\":\"2\""), std::string::npos);
  EXPECT_NE(output.find("\"upper_bound\":16,\"count\":\"2\""), std::string::npos);
  EXPECT_NE(output.find("\"upper_bound\":null,\"count\":\"1\""), std::string::npos);
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
  EXPECT_EQ(output.find("\"record\":\"run\""), output.rfind("\"record\":\"run\""));
}

TEST_F(StatisticsSessionTest, SeparateSessionsNeverTruncateOneAnothersOutput) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto first = stats::Session::create(config);
  auto second = stats::Session::create(config);
  ASSERT_TRUE(first.succeeded());
  ASSERT_TRUE(second.succeeded());
  EXPECT_NE(first.value()->value.output_path(), second.value()->value.output_path());
  first.value()->value.finish(true);
  second.value()->value.finish(true);
  EXPECT_GT(std::filesystem::file_size(first.value()->value.output_path()), 0u);
  EXPECT_GT(std::filesystem::file_size(second.value()->value.output_path()), 0u);
}

TEST_F(StatisticsSessionTest, ConflictingDescriptorsAndBucketLayoutsReturnAnExplicitFailureStatus) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto scope = result.value()->value.scope("worker-0", "worker");
  auto counter = scope->value.counter("count", "requests", "Requests");
  EXPECT_EQ(scope->value.counter("count", "requests", "Requests"), counter);
  EXPECT_FALSE(scope->value.counter("count", "bytes", "Requests"));
  EXPECT_TRUE(scope->value.registration_failed());
  auto other = result.value()->value.scope("worker-1", "worker");
  constexpr std::array<double, 2> bounds{4, 16};
  constexpr std::array<double, 2> conflicting_bounds{4, 32};
  auto histogram = other->value.histogram("sizes", "bytes", "Request size", bounds);
  EXPECT_EQ(other->value.histogram("sizes", "bytes", "Request size", bounds), histogram);
  EXPECT_FALSE(other->value.histogram("sizes", "bytes", "Request size", conflicting_bounds));
  EXPECT_TRUE(other->value.registration_failed());
  result.value()->value.finish(true);
  std::ifstream file(result.value()->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
}

TEST_F(StatisticsSessionTest, SampledValuesHaveInstantaneousTemporalityAndOwnedScopeAttributes) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto scope = result.value()->value.scope("worker-0", "worker");
  std::string kernel = "kernel\"name";
  scope->value.set_attribute("kernel", kernel);
  kernel.clear();
  scope->value.sampled_value("memory.pending", "operations", "Pending");
  std::ostringstream output;
  scope->value.write_descriptors(output);
  EXPECT_NE(output.str().find("\"kind\":\"gauge\""), std::string::npos);
  EXPECT_NE(output.str().find("\"temporality\":\"instantaneous\""), std::string::npos);
  EXPECT_NE(output.str().find("kernel\\\"name"), std::string::npos);
}

TEST_F(StatisticsSessionTest, ExpandedSummaryNamesCannotAliasExplicitMetricsInEitherOrder) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  for (std::string_view suffix : {"count", "sum", "minimum", "maximum", "mean", "variance"}) {
    SCOPED_TRACE(suffix);
    const std::string name = "latency." + std::string(suffix);
    auto explicit_first = result.value()->value.scope("explicit-first-" + name, "worker");
    ASSERT_TRUE(explicit_first->value.counter(name, "items", "Explicit value"));
    EXPECT_FALSE(explicit_first->value.sample_summary("latency", "seconds", "Latency"));
    EXPECT_TRUE(explicit_first->value.registration_failed());

    auto summary_first = result.value()->value.scope("summary-first-" + name, "worker");
    auto summary = summary_first->value.sample_summary("latency", "seconds", "Latency");
    ASSERT_TRUE(summary);
    EXPECT_FALSE(summary_first->value.counter(name, "items", "Explicit value"));
    EXPECT_TRUE(summary_first->value.registration_failed());
    EXPECT_EQ(summary_first->value.sample_summary("latency", "seconds", "Latency"), summary);
    EXPECT_TRUE(summary_first->value.counter("latency.extra", "items", "Separate quantity"));
  }
}

TEST_F(StatisticsSessionTest, HistogramSummaryNamesCannotAliasExplicitMetricsInEitherOrder) {
  stats::Config config{.enabled = true, .directory = directory_.string()};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  constexpr std::array<double, 2> bounds{4, 16};
  for (std::string_view suffix : {"count", "sum", "minimum", "maximum", "mean", "variance"}) {
    SCOPED_TRACE(suffix);
    const std::string name = "sizes." + std::string(suffix);
    auto explicit_first = result.value()->value.scope("explicit-first-" + name, "worker");
    ASSERT_TRUE(explicit_first->value.sampled_value(name, "items", "Explicit value"));
    EXPECT_FALSE(explicit_first->value.histogram("sizes", "bytes", "Request size", bounds));
    EXPECT_TRUE(explicit_first->value.registration_failed());

    auto histogram_first = result.value()->value.scope("histogram-first-" + name, "worker");
    auto histogram = histogram_first->value.histogram("sizes", "bytes", "Request size", bounds);
    ASSERT_TRUE(histogram);
    EXPECT_FALSE(histogram_first->value.sampled_value(name, "items", "Explicit value"));
    EXPECT_TRUE(histogram_first->value.registration_failed());
    EXPECT_EQ(histogram_first->value.histogram("sizes", "bytes", "Request size", bounds),
              histogram);
  }
}

TEST_F(StatisticsSessionTest, DisabledAndInvalidConfigurationHaveNoFilesystemEffects) {
  stats::Config config{.directory = directory_.string()};
  auto disabled = stats::Session::create(config);
  ASSERT_TRUE(disabled.succeeded());
  EXPECT_FALSE(disabled.value());
  EXPECT_FALSE(std::filesystem::exists(directory_));

  config.enabled = true;
  for (std::string_view pattern : {"", "cache.*.misses", "cache.**"}) {
    config.include = {std::string(pattern)};
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(stats::Session::create(config, diagnostic.emitter()).failed());
    EXPECT_NE(diagnostic.message().find("trailing-*"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(directory_));
  }
  config.include.clear();
  config.format = "unknown";
  EXPECT_TRUE(stats::Session::create(config).failed());
  EXPECT_FALSE(std::filesystem::exists(directory_));
  config.format = "jsonl";
  config.schema.clear();
  EXPECT_TRUE(stats::Session::create(config).failed());
  EXPECT_FALSE(std::filesystem::exists(directory_));
  config.schema = "util.statistics.v1";
  config.directory.clear();
  EXPECT_TRUE(stats::Session::create(config).failed());
  EXPECT_FALSE(std::filesystem::exists(directory_));
}

TEST_F(StatisticsSessionTest, CallerMetadataAndScopeIdentitySurviveFinalExport) {
  stats::Config config{.enabled = true,
                       .directory = directory_.string(),
                       .schema = "example.statistics.v1",
                       .default_domain = "host_events"};
  auto result = stats::Session::create(config);
  ASSERT_TRUE(result.succeeded());
  auto session = std::move(result).value();
  std::string label = "thread\n\"primary";
  auto scope = session->value.scope("worker-0", "worker", [label](std::ostream &output) {
    output << ",\"worker_label\":" << stats::json_string(label);
  });
  label.clear();
  ASSERT_TRUE(scope);
  EXPECT_EQ(session->value.scope("worker-0", "ignored"), scope);
  EXPECT_EQ(scope->value.name(), "worker");
  auto counter = scope->value.counter("processed", "items", "Completed items");
  ASSERT_TRUE(counter);
  EXPECT_EQ(scope->value.counter("processed", "items", "Completed items", "host_events"), counter);
  ASSERT_TRUE(scope->value.counter("modeled", "items", "Modeled items", "model_events"));
  counter->value.add(7);
  session->value.finish(
      true,
      [](std::ostream &output) {
        output << ",\"application\":" << stats::json_string("tool\tname");
      },
      [](std::ostream &output) { output << ",\"records_dropped\":\"0\""; });
  bool called_again = false;
  session->value.finish(false, [&called_again](std::ostream &) { called_again = true; });
  EXPECT_FALSE(called_again);
  EXPECT_FALSE(session->value.scope("late", "late"));
  EXPECT_FALSE(session->value.find_scope("worker-0"));

  std::ifstream file(session->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  EXPECT_NE(output.find("\"schema\":\"example.statistics.v1\""), std::string::npos);
  EXPECT_NE(output.find("\"worker_label\":\"thread\\u000a\\\"primary\""), std::string::npos);
  EXPECT_NE(output.find("\"application\":\"tool\\u0009name\""), std::string::npos);
  EXPECT_NE(output.find("\"domain\":\"host_events\""), std::string::npos);
  EXPECT_NE(output.find("\"domain\":\"model_events\""), std::string::npos);
  EXPECT_NE(output.find("\"value\":\"7\""), std::string::npos);
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":true,\"records_dropped\":\"0\""),
            std::string::npos);
}

} // namespace
