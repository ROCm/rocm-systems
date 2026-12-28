// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file simdojo_pipe_latch_test.cpp
/// @brief Tests for simdojo::PipeLatch: the clock edge, and use between the
/// stages of a clocked component.

#include "simdojo/components/pipe_latch.h"
#include "simdojo/sim/clock_domain.h"
#include "simdojo/sim/clocked.h"
#include "simdojo/sim/event_queue.h"
#include "simdojo/sim/local_event_queue.h"
#include "simdojo/sim/sim_types.h"
#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace simdojo;

namespace {

TEST(ClockDomainTest, QuantizesDurationsIndependentlyOfPhase) {
  const auto domain = ClockDomain::create("clk", 3'000'000'000, 5000);
  ASSERT_TRUE(domain.succeeded());
  const auto &clock = domain.value();
  EXPECT_EQ(clock.latency_cycles(0), 0u);
  EXPECT_EQ(clock.latency_cycles(1), 1u);
  EXPECT_EQ(clock.latency_cycles(499), 1u);
  EXPECT_EQ(clock.latency_cycles(500), 2u);
  EXPECT_EQ(clock.latency_cycles(TICKS_PER_SECOND), clock.frequency());
  const auto fastest = ClockDomain::create("fast", TICKS_PER_SECOND);
  ASSERT_TRUE(fastest.succeeded());
  EXPECT_EQ(fastest.value().latency_cycles(kMaxTick), kMaxCycle);
}

TEST(LocalEventQueueTest, MovesValuesAndBreaksTiesByTheKeyOnly) {
  LocalEventQueue<std::unique_ptr<int>, std::pair<Tick, int>> pending;
  pending.push({7, 2}, std::make_unique<int>(30));
  pending.push({4, 3}, std::make_unique<int>(10));
  pending.push({7, 1}, std::make_unique<int>(20));
  EXPECT_EQ(pending.front().time.first, 4u);
  EXPECT_EQ(*pending.pop().value, 10);
  EXPECT_EQ(*pending.pop().value, 20);
  EXPECT_EQ(*pending.pop().value, 30);
  EXPECT_TRUE(pending.empty());
}

TEST(EventQueueTest, BringingANonRootTimerForwardPreservesHeapAndTieOrder) {
  EventQueue queue;
  Event other(nullptr, EventType::TIMER_CALLBACK);
  Event moved(nullptr, EventType::TIMER_CALLBACK);
  Event waiting(nullptr, EventType::TIMER_CALLBACK);
  queue.push({1, 0, &other, nullptr});
  queue.push({20, 0, &other, nullptr});
  queue.push({30, 0, &other, nullptr});
  queue.push({40, 0, &other, nullptr});
  queue.push({50, 0, &moved, nullptr});
  queue.push({5, 0, &waiting, nullptr});
  queue.push({12, 0, &other, nullptr});

  // The timer must pass its parent at tick 20. Moving it counts as a
  // new request at tick 5 even though we first queued it before waiting.
  queue.bring_forward(&moved, 5);
  std::vector<std::pair<Tick, Event *>> order;
  while (!queue.empty()) {
    const auto entry = queue.pop();
    order.emplace_back(entry.timestamp, entry.event);
  }
  const std::vector<std::pair<Tick, Event *>> expected{{1, &other},  {5, &waiting}, {5, &moved},
                                                       {12, &other}, {20, &other},  {30, &other},
                                                       {40, &other}};
  EXPECT_EQ(order, expected);
}

TEST(ClockedTest, EarlierInputsPreemptDeferredEdgesWithoutDuplicateCallbacks) {
  class Receiver final : public Clocked<Component> {
  public:
    explicit Receiver(ClockDomain domain) : Clocked("receiver", std::move(domain)) {}
    void startup() override {
      wake_on(42);
      wake_on(14);
      wake_on(9);
      wake_on(12);
      schedule_event(&input_, clock_domain().edge(3) - 1);
    }
    bool advance(Tick now) override {
      EXPECT_EQ(now, clock_domain().edge(clock_cycle()));
      EXPECT_EQ(now, current_tick());
      cycles.push_back(clock_cycle());
      if (clock_cycle() == 4) {
        wake_on(9);
      }
      if (clock_cycle() == 9) {
        wake_on(14);
        return true;
      }
      if (clock_cycle() == 10) {
        wake_on(14);
      }
      return false;
    }
    std::vector<uint64_t> cycles;

  private:
    Event input_{this, EventType::TIMER_CALLBACK, [this](Tick now, Message *) {
                   EXPECT_EQ(landing_cycle(now), 3u);
                   wake_on(landing_cycle(now, 2));
                 }};
  };

  auto clock = ClockDomain::create("clock", 3'000'000'000, 7);
  ASSERT_TRUE(clock.succeeded());
  EXPECT_EQ(clock.value().cycle_after(kMaxTick - 7, 10), clock.value().cycle_at_or_after(kMaxTick));
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto receiver = std::make_unique<Receiver>(std::move(clock).value());
  auto *probe = receiver.get();
  root->add_child(std::move(receiver));
  engine.topology().set_root(std::move(root));
  util::StringDiagnostic error;
  ASSERT_TRUE(engine.create(error.emitter()).succeeded()) << error.message();
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(probe->cycles, (std::vector<uint64_t>{4, 9, 10, 14}));
  EXPECT_FALSE(probe->running());
  EXPECT_EQ(probe->current_tick(), probe->clock_domain().edge(14));
}

TEST(PipeLatchTest, WrittenValueIsValidAfterTheClockEdge) {
  PipeLatch<int> latch;
  EXPECT_TRUE(latch.empty());
  latch.write(7);
  EXPECT_FALSE(latch.valid());
  EXPECT_FALSE(latch.empty());
  latch.clock();
  ASSERT_TRUE(latch.valid());
  EXPECT_EQ(latch.take(), 7);
  EXPECT_FALSE(latch.valid());
  EXPECT_TRUE(latch.empty());
}

TEST(PipeLatchTest, EdgeWithoutAWriteLatchesNothing) {
  PipeLatch<int> latch;
  latch.write(1);
  latch.clock();
  latch.clock();
  EXPECT_FALSE(latch.valid());
  EXPECT_TRUE(latch.empty());
}

TEST(PipeLatchTest, WriteAndTakeInTheSameCycle) {
  PipeLatch<int> latch;
  latch.write(1);
  latch.clock();
  latch.write(2);
  EXPECT_EQ(latch.take(), 1);
  EXPECT_FALSE(latch.valid());
  latch.clock();
  EXPECT_EQ(latch.take(), 2);
}

TEST(PipeLatchTest, CarriesMoveOnlyValues) {
  PipeLatch<std::unique_ptr<int>> latch;
  latch.write(std::make_unique<int>(3));
  latch.clock();
  ASSERT_TRUE(latch.valid());
  auto value = latch.take();
  ASSERT_NE(value, nullptr);
  EXPECT_EQ(*value, 3);
}

/// A three-stage pipeline (source -> double -> sink) built from two latches.
/// Each stage runs once per cycle, front-to-back or back-to-front, and the
/// latches are clocked after all of them.
class ThreeStagePipeline : public Clocked<Component> {
public:
  ThreeStagePipeline(const ClockDomain &domain, int count, bool back_to_front)
      : Clocked<Component>("pipeline", domain), count_(count), back_to_front_(back_to_front) {}

  bool advance(Tick) override {
    if (back_to_front_) {
      sink();
      double_stage();
      source();
    } else {
      source();
      double_stage();
      sink();
    }
    source_to_double_.clock();
    double_to_sink_.clock();
    ++cycle_;
    return next_ < count_ || !source_to_double_.empty() || !double_to_sink_.empty();
  }

  std::vector<std::pair<uint64_t, int>> arrivals; ///< (cycle, value) at the sink.

private:
  void source() {
    if (next_ < count_) {
      source_to_double_.write(next_++);
    }
  }
  void double_stage() {
    if (source_to_double_.valid()) {
      double_to_sink_.write(2 * source_to_double_.take());
    }
  }
  void sink() {
    if (double_to_sink_.valid()) {
      arrivals.emplace_back(cycle_, double_to_sink_.take());
    }
  }

  PipeLatch<int> source_to_double_;
  PipeLatch<int> double_to_sink_;
  int count_;
  int next_ = 0;
  uint64_t cycle_ = 0;
  bool back_to_front_;
};

/// A clocked component that records the tick and clock_cycle() of each edge.
class EdgeRecorder : public Clocked<Component> {
public:
  EdgeRecorder(const ClockDomain &domain, int edges)
      : Clocked<Component>("edge_recorder", domain), remaining_(edges) {}

  bool advance(Tick now) override {
    ticks.push_back(now);
    cycles.push_back(clock_cycle());
    return --remaining_ > 0;
  }

  std::vector<Tick> ticks;      ///< The tick of each edge it saw.
  std::vector<uint64_t> cycles; ///< clock_cycle() at each edge it saw.

private:
  int remaining_; ///< Edges left to clock.
};

/// A component whose clock starts only when resume_clock() is called, not at
/// startup. It counts its edges.
class ResumeOnlyClocked : public Clocked<Component> {
public:
  ResumeOnlyClocked(const ClockDomain &domain, int edges)
      : Clocked<Component>("resume_only", domain), edges_(edges), remaining_(edges) {}

  void startup() override { remaining_ = edges_; }

  bool advance(Tick now) override {
    ticks.push_back(now);
    cycles.push_back(clock_cycle());
    return --remaining_ > 0;
  }

  std::vector<Tick> ticks; ///< The tick of each edge it saw.
  std::vector<uint64_t> cycles;

private:
  int edges_;     ///< Edges to clock in each engine generation.
  int remaining_; ///< Edges left to clock in this generation.
};

std::vector<std::pair<uint64_t, int>> run_pipeline(int count, bool back_to_front) {
  util::StringDiagnostic diagnostic;
  auto maybe_domain = ClockDomain::create("clk", 1'000'000'000, 0, diagnostic.emitter());
  EXPECT_TRUE(maybe_domain.succeeded()) << diagnostic.message();
  if (maybe_domain.failed()) {
    return {};
  }
  const auto &domain = maybe_domain.value();
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *pipeline = static_cast<ThreeStagePipeline *>(
      root->add_child(std::make_unique<ThreeStagePipeline>(domain, count, back_to_front)));
  engine.topology().set_root(std::move(root));
  const auto created = engine.create(diagnostic.emitter());
  EXPECT_TRUE(created.succeeded()) << diagnostic.message();
  if (created.failed()) {
    return {};
  }
  const ExitStatus exit = engine.run();
  EXPECT_EQ(exit.reason, ExitReason::COMPLETED);
  return pipeline->arrivals;
}

TEST(ClockDomainTest, EdgesAreExact) {
  // 3 GHz does not divide TICKS_PER_SECOND: the period rounds down to 333
  // ticks, but edges keep the exact frequency.
  const ClockDomain domain = ClockDomain::create("clk", 3'000'000'000).value();
  EXPECT_EQ(domain.period(), 333u);
  EXPECT_EQ(domain.edge(0), 0u);
  EXPECT_EQ(domain.edge(1), 333u);
  EXPECT_EQ(domain.edge(2), 666u);
  EXPECT_EQ(domain.edge(3), 1000u);
  EXPECT_EQ(domain.edge(3'000'000'000), TICKS_PER_SECOND);
  EXPECT_EQ(domain.edge(kMaxCycle), kMaxTick) << "saturates";

  for (const uint64_t edge_index : {1ULL, 2ULL, 3ULL, 1'000'003ULL, 3'000'000'000ULL}) {
    const Tick at = domain.edge(edge_index);
    EXPECT_EQ(domain.next_edge(at), at);
    EXPECT_EQ(domain.next_edge(at - 1), at);
    EXPECT_EQ(domain.next_edge(at + 1), domain.edge(edge_index + 1));
  }
  EXPECT_EQ(domain.next_edge(0), 0u);

  // The phase offset shifts every edge, and ticks up to it map to edge 0.
  const ClockDomain shifted = ClockDomain::create("shifted", 1'500'000'000, 1000).value();
  EXPECT_EQ(shifted.period(), 666u);
  EXPECT_EQ(shifted.edge(0), 1000u);
  EXPECT_EQ(shifted.edge(1), 1000u + 666u);
  EXPECT_EQ(shifted.edge(15), 1000u + 10'000u);
  EXPECT_EQ(shifted.next_edge(0), 1000u);
  EXPECT_EQ(shifted.next_edge(1000), 1000u);
  EXPECT_EQ(shifted.next_edge(1001), 1000u + 666u);
}

TEST(ClockDomainTest, WholeTickPeriodKeepsItsEdges) {
  // 1 GHz divides TICKS_PER_SECOND, so its edges are whole periods apart, as
  // they were when the clock stepped by period().
  const ClockDomain domain = ClockDomain::create("clk", 1'000'000'000, 7).value();
  EXPECT_EQ(domain.period(), 1000u);
  for (const uint64_t edge_index : {0ULL, 1ULL, 2ULL, 3ULL, 1'000'003ULL}) {
    EXPECT_EQ(domain.edge(edge_index), 7 + edge_index * domain.period());
  }
  EXPECT_EQ(domain.edge(1), 1007u);
  EXPECT_EQ(domain.edge(kMaxCycle), kMaxTick) << "saturates";
  EXPECT_EQ(domain.next_edge(2007), 2007u);
  EXPECT_EQ(domain.next_edge(2008), 3007u);
}

TEST(ClockedTest, ClocksOnExactEdgesAndNumbersThem) {
  // A clock started at startup and one resumed before it both land on their
  // domain's edges and count them from the phase offset. startup() keeps the
  // resumed clock's pending edge rather than restarting it at edge 1.
  util::StringDiagnostic diagnostic;
  auto maybe_domain = ClockDomain::create("clk", 3'000'000'000, 0, diagnostic.emitter());
  ASSERT_TRUE(maybe_domain.succeeded()) << diagnostic.message();
  const ClockDomain &domain = maybe_domain.value();
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *started =
      static_cast<EdgeRecorder *>(root->add_child(std::make_unique<EdgeRecorder>(domain, 6)));
  auto *resumed =
      static_cast<EdgeRecorder *>(root->add_child(std::make_unique<EdgeRecorder>(domain, 2)));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  resumed->resume_clock(2001);
  EXPECT_TRUE(resumed->running());
  EXPECT_EQ(resumed->clock_cycle(), 0u) << "edge 7 is pending";
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(started->ticks, (std::vector<Tick>{333, 666, 1000, 1333, 1666, 2000}));
  EXPECT_EQ(started->cycles, (std::vector<uint64_t>{1, 2, 3, 4, 5, 6}));
  EXPECT_EQ(resumed->ticks, (std::vector<Tick>{2333, 2666}));
  EXPECT_EQ(resumed->cycles, (std::vector<uint64_t>{7, 8}));
  EXPECT_FALSE(started->running());
  EXPECT_FALSE(resumed->running());
}

TEST(ClockedTest, ClockResumedAtTickMaxFiresOnceAndStops) {
  // At TICKS_PER_SECOND every tick is an edge, so the edge at kMaxTick is the
  // last edge index. Processing that edge must stop the clock.
  util::StringDiagnostic diagnostic;
  auto maybe_domain = ClockDomain::create("clk", TICKS_PER_SECOND, 0, diagnostic.emitter());
  ASSERT_TRUE(maybe_domain.succeeded()) << diagnostic.message();
  const ClockDomain &domain = maybe_domain.value();
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *recorder =
      static_cast<EdgeRecorder *>(root->add_child(std::make_unique<EdgeRecorder>(domain, 2)));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  recorder->resume_clock(kMaxTick);
  EXPECT_EQ(recorder->clock_cycle(), 0u);
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(recorder->clock_cycle(), kMaxCycle);
  EXPECT_EQ(recorder->ticks, (std::vector<Tick>{kMaxTick}));
  EXPECT_EQ(recorder->cycles, (std::vector<uint64_t>{kMaxCycle}));
  EXPECT_FALSE(recorder->running());
}

TEST(ClockedTest, ResumedClockRestartsInANewEngineGeneration) {
  // Resume the clock before the first run, shut the engine down without
  // running, recreate it and resume again: the component must clock in the
  // new generation.
  util::StringDiagnostic diagnostic;
  auto maybe_domain = ClockDomain::create("clk", 500'000'000, 0, diagnostic.emitter());
  ASSERT_TRUE(maybe_domain.succeeded()) << diagnostic.message();
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *clocked = static_cast<ResumeOnlyClocked *>(
      root->add_child(std::make_unique<ResumeOnlyClocked>(maybe_domain.value(), 2)));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  clocked->resume_clock(0);
  EXPECT_TRUE(clocked->running());
  engine.shutdown();
  EXPECT_FALSE(clocked->running()) << "shutdown discarded the queued clock edge";
  ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded()) << diagnostic.message();
  clocked->resume_clock(0);
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(clocked->ticks.size(), 2u);
  EXPECT_EQ(clocked->cycles, (std::vector<uint64_t>{1, 2}));
}

TEST(ClockDomainTest, FractionalEdgesAndTheirInverseAgreeEvenAfterALongRun) {
  constexpr uint64_t frequency = 3'000'000'000;
  auto domain = ClockDomain::create("clk", frequency, 7);
  ASSERT_TRUE(domain.succeeded());
  const auto &clock = domain.value();
  EXPECT_EQ(clock.period(), 333u);
  EXPECT_EQ(clock.edge(1), 340u);
  EXPECT_EQ(clock.edge(2), 673u);
  EXPECT_EQ(clock.edge(3), 1007u);
  EXPECT_EQ(clock.edge(frequency), TICKS_PER_SECOND + 7);
  EXPECT_EQ(clock.cycle_at_or_after(0), 0u);
  EXPECT_EQ(clock.cycle_at_or_after(7), 0u);
  EXPECT_EQ(clock.cycle_at_or_after(8), 1u);
  EXPECT_EQ(clock.cycle_at_or_after(TICKS_PER_SECOND + 7), frequency);
  EXPECT_EQ(clock.cycle_at_or_after(TICKS_PER_SECOND + 8), frequency + 1);
  const uint64_t last = clock.cycle_at_or_after(kMaxTick);
  EXPECT_LT(clock.edge(last - 1), kMaxTick);
  EXPECT_EQ(clock.edge(last), kMaxTick);
  EXPECT_EQ(clock.edge(kMaxCycle), kMaxTick);
}

TEST(ClockDomainTest, WholeTickEdgesSaturateAndDerivedPhaseCannotWrap) {
  auto domain = ClockDomain::create("clk", TICKS_PER_SECOND / 2, kMaxTick - 1);
  ASSERT_TRUE(domain.succeeded());
  const auto &clock = domain.value();
  EXPECT_EQ(clock.edge(0), kMaxTick - 1);
  EXPECT_EQ(clock.edge(1), kMaxTick);
  EXPECT_EQ(clock.cycle_at_or_after(kMaxTick), 1u);
  EXPECT_EQ(clock.edge(kMaxCycle), kMaxTick);
  EXPECT_TRUE(clock.derive("child", 1, 2).failed());
}

TEST(ClockedTest, FractionalPeriodKeepsPhaseOnResumeAndConsecutiveEdges) {
  auto domain = ClockDomain::create("clk", 3'000'000'000, 7);
  ASSERT_TRUE(domain.succeeded());
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *clocked = static_cast<ResumeOnlyClocked *>(
      root->add_child(std::make_unique<ResumeOnlyClocked>(domain.value(), 4)));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create().succeeded());
  clocked->resume_clock(1007);
  clocked->resume_clock(1008);
  EXPECT_EQ(clocked->clock_cycle(), 0u);
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(clocked->ticks, (std::vector<Tick>{1007, 1340, 1673, 2007}));
  EXPECT_EQ(clocked->cycles, (std::vector<uint64_t>{3, 4, 5, 6}));
  EXPECT_FALSE(clocked->running());
  EXPECT_EQ(clocked->clock_cycle(), 6u);
}

TEST(ClockedTest, StartupPreservesAnEdgeAlreadyScheduledByTheParent) {
  class RecordingClock : public Clocked<Component> {
  public:
    using Clocked::Clocked;
    bool advance(Tick now) override {
      ticks.push_back(now);
      return false;
    }
    std::vector<Tick> ticks;
  };
  auto domain = ClockDomain::create("clk", 3'000'000'000, 7);
  ASSERT_TRUE(domain.succeeded());
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *clocked = static_cast<RecordingClock *>(
      root->add_child(std::make_unique<RecordingClock>("child", domain.value())));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create().succeeded());
  clocked->resume_clock(1008);
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(clocked->ticks, (std::vector<Tick>{1340}));
  EXPECT_EQ(clocked->clock_cycle(), 4u);
}

TEST(ClockedTest, TheLastRepresentableEdgeDoesNotRepeat) {
  // Cycle two saturates the tick even though the cycle index can still advance.
  auto domain = ClockDomain::create("clk", TICKS_PER_SECOND / 2, kMaxTick - 3);
  ASSERT_TRUE(domain.succeeded());
  SimulationEngine engine({.num_threads = 1});
  auto root = std::make_unique<CompositeComponent>("root");
  auto *clocked = static_cast<ResumeOnlyClocked *>(
      root->add_child(std::make_unique<ResumeOnlyClocked>(domain.value(), 3)));
  engine.topology().set_root(std::move(root));
  ASSERT_TRUE(engine.create().succeeded());
  clocked->resume_clock(kMaxTick - 1);
  EXPECT_EQ(engine.run().reason, ExitReason::COMPLETED);
  EXPECT_EQ(clocked->ticks, (std::vector<Tick>{kMaxTick - 1, kMaxTick}));
  EXPECT_EQ(clocked->cycles, (std::vector<uint64_t>{1, 2}));
  EXPECT_FALSE(clocked->running());
}

TEST(PipeLatchTest, ClockedPipelineMovesOneStagePerCycleInEitherOrder) {
  // Written in cycle c, a value is doubled in c + 1 and sunk in c + 2.
  const std::vector<std::pair<uint64_t, int>> expected{{2, 0}, {3, 2}, {4, 4}, {5, 6}};
  EXPECT_EQ(run_pipeline(4, false), expected);
  EXPECT_EQ(run_pipeline(4, true), expected);
}

} // namespace
