// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "simdojo/sim/simulation.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <string>
#include <thread>
#include <utility>

namespace simdojo {

namespace {

std::string link_endpoints(const Link &link) {
  return link.src()->full_path() + " -> " + link.dst()->full_path();
}

} // namespace

void PartitionContext::drain_incoming() {
  if (!incoming_pending_.load(std::memory_order_acquire)) {
    return;
  }
  // Clear before taking the queue locks. A concurrent push either enters
  // this drain or publishes the flag again after its queue has been drained.
  incoming_pending_.store(false, std::memory_order_relaxed);
  for (auto &queue : incoming) {
    queue->drain_into(event_queue);
  }
}

SimulationEngine::SimulationEngine(Config config)
    : config_(config), pacer_(PacingController::Config{.ratio = config.wall_clock_ratio}) {}

SimulationEngine::~SimulationEngine() {
  if (created_) {
    shutdown();
  }
}

util::Result SimulationEngine::create(util::DiagnosticEmitter emit_error) {
  assert(!created_ && "create() called twice without shutdown()");
  if (config_.num_threads == 0) {
    return emit_error.emit() << "SimulationEngine requires at least one worker thread";
  }

  if (topology_.partitions().empty()) {
    if (config_.num_threads > 1) {
      return emit_error.emit()
             << "multi-threaded SimulationEngine requires an explicit topology partition policy";
    }
    if (topology_.partition_balanced(1, emit_error).failed()) {
      return util::Result::failure();
    }
  }
  if (setup_partitions(emit_error).failed()) {
    return util::Result::failure();
  }

  done_.store(false, std::memory_order_release);
  startup_complete_.store(false, std::memory_order_release);
  startup_failed_.store(false, std::memory_order_release);
  initialized_components_count_ = 0;
  active_primaries_.store(0, std::memory_order_release);
  has_primaries_.store(false, std::memory_order_release);
  exit_status_ = {};
  exit_set_ = false;
  current_time_.store(0, std::memory_order_release);
  global_lbts_.store(0, std::memory_order_release);

  const util::Result initialized = initialize_components(emit_error);
  created_ = true;
  if (initialized.failed()) {
    shutdown();
    set_terminal_exit(ExitReason::INTERRUPTED, 0, "component initialization failed", 1);
    latch_startup(/*failed=*/true);
    return util::Result::failure();
  }
  return util::Result::success();
}

void SimulationEngine::shutdown() {
  if (!created_) {
    return;
  }

  // Lifecycle cleanup requires run() to have returned. A foreign thread stops
  // an active engine through request_exit(), then joins its runner first.
  done_.store(true, std::memory_order_release);

  // Preserve the terminal publication while the contexts are still alive.
  wake_partition(0);

  workers_.clear();
  barrier_.reset();
  shutdown_components();

  running_ = false;
  {
    // Exclusive: a foreign thread may be mid-wake or mid-async-schedule on these
    // vectors. Workers are already joined above, so nothing we join can be waiting
    // on this lock. Taken after shutdown_components() so component teardown, which
    // may still schedule, is not blocked.
    std::unique_lock<std::shared_mutex> lock(contexts_mutex_);
    contexts_.clear();
    async_queues_.clear();
  }
  created_ = false;
}

util::Result SimulationEngine::setup_partitions(util::DiagnosticEmitter emit_error) {
  const uint32_t num_threads = config_.num_threads;
  if (topology_.partitions().size() != num_threads) {
    return emit_error.emit()
           << "SimulationEngine topology partition count must match the worker thread count";
  }

  // Validate cross-partition link constraints.
  for (auto &link : topology_.links()) {
    if (link->is_cross_partition()) {
      if (link->latency() == 0) {
        return emit_error.emit() << "SimulationEngine cross-partition link "
                                 << link_endpoints(*link) << " requires positive latency";
      }
      if (dynamic_cast<QueuedLink *>(link.get()) != nullptr) {
        return emit_error.emit() << "SimulationEngine QueuedLink " << link_endpoints(*link)
                                 << " must not cross partition boundaries";
      }
    }
  }

  contexts_.reserve(num_threads);
  for (uint32_t i = 0; i < num_threads; ++i) {
    contexts_.push_back(std::make_unique<PartitionContext>(i, num_threads));
  }

  async_queues_.reserve(num_threads);
  for (uint32_t i = 0; i < num_threads; ++i) {
    async_queues_.push_back(std::make_unique<AsyncQueue>());
  }

  // Set engine pointer on all components.
  for (auto &part : topology_.partitions()) {
    for (auto *comp : part.components) {
      comp->set_engine(this);
    }
  }
  return util::Result::success();
}

ExitStatus SimulationEngine::run() {
  return run_workers([](SimulationEngine &engine, PartitionID id) { engine.worker_loop(id); });
}

ExitStatus SimulationEngine::run_workers(void (*run_worker)(SimulationEngine &, PartitionID)) {
  assert(created_ && "run() called before create()");
  const uint32_t num_threads = config_.num_threads;

  // An embedding may have marked this generation terminal before run().
  if (startup_failed()) {
    std::lock_guard<std::mutex> lock(exit_mutex_);
    return exit_status_;
  }
  startup_components();
  running_ = true;
  // Publish readiness only after every component's startup() has run, so an
  // embedding that launched run() on a background thread (the LD_PRELOAD
  // interposer's local VM) does not expose a half-started device.
  latch_startup(/*failed=*/false);
  pacer_.anchor(0);

  if (config_.max_ticks > 0 && num_threads == 1) {
    max_ticks_event_.set_handler([this](Tick ts, Message *) {
      set_exit(ExitCause::MAX_TICKS, ts, "max ticks reached");
      done_.store(true, std::memory_order_release);
    });
    contexts_[0]->event_queue.push(
        EventQueueEntry{config_.max_ticks, 0, &max_ticks_event_, nullptr});
  }

  if (num_threads == 1) {
    run_worker(*this, 0);
  } else {
    barrier_ = std::make_unique<std::barrier<std::function<void()>>>(
        static_cast<std::ptrdiff_t>(num_threads),
        std::function<void()>([this]() { barrier_completion(); }));

    for (uint32_t i = 0; i < num_threads; ++i) {
      workers_.emplace_back(run_worker, std::ref(*this), i);
    }
    workers_.clear();
    barrier_.reset();
  }

  running_ = false;
  // Copy under the lock: a foreign thread can still be inside request_exit()
  // assigning exit_status_ as run() unwinds, and the copy reads its message string.
  std::lock_guard<std::mutex> lock(exit_mutex_);
  return exit_status_;
}

void SimulationEngine::latch_startup_if_unlatched(bool failed) {
  if (startup_complete_.load(std::memory_order_acquire)) {
    return;
  }
  if (failed) {
    // The terminal guard needs a status recorded together with done_.
    set_terminal_exit(ExitReason::INTERRUPTED, current_time_.load(std::memory_order_acquire),
                      "engine thread returned without completing component startup",
                      /*code=*/1);
  }
  latch_startup(failed);
}

bool SimulationEngine::wait_until_started() const {
  while (!startup_complete_.load(std::memory_order_acquire)) {
    startup_complete_.wait(false, std::memory_order_acquire);
  }
  return !startup_failed_.load(std::memory_order_acquire);
}

bool SimulationEngine::step() {
  assert(created_ && "step() called before create()");
  assert(config_.num_threads == 1 && "step() requires single-threaded mode");

  if (!running_) {
    if (startup_failed()) {
      return false;
    }
    startup_components();
    running_ = true;
    latch_startup(/*failed=*/false);

    if (config_.max_ticks > 0) {
      max_ticks_event_.set_handler([this](Tick ts, Message *) {
        set_exit(ExitCause::MAX_TICKS, ts, "max ticks reached");
        done_.store(true, std::memory_order_release);
      });
      contexts_[0]->event_queue.push(
          EventQueueEntry{config_.max_ticks, 0, &max_ticks_event_, nullptr});
    }
  }

  if (done_.load(std::memory_order_acquire)) {
    return false;
  }

  drain_async_events();

  PartitionContext &ctx = *contexts_[0];

  if (ctx.event_queue.empty()) {
    if (check_termination(kMaxTick)) {
      running_ = false;
      return false;
    }
    return true;
  }

  // The max-ticks sentinel is a horizon, not simulated work. If it is the only
  // queued event before that horizon, first classify the drained state at the
  // real current time. This keeps finite runs consistent with the partitioned
  // engine, which publishes kMaxTick when no work remains.
  if (config_.max_ticks > 0 && ctx.event_queue.current_tick() < config_.max_ticks &&
      ctx.event_queue.contains_only(&max_ticks_event_)) {
    current_time_.store(ctx.event_queue.current_tick(), std::memory_order_release);
    if (check_termination(kMaxTick)) {
      running_ = false;
      return false;
    }
    drain_async_events();
    if (ctx.event_queue.contains_only(&max_ticks_event_)) {
      return true;
    }
  }

  Tick step_tick = ctx.event_queue.next_event_time();
  while (!ctx.event_queue.empty() && ctx.event_queue.next_event_time() == step_tick) {
    auto entry = ctx.event_queue.pop();
    process_event(ctx, entry);
    if (done_.load(std::memory_order_acquire)) {
      current_time_.store(step_tick, std::memory_order_release);
      running_ = false;
      return false;
    }
    if (async_queues_[0]->pending.load(std::memory_order_acquire)) {
      drain_async_events();
    }
  }

  current_time_.store(step_tick, std::memory_order_release);
  return true;
}

void SimulationEngine::worker_loop(PartitionID partition_id) {
  PartitionContext &ctx = *contexts_[partition_id];
  uint32_t num_threads = config_.num_threads;

  while (true) {
    if (done_.load(std::memory_order_acquire) && num_threads == 1) {
      break; // Single-threaded: safe to exit immediately.
    }

    if (num_threads == 1) {
      // Drain async events first (doorbells, external stimuli).
      drain_async_events();

      // Single-threaded: drain all events in timestamp order.
      // Drain async events at each tick boundary and after every event that
      // observes a pending async insertion. A same-tick batch can contain a
      // small number of very expensive handlers (for example, functional CU
      // quanta), so deferring an externally injected doorbell until the next
      // tick can starve peer work for an unbounded amount of wall-clock time.
      // The pending load keeps the ordinary event path lock-free; heap work is
      // incurred only when a producer actually queued an async event.
      Tick last_drained_tick = 0;
      while (!ctx.event_queue.empty()) {
        Tick next_tick = ctx.event_queue.next_event_time();
        // A lone max-ticks sentinel means the finite simulation has drained
        // before its horizon. Classify that state without processing the
        // sentinel, then wait if await_primaries keeps the engine alive.
        if (config_.max_ticks > 0 && ctx.event_queue.current_tick() < config_.max_ticks &&
            ctx.event_queue.contains_only(&max_ticks_event_)) {
          current_time_.store(ctx.event_queue.current_tick(), std::memory_order_release);
          if (check_termination(kMaxTick)) {
            return;
          }
          drain_async_events();
          if (ctx.event_queue.contains_only(&max_ticks_event_)) {
            pacer_.pause();
            idle_wait_quiescent();
            pacer_.resume();
            if (done_.load(std::memory_order_acquire)) {
              return;
            }
          }
          continue;
        }
        if (next_tick > last_drained_tick) {
          last_drained_tick = next_tick;
          drain_async_events();
        }
        auto entry = ctx.event_queue.pop();
        process_event(ctx, entry);
        if (done_.load(std::memory_order_acquire)) {
          return;
        }
        if (async_queues_[0]->pending.load(std::memory_order_acquire)) {
          drain_async_events();
        }
      }

      // Queue drained now update global time for external observers.
      current_time_.store(ctx.event_queue.current_tick(), std::memory_order_release);

      // Throttle: PI-controlled pacing against wall clock.
      pacer_.throttle(ctx.event_queue.current_tick());

      drain_async_events();

      // If async events added new work, continue processing.
      if (!ctx.event_queue.empty()) {
        continue;
      }

      // Quiescent, check termination.
      if (check_termination(kMaxTick)) {
        break;
      }

      // Primaries still active so wait for an async event. With wall-clock
      // sync, use a timed sleep+check loop so we can advance sim time
      // proportionally to elapsed wall time during idle periods. Without
      // pacing, block on the publication flag until a producer changes it.
      pacer_.pause();
      {
        auto timeout = pacer_.idle_wait_duration();
        if (timeout.count() > 0) {
          // Timed idle wait: sleep+check loop (std::atomic has no wait_for).
          while (!ctx.idle_wakeup_.load(std::memory_order_acquire) &&
                 !done_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(timeout);
          }
        } else {
          // All foreign-thread exit paths publish a wake after storing done_.
          // A publication before wait() changes its expected value; a later
          // publication notifies the waiter. Only this worker consumes the
          // flag, so it cannot change true->false while this thread waits.
          while (!ctx.idle_wakeup_.load(std::memory_order_acquire) &&
                 !done_.load(std::memory_order_acquire)) {
            ctx.idle_wakeup_.wait(false, std::memory_order_acquire);
          }
        }
      }
      if (done_.load(std::memory_order_acquire)) {
        break;
      }
      // Consume the notification atomically with respect to producers. A plain
      // store can overwrite a concurrent wake without acquiring the producer's
      // preceding writes (async work or a primary-count decrement), leaving the
      // event or termination checks stale and the worker asleep. An exchange
      // either acquires those writes or leaves a later producer's notification
      // set for the next idle wait.
      ctx.idle_wakeup_.exchange(false, std::memory_order_acq_rel);

      // After waking from idle, resume the pacing clock.
      pacer_.resume();

      drain_async_events();
    } else {
      // Multi-threaded barrier-based LBTS path.
      //
      // Each epoch:
      //   1. Drain incoming cross-partition events + async events
      //   2. Process events <= global_lbts
      //   3. Publish local_next (earliest possible future activity)
      //   4. Arrive at barrier (completion function computes new global_lbts)

      // Check done_ early. Use arrive_and_drop to permanently decrement the
      // barrier's expected count, then exit. This prevents deadlock when some
      // workers exit while others are still processing.
      if (done_.load(std::memory_order_acquire)) {
        ctx.local_next.store(kMaxTick, std::memory_order_relaxed);
        barrier_->arrive_and_drop();
        return;
      }

      // Phase 1: Drain incoming + async.
      ctx.drain_incoming();
      drain_async_for_partition(ctx);

      // Phase 2: Process all events with timestamp <= global LBTS.
      //
      // kMaxTick is the absence of a horizon, not an infinite one: it says every
      // partition published "nothing scheduled" at the last barrier, so this
      // epoch has no bound to process against. Treating it as one lets a
      // partition whose handlers keep re-arming (the command processor's stall
      // re-check does, once per doorbell wait) run the entire simulation inside
      // a single epoch while every peer sits in the barrier waiting for it --
      // which is the multi-partition hang. Skip processing instead: whatever the
      // drain above just pulled in is published below, the barrier turns it into
      // a finite LBTS, and the next epoch processes it. The cost is one extra
      // epoch per idle-to-busy transition.
      Tick lbts = global_lbts_.load(std::memory_order_acquire);
      while (lbts != kMaxTick && !ctx.event_queue.empty() &&
             ctx.event_queue.next_event_time() <= lbts) {
        auto entry = ctx.event_queue.pop();
        process_event(ctx, entry);
        if (done_.load(std::memory_order_acquire)) {
          ctx.local_next.store(kMaxTick, std::memory_order_relaxed);
          barrier_->arrive_and_drop();
          return;
        }
      }

      // Phase 3: Publish local_next.
      Tick next = std::min(ctx.event_queue.next_event_time(), ctx.local_min_outgoing);
      ctx.local_next.store(next, std::memory_order_relaxed);
      ctx.local_min_outgoing = kMaxTick;

      // Phase 4: Barrier (completion function computes new global_lbts).
      barrier_->arrive_and_wait();
      if (done_.load(std::memory_order_acquire)) {
        // request_exit() can set done_ while peers released from the same phase
        // are already entering the next one. Contribute this worker's arrival
        // instead of abandoning that phase and stranding those peers.
        ctx.local_next.store(kMaxTick, std::memory_order_relaxed);
        barrier_->arrive_and_drop();
        return;
      }
    }
  }
}

void SimulationEngine::barrier_completion() {
  // Workers have published their local and outgoing bounds. Include buffered
  // callbacks before advancing the bound, which would floor their timestamps.
  Tick new_lbts = kMaxTick;
  for (auto &ctx : contexts_) {
    drain_async_for_partition(*ctx);
    new_lbts = std::min({new_lbts, ctx->local_next.load(std::memory_order_relaxed),
                         ctx->event_queue.next_event_time()});
  }

  // A nonempty partition can have its next event at kMaxTick itself.
  if (config_.max_ticks > 0 && new_lbts >= config_.max_ticks &&
      (new_lbts != kMaxTick || !is_fully_quiescent())) {
    // A producer can still post work after its partition's drain.
    if (any_async_pending()) {
      return;
    }
    current_time_.store(config_.max_ticks, std::memory_order_release);
    set_exit(ExitCause::MAX_TICKS, config_.max_ticks, "max ticks reached");
    done_.store(true, std::memory_order_release);
    return;
  }

  // Update global LBTS and current time.
  global_lbts_.store(new_lbts, std::memory_order_release);
  if (new_lbts != kMaxTick) {
    current_time_.store(new_lbts, std::memory_order_release);
  }

  if (check_termination(new_lbts)) {
    return;
  }

  if (new_lbts == kMaxTick) {
    idle_wait_quiescent();
  }
}

void SimulationEngine::idle_wait_quiescent() {
  // Every partition published kMaxTick, so nothing in the simulation can advance
  // until a foreign thread posts an async event -- a doorbell, a primary
  // releasing, or request_exit(). Without a wait here the epoch loop runs flat
  // out, and an idle engine pins one host core per partition. That is not just
  // waste: rocjitsu's own suite runs many emulators at once under `ctest -j`, and
  // the spinning partitions starve the guest process that has to ring the
  // doorbell, so a run that is merely idle never becomes busy again.
  //
  // This runs in the barrier's completion function, which means every other
  // worker is already parked inside the barrier. Thus only its completion can
  // consume the engine's idle publication flag (stored in context zero), even
  // when different partitions complete successive epochs.
  //
  // Async insertion into ANY partition, the last primary release and request_exit all
  // publish here. Internal done_ stores run on this thread or before workers start,
  // so cannot leave a completion asleep. Return on even a
  // stale publication: its acquire exchange orders the next epoch's event and
  // termination checks after the producer. Clearing and then continuing to wait
  // without those checks could strand a last-primary release.
  auto &wakeup = contexts_[0]->idle_wakeup_;
  while (!done_.load(std::memory_order_acquire) && !any_async_pending()) {
    if (wakeup.exchange(false, std::memory_order_acq_rel)) {
      return;
    }
    wakeup.wait(false, std::memory_order_acquire);
  }
}

bool SimulationEngine::any_async_pending() const {
  for (const auto &aq : async_queues_) {
    if (aq->pending.load(std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void SimulationEngine::process_event(PartitionContext &ctx, EventQueueEntry &entry) {
  ctx.event_queue.set_current_tick(entry.timestamp);
  if (config_.num_threads == 1) {
    current_time_.store(entry.timestamp, std::memory_order_release);
  }

  if (entry.event->has_handler()) {
    entry.event->execute(entry.timestamp, entry.message.get());
  }
}

void SimulationEngine::schedule_event(Event *event, Tick timestamp,
                                      std::unique_ptr<Message> message) {
  Component *target = event->target();
  assert(target != nullptr && "schedule_event: event has no target component");
  PartitionID pid = target->partition_id();
  assert(pid < contexts_.size() && "schedule_event: target partition ID out of range");
  contexts_[pid]->event_queue.push(EventQueueEntry{timestamp, 0, event, std::move(message)});
}

void SimulationEngine::bring_forward(Event *timer, Tick timestamp) {
  auto &queue = context(timer->target()->partition_id()).event_queue;
  queue.bring_forward(timer, timestamp);
}

void SimulationEngine::send_cross_partition(PartitionID src_partition, PartitionID dst_partition,
                                            Event *event, Tick timestamp,
                                            std::unique_ptr<Message> message) {
  assert(src_partition < contexts_.size());
  assert(dst_partition < contexts_.size());

  PartitionContext &src_ctx = *contexts_[src_partition];
  PartitionContext &dst_ctx = *contexts_[dst_partition];

  // Deposit into the destination partition's incoming queue for this source.
  dst_ctx.incoming[src_partition]->push(EventQueueEntry{timestamp, 0, event, std::move(message)});
  dst_ctx.incoming_pending_.store(true, std::memory_order_release);

  // Update the source partition's min_outgoing (accessed only by owning thread).
  if (timestamp < src_ctx.local_min_outgoing) {
    src_ctx.local_min_outgoing = timestamp;
  }
}

void SimulationEngine::register_as_primary() {
  active_primaries_.fetch_add(1, std::memory_order_release);
  has_primaries_.store(true, std::memory_order_release);
}

void SimulationEngine::primary_release() {
  [[maybe_unused]] uint32_t prev = active_primaries_.fetch_sub(1, std::memory_order_release);
  assert(prev > 0 && "primary_release called without matching register_as_primary or retain");
  // Wake idle engine so it can check termination (e.g., doorbell monitor releasing primary).
  if (prev == 1) {
    wake_partition(0);
  }
}

void SimulationEngine::primary_retain() {
  active_primaries_.fetch_add(1, std::memory_order_release);
}

bool SimulationEngine::is_fully_quiescent() const {
  for (auto &ctx : contexts_) {
    // Check incoming queues for undelivered cross-partition messages.
    for (auto &q : ctx->incoming) {
      if (!q->empty()) {
        return false;
      }
    }
    // A lone max-ticks sentinel is only a finite horizon. Before reaching it,
    // it does not prevent an otherwise drained simulation from terminating.
    const bool only_pre_horizon_sentinel = config_.max_ticks > 0 &&
                                           ctx->event_queue.current_tick() < config_.max_ticks &&
                                           ctx->event_queue.contains_only(&max_ticks_event_);
    if (!ctx->event_queue.empty() && !only_pre_horizon_sentinel) {
      return false;
    }
  }
  return true;
}

bool SimulationEngine::check_termination(Tick lbts) {
  if (any_async_pending()) {
    return false;
  }
  const bool has_primaries = has_primaries_.load(std::memory_order_acquire);
  const uint32_t active_primaries = active_primaries_.load(std::memory_order_acquire);
  if (has_primaries && active_primaries == 0) {
    // The last primary may have posted a callback after the first pending
    // check. Recheck after acquiring its release before declaring completion.
    if (!is_fully_quiescent() || any_async_pending()) {
      return false;
    }
    const Tick completion_tick =
        lbts == kMaxTick ? current_time_.load(std::memory_order_acquire) : lbts;
    set_exit(ExitCause::ALL_PRIMARIES_COMPLETED, completion_tick, "all primaries completed");
    done_.store(true, std::memory_order_release);
    return true;
  }
  // A kMaxTick horizon means every partition is quiescent. Report an active
  // primary stall separately from simulated budget exhaustion.
  if (config_.max_ticks > 0 && lbts == kMaxTick && active_primaries > 0) {
    set_exit(ExitCause::ACTIVE_PRIMARY_STALL, current_time_.load(std::memory_order_acquire),
             "active primaries quiescent");
    done_.store(true, std::memory_order_release);
    return true;
  }
  if (lbts == kMaxTick) {
    // If primaries are still active, they are promising future work
    // (via async events). Don't terminate.
    if (active_primaries > 0) {
      return false;
    }
    // If await_primaries is set (e.g., KFD driver mode), don't terminate on
    // quiescence until at least one primary has registered. This keeps the
    // engine alive while waiting for external stimuli (doorbells).
    if (config_.await_primaries && !has_primaries) {
      return false;
    }
    set_exit(ExitCause::QUIESCENCE, current_time_.load(std::memory_order_acquire),
             "all partitions quiescent");
    done_.store(true, std::memory_order_release);
    return true;
  }
  return false;
}

void SimulationEngine::wake_partition_locked(PartitionID pid) {
  if (pid >= contexts_.size()) {
    return;
  }
  // Multi-threaded quiescence has one waiter: the barrier completion, which may
  // run on any partition. Route all async/exit/primary publications to one flag.
  PartitionContext &ctx = *contexts_[0];
  // Keep concurrent producers in one release sequence so consuming the wake
  // acquires every publication, including one followed by a delayed older wake.
  // Only the waiter can clear the flag. Until it does, the first producer
  // already owns the notification for this wake.
  if (!ctx.idle_wakeup_.exchange(true, std::memory_order_release)) {
    ctx.idle_wakeup_.notify_one();
  }
}

void SimulationEngine::wake_partition(PartitionID pid) {
  std::shared_lock<std::shared_mutex> lock(contexts_mutex_);
  wake_partition_locked(pid);
}

void SimulationEngine::request_exit(std::string reason, int code) {
  Tick tick = current_time_.load(std::memory_order_acquire);
  {
    std::lock_guard<std::mutex> lock(exit_mutex_);
    // done_.store must be inside the lock: without it, a concurrent caller
    // could acquire the lock after we release it but before we store done_=true,
    // see done_=false, and overwrite exit_status_.
    if (!done_.load(std::memory_order_acquire)) {
      exit_status_ = ExitStatus(ExitReason::EXIT_REQUEST, tick, std::move(reason), code);
      exit_set_ = true;
    }
    done_.store(true, std::memory_order_release);
  }

  // Wake the idle wait. Guarded: the engine thread may be inside shutdown()
  // destroying the contexts while the host thread requests exit.
  wake_partition(0);
}

void SimulationEngine::schedule_event_async(Event *event, Tick timestamp,
                                            std::unique_ptr<Message> message) {
  Component *target = event->target();
  assert(target != nullptr && "schedule_event_async: event has no target component");
  PartitionID pid = target->partition_id();

  // Shared: keeps async_queues_ and contexts_ alive for the duration. Producers do
  // not exclude one another, so this stays off the critical path; only shutdown()
  // blocks here. Held across the wake so the context cannot be freed under us.
  std::shared_lock<std::shared_mutex> lock(contexts_mutex_);
  if (pid >= async_queues_.size()) {
    // shutdown() has cleared the queues, so the event has nowhere left to go. A
    // non-empty queue vector here instead means an out-of-range partition ID, which
    // is a caller bug. (Checked against async_queues_ rather than created_: that
    // flag is written outside the lock, so reading it here would itself race.)
    assert(async_queues_.empty() && "schedule_event_async: target partition ID out of range");
    return;
  }
  auto &aq = *async_queues_[pid];
  {
    std::lock_guard<std::mutex> qlock(aq.mutex);
    aq.events.push_back(EventQueueEntry{timestamp, 0, event, std::move(message), true});
    aq.pending.store(true, std::memory_order_release);
  }

  // Publish to context zero so the single worker or quiescent barrier completion
  // resumes event processing, regardless of the event's target partition.
  wake_partition_locked(pid);
}

void SimulationEngine::schedule_event_now(Event *event, std::unique_ptr<Message> message) {
  Tick timestamp =
      pacer_.enabled() ? pacer_.sim_tick_now() : current_time_.load(std::memory_order_acquire);
  schedule_event_async(event, timestamp, std::move(message));
}

void SimulationEngine::schedule_event_next_tick(Event *event, std::unique_ptr<Message> message) {
  Tick timestamp =
      pacer_.enabled() ? pacer_.sim_tick_now() : current_time_.load(std::memory_order_acquire);
  if (timestamp != kMaxTick) {
    ++timestamp;
  }
  schedule_event_async(event, timestamp, std::move(message));
}

void SimulationEngine::drain_async_events() {
  for (uint32_t i = 0; i < async_queues_.size(); ++i) {
    auto &aq = *async_queues_[i];
    if (!aq.pending.load(std::memory_order_acquire)) {
      continue;
    }
    std::lock_guard<std::mutex> lock(aq.mutex);
    const Tick floor = contexts_[i]->event_queue.current_tick();
    for (auto &e : aq.events) {
      if (e.timestamp < floor) {
        e.timestamp = floor;
      }
      contexts_[i]->event_queue.push(std::move(e));
    }
    aq.events.clear();
    aq.pending.store(false, std::memory_order_release);
  }
}

void SimulationEngine::set_exit(ExitCause cause, Tick tick, std::string message) {
  std::lock_guard<std::mutex> lock(exit_mutex_);
  // First writer wins. Use an explicit flag rather than message.empty() to
  // avoid false negatives when the message string happens to be empty.
  if (!exit_set_) {
    exit_status_ = ExitStatus(ExitReason::COMPLETED, tick, std::move(message), 0, cause);
    exit_set_ = true;
  }
}

void SimulationEngine::set_terminal_exit(ExitReason reason, Tick tick, std::string message,
                                         int code) {
  std::lock_guard<std::mutex> lock(exit_mutex_);
  // Deliberately NOT first-writer-wins, unlike set_exit(). Only terminal failures
  // reach here, and a terminal failure outranks whatever was recorded before it: a
  // request_exit() that already stored its default code-0 EXIT_REQUEST -- including
  // one issued from inside an initialization callback that then failed -- would otherwise
  // survive, and run() would hand back a success status for a generation whose
  // components never started. done_ is stored in this same critical section for the
  // mirror-image reason: request_exit() gates its own overwrite on done_ read under
  // this lock, so releasing before storing it would let a LATER request_exit()
  // replace this failure.
  exit_status_ = ExitStatus(reason, tick, std::move(message), code);
  exit_set_ = true;
  done_.store(true, std::memory_order_release);
}

util::Result SimulationEngine::initialize_components(util::DiagnosticEmitter emit_error) {
  for (auto &part : topology_.partitions()) {
    for (auto *comp : part.components) {
      // Include the failing hook so shutdown releases its partial resources too.
      ++initialized_components_count_;
      if (comp->initialize(emit_error).failed()) {
        return util::Result::failure();
      }
    }
  }
  return util::Result::success();
}

void SimulationEngine::startup_components() {
  for (auto &part : topology_.partitions()) {
    for (auto *comp : part.components) {
      comp->startup();
    }
  }
}

void SimulationEngine::shutdown_components() {
  // The initialized prefix includes a hook that returned failure. Skip every
  // component after that prefix, then release the prefix in reverse order.
  auto &partitions = topology_.partitions();
  size_t component_index = 0;
  for (const auto &partition : partitions) {
    component_index += partition.components.size();
  }
  const size_t initialized_count = std::exchange(initialized_components_count_, 0);
  for (auto part = partitions.rbegin(); part != partitions.rend(); ++part) {
    for (auto comp = part->components.rbegin(); comp != part->components.rend(); ++comp) {
      if (--component_index < initialized_count) {
        (*comp)->shutdown();
      }
    }
  }
}

Tick SimulationEngine::compute_async_floor(const PartitionContext &ctx) const {
  if (config_.num_threads == 1) {
    return 0;
  }
  // Keep the last committed simulation tick as the floor even when the
  // global LBTS is kMaxTick because the partitions have gone idle.
  return std::max(ctx.event_queue.current_tick(), current_time_.load(std::memory_order_acquire));
}

void SimulationEngine::drain_async_for_partition(PartitionContext &ctx) {
  auto &aq = *async_queues_[ctx.partition_id];
  if (!aq.pending.load(std::memory_order_acquire)) {
    return;
  }
  std::lock_guard<std::mutex> lock(aq.mutex);
  Tick floor = compute_async_floor(ctx);
  for (auto &e : aq.events) {
    if (e.timestamp < floor) {
      e.timestamp = floor;
    }
    ctx.event_queue.push(std::move(e));
  }
  aq.events.clear();
  aq.pending.store(false, std::memory_order_release);
}

} // namespace simdojo
