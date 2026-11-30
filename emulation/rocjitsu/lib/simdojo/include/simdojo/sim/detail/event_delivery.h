// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Components own ports, ports send over links, and links deliver to components.
// Each public header declares its type before including these cross-type definitions.
#pragma once

#include "simdojo/sim/component.h"
#include "simdojo/sim/detail/simulation_decl.h"
#include "simdojo/sim/link.h"
#include "simdojo/sim/port.h"

namespace simdojo {

inline Port::Port(std::string name, PortID port_id, Component *owner, PortDirection direction,
                  PortProtocol protocol)
    : Node(std::move(name)), port_id_(port_id), owner_(owner), direction_(direction),
      protocol_(protocol) {
  set_parent(owner);
}

inline void Component::schedule_event(Event *event, Tick timestamp,
                                      std::unique_ptr<Message> message) {
  engine_->schedule_event(event, timestamp, std::move(message));
}

inline Port *Component::add_port(std::unique_ptr<Port> port) {
  Port *raw = port.get();
  ports_.push_back(std::move(port));
  return raw;
}

inline Port *Component::find_port(PortID port_id) const {
  for (auto &p : ports_) {
    if (p->port_id() == port_id) {
      return p.get();
    }
  }
  return nullptr;
}

inline Port *Port::peer() const {
  if (link_ == nullptr) {
    return nullptr;
  }
  return (link_->src() == this) ? link_->dst() : link_->src();
}

inline void Port::send(std::unique_ptr<Message> msg) {
  assert(link_ != nullptr && "Port::send called on unconnected port");
  assert(direction_ == PortDirection::OUT && "can only send from OUT ports");
  Port *p = peer();
  assert(p != nullptr && "Port::send peer is null");
  msg->set_ports(port_id_, p->port_id());
  link_->send(std::move(msg));
}

inline bool Link::is_cross_partition() const {
  return src_->owner()->partition_id() != dst_->owner()->partition_id();
}

inline void Link::send(std::unique_ptr<Message> msg) {
  if (exec_mode_ == ExecMode::FUNCTIONAL) {
    // FUNCTIONAL mode: call the destination handler synchronously and return.
    // This bypasses LBTS and cross-partition ordering — correct for single-
    // partition functional simulation, but must not be used across partitions
    // in future clocked-mode configurations where LBTS synchronization is needed.
    msg->set_latency(latency_);
    Event *port_event = dst_->recv_event();
    if (port_event->has_handler()) {
      port_event->execute(/*timestamp=*/0, msg.get());
    }
    return;
  }

  SimulationEngine *engine = src_->owner()->engine();
  assert(engine != nullptr);

  // Stamp the message with the partition's local processing tick (not GVT).
  // Using GVT would be stale in multi-threaded mode, potentially causing
  // cross-partition messages to arrive before what neighbors have processed.
  // TICK_MAX is the "not yet stamped" sentinel (default in MessageHeader).
  if (msg->header().timestamp == TICK_MAX) {
    PartitionID pid = src_->owner()->partition_id();
    msg->set_timestamp(engine->context(pid).current_tick());
  }
  msg->set_latency(latency_);
  Tick arrival = msg->arrival_tick();

  Event *port_event = dst_->recv_event();

  if (is_cross_partition()) {
    engine->send_cross_partition(src_->owner()->partition_id(), dst_->owner()->partition_id(),
                                 port_event, arrival, std::move(msg));
  } else {
    engine->schedule_event(port_event, arrival, std::move(msg));
  }
}

inline void SimulationEngine::schedule_event(Event *event, Tick timestamp,
                                             std::unique_ptr<Message> message) {
  Component *target = event->target();
  assert(target != nullptr && "schedule_event: event has no target component");
  PartitionID pid = target->partition_id();
  assert(pid < contexts_.size() && "schedule_event: target partition ID out of range");
  contexts_[pid]->event_queue.push(EventQueueEntry{timestamp, 0, event, std::move(message)});
}

inline void SimulationEngine::send_cross_partition(PartitionID src_partition,
                                                   PartitionID dst_partition, Event *event,
                                                   Tick timestamp,
                                                   std::unique_ptr<Message> message) {
  assert(src_partition < contexts_.size());
  assert(dst_partition < contexts_.size());

  PartitionContext &src_ctx = *contexts_[src_partition];
  PartitionContext &dst_ctx = *contexts_[dst_partition];

  // Deposit into the destination partition's incoming queue for this source.
  dst_ctx.incoming[src_partition]->push(EventQueueEntry{timestamp, 0, event, std::move(message)});

  // Update the source partition's min_outgoing (accessed only by owning thread).
  if (timestamp < src_ctx.local_min_outgoing) {
    src_ctx.local_min_outgoing = timestamp;
  }
}

} // namespace simdojo
