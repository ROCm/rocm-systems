// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file link.h
/// @brief Message transport between simulation ports.

#ifndef SIMDOJO_SIM_LINK_H_
#define SIMDOJO_SIM_LINK_H_

#include "simdojo/sim/exec_mode.h"
#include "simdojo/sim/message.h"
#include "simdojo/sim/sim_types.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace simdojo {

class Port;

/// @brief A directional connection between two ports.
///
/// @details Links carry messages between ports and model communication latency.
/// They are the adjacency edges in the compound graph.
class Link {
public:
  /// @brief Construct a link between two ports.
  /// @param[in] id Unique link identifier.
  /// @param[in] src Source port.
  /// @param[in] dst Destination port.
  /// @param[in] latency Propagation delay in simulation ticks.
  Link(LinkID id, Port *src, Port *dst, Tick latency)
      : id_(id), src_(src), dst_(dst), latency_(latency) {}
  virtual ~Link() = default;

  /// @brief Return the unique link identifier.
  /// @returns The LinkID.
  LinkID id() const { return id_; }

  /// @brief Return the source port.
  /// @returns Pointer to the source port.
  Port *src() const { return src_; }

  /// @brief Return the destination port.
  /// @returns Pointer to the destination port.
  Port *dst() const { return dst_; }

  /// @brief Return the propagation latency in simulation ticks.
  /// @returns Latency value.
  Tick latency() const { return latency_; }

  /// @brief Send a message over this link. Routes to local queue or
  /// cross-partition inbox based on partition assignment.
  /// @param[in] msg The message to send (ownership transferred).
  virtual void send(std::unique_ptr<Message> msg);

  /// @brief Whether this link crosses a partition boundary.
  /// @retval true Source and destination are in different partitions.
  /// @retval false Both endpoints are in the same partition.
  bool is_cross_partition() const;

  /// @brief Return the link weight (for partitioning cut cost).
  /// @returns The weight value.
  uint32_t weight() const { return weight_; }

  /// @brief Set the link weight.
  /// @param[in] w New weight value.
  void set_weight(uint32_t w) { weight_ = w; }

  /// @brief Return the execution mode for this link.
  /// @returns The ExecMode (FUNCTIONAL or CLOCKED).
  ExecMode exec_mode() const { return exec_mode_; }

  /// @brief Set the execution mode for this link.
  ///
  /// @details In FUNCTIONAL mode, send() directly invokes the destination
  /// port's handler synchronously (zero event overhead). In CLOCKED mode,
  /// send() routes through the simulation engine's event queue with
  /// propagation latency.
  /// @param[in] mode The execution mode to set.
  void set_exec_mode(ExecMode mode) { exec_mode_ = mode; }

private:
  LinkID id_;                              ///< Unique link identifier.
  Port *src_;                              ///< Source port endpoint.
  Port *dst_;                              ///< Destination port endpoint.
  Tick latency_;                           ///< Propagation delay in ticks.
  uint32_t weight_ = 1;                    ///< Partitioning cut weight.
  ExecMode exec_mode_ = ExecMode::CLOCKED; ///< Execution mode (default: event-based).
};

/// @brief A link that buffers messages in a timestamp-ordered queue.
///
/// @details Unlike the base Link which immediately routes messages through the
/// simulation engine, QueuedLink stores them internally. The receiving
/// component explicitly pops or drains messages when ready.
class QueuedLink : public Link {
public:
  /// @brief Construct a queued link with bounded capacity.
  /// @param[in] id Unique link identifier.
  /// @param[in] src Source port.
  /// @param[in] dst Destination port.
  /// @param[in] latency Propagation delay in simulation ticks.
  /// @param[in] capacity Maximum number of buffered messages.
  QueuedLink(LinkID id, Port *src, Port *dst, Tick latency, size_t capacity)
      : Link(id, src, dst, latency), queue_(capacity) {}

  /// @brief Enqueue a message without asserting on a full queue.
  /// @param[in] msg The message to enqueue (ownership transferred).
  /// @retval true Message was enqueued successfully.
  /// @retval false Queue is full; message was not enqueued.
  bool try_send(std::unique_ptr<Message> msg) {
    msg->set_latency(latency());
    return queue_.push(std::move(msg));
  }

  /// @brief Enqueue a message, asserting the queue is not full.
  /// @param[in] msg The message to enqueue (ownership transferred).
  void send(std::unique_ptr<Message> msg) override {
    msg->set_latency(latency());
    [[maybe_unused]] bool ok = queue_.push(std::move(msg));
    assert(ok && "QueuedLink: send on full queue");
  }

  /// @brief Pop the next message from the queue (asserts non-empty).
  /// @returns The oldest message.
  std::unique_ptr<Message> pop() { return queue_.pop(); }

  /// @brief Peek at the next message without removing it.
  /// @returns Pointer to the oldest message, or nullptr if empty.
  const Message *peek() const { return queue_.peek(); }

  /// @brief Check whether the queue is empty.
  /// @retval true No messages are buffered.
  /// @retval false At least one message is buffered.
  bool empty() const { return queue_.empty(); }

  /// @brief Check whether the queue is at capacity.
  /// @retval true Queue has reached its maximum capacity.
  /// @retval false Queue has room for more messages.
  bool full() const { return queue_.full(); }

  /// @brief Return the number of buffered messages.
  /// @returns Current queue size.
  size_t size() const { return queue_.size(); }

  /// @brief Return the maximum number of messages the queue can hold.
  /// @returns Queue capacity.
  size_t capacity() const { return queue_.capacity(); }

  /// @brief Return the arrival tick of the next message.
  /// @returns Tick of the oldest message, or TICK_MAX if empty.
  Tick next_message_time() const { return queue_.next_message_time(); }

  /// @brief Pop all messages with arrival_tick <= current_time.
  /// @param[in] current_time The current simulation tick.
  /// @param[out] out Vector to append ready messages into.
  void drain_ready(Tick current_time, std::vector<std::unique_ptr<Message>> &out) {
    while (!queue_.empty() && queue_.next_message_time() <= current_time) {
      out.push_back(queue_.pop());
    }
  }

private:
  MessageQueue queue_; ///< Bounded timestamp-ordered message buffer.
};

} // namespace simdojo

// Complete the methods shared by components, ports and links after their class definitions.
#include "simdojo/sim/detail/event_delivery.h"

#endif // SIMDOJO_SIM_LINK_H_
