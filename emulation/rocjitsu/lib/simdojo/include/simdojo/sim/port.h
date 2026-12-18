// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file port.h
/// @brief Directional message endpoints and their protocol contracts.

#ifndef SIMDOJO_SIM_PORT_H_
#define SIMDOJO_SIM_PORT_H_

#include "simdojo/sim/event_queue.h"
#include "simdojo/sim/link.h"
#include "simdojo/sim/message.h"
#include "simdojo/sim/node.h"

#include <cassert>
#include <concepts>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>

namespace simdojo {

class Component;

/// @brief Direction of a port (input or output).
enum class PortDirection : uint8_t {
  IN,  ///< Receives messages.
  OUT, ///< Sends messages.
};

/// @brief Protocol family used when wiring two ports.
///
/// @details MEMORY, DISPATCH and STATUS tag built-in families of traffic.
/// UNTYPED can connect to any built-in family. SPECIALIZED ports require a
/// matching protocol name and concrete message type on both endpoints.
enum class PortProtocol : uint8_t {
  UNTYPED,     ///< Wildcard for built-in protocols (default).
  MEMORY,      ///< Memory transactions (load/store/atomic).
  DISPATCH,    ///< Workgroup/wavefront dispatch.
  STATUS,      ///< Status reporting (idle, busy, done).
  SPECIALIZED, ///< Named protocol with a concrete message type.
};

/// @brief A named connection point on a Component.
///
/// @details Ports are the endpoints of Links. Each port belongs to a single component
/// and connects to at most one peer port via a link.
class Port : public Node {
public:
  /// @brief Construct a port.
  /// @param[in] name Human-readable port name.
  /// @param[in] port_id Unique port identifier within the component.
  /// @param[in] owner The component that owns this port.
  /// @param[in] direction Whether this port sends or receives messages.
  /// @param[in] protocol Protocol tag for type-safe wiring (default: UNTYPED).
  Port(std::string name, PortID port_id, Component *owner,
       PortDirection direction = PortDirection::OUT, PortProtocol protocol = PortProtocol::UNTYPED);

  /// @brief Return the port identifier.
  /// @returns The PortID.
  PortID port_id() const { return port_id_; }

  /// @brief Return the component that owns this port.
  /// @returns Pointer to the owning component.
  Component *owner() const { return owner_; }

  /// @brief Return the link attached to this port.
  /// @returns Pointer to the link, or nullptr if unconnected.
  Link *link() const { return link_; }

  /// @brief Attach a link to this port.
  /// @param[in] lnk Pointer to the link to attach.
  void set_link(Link *lnk) { link_ = lnk; }

  /// @brief The peer port at the other end of the link.
  /// @returns Pointer to the peer port, or nullptr if unconnected.
  Port *peer() const {
    if (link_ == nullptr) {
      return nullptr;
    }
    return (link_->src() == this) ? link_->dst() : link_->src();
  }

  /// @brief Send a message through this port's link.
  /// @param[in] msg The message to send (ownership transferred).
  void send(std::unique_ptr<Message> msg) {
    assert(link_ != nullptr && "Port::send called on unconnected port");
    assert(direction_ == PortDirection::OUT && "can only send from OUT ports");
    Port *p = peer();
    assert(p != nullptr && "Port::send peer is null");
    msg->set_ports(port_id_, p->port_id());
    link_->send(std::move(msg));
  }

  /// @brief Return the port's reusable message-arrival event.
  /// @returns Pointer to the event.
  Event *recv_event() { return &recv_event_; }

  /// @brief Set the handler invoked when a message arrives at this port.
  /// @param h Handler callback.
  void set_handler(EventHandler h) { recv_event_.set_handler(std::move(h)); }

  /// @brief Return the port direction (IN or OUT).
  /// @returns The PortDirection.
  PortDirection direction() const { return direction_; }

  /// @brief Return the port protocol tag.
  /// @returns The PortProtocol.
  PortProtocol protocol() const { return protocol_; }

private:
  PortID port_id_;          ///< Port identifier within the component.
  Component *owner_;        ///< Owning component.
  PortDirection direction_; ///< Input or output.
  PortProtocol protocol_;   ///< Protocol tag for type-safe wiring.
  Link *link_ = nullptr;    ///< Attached link (nullptr if unconnected).
  Event recv_event_{owner_, EventType::MESSAGE_ARRIVAL}; ///< Reusable event for message arrivals.
};

/// The protocol name describes the modeled traffic. The C++ type determines
/// which messages the input handler can consume in this simulation.
class ProtocolPort : public Port {
public:
  [[nodiscard]] virtual std::string_view protocol_name() const noexcept = 0;
  [[nodiscard]] virtual const std::type_info &message_type() const noexcept = 0;

protected:
  ProtocolPort(std::string name, PortID id, Component *owner, PortDirection direction)
      : Port(std::move(name), id, owner, direction, PortProtocol::SPECIALIZED) {}
};

/// A model declares its protocol name on Packet. Outputs send that packet
/// type and inputs register handlers that receive it by reference.
template <std::derived_from<Message> Packet, PortDirection Direction>
class TypedPort final : public ProtocolPort {
public:
  TypedPort(std::string name, PortID id, Component *owner)
      : ProtocolPort(std::move(name), id, owner, Direction) {
    static_assert(!std::string_view(Packet::protocol_name).empty());
  }

  std::string_view protocol_name() const noexcept override { return Packet::protocol_name; }
  const std::type_info &message_type() const noexcept override { return typeid(Packet); }

  void send(std::unique_ptr<Packet> packet)
    requires(Direction == PortDirection::OUT)
  {
    Port::send(std::move(packet));
  }

  template <class Handler>
  void set_handler(Handler handler)
    requires(Direction == PortDirection::IN)
  {
    Port::set_handler([handler = std::move(handler)](Tick tick, Message *message) {
      if (auto *packet = dynamic_cast<Packet *>(message)) {
        handler(tick, *packet);
      }
    });
  }
};

/// Whether the source's direction and protocol can feed the destination.
/// Topology checks link occupancy separately when it wires the endpoints.
[[nodiscard]] inline bool compatible_ports(const Port &source, const Port &destination) noexcept {
  if (source.protocol() == PortProtocol::SPECIALIZED ||
      destination.protocol() == PortProtocol::SPECIALIZED) {
    const auto *out = dynamic_cast<const ProtocolPort *>(&source);
    const auto *in = dynamic_cast<const ProtocolPort *>(&destination);
    return out && in && out->direction() == PortDirection::OUT &&
           in->direction() == PortDirection::IN && out->protocol_name() == in->protocol_name() &&
           out->message_type() == in->message_type();
  }
  const bool source_untyped = source.protocol() == PortProtocol::UNTYPED;
  const bool destination_untyped = destination.protocol() == PortProtocol::UNTYPED;
  return (source_untyped || destination_untyped || source.protocol() == destination.protocol()) &&
         (source_untyped || source.direction() == PortDirection::OUT) &&
         (destination_untyped || destination.direction() == PortDirection::IN);
}

} // namespace simdojo

#endif // SIMDOJO_SIM_PORT_H_
