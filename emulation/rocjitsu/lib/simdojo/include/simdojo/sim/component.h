// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file component.h
/// @brief Components and their ownership of ports and child components.

#ifndef SIMDOJO_SIM_COMPONENT_H_
#define SIMDOJO_SIM_COMPONENT_H_

#include "simdojo/sim/event_queue.h"
#include "simdojo/sim/node.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace simdojo {

class Port;
class SimulationEngine;

/// @brief A component in the simulation compound graph.
///
/// @details Components are the active simulation entities. They own ports
/// and interact with the simulation engine. Event handlers are registered
/// directly on Ports via Port::set_handler().
class Component : public Node {
public:
  /// @brief Construct a component with the given name.
  /// @param[in] name Human-readable name for this component.
  explicit Component(std::string name) : Node(std::move(name)) {}
  ~Component() override = default;

  /// @brief Called once before simulation starts.
  /// @details On failure, shutdown() releases any partially initialized resources.
  /// Lifecycle hooks and event callbacks must not throw.
  virtual util::Result initialize(util::DiagnosticEmitter = {}) { return util::Result::success(); }

  /// @brief Called after initialize to kick off steady-state execution.
  ///
  /// @details Components override this to schedule their initial events (for
  /// event-driven mode) or prepare for their run() loop (functional mode).
  /// Called on all components before the main simulation loop starts.
  virtual void startup() {}

  /// @brief Called once after simulation ends. Override to release resources.
  virtual void shutdown() {}

  /// @brief Execute one unit of component-specific work.
  ///
  /// What constitutes a "step" is defined by each component: one instruction
  /// for a compute unit, one packet for a command processor, etc. The engine
  /// does not call this — it is a domain-level API for use on concrete types.
  /// @retval true Component has more work.
  /// @retval false Component is idle.
  virtual bool step() { return false; }

  /// @brief Return the list of ports owned by this component.
  /// @returns Const reference to the port vector.
  const std::vector<std::unique_ptr<Port>> &ports() const { return ports_; }

  /// @brief Add a port to this component. Ownership is transferred.
  /// @param[in] port The port to add (ownership transferred).
  /// @returns Raw pointer to the added port.
  Port *add_port(std::unique_ptr<Port> port);

  template <class PortType> PortType *add_port(std::unique_ptr<PortType> port) {
    auto *result = port.get();
    add_port(std::unique_ptr<Port>(std::move(port)));
    return result;
  }

  /// @brief Find a port by its ID.
  /// @param[in] port_id The port ID to search for.
  /// @returns Pointer to the port, or nullptr if not found.
  Port *find_port(PortID port_id) const;

  /// @brief Return the partition this component is assigned to.
  /// @returns The partition ID, or INVALID_PARTITION_ID if unassigned.
  PartitionID partition_id() const { return partition_id_; }

  /// @brief Assign this component to a partition.
  /// @param[in] pid The partition ID to assign.
  void set_partition_id(PartitionID pid) { partition_id_ = pid; }

  /// @brief Return the partitioning weight.
  /// @returns The component's weight.
  uint32_t weight() const { return weight_; }

  /// @brief Set the partitioning weight.
  /// @param[in] w New weight value.
  void set_weight(uint32_t w) { weight_ = w; }

  /// @brief Whether this component is a composite (has children).
  /// @retval false This is a leaf component.
  virtual bool is_composite() const { return false; }

  /// @brief Return the simulation engine this component belongs to.
  /// @returns Pointer to the engine, or nullptr if not yet registered.
  SimulationEngine *engine() const { return engine_; }

  /// @brief Associate this component with a simulation engine.
  /// @param[in] e Pointer to the simulation engine.
  void set_engine(SimulationEngine *e) { engine_ = e; }

protected:
  /// @brief Schedule an event into this component's partition queue.
  ///
  /// @details Convenience method for subclasses. Delegates to the engine's
  /// private schedule_event(). Must only be called from the owning partition's
  /// thread during event processing.
  void schedule_event(Event *event, Tick timestamp, std::unique_ptr<Message> message = nullptr);

private:
  std::vector<std::unique_ptr<Port>> ports_;        ///< Owned ports.
  PartitionID partition_id_ = INVALID_PARTITION_ID; ///< Assigned partition.
  uint32_t weight_ = 1;                             ///< Partitioning weight.
  SimulationEngine *engine_ = nullptr;              ///< Owning engine.
};

/// @brief A component that contains child components (inclusion edges).
class CompositeComponent : public Component {
public:
  /// @brief Construct a composite component with the given name.
  /// @param[in] name Human-readable name.
  explicit CompositeComponent(std::string name) : Component(std::move(name)) {}
  ~CompositeComponent() override = default;

  /// @brief This is a composite component.
  bool is_composite() const override { return true; }

  /// @brief Add a child component. Sets the child's parent and depth.
  /// @param[in] child The child to add (ownership transferred).
  /// @returns Raw pointer to the added child.
  Component *add_child(std::unique_ptr<Component> child) {
    assert(child->parent() == nullptr && "Component already has a parent - remove it first");
    child->set_parent(this);
    child->set_depth(depth() + 1);
    Component *raw = child.get();
    children_.push_back(std::move(child));
    return raw;
  }

  /// @brief Return the list of child components.
  /// @returns Const reference to the children vector.
  const std::vector<std::unique_ptr<Component>> &children() const { return children_; }

  /// @brief Find a direct child by name.
  /// @param[in] name The name to search for.
  /// @returns Pointer to the child, or nullptr if not found.
  Component *find_child(const std::string &name) const {
    for (auto &c : children_) {
      if (c->name() == name) {
        return c.get();
      }
    }
    return nullptr;
  }

  /// @brief Move all children from another composite into this one.
  /// @details Used to absorb a component's subtree without changing paths.
  void adopt_children(CompositeComponent &donor) {
    for (auto &child : donor.children_) {
      child->set_parent(this);
      child->set_depth(depth() + 1);
      children_.push_back(std::move(child));
    }
    donor.children_.clear();
  }

  /// @brief Recursively collect all components in the subtree, including this composite.
  /// @param[out] out Vector to append components into.
  void collect_components(std::vector<Component *> &out) {
    out.push_back(this);
    for (auto &child : children_) {
      auto *composite = dynamic_cast<CompositeComponent *>(child.get());
      if (composite != nullptr) {
        composite->collect_components(out);
      } else {
        out.push_back(child.get());
      }
    }
  }

  /// @brief Return the total number of descendants (recursive).
  /// @returns Count of all children, grandchildren, etc.
  uint32_t num_descendants() const {
    uint32_t count = 0;
    for (auto &child : children_) {
      count++;
      auto *composite = dynamic_cast<const CompositeComponent *>(child.get());
      if (composite != nullptr) {
        count += composite->num_descendants();
      }
    }
    return count;
  }

private:
  std::vector<std::unique_ptr<Component>> children_; ///< Owned child components.
};

} // namespace simdojo

// Complete the methods shared by components, ports and links after their class definitions.
#include "simdojo/sim/detail/event_delivery.h"

#endif // SIMDOJO_SIM_COMPONENT_H_
