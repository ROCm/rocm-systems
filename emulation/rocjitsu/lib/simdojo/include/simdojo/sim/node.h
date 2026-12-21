// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file node.h
/// @brief Named nodes in the simulation component graph.

#ifndef SIMDOJO_SIM_NODE_H_
#define SIMDOJO_SIM_NODE_H_

#include "simdojo/sim/sim_types.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <utility>

namespace simdojo {

/// @brief Base node in the simulation compound graph.
///
/// @details Nodes form a compound graph where edges are either:
///   - Inclusion edges (parent-child in the component tree)
///   - Adjacency edges (links between ports)
class Node {
public:
  /// @brief Construct a node with the given name.
  /// @param[in] name Human-readable name for this node.
  explicit Node(std::string name) : name_(std::move(name)) {}
  virtual ~Node() = default;

  /// @brief Return the human-readable name.
  /// @returns Const reference to the name string.
  const std::string &name() const { return name_; }

  /// @brief Return the auto-assigned unique identifier.
  /// @returns The ComponentID.
  ComponentID id() const { return id_; }

  /// @brief Return the parent node in the component tree.
  /// @returns Pointer to the parent, or nullptr if this is the root.
  Node *parent() const { return parent_; }

  /// @brief Set the parent node.
  /// @param[in] parent Pointer to the new parent node.
  void set_parent(Node *parent) { parent_ = parent; }

  /// @brief Return the depth in the component tree (root = 0).
  /// @returns Depth value.
  uint32_t depth() const { return depth_; }

  /// @brief Set the depth in the component tree.
  /// @param[in] d New depth value.
  void set_depth(uint32_t d) { depth_ = d; }

  /// @brief Full hierarchical path name (e.g., "soc.subsystem0.unit3").
  /// @returns Dot-separated path from the root to this node.
  std::string full_path() const {
    if (!parent_) {
      return name_;
    }
    return parent_->full_path() + "." + name_;
  }

private:
  /// @brief Global counter for auto-assigning unique IDs.
  static inline std::atomic<ComponentID> next_id_ = 0;

  const std::string name_; ///< Human-readable node name.
  const ComponentID id_ =
      next_id_.fetch_add(1, std::memory_order_relaxed); ///< Auto-assigned unique identifier.
  Node *parent_ = nullptr;                              ///< Parent in the component tree.
  uint32_t depth_ = 0;                                  ///< Depth in the component tree.
};

} // namespace simdojo

#endif // SIMDOJO_SIM_NODE_H_
