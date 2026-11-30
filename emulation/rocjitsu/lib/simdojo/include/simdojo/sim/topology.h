// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file topology.h
/// @brief Simulation topology, adjacency graph, partitioning, and clock domain management.

#pragma once

#include "simdojo/sim/component.h"
#include "simdojo/sim/detail/topology_decl.h"

namespace simdojo {

inline void Topology::set_root(std::unique_ptr<CompositeComponent> root) {
  root_ = std::move(root);
}

/// @brief Adjacency representation for the partitioning algorithm.
///
/// @details Converts the compound graph into a flat undirected graph where:
///   - Nodes = all components (leaves and composites)
///   - Edges = links between ports of different components
///   - Edge weights = link weights (for cut cost)
///   - Node weights = component weights (for balance)
class AdjacencyGraph {
public:
  /// @brief Build an adjacency graph from a collected component list and links.
  /// @param components Flat list of all components (from collect_all_components).
  /// @param links All links in the topology.
  /// @returns A flat undirected AdjacencyGraph.
  static AdjacencyGraph build(const std::vector<Component *> &components,
                              const std::vector<std::unique_ptr<Link>> &links);

  uint32_t num_nodes = 0; ///< Number of nodes (all components).
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>>
      adjacency;                      ///< Per-node adjacency list: (neighbor_index, edge_weight).
  std::vector<uint32_t> node_weights; ///< Per-node weights for balance constraints.
  std::vector<Component *> index_to_component; ///< Maps graph index back to the Component.
};

/// @brief Graph partitioner using a multilevel Fiduccia-Mattheyses (FM)
/// approach.
///
/// Self-contained implementation (no external libraries). The algorithm:
/// 1. Coarsening: heavy-edge matching to contract the graph
/// 2. Initial partitioning: FM bisection on the coarsened graph
/// 3. Uncoarsening/refinement: project back, FM refine at each level
/// 4. k-way: recursive bisection
class Partitioner {
public:
  /// @brief Configuration parameters for graph partitioning.
  struct Config {
    uint32_t num_partitions = 1;       ///< Target number of partitions.
    double imbalance_tolerance = 0.05; ///< Max allowed imbalance ratio (0.05 = 5%).
    uint32_t fm_max_passes = 10;       ///< Maximum FM refinement passes per level.
    uint32_t coarsen_threshold = 100;  ///< Stop coarsening when graph is this small.
  };

  /// @brief Construct a partitioner with the given configuration.
  /// @param config Partitioning parameters.
  explicit Partitioner(Config config) : config_(config) {}

  /// @brief Partition the graph and assign PartitionIDs to components.
  /// @param graph The adjacency graph to partition (components are updated in-place).
  /// @returns Vector of Partition descriptors.
  std::vector<Partition> partition(AdjacencyGraph &graph);

private:
  struct CoarsenLevel {
    AdjacencyGraph graph;
    std::vector<uint32_t> fine_to_coarse;
    std::vector<std::vector<uint32_t>> coarse_to_fine;
  };

  CoarsenLevel coarsen(const AdjacencyGraph &graph);

  void fm_bisect(const AdjacencyGraph &graph, std::vector<uint8_t> &assignment);

  int64_t fm_refine(const AdjacencyGraph &graph, std::vector<uint8_t> &assignment);

  void uncoarsen(const CoarsenLevel &level, const std::vector<uint8_t> &coarse_assignment,
                 std::vector<uint8_t> &fine_assignment);

  void recursive_bisect(AdjacencyGraph &graph, std::vector<PartitionID> &assignment,
                        PartitionID base_id, uint32_t num_parts);

  uint64_t compute_cut(const AdjacencyGraph &graph, const std::vector<uint8_t> &assignment) const;

  Config config_; ///< Partitioning parameters.
};

} // namespace simdojo

#include "simdojo/sim/detail/topology_impl.h"
