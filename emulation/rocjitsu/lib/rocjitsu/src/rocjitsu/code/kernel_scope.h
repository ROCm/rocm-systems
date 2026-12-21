// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file kernel_scope.h
/// @brief Shared block-offset indices and the kernel reachability walk that
///        forms one kernel's block scope.
///
/// @details A kernel scope is the set of decoded blocks reachable from one
/// kernel entry, which is the unit `LivenessAnalysis` and the EXEC-state
/// analyses model (see `analysis/liveness.h`: edges leaving the scope are
/// silently ignored, so passing every decoded block in a code object gives
/// wrong liveness). DBT and DBI both need that set and must agree on which
/// blocks belong to a kernel, so the walk lives here rather than inside either
/// one. DBT wraps it with its own `KdTranslation`-keyed scope construction;
/// this header knows only about block offsets.

#pragma once

#include "rocjitsu/code/analysis/liveness.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/result.h"
#include "util/diagnostic.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu {

class BasicBlock;

/// @brief Sorted index from source .text byte offsets to decoded blocks.
///
/// @details DBT relocation repeatedly maps descriptor entries, branch targets,
/// and recovered indirect targets back to the BasicBlock that owns a source
/// offset. Keeping this compact sorted index avoids rebuilding that lookup while
/// preserving BasicBlock ownership in the vector returned by BasicBlock::build().
using BlockOffsetIndex = std::vector<std::pair<uint64_t, BasicBlock *>>;
using BlockPositionIndex = std::unordered_map<const BasicBlock *, size_t>;

[[nodiscard]] BlockOffsetIndex
build_block_offset_index(const std::vector<std::unique_ptr<BasicBlock>> &blocks);

[[nodiscard]] BlockPositionIndex
build_block_position_index(const std::vector<std::unique_ptr<BasicBlock>> &blocks);

/// @brief The block containing @p offset, or nullptr when no block covers it.
///
/// @details Answers with the block CONTAINING the offset, not the block starting
/// at it: an offset in the middle of a block resolves to that block.
[[nodiscard]] BasicBlock *block_for_offset(const BlockOffsetIndex &index, uint64_t offset);

/// @brief Entry-offset sets that bound one kernel reachability walk.
struct KernelScopeSpec {
  /// @brief Every hardware kernel entry in the code object.
  ///
  /// @details A successor or callee that is another kernel's entry stops the
  /// walk, so one kernel's scope never absorbs another's body.
  std::unordered_set<uint64_t> kernel_entries;

  /// @brief Entries this scope owns, including its own kernel entry.
  ///
  /// @details Membership here overrides the kernel_entries stop, which is what
  /// lets a scope keep its kernarg-preload firmware entry and any adopted
  /// device-function roots.
  std::unordered_set<uint64_t> own_entries;

  /// @brief Device-function entries whose address is taken.
  ///
  /// @details Such a body is emitted once as an adopted root and is not cloned
  /// into the scope of an indirect caller; see the comment at the call-edge walk
  /// in kernel_scope.cpp for why cloning it diverges under repeat translation.
  /// A consumer that does not relocate `.text` can leave this empty.
  std::unordered_set<uint64_t> address_taken_entries;
};

/// @brief Blocks reachable from @p entry, in source .text order.
///
/// @details Walks ordinary CFG successors plus call edges, stopping at entries
/// owned by another scope per @p spec. Returned in ascending source order, which
/// callers rely on to emit a scope's body with fallthrough preserved.
[[nodiscard]] std::vector<BasicBlock *> reachable_kernel_blocks(
    const std::vector<std::unique_ptr<BasicBlock>> &blocks, const BlockOffsetIndex &block_index,
    const BlockPositionIndex &block_positions, BasicBlock &entry, const KernelScopeSpec &spec);

class AmdGpuCodeObject;
enum class KernelOwnerProof { KernelLocal, DirectCall, RecoveredIndirectCall };
struct KernelExecutionOwner {
  size_t kernel_index = 0;
  KernelOwnerProof proof = KernelOwnerProof::KernelLocal;
  bool operator==(const KernelExecutionOwner &) const = default;
};

/// @brief Borrowed, owner-specific inputs to existing CFG analyses.
/// @details The pointed-to graph is logically immutable: callers must not mutate
/// blocks or edges. Current analysis APIs require BasicBlock pointers despite that
/// contract. All views expire with the source or KernelOwnership instance.
struct KernelOwnerFlow {
  std::span<BasicBlock *const> blocks;
  std::span<BasicBlock *const> roots;
  std::span<const ScopedCfgEdge> call_return_edges;
  std::span<const uint8_t> text;
  rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID;
  uint8_t wave_size = 0;
};

/// @brief Complete all-descriptor execution ownership for one immutable source.
/// @details The result borrows the immutable source via weak_ptr and owns its CFG.
/// The factory discovers and validates descriptor roots and constructs the
/// target-bound CFG itself. Unknown flow or unproved returns fail without facts.
/// Shared multi-target transfers require kernel-specific provenance; PC builders
/// carried across calls require callee-preservation proof. Both fail in this profile.
/// For CDNA1-4, VCC writes invalidate return links through their descriptor-dependent
/// backing SGPRs. FLAT_SCRATCH backing is qualified only on CDNA3/4; writes on
/// CDNA1/2 invalidate all saved links and exclude recovered-PC proofs in that scope,
/// even if they precede a builder. Recovered pairs must name ordinary SGPRs that
/// do not overlap the qualified aliases.
/// Query spans are valid only while both this result and the source remain alive;
/// callers must retain the source when consuming a returned span.
class KernelOwnership {
public:
  ~KernelOwnership();
  KernelOwnership(KernelOwnership &&) noexcept;
  KernelOwnership &operator=(KernelOwnership &&) noexcept;
  KernelOwnership(const KernelOwnership &) = delete;
  KernelOwnership &operator=(const KernelOwnership &) = delete;

  [[nodiscard]] static FailureOr<KernelOwnership>
  build(std::shared_ptr<const AmdGpuCodeObject> source, rj_code_target_id_t expected_target,
        std::string &error);
  [[nodiscard]] std::optional<std::span<const KernelExecutionOwner>>
  owners_at(uint64_t offset) const;
  [[nodiscard]] bool belongs_to(const AmdGpuCodeObject &source) const;
  [[nodiscard]] std::optional<std::span<const KernelDescriptorInfo>> kernels() const;
  [[nodiscard]] std::optional<KernelOwnerFlow> owner_flow(size_t kernel_index) const;
  [[nodiscard]] const Instruction *instruction_at(size_t kernel_index, uint64_t offset) const;

private:
  struct FlowStorage {
    std::vector<BasicBlock *> blocks;
    std::vector<BasicBlock *> roots;
    std::vector<ScopedCfgEdge> edges;
    uint8_t wave_size = 0;
  };
  KernelOwnership();
  std::weak_ptr<const AmdGpuCodeObject> source_;
  std::vector<KernelDescriptorInfo> kernels_;
  std::vector<FlowStorage> flows_;
  std::vector<std::unique_ptr<BasicBlock>> blocks_;
  BlockOffsetIndex offsets_;
  std::unordered_map<const BasicBlock *, std::vector<KernelExecutionOwner>> owners_;
};

/// @brief Prove bounded local computed control flow without relocating original text.
/// @details Initial support is gfx1250 get-PC literal chains and acyclic leaf swap-PC calls.
/// Every computed target must be complete and in-scope; each callee path returns through its
/// unchanged hardware link. A target pair that a leaf may overwrite must be rebuilt before
/// reuse. A per-word SGPR proof rejects code-address and link data escapes.
/// This is a whole-scope proof, not permission to move PC-relative instructions or instrument
/// arbitrary interior sites. Callers retain hardware-owner and instrumentation-point checks.
[[nodiscard]] Result qualify_closed_kernel_pc_flow(std::span<BasicBlock *const> scope,
                                                   const BasicBlock &entry,
                                                   std::span<const uint64_t> hardware_entries,
                                                   rj_code_target_id_t target,
                                                   const util::DiagnosticEmitter &emit_error = {});

} // namespace rocjitsu
