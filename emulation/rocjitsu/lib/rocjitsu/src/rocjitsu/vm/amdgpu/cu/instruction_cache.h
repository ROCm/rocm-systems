// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>

namespace rocjitsu {
namespace amdgpu {

/// @brief Per-compute-unit instruction cache (I$).
///
/// @details The issue path reads the 16 bytes at the PC for every instruction
/// it retires. Uncached, each of those reads walks the page table and takes a
/// reader lock on a GpuMemory page stripe. Every CU of a dispatch runs the same
/// kernel, so those reads all fall on the one stripe holding the code page and
/// contend on a single host cache line; that contention, not the emulation
/// work, dominates a multi-threaded run.
///
/// The cache is private to one CU and takes no lock. Lines are 64 bytes and
/// never straddle a page, so a fill costs one page-stripe lock instead of
/// sixteen word reads, and a kernel loop that fits in @ref kCacheBytes costs
/// none at all.
///
/// Coherence follows hardware: an AMDGPU I$ is not coherent with data writes,
/// and code that rewrites itself must issue s_icache_inv. The cache is
/// invalidated where the driver would issue one -- once per dispatch at kernel
/// launch, on s_icache_inv itself, at CU cache maintenance, and at the command
/// device-wide maintenance around direct backing writes. It is
/// bypassed entirely while a debugger is attached, because breakpoint writes
/// reach code memory without any of those, and dropped on every attach and
/// detach so a session cannot leave a stale line behind either way.
class InstructionCache {
public:
  InstructionCache() : coherence_(std::make_shared<DeviceCacheCoherence>()) {}

  /// @brief Start a CU in its L2 domain, or a private one if it has no L2.
  explicit InstructionCache(const L2Cache *l2) { set_l2(l2); }

  /// @name Cache geometry
  /// @details Chosen for host speed, not copied from an ISA profile, and
  /// deliberately not derived from one. The CDNA5 manual gives a 64 KiB
  /// instruction cache per WGP; ComputeUnitCore::Config::l1_size_kb is the
  /// WGP *data* cache. Keeping both prologue and epilogue in the host cache
  /// alongside the loop lets successive workgroups on one CU reuse code
  /// throughout a dispatch. The I$ models only coherence.
  /// @{
  static constexpr uint32_t kLineSize = 64;
  static constexpr uint32_t kNumLines = 128;
  static constexpr uint32_t kCacheBytes = kLineSize * kNumLines;
  /// @}

  /// @brief Number of bytes the issue path reads at the PC.
  static constexpr uint32_t kFetchBytes = 16;

  static_assert(kLineSize >= kFetchBytes, "a fetch may straddle at most two lines");
  static_assert(GpuMemory::PAGE_SIZE % kLineSize == 0,
                "an aligned line must fall inside one page, so a fill is one page chunk");

  /// @brief Read @p byte_count at @p pc, filling from @p memory on a miss.
  /// @param memory Backing GPU memory.
  /// @param pc Program counter; four-byte aligned.
  /// @param[out] dst Buffer of at least @p byte_count bytes.
  /// @param byte_count Number of bytes to read, at most one cache line.
  void fetch(const GpuMemory &memory, uint64_t pc, uint8_t *dst,
             uint32_t byte_count = kFetchBytes) {
    synchronize_coherence_epoch();
    const uint32_t offset = static_cast<uint32_t>(pc) & (kLineSize - 1);
    const uint8_t *line = line_for(memory, pc);

    if (offset + byte_count <= kLineSize) {
      std::memcpy(dst, line + offset, byte_count);
      return;
    }

    // Straddles into the next line. Copy the head out first: the second lookup
    // may fill, and while adjacent lines never share a set today, relying on
    // that would make the geometry load-bearing.
    const uint32_t head = kLineSize - offset;
    std::memcpy(dst, line + offset, head);
    const uint64_t next = (pc & ~uint64_t{kLineSize - 1}) + kLineSize;
    std::memcpy(dst + head, line_for(memory, next), byte_count - head);
  }

  /// @brief Fetch through a retained VM binding and generation-safe namespace.
  ///
  /// This path is used by translated PCI/VFIO address spaces.  Lines from a
  /// replaced root or a reused address-space slot cannot alias because both
  /// the handle generation and translation epoch participate in the tag.
  [[nodiscard, gnu::always_inline]] VmAccessOutcome
  fetch(const GpuVmAccess &access, uint64_t pc, uint8_t *dst, uint32_t byte_count = kFetchBytes) {
    synchronize_coherence_epoch();
    if (byte_count == kFetchBytes && granted_window(access, pc)) {
      std::memcpy(dst, bytes_ + byte_offset(pc), kFetchBytes);
      return VmAccessOutcome::Complete;
    }
    return fetch_resident(access, pc, dst, byte_count);
  }

  /// Recheck a previously fetched window without filling or calling the frontend.
  /// A miss leaves maintenance and any faults to ordinary fetch.
  [[gnu::always_inline]] bool matches_granted_window(const GpuVmAccess &access, uint64_t pc,
                                                     const uint32_t *words) const {
    if (coherence_->current_instruction_epoch() != coherence_epoch_ ||
        !granted_window(access, pc)) {
      return false;
    }
    return std::memcmp(bytes_ + byte_offset(pc), words, kFetchBytes) == 0;
  }

private:
  // The contiguous range remembers which slots have matching tags under
  // this grant. Still validate its owner before reading the live publication
  // and revocation counters for every instruction.
  [[gnu::always_inline]] bool granted_window(const GpuVmAccess &access, uint64_t pc) const {
    return pc - first_pc_ < pc_count_ && access.cache_identity() == code_grant_.identity() &&
           code_grant_.covers(pc, kFetchBytes);
  }

  RJ_NOINLINE VmAccessOutcome fetch_resident(const GpuVmAccess &access, uint64_t pc, uint8_t *dst,
                                             uint32_t byte_count) {
    const uint32_t line_offset = static_cast<uint32_t>(pc) & (kLineSize - 1);
    if (access.info().legacy_cache_compatible && byte_count && byte_count <= kLineSize) {
      const uint64_t base = pc & ~uint64_t{kLineSize - 1};
      const Line &first = lines_[(base / kLineSize) & (kNumLines - 1)];
      const uint32_t head = std::min(byte_count, kLineSize - line_offset);
      const auto resident = [&](const Line &line, uint64_t address) {
        return line.tag == address && line.cache_namespace == access.cache_namespace();
      };
      if (resident(first, base)) {
        // Only the matching live snapshot owns the counters referenced by the
        // copied grant. Check its unique identity before touching those counters.
        const uint32_t bytes = head == byte_count ? kLineSize : 2 * kLineSize;
        if (code_grant_.identity() != access.cache_identity() || !code_grant_.covers(base, bytes)) {
          code_grant_ = access.local_grant_view(base, bytes);
          pc_count_ = 0;
          // Acquiring the grant can call back into the frontend.
          if (!resident(first, base)) {
            return fetch_miss(access, pc, dst, byte_count);
          }
        }
        const auto &second = lines_[((base / kLineSize) + 1) & (kNumLines - 1)];
        if (code_grant_ && first.admission_generation == code_grant_.generation() &&
            (head == byte_count || (resident(second, base + kLineSize) &&
                                    second.admission_generation == code_grant_.generation()))) {
          // The mirrored prefix makes an ordinary fetch contiguous
          // even across the end of the direct-mapped array.
          const uint32_t pos = byte_offset(pc);
          if (byte_count == kFetchBytes || pos + byte_count <= kCacheBytes) {
            if (byte_count == kFetchBytes) {
              remember_window(base, bytes);
            }
            std::memcpy(dst, bytes_ + pos, byte_count);
          } else {
            for (uint32_t i = 0; i < byte_count; ++i) {
              dst[i] = bytes_[byte_offset(pos + i)];
            }
          }
          return VmAccessOutcome::Complete;
        }
      }
    }
    if (access.execute_admission_is_fixed() && byte_count <= kLineSize - line_offset) {
      // PCI/VFIO bindings have no live execute grant to recheck. A resident
      // line still belongs to its original VM generation and may not survive
      // revocation or an instruction-cache maintenance event.
      if (access.revoked()) {
        return VmAccessOutcome::Revoked;
      }
      const uint64_t line_address = pc & ~uint64_t{kLineSize - 1};
      const Line &line = lines_[(line_address / kLineSize) & (kNumLines - 1)];
      if (line.tag == line_address && line.cache_namespace == access.cache_namespace() &&
          line.admission_generation == 0) {
        std::memcpy(dst, bytes_ + byte_offset(pc), byte_count);
        return VmAccessOutcome::Complete;
      }
    }
    return fetch_miss(access, pc, dst, byte_count);
  }

  // Leave the admission and fill loop out of the resident-window path.
  RJ_NOINLINE VmAccessOutcome fetch_miss(const GpuVmAccess &access, uint64_t pc, uint8_t *dst,
                                         uint32_t byte_count) {
    const auto admit = [&](uint64_t address, uint32_t bytes, bool report_fault = true) {
      // A current uniform grant authorizes all of its subspans. Recheck
      // the borrowed counters only with their original live VM binding.
      if (code_grant_.identity() == access.cache_identity() && code_grant_.covers(address, bytes)) {
        return VmAccessAdmission{.generation = code_grant_.generation()};
      }
      return access.admit_access(address, bytes, VmAccessKind::Execute, report_fault);
    };
    const VmAccessAdmission admission = admit(pc, byte_count);
    if (!admission) {
      return admission.outcome;
    }
    uint32_t copied = 0;
    while (copied < byte_count) {
      // A translated hit otherwise bypasses GpuVmAccess entirely and could
      // continue executing cached code after its snapshot was revoked.
      if (access.revoked()) {
        return VmAccessOutcome::Revoked;
      }
      const uint64_t address = pc + copied;
      const uint64_t line_address = address & ~uint64_t{kLineSize - 1};
      const uint32_t line_offset = static_cast<uint32_t>(address) & (kLineSize - 1);
      const uint32_t chunk = std::min(byte_count - copied, kLineSize - line_offset);
      const VmAccessAdmission chunk_admission =
          copied == 0 && chunk == byte_count ? admission : admit(address, chunk);
      if (!chunk_admission) {
        return chunk_admission.outcome;
      }
      const VmAccessAdmission line_admission =
          admit(line_address, kLineSize, /*report_fault=*/false);
      const bool cache_line = line_admission && line_admission.cacheable &&
                              line_admission.generation == chunk_admission.generation;
      const VmCacheNamespace cache_namespace = access.cache_namespace();
      Line &line = lines_[(line_address / kLineSize) & (kNumLines - 1)];

      const bool resident = line.tag == line_address && line.cache_namespace == cache_namespace &&
                            line.admission_generation == chunk_admission.generation;
      if (cache_line &&
          (resident || fill_granted_line(access, line_address, chunk_admission.generation))) {
        std::memcpy(dst + copied, bytes_ + byte_offset(address), chunk);
      } else if (!cache_line ||
                 access.query_access(line_address, kLineSize, VmAccessKind::Execute) !=
                     VmAccessOutcome::Complete) {
        const VmAccessOutcome outcome = access.read(
            address, std::span<std::byte>(reinterpret_cast<std::byte *>(dst + copied), chunk),
            VmAccessKind::Execute);
        if (outcome != VmAccessOutcome::Complete) {
          return outcome;
        }
      } else {
        const uint8_t *line_data = nullptr;
        const VmAccessOutcome outcome =
            line_for(access, address, chunk_admission.generation, line_data);
        if (outcome != VmAccessOutcome::Complete) {
          return outcome;
        }
        std::memcpy(dst + copied, line_data + line_offset, chunk);
      }
      copied += chunk;
    }
    return VmAccessOutcome::Complete;
  }

public:
  /// @brief Bind instruction invalidation to the same domain as the CU's L2.
  void set_l2(const L2Cache *l2) {
    coherence_ = l2 ? l2->coherence_domain() : std::make_shared<DeviceCacheCoherence>();
    invalidate_all();
  }

  const std::shared_ptr<DeviceCacheCoherence> &coherence_domain() const { return coherence_; }

  /// @brief Discard every cached line (s_icache_inv).
  void invalidate_all() {
    ++epoch_;
    pc_count_ = 0;
    if (has_cached_lines_) {
      for (Line &line : lines_) {
        line.tag = kInvalidTag;
      }
      has_cached_lines_ = false;
    }
    coherence_epoch_ = coherence_->current_instruction_epoch();
  }

  /// @brief Discard translated instructions belonging to one VM root.
  /// @details Completion advances the public epoch even if no matching line
  /// is resident. Other namespaces and legacy lines stay cached. A pending
  /// device-wide instruction invalidation still discards every line first.
  void invalidate_for_completion(const VmCacheNamespace &cache_namespace) {
    synchronize_coherence_epoch();
    ++epoch_;
    pc_count_ = 0;
    if (!has_cached_lines_) {
      return;
    }
    bool retained_line = false;
    for (Line &line : lines_) {
      if (line.tag == kInvalidTag) {
        continue;
      }
      if (!(line.tag & kLegacyTag) && line.cache_namespace == cache_namespace) {
        line.tag = kInvalidTag;
      } else {
        retained_line = true;
      }
    }
    has_cached_lines_ = retained_line;
  }

  uint64_t epoch() const { return epoch_; }

  /// @brief Read an already cached instruction word without fetching or filling.
  /// @details This is only a hint for choosing an execution path. The caller
  /// must still perform ordinary fetchability and debugger-coherence checks.
  bool peek_word(uint64_t pc, uint32_t vmid, uint32_t &word) const {
    const uint64_t addr = pc & ~uint64_t{kLineSize - 1};
    const auto &line = lines_[(addr / kLineSize) & (kNumLines - 1)];
    if ((pc & 3) || line.tag != (addr | kLegacyTag) || vmid != 0) {
      return false;
    }
    std::memcpy(&word, bytes_ + byte_offset(pc), sizeof(word));
    return true;
  }

  /// @brief Read a resident hint in the retained access's translated namespace.
  /// @details Like the VMID overload, this only selects an execution path and
  /// may return a stale word. Ordinary fetch must validate execution access,
  /// including revocation, and synchronize cache and debugger coherence.
  bool peek_word(const GpuVmAccess &access, uint64_t pc, uint32_t &word) const {
    const uint64_t addr = pc & ~uint64_t{kLineSize - 1};
    const auto &line = lines_[(addr / kLineSize) & (kNumLines - 1)];
    if ((pc & 3) || line.tag != addr || line.cache_namespace != access.cache_namespace()) {
      return false;
    }
    std::memcpy(&word, bytes_ + byte_offset(pc), sizeof(word));
    return true;
  }

private:
  [[gnu::always_inline]] void synchronize_coherence_epoch() {
    const uint64_t current_epoch = coherence_->current_instruction_epoch();
    if (coherence_epoch_ != current_epoch) [[unlikely]] {
      invalidate_all();
    }
  }

  // Translated lines use their aligned base address as the tag. Unused
  // low bits distinguish legacy VMID 0 and invalid lines without extra
  // per-fetch tests or restricting the address range.
  static constexpr uint64_t kLegacyTag = 1;
  static constexpr uint64_t kInvalidTag = 2;
  static_assert((kLegacyTag | kInvalidTag) < kLineSize);
  static_assert((kCacheBytes & (kCacheBytes - 1)) == 0);

  static constexpr uint32_t byte_offset(uint64_t pc) { return pc & (kCacheBytes - 1); }

  struct Line {
    uint64_t tag = kInvalidTag;
    uint64_t admission_generation = 0;
    VmCacheNamespace cache_namespace;
  };

  const uint8_t *line_for(const GpuMemory &memory, uint64_t addr) {
    const uint64_t line_addr = addr & ~uint64_t{kLineSize - 1};
    Line &line = lines_[(line_addr / kLineSize) & (kNumLines - 1)];
    uint8_t *line_data = bytes_ + byte_offset(line_addr);
    if (line.tag == (line_addr | kLegacyTag)) {
      return line_data;
    }

    memory.read_block(line_addr, std::span<uint8_t>(line_data, kLineSize));
    pc_count_ = 0;
    line.tag = line_addr | kLegacyTag;
    has_cached_lines_ = true;
    return line_data;
  }

  bool fill_granted_line(const GpuVmAccess &access, uint64_t base, uint64_t generation) {
    if (!code_grant_ || code_grant_.generation() != generation) {
      return false;
    }
    const VmCacheNamespace cache_namespace = access.cache_namespace();
    // Cold instruction streams otherwise reacquire the same page-table
    // and mapping leases once per line. The optional fetch proves the
    // entire in-page window and publishes no faults on an incomplete span.
    constexpr uint32_t bytes = GpuVmAccess::kMaxContiguousBytes;
    static_assert(bytes % kLineSize == 0 && kCacheBytes % bytes == 0 &&
                  GpuMemory::PAGE_SIZE % bytes == 0);
    const uint64_t block = base & ~uint64_t{bytes - 1};
    std::byte staging[bytes];
    if (access.try_fetch_granted(code_grant_, block, staging)) {
      for (uint32_t offset = 0; offset < bytes; offset += kLineSize) {
        const uint64_t address = block + offset;
        const uint32_t pos = byte_offset(address);
        const Line &line = lines_[pos / kLineSize];
        // Do not refresh an already resident sibling.
        if (line.tag == address && line.cache_namespace == cache_namespace &&
            line.admission_generation == generation) {
          continue;
        }
        std::memcpy(bytes_ + pos, staging + offset, kLineSize);
        install_translated_line(access, cache_namespace, address, generation);
      }
      return true;
    }
    auto *dst = reinterpret_cast<std::byte *>(bytes_ + byte_offset(base));
    if (!access.try_fetch_granted(code_grant_, base, {dst, kLineSize})) {
      return false;
    }
    install_translated_line(access, cache_namespace, base, generation);
    return true;
  }

  VmAccessOutcome line_for(const GpuVmAccess &access, uint64_t addr, uint64_t admission_generation,
                           const uint8_t *&data) {
    const uint64_t line_addr = addr & ~uint64_t{kLineSize - 1};
    const VmCacheNamespace cache_namespace = access.cache_namespace();
    Line &line = lines_[(line_addr / kLineSize) & (kNumLines - 1)];
    uint8_t *line_data = bytes_ + byte_offset(line_addr);
    if (line.tag == line_addr && line.cache_namespace == cache_namespace &&
        line.admission_generation == admission_generation) {
      data = line_data;
      return VmAccessOutcome::Complete;
    }

    const VmAccessOutcome outcome = access.read(
        line_addr, std::span<std::byte>(reinterpret_cast<std::byte *>(line_data), kLineSize),
        VmAccessKind::Execute);
    if (outcome != VmAccessOutcome::Complete) {
      pc_count_ = 0;
      line.tag = kInvalidTag;
      data = nullptr;
      return outcome;
    }
    install_translated_line(access, cache_namespace, line_addr, admission_generation);
    data = line_data;
    return VmAccessOutcome::Complete;
  }

  void install_translated_line(const GpuVmAccess &access, const VmCacheNamespace &cache_namespace,
                               uint64_t line_addr, uint64_t admission_generation) {
    Line &line = lines_[(line_addr / kLineSize) & (kNumLines - 1)];
    if (byte_offset(line_addr) == 0) {
      std::memcpy(bytes_ + kCacheBytes, bytes_, kFetchBytes - 1);
    }
    line.tag = line_addr;
    line.cache_namespace = cache_namespace;
    line.admission_generation = admission_generation;
    has_cached_lines_ = true;
    if (cache_namespace == access.cache_namespace() &&
        code_grant_.identity() == access.cache_identity() &&
        code_grant_.generation() == admission_generation &&
        code_grant_.covers(line_addr, kLineSize)) {
      remember_window(line_addr, kLineSize);
    } else {
      pc_count_ = 0;
    }
  }

  // Join adjacent or overlapping validated lines. The entire range
  // must fit so the new lines cannot displace any previously joined slot.
  void remember_window(uint64_t base, uint32_t bytes) {
    if (!pc_count_ || base - first_pc_ > pc_count_ + kFetchBytes - 1 ||
        base - first_pc_ > kCacheBytes - bytes) {
      first_pc_ = base;
    }
    pc_count_ = base - first_pc_ + bytes - kFetchBytes + 1;
  }

  // Valid starting PCs for a complete kFetchBytes window. Only lines
  // covered by the same live grant can extend the range after a fill.
  uint64_t first_pc_ = 0;
  uint64_t pc_count_ = 0;
  VmLocalGrantView code_grant_;
  Line lines_[kNumLines];
  // Slot zero's translated prefix also follows the last slot. Legacy
  // replacement drops the validated range and cannot use the prefix.
  uint8_t bytes_[kCacheBytes + kFetchBytes - 1] = {};
  uint64_t epoch_ = 0;
  std::shared_ptr<DeviceCacheCoherence> coherence_;
  uint64_t coherence_epoch_ = 0;
  // Only successful fills make a line valid. Repeated maintenance still
  // advances the public epoch, but need not revisit already invalid lines.
  bool has_cached_lines_ = false;
};

} // namespace amdgpu
} // namespace rocjitsu
