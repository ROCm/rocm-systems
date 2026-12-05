// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"

#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/vm/amdgpu/coalesced_lane_runs.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/request_mtype_resolver.h"
#include "rocjitsu/vm/amdgpu/translated_local_cache_policy.h"
#include "util/log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstring>
#include <format>
#include <optional>

namespace rocjitsu {
namespace amdgpu {
namespace {

uint64_t fully_valid_lane_mask(std::span<const uint64_t> element_lane_masks, uint64_t lane_mask) {
  uint64_t full_lane_mask = lane_mask;
  for (uint64_t element_mask : element_lane_masks) {
    full_lane_mask &= element_mask;
  }
  return full_lane_mask;
}

// Fix the copy width outside the lane loop so a hit needs only a load and store.
void gather_cached_lanes(uint64_t mask, uint32_t stride, uint8_t *dst, const auto &source) {
  const auto gather = [&]<uint32_t Width>() {
    for (uint64_t lanes = mask; lanes; lanes &= lanes - 1) {
      const uint32_t lane = std::countr_zero(lanes);
      std::memcpy(dst + lane * Width, source(lane), Width);
    }
  };
  if (stride == 4)
    gather.template operator()<4>();
  else if (stride == 8)
    gather.template operator()<8>();
  else {
    assert(stride == 16);
    gather.template operator()<16>();
  }
}

// Under the L1 lock all full hits on a locally granted private page can be
// gathered directly. A page has at most one line per set, so coalescing and
// ordering the lanes would leave exactly the same replacement order. Check
// every line and the page policy before promoting any way or writing results.
RJ_NOINLINE bool try_resident_gather(L1VectorCache::CacheStore &cache, RequestMtypeResolver &mtypes,
                                     const uint64_t *addresses, uint64_t mask, uint32_t stride,
                                     uint8_t *dst, uint32_t vmid) {
  using Store = L1VectorCache::CacheStore;
  constexpr uint64_t page_size = IdentityAddressSpaceTranslator::kPageSize;
  constexpr size_t lines = page_size / Store::LINE_SIZE;
  static_assert(lines <= L1VectorCache::NUM_SETS && lines <= 32);
  const uint64_t first = addresses[std::countr_zero(mask)];
  const uint64_t page = first & ~(page_size - 1);
  const auto policy = mtypes.cached_private_ram_mtype(page);
  if (!policy || (*policy != Mtype::RW && *policy != Mtype::WB))
    return false;
  uint32_t used = 0;
  for (uint64_t lanes = mask; lanes; lanes &= lanes - 1) {
    const uint64_t offset = addresses[std::countr_zero(lanes)] - page;
    if (offset >= page_size || (offset & (stride - 1)))
      return false;
    used |= 1u << (offset / Store::LINE_SIZE);
  }
  const auto *grant = mtypes.local_grant(Store::line_address(first), Store::LINE_SIZE);
  if (!grant || !grant->covers(page, page_size))
    return false;
  for (uint32_t bits = used; bits; bits &= bits - 1) {
    const uint64_t address = page + std::countr_zero(bits) * Store::LINE_SIZE;
    const auto *tag = cache.peek(address, vmid);
    if (!tag || tag->cache_identity != grant->identity() ||
        tag->admission_generation != grant->generation() ||
        !Store::bytes_valid(*tag, 0, Store::LINE_SIZE))
      return false;
  }
  // Both endpoints use the same policy-cache slot. Checking the second
  // endpoint revalidates the mutation token and proves whole-page coverage.
  if (mtypes.cached_private_ram_mtype(page + page_size - 1) != policy ||
      !grant->covers(page, page_size))
    return false;
  std::array<const uint8_t *, lines> sources;
  for (uint32_t bits = used; bits; bits &= bits - 1) {
    const unsigned line = std::countr_zero(bits);
    sources[line] = cache.lookup_with_data(page + line * Store::LINE_SIZE, vmid).data;
  }
  gather_cached_lanes(mask, stride, dst, [&](uint32_t lane) {
    const uint64_t offset = addresses[lane] - page;
    return sources[offset / Store::LINE_SIZE] + Store::line_offset(offset);
  });
  return true;
}

} // namespace

// Supported transaction sizes are powers of two that divide a cache line, so
// bounding a transfer by its transaction also bounds it by its cache line.
static_assert(L1VectorCache::LINE_SIZE % kMaxMemoryTransactionBytes == 0);

L1VectorCache::L1VectorCache(L2Cache *l2, MemoryTransactionPolicy transactions)
    : l2_(l2), transactions_(transactions),
      registered_domain_(l2_ ? l2_->coherence_domain() : nullptr),
      coherence_epoch_(registered_domain_ ? registered_domain_->current_epoch() : 0) {
  if (registered_domain_) {
    registered_domain_->register_l1_vector_cache(this);
  }
}

L1VectorCache::~L1VectorCache() {
  if (registered_domain_) {
    registered_domain_->unregister_l1_vector_cache(this);
  }
}

void L1VectorCache::set_l2(L2Cache *l2) {
  std::shared_ptr<DeviceCacheCoherence> next_domain = l2 ? l2->coherence_domain() : nullptr;
  if (next_domain != registered_domain_) {
    if (next_domain) {
      next_domain->register_l1_vector_cache(this);
    }
    if (registered_domain_) {
      registered_domain_->unregister_l1_vector_cache(this);
    }
  }
  std::lock_guard lock(maintenance_mutex_);
  invalidate_all_lines();
  l2_ = l2;
  registered_domain_ = std::move(next_domain);
  coherence_epoch_ = registered_domain_ ? registered_domain_->current_epoch() : 0;
}

void L1VectorCache::set_gpu_vm(GpuVm *gpu_vm) {
  auto l1_access = DeviceCacheCoherence::acquire_l1_exclusive(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  invalidate_all_lines();
  gpu_vm_ = gpu_vm;
  mtype_cache_.clear();
}

VmAccessOutcome L1VectorCache::load_translated_local(const GpuVmAccess &access, uint64_t address,
                                                     std::span<uint8_t> bytes,
                                                     Mtype instruction_mtype, bool non_temporal,
                                                     bool request_l1_bypass) {
  const uint32_t offset = CacheStore::line_offset(address);
  if (l2_ == nullptr || registered_domain_ == nullptr || bytes.empty() ||
      bytes.size() > LINE_SIZE - offset || access.info().legacy_cache_compatible ||
      !access.supports_translated_local_cache() || access.cache_identity() == 0) {
    return VmAccessOutcome::Malformed;
  }

  statistics_.request(bytes.size());
  MemoryIngressAdmission transport = access.admit_pt_rewalk();
  if (transport.outcome != VmAccessOutcome::Complete) {
    return transport.outcome;
  }

  // Fabric maintenance takes this domain exclusively through its backing
  // effect. The access lease also orders an HDP flush or local VRAM write with
  // a clean hit, without keeping a VM registry lock across a backing read.
  auto domain_access = registered_domain_->acquire_local_cache_access();
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  if (gpu_vm_ == nullptr) {
    return VmAccessOutcome::Malformed;
  }
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  const uint64_t line_address = CacheStore::line_address(address);
  const auto selected =
      query_translated_local_line(access, line_address, LINE_SIZE, instruction_mtype);
  if (!selected) {
    return VmAccessOutcome::Unavailable;
  }
  const VmAccessAdmission admission =
      access.admit_access(line_address, LINE_SIZE, VmAccessKind::Read, false);
  if (!admission) {
    return admission.outcome;
  }
  const uint64_t identity = access.cache_identity();
  const uint64_t backing_epoch = registered_domain_->current_local_backing_epoch();
  const uint64_t line_epoch =
      registered_domain_->current_local_line_epoch(selected->backing_address);
  const bool use_l1 = admission.cacheable && !non_temporal && !request_l1_bypass &&
                      selected->effective_type != Mtype::NT;
  const simdojo::CacheTag *resident = cache_.peek(address, 0, identity);
  if (resident != nullptr &&
      (!use_l1 ||
       !translated_local_tag_matches(*resident, *selected, identity, backing_epoch, line_epoch) ||
       resident->admission_generation != admission.generation)) {
    cache_.invalidate(address, 0, identity);
    resident = nullptr;
  }
  if (resident != nullptr && CacheStore::bytes_valid(*resident, offset, bytes.size())) {
    auto current = gpu_vm_->try_acquire_current_namespace(access.cache_namespace().address_space,
                                                          access.cache_namespace());
    if (!current) {
      return VmAccessOutcome::Unavailable;
    }
    statistics_.hit();
    cache_.lookup(address, nullptr, 0, identity);
    cache_.read_line(address, bytes.data(), offset, bytes.size(), 0, identity);
    return VmAccessOutcome::Complete;
  }

  if (!use_l1) {
    statistics_.bypass();
    return l2_->read_translated_local(access, address, bytes, instruction_mtype, domain_access);
  }
  statistics_.miss();

  std::array<uint8_t, LINE_SIZE> line_bytes{};
  const VmAccessOutcome outcome = l2_->read_translated_local(
      access, line_address, std::span<uint8_t>(line_bytes), instruction_mtype, domain_access);
  if (outcome != VmAccessOutcome::Complete) {
    return outcome;
  }
  const auto rewalked =
      query_translated_local_line(access, line_address, LINE_SIZE, instruction_mtype);
  if (!rewalked || rewalked->backing_address != selected->backing_address ||
      rewalked->mapping_attributes != selected->mapping_attributes ||
      registered_domain_->current_local_backing_epoch() != backing_epoch ||
      registered_domain_->current_local_line_epoch(selected->backing_address) != line_epoch) {
    return VmAccessOutcome::Unavailable;
  }
  auto current = gpu_vm_->try_acquire_current_namespace(access.cache_namespace().address_space,
                                                        access.cache_namespace());
  if (!current) {
    return VmAccessOutcome::Unavailable;
  }
  const CacheStore::Allocation allocated =
      cache_.allocate_clean_victim_with_data(line_address, 0, nullptr, nullptr, identity);
  if (allocated.tag != nullptr) {
    allocated.tag->cache_identity = identity;
    allocated.tag->admission_generation = admission.generation;
    allocated.tag->backing_address = selected->backing_address;
    allocated.tag->mapping_attributes = selected->mapping_attributes;
    allocated.tag->local_backing_epoch = backing_epoch;
    allocated.tag->local_line_epoch = line_epoch;
    allocated.tag->coherence = simdojo::CoherenceState::EXCLUSIVE;
    cache_.fill_line(line_address, line_bytes.data(), 0, identity);
    registered_domain_->mark_translated_local_cache_used();
  }
  std::memcpy(bytes.data(), line_bytes.data() + offset, bytes.size());
  return VmAccessOutcome::Complete;
}

bool L1VectorCache::try_read_peer_cached(uint64_t addr, std::span<uint8_t> dst, uint32_t vmid,
                                         uint64_t admission_generation, uint64_t cache_identity) {
  const uint32_t offset = CacheStore::line_offset(addr);
  if (dst.empty() || dst.size() > LINE_SIZE - offset ||
      (vmid == 0 ? (admission_generation != 0 || cache_identity != 0)
                 : (admission_generation == 0 || cache_identity == 0))) {
    return false;
  }

  statistics_.request(dst.size());

  auto l1_access = DeviceCacheCoherence::try_acquire_l1_access(registered_domain_.get());
  if (registered_domain_ && !l1_access.owns_lock()) {
    statistics_.peer_probe_unavailable();
    return false;
  }
  std::unique_lock lock(maintenance_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    statistics_.peer_probe_unavailable();
    return false;
  }
  if (l2_ == nullptr) {
    statistics_.peer_probe_unavailable();
    return false;
  }
  synchronize_epoch();
  const simdojo::CacheTag *tag = cache_.peek(addr, vmid);
  if (tag == nullptr || tag->admission_generation != admission_generation ||
      tag->cache_identity != cache_identity ||
      !CacheStore::bytes_valid(*tag, offset, static_cast<uint32_t>(dst.size()))) {
    statistics_.miss();
    return false;
  }
  statistics_.hit();
  cache_.read_line(addr, dst.data(), offset, static_cast<uint32_t>(dst.size()), vmid);
  return true;
}

bool L1VectorCache::try_fill_peer_cached(uint64_t addr, std::span<const uint8_t> src, uint32_t vmid,
                                         uint64_t admission_generation, uint64_t cache_identity) {
  const uint32_t offset = CacheStore::line_offset(addr);
  if (src.empty() || src.size() > LINE_SIZE - offset ||
      (vmid == 0 ? (admission_generation != 0 || cache_identity != 0)
                 : (admission_generation == 0 || cache_identity == 0))) {
    return false;
  }

  auto l1_access = DeviceCacheCoherence::try_acquire_l1_access(registered_domain_.get());
  if (registered_domain_ && !l1_access.owns_lock()) {
    return false;
  }
  std::unique_lock lock(maintenance_mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    return false;
  }
  if (l2_ == nullptr) {
    return false;
  }
  synchronize_epoch();
  const simdojo::CacheTag *resident = cache_.peek(addr, vmid);
  if (resident != nullptr && resident->dirty) {
    return false;
  }
  if (resident != nullptr && (resident->admission_generation != admission_generation ||
                              resident->cache_identity != cache_identity)) {
    cache_.invalidate(addr, vmid);
    resident = nullptr;
  }
  if (resident == nullptr) {
    const CacheStore::Allocation allocated = cache_.allocate_clean_victim_with_data(addr, vmid);
    if (allocated.tag == nullptr) {
      return false;
    }
    allocated.tag->admission_generation = admission_generation;
    allocated.tag->cache_identity = cache_identity;
    CacheStore::clear_valid_bytes(*allocated.tag);
  }
  cache_.write_line(addr, src.data(), offset, static_cast<uint32_t>(src.size()), vmid);
  return true;
}

uint64_t L1VectorCache::current_cache_identity(uint32_t vmid) const {
  if (vmid == 0 || gpu_vm_ == nullptr) {
    return 0;
  }
  return gpu_vm_->with_vmid_snapshot(vmid, [](const GpuVmAccess *access) {
    return access != nullptr && access->is_current() ? access->cache_identity() : uint64_t{0};
  });
}

bool L1VectorCache::has_unidentified_overlap(std::span<const DeviceCacheAliasScope> aliases) {
  bool ambiguous = false;
  cache_.for_each_valid_line([&](const simdojo::CacheTag &tag, uint64_t address, const uint8_t *) {
    if (tag.vmid == 0 || (tag.cache_identity != 0 && tag.admission_generation != 0)) {
      return;
    }
    ambiguous |= std::ranges::any_of(aliases, [&](const DeviceCacheAliasScope &alias) {
      return alias.domain.coherence.get() == registered_domain_.get() && alias.vmid == tag.vmid &&
             address >= alias.address && address - alias.address < alias.size;
    });
  });
  return ambiguous;
}

void L1VectorCache::invalidate_selected_lines(std::span<const DeviceCacheAliasScope> aliases) {
  cache_.for_each_valid_line([&](simdojo::CacheTag &tag, uint64_t address, uint8_t *) {
    if (!std::ranges::any_of(aliases, [&](const DeviceCacheAliasScope &alias) {
          return alias.domain.coherence.get() == registered_domain_.get() &&
                 alias.vmid == tag.vmid && alias.admission_generation == tag.admission_generation &&
                 alias.cache_identity == tag.cache_identity && address >= alias.address &&
                 address - alias.address < alias.size;
        })) {
      return;
    }
    assert(!tag.dirty && "L1 V$ is write-through; lines should never be dirty");
    cache_.invalidate(address, tag.vmid, tag.address_space_identity);
  });
}

VmAccessAdmission L1VectorCache::admit_access(uint64_t addr, uint32_t size, uint32_t vmid,
                                              VmAccessKind kind, bool report_fault) const {
  if (vmid == 0 || gpu_vm_ == nullptr) {
    return {};
  }
  return gpu_vm_->with_vmid_snapshot(vmid, [&](const GpuVmAccess *access) {
    return access ? access->admit_access(addr, size, kind, report_fault)
                  : VmAccessAdmission{.outcome = VmAccessOutcome::Faulted};
  });
}

VmAccessOutcome L1VectorCache::ensure_line(uint64_t addr, uint32_t vmid,
                                           uint64_t admission_generation, bool fetch_on_miss,
                                           const VmLocalGrantView *local,
                                           CacheStore::Allocation *ensured,
                                           const GpuVmAccess *borrowed) {
  const uint64_t line_addr = CacheStore::line_address(addr);
  const uint64_t cache_identity = local ? local->identity() : current_cache_identity(vmid);
  const auto still_admitted = [&] {
    if (local && local->covers(line_addr, LINE_SIZE)) {
      return true;
    }
    const auto current = admit_access(line_addr, LINE_SIZE, vmid, VmAccessKind::Read, false);
    return current && current.cacheable && current.generation == admission_generation &&
           current_cache_identity(vmid) == cache_identity;
  };
  CacheStore::Allocation resident = cache_.lookup_with_data(addr, vmid);
  if (resident.tag) {
    if (resident.tag->admission_generation != admission_generation ||
        resident.tag->cache_identity != cache_identity) {
      assert(!resident.tag->dirty && "L1 V$ is write-through; lines should never be dirty");
      cache_.invalidate(addr, vmid);
      resident = {};
    }
  }
  if (resident.tag != nullptr) {
    if (!fetch_on_miss || CacheStore::bytes_valid(*resident.tag, 0, LINE_SIZE)) {
      if (ensured) {
        *ensured = resident;
      }
      return VmAccessOutcome::Complete;
    }

    uint8_t line_buf[LINE_SIZE];
    const VmAccessOutcome outcome = l2_->fetch_line(line_addr, line_buf, vmid, local, borrowed);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    if (!still_admitted()) {
      cache_.invalidate(addr, vmid);
      return VmAccessOutcome::Unavailable;
    }
    cache_.fill_missing_bytes(addr, line_buf, vmid);
    if (ensured) {
      *ensured = resident;
    }
    return VmAccessOutcome::Complete;
  }

  simdojo::CacheTag evicted;
  const auto allocation = cache_.allocate_with_data(addr, vmid, &evicted);
  allocation.tag->admission_generation = admission_generation;
  allocation.tag->cache_identity = cache_identity;
  assert(!evicted.dirty && "L1 V$ is write-through; lines should never be dirty");

  // A store supplies only its architectural byte range. Keep all other bytes
  // absent so the store never speculatively reads backing memory.
  if (!fetch_on_miss) {
    CacheStore::clear_valid_bytes(*allocation.tag);
    if (ensured) {
      *ensured = allocation;
    }
    return VmAccessOutcome::Complete;
  }

  const VmAccessOutcome outcome =
      l2_->fetch_line(line_addr, allocation.data, vmid, local, borrowed);
  if (outcome != VmAccessOutcome::Complete) {
    cache_.invalidate(addr, vmid);
    return outcome;
  }
  if (!still_admitted()) {
    cache_.invalidate(addr, vmid);
    return VmAccessOutcome::Unavailable;
  }
  if (ensured) {
    *ensured = allocation;
  }
  return VmAccessOutcome::Complete;
}

void L1VectorCache::cache_partial_bytes(uint64_t addr, const uint8_t *src, uint32_t size,
                                        uint32_t vmid, uint64_t admission_generation,
                                        uint64_t cache_identity) {
  const VmAccessAdmission current =
      admit_access(CacheStore::line_address(addr), LINE_SIZE, vmid, VmAccessKind::Read,
                   /*report_fault=*/false);
  if (!current || !current.cacheable || current.generation != admission_generation ||
      current_cache_identity(vmid) != cache_identity) {
    return;
  }
  simdojo::CacheTag *tag = nullptr;
  if (cache_.lookup(addr, &tag, vmid) && (tag->admission_generation != admission_generation ||
                                          tag->cache_identity != cache_identity)) {
    assert(!tag->dirty && "L1 V$ is write-through; lines should never be dirty");
    cache_.invalidate(addr, vmid);
    tag = nullptr;
  }
  if (tag == nullptr) {
    simdojo::CacheTag evicted;
    tag = cache_.allocate(addr, vmid, &evicted, nullptr);
    assert(!evicted.dirty && "L1 V$ is write-through; lines should never be dirty");
    tag->admission_generation = admission_generation;
    tag->cache_identity = cache_identity;
    CacheStore::clear_valid_bytes(*tag);
  }
  cache_.write_line(addr, src, CacheStore::line_offset(addr), size, vmid);
}

// Accessing a fully valid line leaves it MRU until another access changes the cache.
// load() retains the L1 lease and mutex, one VMID, and one policy snapshot throughout.
struct L1VectorCache::ReadRequest {
  RequestMtypeResolver mtypes;
  uint64_t address = UINT64_MAX;
  uint64_t generation = 0;
  const uint8_t *data = nullptr;
};

// Per-line CC invalidation is sufficient: the CP serializes dispatch N's cache
// management before dispatch N+1 begins execution, so no blanket invalidation
// at dispatch boundaries is needed.
VmAccessOutcome L1VectorCache::read_bytes(uint64_t addr, uint8_t *dst, uint32_t size,
                                          bool non_temporal, bool request_l1_bypass, uint32_t vmid,
                                          ReadRequest &request) {
  auto &mtypes = request.mtypes;
  statistics_.request(size);
  util::Logger::cp([&](auto &os) {
    const Mtype effective = mtypes.at(addr);
    static thread_local uint64_t mtype_counts[5] = {};
    static thread_local uint64_t total = 0;
    ++mtype_counts[static_cast<int>(effective)];
    ++total;
    if ((total & (total - 1)) == 0 && total >= 1024) {
      os << std::format("L1V_READ_MTYPE_STATS total={} UC={} CC={} RW={} WB={} NT={} "
                        "last: addr={:#x} inst={} eff={} vmid={}",
                        total, mtype_counts[0], mtype_counts[1], mtype_counts[2], mtype_counts[3],
                        mtype_counts[4], addr, static_cast<int>(mtypes.fallback()),
                        static_cast<int>(effective), vmid);
    }
  });

  // Recheck the grant before consuming resident bytes. A fill also needs
  // backing coverage and revalidation after reading L2. Only share the
  // request's VM snapshot with L2 when both caches route through the same VM.
  const auto read_local = [&](uint64_t ea, uint32_t chunk, uint8_t *out,
                              const VmLocalGrantView &grant) -> std::optional<VmAccessOutcome> {
    const uint32_t offset = CacheStore::line_offset(ea);
    const uint64_t line_addr = CacheStore::line_address(ea);
    request.address = UINT64_MAX;
    bool full = false;
    const auto *line = cache_.line_data_for_read_if(ea, vmid, 0, [&](const auto &tag) {
      full = CacheStore::bytes_valid(tag, 0, LINE_SIZE);
      return tag.cache_identity == grant.identity() &&
             tag.admission_generation == grant.generation() &&
             (full || CacheStore::bytes_valid(tag, offset, chunk)) &&
             grant.covers(line_addr, LINE_SIZE);
    });
    if (line) {
      if (full) {
        request.address = line_addr;
        request.generation = grant.generation();
        request.data = line;
      }
      statistics_.hit();
      std::memcpy(out, line + offset, chunk);
      return VmAccessOutcome::Complete;
    }
    if (!grant.covers(line_addr, LINE_SIZE)) {
      return std::nullopt;
    }
    const auto *borrowed = gpu_vm_ == l2_->gpu_vm_ ? mtypes.access() : nullptr;
    const bool can_fetch = borrowed && borrowed->is_current()
                               ? borrowed->query_access(line_addr, LINE_SIZE, VmAccessKind::Read) ==
                                     VmAccessOutcome::Complete
                               : l2_->can_fetch_range(line_addr, LINE_SIZE, vmid);
    if (!can_fetch) {
      return std::nullopt;
    }
    statistics_.miss();
    CacheStore::Allocation ensured;
    const auto outcome =
        ensure_line(ea, vmid, grant.generation(), true, &grant, &ensured, borrowed);
    if (outcome == VmAccessOutcome::Complete) {
      request.address = line_addr;
      request.generation = grant.generation();
      request.data = ensured.data;
      std::memcpy(out, ensured.data + offset, chunk);
    }
    return outcome;
  };

  const bool single = size != 0 && transactions_.chunk_size(addr, size) == size;
  if (single) {
    const uint64_t line_addr = CacheStore::line_address(addr);
    if (const auto *grant = mtypes.local_grant(line_addr, LINE_SIZE)) {
      const auto policy = mtypes.at(addr);
      if (policy == Mtype::UC || policy == Mtype::CC || non_temporal || request_l1_bypass) {
        // A live grant for the line admits this entire single-transaction
        // request. Only lend it to L2 when both caches use the same VM.
        if (grant->covers(line_addr, LINE_SIZE)) {
          statistics_.bypass();
          request.address = UINT64_MAX;
          cache_.invalidate(addr, vmid);
          if (gpu_vm_ == l2_->gpu_vm_)
            return l2_->read_impl(addr, dst, size, policy, vmid, grant, mtypes.access());
          return l2_->read(addr, dst, size, policy, vmid);
        }
      } else {
        if (request.address == line_addr && request.generation == grant->generation() &&
            grant->covers(line_addr, LINE_SIZE)) {
          statistics_.hit();
          const auto *source = request.data + CacheStore::line_offset(addr);
          if (size == sizeof(uint32_t)) {
            std::memcpy(dst, source, sizeof(uint32_t));
          } else {
            std::memcpy(dst, source, size);
          }
          return VmAccessOutcome::Complete;
        }
        if (const auto outcome = read_local(addr, size, dst, *grant)) {
          return *outcome;
        }
      }
    }
  }
  const VmAccessAdmission admission = admit_access(addr, size, vmid, VmAccessKind::Read);
  if (!admission) {
    return admission.outcome;
  }
  uint32_t copied = 0;
  while (copied < size) {
    const uint64_t ea = addr + copied;
    const uint32_t line_offset = CacheStore::line_offset(ea);
    const uint32_t chunk = transactions_.chunk_size(ea, size - copied);
    const Mtype chunk_mtype = mtypes.at(ea);
    const uint64_t line_addr = CacheStore::line_address(ea);
    const bool bypass =
        chunk_mtype == Mtype::UC || chunk_mtype == Mtype::CC || non_temporal || request_l1_bypass;
    // Ordered runs can span several transactions. Admit the complete range
    // first, then independently resolve policy and coverage for every chunk.
    if (!single && !bypass) {
      if (const auto *grant = mtypes.local_grant(line_addr, LINE_SIZE)) {
        if (const auto outcome = read_local(ea, chunk, dst + copied, *grant)) {
          if (*outcome != VmAccessOutcome::Complete) {
            return *outcome;
          }
          copied += chunk;
          continue;
        }
      }
    }

    // Ordinary reads can invalidate, replace or promote another line.
    request.address = UINT64_MAX;
    const VmAccessAdmission chunk_admission = admit_access(ea, chunk, vmid, VmAccessKind::Read);
    if (!chunk_admission) {
      return chunk_admission.outcome;
    }
    const VmAccessAdmission line_admission =
        admit_access(line_addr, LINE_SIZE, vmid, VmAccessKind::Read, false);
    const bool cache_line = line_admission && line_admission.cacheable &&
                            line_admission.generation == chunk_admission.generation;

    if (!cache_line || bypass) {
      statistics_.bypass();
      cache_.invalidate(ea, vmid);
      const VmAccessOutcome outcome = l2_->read(ea, dst + copied, chunk, chunk_mtype, vmid);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      copied += chunk;
      continue;
    }

    const auto resident = cache_.lookup_with_data(ea, vmid);
    if (resident.tag && resident.tag->admission_generation == chunk_admission.generation &&
        resident.tag->cache_identity == current_cache_identity(vmid) &&
        CacheStore::bytes_valid(*resident.tag, line_offset, chunk)) {
      statistics_.hit();
      std::memcpy(dst + copied, resident.data + line_offset, chunk);
      copied += chunk;
      continue;
    }

    statistics_.miss();
    if (!l2_->can_fetch_range(line_addr, LINE_SIZE, vmid)) {
      const uint64_t cache_identity = current_cache_identity(vmid);
      const VmAccessOutcome outcome = l2_->read(ea, dst + copied, chunk, chunk_mtype, vmid);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      cache_partial_bytes(ea, dst + copied, chunk, vmid, chunk_admission.generation,
                          cache_identity);
      copied += chunk;
      continue;
    }

    CacheStore::Allocation ensured;
    const VmAccessOutcome outcome =
        ensure_line(ea, vmid, chunk_admission.generation, true, nullptr, &ensured);
    if (outcome != VmAccessOutcome::Complete) {
      return outcome;
    }
    std::memcpy(dst + copied, ensured.data + line_offset, chunk);
    copied += chunk;
  }
  return VmAccessOutcome::Complete;
}

VmAccessOutcome L1VectorCache::write_bytes(uint64_t addr, const uint8_t *src, uint32_t size,
                                           bool non_temporal, uint32_t vmid,
                                           RequestMtypeResolver &mtypes) {
  const GpuVmAccess *access = GpuVmAccessBatchGuard::active() ? mtypes.access() : nullptr;
  const VmAccessAdmission admission = access && access->is_current()
                                          ? access->admit_access(addr, size, VmAccessKind::Write)
                                          : admit_access(addr, size, vmid, VmAccessKind::Write);
  if (!admission) {
    return admission.outcome;
  }
  util::Logger::vm([&](auto &os) {
    if (addr >= 0x4d00c00000ULL && addr < 0x4d00c00100ULL) {
      const Mtype effective = mtypes.at(addr);
      uint32_t val = 0;
      if (size >= 4) {
        std::memcpy(&val, src, 4);
      } else if (size >= 2) {
        std::memcpy(&val, src, size);
      } else {
        val = src[0];
      }
      static thread_local uint32_t tw = 0;
      if (++tw <= 20) {
        os << std::format("L1_WRITE @{:#x} size={} val={:#x} mtype={}", addr, size, val,
                          static_cast<int>(effective));
      }
    }
  });

  uint32_t copied = 0;
  while (copied < size) {
    const uint64_t ea = addr + copied;
    const uint32_t line_offset = CacheStore::line_offset(ea);
    const uint32_t chunk = transactions_.chunk_size(ea, size - copied);
    const Mtype chunk_mtype = mtypes.at(ea);
    // One isolated grant covers both the chunk and its cache line. The
    // architecture's write was counted above. A failed optional lookup still
    // uses the original fault reporting and partial-line policy.
    const uint64_t line_addr = CacheStore::line_address(ea);
    const VmLocalGrantView *local = mtypes.local_grant(line_addr, LINE_SIZE);
    const VmAccessAdmission chunk_admission =
        local ? VmAccessAdmission{.generation = local->generation()}
              : admit_access(ea, chunk, vmid, VmAccessKind::Write);
    if (!chunk_admission) {
      return chunk_admission.outcome;
    }
    const VmAccessAdmission line_admission =
        local ? chunk_admission
              : admit_access(line_addr, LINE_SIZE, vmid, VmAccessKind::Write, false);
    const bool cache_line = line_admission && line_admission.cacheable &&
                            line_admission.generation == chunk_admission.generation;

    if (!cache_line) {
      cache_.invalidate(ea, vmid);
      const VmAccessOutcome outcome = l2_->write(ea, src + copied, chunk, chunk_mtype, vmid);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      copied += chunk;
      continue;
    }

    if (chunk_mtype == Mtype::UC || non_temporal) {
      cache_.invalidate(ea, vmid);
      const VmAccessOutcome outcome = l2_->write(ea, src + copied, chunk, chunk_mtype, vmid);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
      copied += chunk;
      continue;
    }

    CacheStore::Allocation ensured;
    const VmAccessOutcome fill_outcome = ensure_line(ea, vmid, chunk_admission.generation,
                                                     /*fetch_on_miss=*/false, local, &ensured);
    if (fill_outcome != VmAccessOutcome::Complete) {
      return fill_outcome;
    }

    // Write through to L2 for all cacheable stores. This ensures partial writes
    // from different CUs sharing the same L2 are properly merged at byte
    // granularity via L2::write(), rather than full-line replacement via
    // writeback_line() during L1 eviction/flush.
    const VmAccessOutcome write_outcome =
        local ? l2_->write_from_l1(*local, ea, src + copied, chunk, chunk_mtype, vmid)
              : l2_->write(ea, src + copied, chunk, chunk_mtype, vmid);
    if (write_outcome != VmAccessOutcome::Complete) {
      return write_outcome;
    }

    // maintenance_mutex_ and the L1 access lease were held across the L2 write,
    // which never reaches this cache, so ensure_line()'s tag is still this
    // line's tag and still MRU. Looking it up again would return it.
    simdojo::CacheTag *const tag = ensured.tag;
    assert(tag != nullptr && "ensure_line must guarantee hit");
    const VmLocalGrantView *refreshed = local ? mtypes.local_grant(line_addr, LINE_SIZE) : nullptr;
    const VmAccessAdmission current =
        refreshed ? VmAccessAdmission{.generation = refreshed->generation()}
                  : admit_access(line_addr, LINE_SIZE, vmid, VmAccessKind::Write, false);
    if (!current || !current.cacheable || current.generation != chunk_admission.generation ||
        tag->cache_identity !=
            (access && refreshed ? refreshed->identity() : current_cache_identity(vmid))) {
      cache_.invalidate(ea, vmid);
      copied += chunk;
      continue;
    }

    CacheStore::write_line(ensured, src + copied, line_offset, chunk);

    // L1 line stays clean since L2 has the authoritative copy.
    tag->coherence = (chunk_mtype == Mtype::CC) ? simdojo::CoherenceState::SHARED
                                                : simdojo::CoherenceState::EXCLUSIVE;
    tag->dirty = false;
    copied += chunk;
  }
  return VmAccessOutcome::Complete;
}

// A reordered transaction owns one snapshot or publication at L2. Gather and
// scatter only its participating lanes, without accessing gaps or inactive bytes.
RJ_NOINLINE VmAccessOutcome L1VectorCache::read_reordered(const CoalescedLaneRun &run,
                                                          const uint64_t *addrs, uint8_t *dst,
                                                          uint32_t stride, bool non_temporal,
                                                          bool request_l1_bypass, uint32_t vmid,
                                                          ReadRequest &request) {
  assert(run.size <= LINE_SIZE);
  std::array<uint8_t, LINE_SIZE> bytes;
  const auto outcome = read_bytes(run.address, bytes.data(), run.size, non_temporal,
                                  request_l1_bypass, vmid, request);
  if (outcome != VmAccessOutcome::Complete) {
    return outcome;
  }
  scatter_lane_run(run.address, run.lane_mask, run.size, addrs, bytes.data(), stride, dst);
  return VmAccessOutcome::Complete;
}

RJ_NOINLINE VmAccessOutcome L1VectorCache::write_reordered(const CoalescedLaneRun &run,
                                                           const uint64_t *addrs,
                                                           const uint8_t *src, uint32_t stride,
                                                           bool non_temporal, uint32_t vmid,
                                                           RequestMtypeResolver &mtypes) {
  assert(run.size <= LINE_SIZE);
  std::array<uint8_t, LINE_SIZE> bytes;
  gather_lane_run(run.address, run.lane_mask, run.size, addrs, src, stride, bytes.data());
  return write_bytes(run.address, bytes.data(), run.size, non_temporal, vmid, mtypes);
}

// With the L1 lock held, unobserved bypasses of one granted L2 line can
// all read the same snapshot. Every request invalidates the same L1 way
// and promotes the same L2 way, without accessing backing memory.
RJ_NOINLINE bool L1VectorCache::try_gather_bypassed_line(const uint64_t *addrs, uint64_t mask,
                                                         uint32_t stride, uint8_t *dst,
                                                         uint32_t vmid,
                                                         RequestMtypeResolver &mtypes) {
  static_assert(LINE_SIZE == L2Cache::LINE_SIZE);
  if (statistics_.observes_uncached_reads() || !l2_ || gpu_vm_ != l2_->gpu_vm_) {
    return false;
  }
  const uint64_t line = CacheStore::line_address(addrs[std::countr_zero(mask)]);
  for (uint64_t lanes = mask; lanes; lanes &= lanes - 1) {
    if (addrs[std::countr_zero(lanes)] - line > LINE_SIZE - stride) {
      return false;
    }
  }
  std::array<uint8_t, LINE_SIZE> bytes;
  if (!l2_->try_read_local_resident(line, bytes.data(), vmid, mtypes)) {
    return false;
  }
  cache_.invalidate(line, vmid);
  gather_cached_lanes(mask, stride, dst,
                      [&](uint32_t lane) { return bytes.data() + (addrs[lane] - line); });
  return true;
}

VmAccessOutcome L1VectorCache::load(const uint64_t *addrs, uint64_t lane_mask, uint32_t elem_size,
                                    uint32_t num_elems, uint8_t *dst, Mtype mtype,
                                    bool non_temporal, bool request_l1_bypass, uint32_t wf_size,
                                    uint32_t vmid, uint32_t addr_stride, uint32_t addr_base_offset,
                                    std::span<const uint64_t> element_lane_masks,
                                    uint32_t swizzle_unit) {
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  ReadRequest request{{gpu_vm_, vmid, mtype_cache_, mtype}};
  uint32_t stride = num_elems * elem_size;
  // Scratch and buffer swizzling: consecutive units of a lane sit
  // addr_stride bytes apart. Addresses are materialized per element, so this honours
  // per-element lane validity: an element a lane is not valid for is skipped
  // rather than strided over. With no element masks this walks exactly the
  // lanes and bytes the uniform path would. addr_base_offset identifies the
  // low bits added after swizzling so they do not move the logical swizzle-unit boundary.
  if (addr_stride != 0) {
    assert((swizzle_unit == 4 || swizzle_unit == 16) && addr_base_offset < swizzle_unit);
    const uint32_t astride = addr_stride;
    for (uint32_t elem = 0; elem < num_elems; ++elem) {
      uint64_t mask =
          element_lane_masks.empty() ? lane_mask : (element_lane_masks[elem] & lane_mask);
      while (mask) {
        const uint32_t lane = std::countr_zero(mask);
        mask &= mask - 1;
        const uint64_t base = addrs[lane];
        const uint32_t first_byte_in_unit =
            static_cast<uint32_t>((base - addr_base_offset) % swizzle_unit);
        uint32_t copied = elem * elem_size;
        const uint32_t elem_end = copied + elem_size;
        while (copied < elem_end) {
          const uint32_t logical_byte = first_byte_in_unit + copied;
          const uint32_t byte_in_unit = logical_byte % swizzle_unit;
          const uint32_t chunk = std::min(elem_end - copied, swizzle_unit - byte_in_unit);
          const uint64_t ea =
              base - first_byte_in_unit + logical_byte / swizzle_unit * astride + byte_in_unit;
          const VmAccessOutcome outcome =
              read_bytes(ea, dst + lane * stride + copied, chunk, non_temporal, request_l1_bypass,
                         vmid, request);
          if (outcome != VmAccessOutcome::Complete) {
            return outcome;
          }
          copied += chunk;
        }
      }
    }
    return VmAccessOutcome::Complete;
  }
  assert(element_lane_masks.empty() || element_lane_masks.size() == num_elems);
  const uint64_t full_lane_mask = fully_valid_lane_mask(element_lane_masks, lane_mask);
  // Keep the contiguous path for regular waves. Scattered cache hits need
  // individual coalesced requests only when their accounting is observed.
  if (lane_mask && lane_mask == full_lane_mask && (stride == 4 || stride == 8 || stride == 16) &&
      request.mtypes.access() && !statistics_.observes_cached_reads() &&
      !util::Logger::runtime_enabled()) {
    const uint32_t first = std::countr_zero(lane_mask);
    const uint32_t last = 63 - std::countl_zero(lane_mask);
    if (addrs[last] - addrs[first] != (last - first) * stride &&
        (addrs[first] ^ addrs[last]) < IdentityAddressSpaceTranslator::kPageSize) {
      const bool hit =
          request_l1_bypass || non_temporal
              ? try_gather_bypassed_line(addrs, lane_mask, stride, dst, vmid, request.mtypes)
              : try_resident_gather(cache_, request.mtypes, addrs, lane_mask, stride, dst, vmid);
      if (hit) {
        return VmAccessOutcome::Complete;
      }
    }
  }
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  for_each_coalesced_lane_run(
      addrs, full_lane_mask, wf_size, stride, transactions_,
      [this, dst, addrs, stride, non_temporal, request_l1_bypass, vmid, &request,
       &outcome](const CoalescedLaneRun &run) {
        outcome = run.lane_ordered
                      ? read_bytes(run.address, dst + run.first_lane * stride, run.size,
                                   non_temporal, request_l1_bypass, vmid, request)
                      : read_reordered(run, addrs, dst, stride, non_temporal, request_l1_bypass,
                                       vmid, request);
        return outcome == VmAccessOutcome::Complete;
      });
  if (outcome != VmAccessOutcome::Complete || full_lane_mask == lane_mask) {
    return outcome;
  }
  for (uint32_t elem = 0; elem < num_elems; ++elem) {
    uint64_t mask = element_lane_masks[elem] & lane_mask & ~full_lane_mask;
    while (mask) {
      const uint32_t lane = std::countr_zero(mask);
      mask &= ~(uint64_t{1} << lane);
      outcome = read_bytes(addrs[lane] + static_cast<uint64_t>(elem) * elem_size,
                           dst + lane * stride + elem * elem_size, elem_size, non_temporal,
                           request_l1_bypass, vmid, request);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
  }
  return outcome;
}

// Keep bounded descriptor storage and swizzled-loop live ranges out of plain stores.
RJ_NOINLINE VmAccessOutcome L1VectorCache::store_swizzled(
    const uint64_t *addrs, uint64_t lane_mask, uint32_t elem_size, uint32_t num_elems,
    const uint8_t *src, Mtype mtype, bool non_temporal, uint32_t vmid, uint32_t addr_stride,
    uint32_t addr_base_offset, std::span<const uint64_t> element_lane_masks, uint32_t swizzle_unit,
    bool allow_private_batch, RequestMtypeResolver &mtypes) {
  const uint32_t stride = num_elems * elem_size;
  assert((swizzle_unit == 4 || swizzle_unit == 16) && addr_base_offset < swizzle_unit);
  const uint32_t astride = addr_stride;
  const bool batch_dwords =
      allow_private_batch && elem_size == sizeof(uint32_t) && (addr_base_offset & 3) == 0;
  uint64_t refused_page = UINT64_MAX;
  for (uint32_t elem = 0; elem < num_elems; ++elem) {
    uint64_t mask = element_lane_masks.empty() ? lane_mask : (element_lane_masks[elem] & lane_mask);
    store_l2_writes_ += std::popcount(mask);
    uint64_t attempted_line = UINT64_MAX;
    while (mask) {
      const uint32_t lane = std::countr_zero(mask);
      mask &= mask - 1;
      const uint64_t base = addrs[lane];
      const uint32_t first_byte_in_unit =
          static_cast<uint32_t>((base - addr_base_offset) % swizzle_unit);
      uint32_t copied = elem * elem_size;
      const uint32_t elem_end = copied + elem_size;
      while (copied < elem_end) {
        const uint32_t logical_byte = first_byte_in_unit + copied;
        const uint32_t byte_in_unit = logical_byte % swizzle_unit;
        const uint32_t chunk = std::min(elem_end - copied, swizzle_unit - byte_in_unit);
        const uint64_t ea =
            base - first_byte_in_unit + logical_byte / swizzle_unit * astride + byte_in_unit;
        const VmAccessOutcome outcome =
            write_bytes(ea, src + lane * stride + copied, chunk, non_temporal, vmid, mtypes);
        if (outcome != VmAccessOutcome::Complete) {
          return outcome;
        }
        copied += chunk;
        // Keep the first request ordinary. It owns all existing allocation,
        // dirty-prefix and fault behavior and warms the copied policy hint.
        const uint64_t line = ea >> LINE_SIZE_BITS;
        if (!batch_dwords || chunk != sizeof(uint32_t) || (ea & 3) || !mask ||
            attempted_line == line || refused_page == (ea >> 12)) {
          continue;
        }
        attempted_line = line;
        const auto policy = mtypes.cached_private_ram_mtype(ea);
        if (!policy) {
          // False is always safe to retain for this instruction; never refresh
          // a policy or call an unknown translator just to attempt batching.
          refused_page = ea >> 12;
          continue;
        }
        const auto *resident = cache_.peek(ea, vmid);
        const VmAccessAdmission admission =
            admit_access(ea, sizeof(uint32_t), vmid, VmAccessKind::Write,
                         /*report_fault=*/false);
        if (!admission || !admission.cacheable ||
            (resident && (resident->admission_generation != admission.generation ||
                          resident->cache_identity != current_cache_identity(vmid)))) {
          continue;
        }
        if (*policy == Mtype::UC || non_temporal) {
          if (resident) {
            continue;
          }
        } else if (!resident || resident->dirty) {
          continue;
        }
        std::array<VmRamDwordStore, VmRamDwordStore::kMaxBatch> stores;
        size_t count = 0;
        uint64_t remaining = mask;
        while (remaining && count < stores.size()) {
          const uint32_t next_lane = std::countr_zero(remaining);
          const uint64_t next_base = addrs[next_lane];
          const uint32_t first_byte =
              static_cast<uint32_t>((next_base - addr_base_offset) % swizzle_unit);
          const uint32_t logical = first_byte + elem * elem_size;
          const uint64_t address =
              next_base - first_byte + logical / swizzle_unit * astride + logical % swizzle_unit;
          if ((next_base & 3) || (address >> LINE_SIZE_BITS) != line) {
            break;
          }
          stores[count++] = {address, src + next_lane * stride + elem * elem_size};
          remaining &= remaining - 1;
        }
        const std::span<const VmRamDwordStore> group(stores.data(), count);
        if (count < 2) {
          continue;
        }
        if (!l2_->try_write_private_dwords(group, mtype, *policy, vmid)) {
          // A refusal grants no access and changes no guest state. Retaining it
          // only selects ordinary requests for later elements on this page.
          refused_page = ea >> 12;
          continue;
        }
        if (*policy != Mtype::UC && !non_temporal) {
          // The L1 lock excludes replacement between these same-line
          // stores. Preserve every admission and rebind check.
          const auto *access = GpuVmAccessBatchGuard::active() ? mtypes.access() : nullptr;
          const auto identity = [&] {
            return access && access->is_current() ? access->cache_identity()
                                                  : current_cache_identity(vmid);
          };
          CacheStore::Allocation target{};
          for (const auto &store : group) {
            const VmAccessAdmission store_admission =
                access && access->is_current()
                    ? access->admit_access(store.address, sizeof(uint32_t), VmAccessKind::Write,
                                           /*report_fault=*/false)
                    : admit_access(store.address, sizeof(uint32_t), vmid, VmAccessKind::Write,
                                   /*report_fault=*/false);
            if (store_admission && store_admission.cacheable && !target.tag) {
              target = cache_.lookup_with_data(store.address, vmid);
            }
            if (!store_admission || !store_admission.cacheable || !target.tag ||
                target.tag->admission_generation != store_admission.generation ||
                target.tag->cache_identity != identity()) {
              cache_.invalidate(store.address, vmid);
              target = {};
              continue;
            }
            CacheStore::write_line(target, store.source, CacheStore::line_offset(store.address),
                                   sizeof(uint32_t));
            target.tag->coherence = *policy == Mtype::CC ? simdojo::CoherenceState::SHARED
                                                         : simdojo::CoherenceState::EXCLUSIVE;
          }
        }
        mask = remaining;
      }
    }
  }
  return VmAccessOutcome::Complete;
}

VmAccessOutcome L1VectorCache::store(const uint64_t *addrs, uint64_t lane_mask, uint32_t elem_size,
                                     uint32_t num_elems, const uint8_t *src, Mtype mtype,
                                     bool non_temporal, uint32_t wf_size, uint32_t vmid,
                                     uint32_t addr_stride, uint32_t addr_base_offset,
                                     std::span<const uint64_t> element_lane_masks,
                                     uint32_t swizzle_unit, bool allow_private_batch) {
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  RequestMtypeResolver mtypes(gpu_vm_, vmid, mtype_cache_, mtype);
  uint32_t stride = num_elems * elem_size;
  const uint32_t active_lanes = std::popcount(lane_mask);
  ++store_count_;
  if (active_lanes > 0) {
    ++store_active_count_;
  }
  // Scratch and buffer swizzling: consecutive units of a lane sit
  // addr_stride bytes apart. Addresses are materialized per element, so this honours
  // per-element lane validity: an element a lane is not valid for is skipped
  // rather than strided over. With no element masks this walks exactly the
  // lanes and bytes the uniform path would. addr_base_offset identifies the
  // low bits added after swizzling so they do not move the logical swizzle-unit boundary.
  if (addr_stride != 0) {
    return store_swizzled(addrs, lane_mask, elem_size, num_elems, src, mtype, non_temporal, vmid,
                          addr_stride, addr_base_offset, element_lane_masks, swizzle_unit,
                          allow_private_batch, mtypes);
  }
  assert(element_lane_masks.empty() || element_lane_masks.size() == num_elems);
  const uint64_t full_lane_mask = fully_valid_lane_mask(element_lane_masks, lane_mask);
  VmAccessOutcome outcome = VmAccessOutcome::Complete;
  for_each_coalesced_lane_run(
      addrs, full_lane_mask, wf_size, stride, transactions_,
      [this, src, addrs, stride, non_temporal, vmid, &mtypes,
       &outcome](const CoalescedLaneRun &run) {
        ++store_l2_writes_;
        outcome = run.lane_ordered
                      ? write_bytes(run.address, src + run.first_lane * stride, run.size,
                                    non_temporal, vmid, mtypes)
                      : write_reordered(run, addrs, src, stride, non_temporal, vmid, mtypes);
        return outcome == VmAccessOutcome::Complete;
      });
  if (outcome != VmAccessOutcome::Complete || full_lane_mask == lane_mask) {
    return outcome;
  }
  for (uint32_t elem = 0; elem < num_elems; ++elem) {
    uint64_t mask = element_lane_masks[elem] & lane_mask & ~full_lane_mask;
    store_l2_writes_ += std::popcount(mask);
    while (mask) {
      const uint32_t lane = std::countr_zero(mask);
      mask &= ~(uint64_t{1} << lane);
      outcome = write_bytes(addrs[lane] + static_cast<uint64_t>(elem) * elem_size,
                            src + lane * stride + elem * elem_size, elem_size, non_temporal, vmid,
                            mtypes);
      if (outcome != VmAccessOutcome::Complete) {
        return outcome;
      }
    }
  }
  return outcome;
}

void L1VectorCache::invalidate(uint64_t addr, uint32_t vmid) {
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  cache_.invalidate(addr, vmid);
}

void L1VectorCache::invalidate_all() {
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  invalidate_all_lines();
}

void L1VectorCache::flush_all() {
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  invalidate_all_lines();
}

void L1VectorCache::invalidate_for_completion(uint32_t vmid, uint64_t cache_identity) {
  assert(vmid != 0 && cache_identity != 0);
  auto l1_access = DeviceCacheCoherence::acquire_l1_access(registered_domain_.get());
  std::lock_guard lock(maintenance_mutex_);
  synchronize_epoch();
  cache_.for_each_valid_line([&](simdojo::CacheTag &tag, uint64_t address, uint8_t *) {
    if (!cache_tag_matches_completion_access(tag, vmid, cache_identity)) {
      return;
    }
    assert(!tag.dirty && "L1 V$ is write-through; lines should never be dirty");
    cache_.invalidate(address, tag.vmid, tag.address_space_identity);
  });
}

void L1VectorCache::invalidate_all_lines() { cache_.invalidate_all(); }

void L1VectorCache::synchronize_epoch() {
  assert(l2_ != nullptr && "L1 vector cache requires an L2 cache");
  const uint64_t current_epoch = l2_->coherence_domain()->current_epoch();
  if (coherence_epoch_ == current_epoch) {
    return;
  }
  invalidate_all_lines();
  coherence_epoch_ = current_epoch;
}

} // namespace amdgpu
} // namespace rocjitsu
