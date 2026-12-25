// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/legacy_address_space.h"

#include "rocjitsu/base/procmap_query.h"
#include "rocjitsu/kmd/linux/private_kfd_fd.h"

namespace rocjitsu::amdgpu {

bool LegacyAddressSpace::local_ingress_mapped(
    std::span<const MemoryIngressSpan> spans, uint64_t begin, uint64_t end, uint32_t vmid,
    const std::shared_ptr<util::DistributedSharedMutex> &expected,
    const std::shared_ptr<LegacyPageTableCacheState> &policies) const {
  // The general lookup drops its page-table lease around allocator metadata queries.
  if constexpr (kCheckAsanBacking) {
    return false;
  }
  // Cached coverage identifies mapped GPU pages. Only the driver owns stable
  // write permissions. Application pages need a fresh check on each ingress.
  auto &cache = thread_pte_caches();
  auto &runs = cache.coverage_runs;
  const bool writing =
      std::ranges::any_of(spans, [](const auto &s) { return s.access != VmAccessKind::Read; });
  // A contiguous application mapping still needs a fresh kernel permission
  // query for each ingress. Only reuse its numeric GPU-to-host offset.
  const auto admitted = [&](const PteCacheSet::Coverage &run) {
    if (!writing || run.driver_owned) {
      return true;
    }
    if (!run.host_begin) {
      return false;
    }
    const auto mapping = rocjitsu::host_mapping_lock().lock_shared();
    const auto host = run.host_begin + (begin - run.begin);
    uintptr_t vma_end = 0;
    return host_page_writability(reinterpret_cast<const uint8_t *>(host), &vma_end) ==
               PageWritability::Writable &&
           vma_end >= host && end - begin <= vma_end - host &&
           policies->generation() == run.generation;
  };
  const auto generation = policies->generation();
  for (const auto &run : runs) {
    if (run.memory == instance_id_ && run.vmid == vmid && run.policies == policies &&
        run.generation == generation && run.begin <= begin && end <= run.end && admitted(run)) {
      cache.current_coverage = static_cast<unsigned>(&run - runs.data());
      return true;
    }
  }

  // L2 can probe coverage with maintenance and set locks held. A request
  // writer may be waiting for maintenance. Leave a cold probe to ordinary
  // translation if we cannot pin this registration immediately.
  if (!expected) {
    return false;
  }
  auto request = borrow_page_table_request(vmid, *expected, /*try_only=*/true);
  if (!request.owns_lock()) {
    return false;
  }
  std::shared_lock page_table_lock(*request.page_table_mutex_);
  // A replacement registration can share the request mutex but provide
  // different copied-policy state. Only publish coverage under its actual epoch.
  if (request.policies_ == policies.get()) {
    const uint64_t first = begin >> PAGE_SHIFT;
    // Keep nearby pages for sequential probes without a long speculative
    // PTE walk on every miss. Wide spans still get the full coverage budget.
    const uint64_t max_pages = first == ((end - 1) >> PAGE_SHIFT) ? 8 : 128;
    uint64_t page = first;
    bool driver_owned = true;
    uintptr_t host_begin = 0;
    for (; page - first < max_pages && page < (UINT64_MAX >> PAGE_SHIFT); ++page) {
      const auto entry = request.page_table_->find(page);
      if (entry == request.page_table_->end() || entry->second.host_extents.size() != 1) {
        break;
      }
      const auto &extent = entry->second.host_extents.front();
      if (!backs_full_page(extent)) {
        break;
      }
      const uintptr_t host = reinterpret_cast<uintptr_t>(extent.host_ptr);
      if (page == first) {
        host_begin = host;
      } else if (host - host_begin != (page - first) * PAGE_SIZE) {
        host_begin = 0;
      }
      driver_owned &= extent.owner != LegacyHostExtentOwner::Application;
    }
    if (page != first) {
      auto &run = runs[cache.next_coverage++ % runs.size()];
      // Assign in place so shared_ptr can reuse its existing policy owner
      // without contending with other workers on the reference count.
      run.memory = instance_id_;
      run.generation = policies->generation();
      run.begin = first << PAGE_SHIFT;
      run.end = page << PAGE_SHIFT;
      run.vmid = vmid;
      run.policies = policies;
      run.driver_owned = driver_owned;
      run.host_begin = host_begin;
      if (end <= run.end && admitted(run)) {
        cache.current_coverage = static_cast<unsigned>(&run - runs.data());
        return true;
      }
    }
  }
  // A wide bounding span can include inactive lanes. If copied PTE coverage
  // did not prove it, let exact ingress inspect only the requested stores.
  if (writing && spans.size() == 1 && spans.front().size > PAGE_SIZE) {
    return false;
  }
  const auto mapping_lease = rocjitsu::host_mapping_lock().lock_shared();
  uintptr_t writable_page = UINTPTR_MAX;
  for (const auto &span : spans) {
    if (!for_each_page_chunk_until(
            span.address, span.size, [&](uint64_t address, size_t, size_t size) {
              const auto entry = request.page_table_->find(address >> PAGE_SHIFT);
              if (entry == request.page_table_->end() || entry->second.host_extents.size() != 1) {
                return false;
              }
              const size_t offset = address & PAGE_MASK;
              const auto *extent = host_extent_at(entry->second, offset);
              if (!extent || !extent->host_ptr ||
                  size > extent->host_backed_bytes - (offset - extent->gpu_page_offset)) {
                return false;
              }
              if (span.access == VmAccessKind::Read ||
                  extent->owner != LegacyHostExtentOwner::Application) {
                return true;
              }
              auto *target = extent->host_ptr + (offset - extent->gpu_page_offset);
              const uintptr_t first = reinterpret_cast<uintptr_t>(target) & ~uintptr_t{PAGE_MASK};
              const uintptr_t last =
                  reinterpret_cast<uintptr_t>(target + size - 1) & ~uintptr_t{PAGE_MASK};
              if ((first != writable_page || last != writable_page) &&
                  host_range_writability(target, size) != PageWritability::Writable) {
                return false;
              }
              writable_page = last;
              return true;
            })) {
      return false;
    }
  }
  return true;
}

LegacyAddressSpace::BackingKeyRange
LegacyAddressSpace::find_backing_key_range(uintptr_t address, uint64_t generation) {
  struct Index {
    std::mutex refresh_mutex;
    std::atomic<uint64_t> generation{0};
    std::vector<BackingKeyRange> shared_mappings;
    bool complete = false;

    void append(uintptr_t first, uintptr_t last, uintptr_t offset, unsigned major, unsigned minor,
                uint64_t inode) {
      const uintptr_t file = shared_backing_base(major, minor, inode);
      shared_mappings.push_back({first, last, UINTPTR_MAX, file + offset - first});
    }

    // The mapping lease pins shared VMAs across calls. Private regions use
    // virtual addresses, so the kernel can skip them during each refresh.
    bool query_shared_mappings(ProcReader fd) {
      struct procmap_query query {};
      query.size = sizeof(query);
      query.query_flags = PROCMAP_QUERY_VMA_SHARED | PROCMAP_QUERY_COVERING_OR_NEXT_VMA;
      while (fd.invoke(SYS_ioctl, PROCMAP_QUERY, &query) == 0) {
        if (query.vma_start < query.query_addr || query.vma_end <= query.vma_start ||
            !(query.vma_flags & PROCMAP_QUERY_VMA_SHARED)) {
          return false;
        }
        append(query.vma_start, query.vma_end, query.vma_offset, query.dev_major, query.dev_minor,
               query.inode);
        query.query_addr = query.vma_end;
      }
      // Require a successful query before interpreting ENOENT as end-of-list.
      return errno == ENOENT && !shared_mappings.empty();
    }

    bool read_shared_mappings(ProcReader fd) {
      std::string pending;
      char buffer[8192];
      off_t position = 0;
      for (;;) {
        const long got = fd.invoke(SYS_pread64, buffer, sizeof(buffer), position);
        if (got < 0 && errno == EINTR) {
          continue;
        }
        if (got <= 0) {
          return got == 0 && pending.empty();
        }
        position += got;
        pending.append(buffer, static_cast<size_t>(got));
        size_t begin = 0;
        for (size_t end = pending.find('\n'); end != std::string::npos;
             end = pending.find('\n', begin)) {
          uintptr_t first, last, offset;
          unsigned major, minor;
          unsigned long long inode;
          char permissions[5]{};
          if (std::sscanf(pending.c_str() + begin, "%zx-%zx %4s %zx %x:%x %llu", &first, &last,
                          permissions, &offset, &major, &minor, &inode) != 7) {
            return false;
          }
          if (permissions[3] == 's') {
            append(first, last, offset, major, minor, inode);
          }
          begin = end + 1;
        }
        pending.erase(0, begin);
      }
    }
  };
  // All callers hold the mapping lease. Publication requires a mutex because
  // multiple readers may see a new layout, but the previous index has no
  // readers once a mapping update takes the exclusive lock.
  // HIP/ROCR finalizers can submit work after C++ static destructors in
  // the preloaded simulator have run. Keep the index alive for those readers.
  alignas(Index) static std::byte storage[sizeof(Index)];
  static Index &index = *new (storage) Index;
  if (index.generation.load(std::memory_order_acquire) != generation) {
    std::lock_guard lock(index.refresh_mutex);
    if (index.generation.load(std::memory_order_relaxed) != generation) {
      index.shared_mappings.clear();
      index.complete = false;
      // Read the actual mappings, including views that existed before the
      // first KFD open. Bypass the interposer as in host_page_writability().
      const int saved_errno = errno;
      rocjitsu::read_vm_maps([&](ProcReader fd) {
        index.complete = index.query_shared_mappings(fd);
        if (!index.complete) {
          // Older kernels and restricted guests may reject the ioctl.
          // Discard any partial index and retry via the same descriptor.
          index.shared_mappings.clear();
          index.complete = index.read_shared_mappings(fd);
        }
        return 0;
      });
      errno = saved_errno;
      index.generation.store(generation, std::memory_order_release);
    }
  }

  // Without a complete map, serialize equal in-page offsets across all
  // mappings. A virtual-address fallback could put only one alias in the
  // canonical namespace. Kernel mapping offsets are host-page aligned.
  if (!index.complete) {
    return {0, UINTPTR_MAX, PAGE_MASK, 0};
  }

  const auto &ranges = index.shared_mappings;
  auto next = std::ranges::upper_bound(ranges, address, {}, &BackingKeyRange::end);
  if (next != ranges.end() && address >= next->begin) {
    return *next;
  }
  return {next == ranges.begin() ? 0 : std::prev(next)->end,
          next == ranges.end() ? UINTPTR_MAX : next->begin, UINTPTR_MAX, 0};
}

static PageWritability query_writability(ProcReader fd, uintptr_t address, uintptr_t *vma_end) {
  // Ask the kernel for the VMA covering this page without walking unrelated mappings.
  struct procmap_query query {};
  query.size = sizeof(query);
  query.query_addr = address;
  if (fd.invoke(SYS_ioctl, PROCMAP_QUERY, &query) == 0) {
    if (vma_end) {
      *vma_end = query.vma_end;
    }
    return (query.vma_flags & PROCMAP_QUERY_VMA_WRITABLE)   ? PageWritability::Writable
           : (query.vma_flags & PROCMAP_QUERY_VMA_READABLE) ? PageWritability::ReadOnly
                                                            : PageWritability::Inaccessible;
  }
  if (errno == ENOENT) {
    return PageWritability::Inaccessible;
  }

  // Parsed incrementally: the table can be large, and a line may straddle
  // reads, so keep any partial tail and prepend it to the next chunk.
  std::string pending;
  char chunk[8192];
  off_t position = 0;
  PageWritability answer = PageWritability::Indeterminate;
  for (bool reading = true; reading;) {
    const long got = fd.invoke(SYS_pread64, chunk, sizeof(chunk), position);
    if (got < 0) {
      // A signal arriving mid-read says nothing about the mapping.
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (got == 0) {
      // Walked the whole table without covering the address: nothing is
      // mapped there, which is a definite answer rather than a failure.
      answer = PageWritability::Inaccessible;
      break;
    }
    position += got;
    pending.append(chunk, static_cast<size_t>(got));
    size_t line_begin = 0;
    for (size_t newline = pending.find('\n', line_begin); newline != std::string::npos;
         newline = pending.find('\n', line_begin)) {
      const std::string line(pending, line_begin, newline - line_begin);
      line_begin = newline + 1;
      uintptr_t begin = 0;
      uintptr_t end = 0;
      char permissions[5] = {};
      if (std::sscanf(line.c_str(), "%zx-%zx %4s", &begin, &end, permissions) != 3) {
        continue;
      }
      if (address < begin || address >= end) {
        continue;
      }
      // A mapping that permits neither read nor write -- a PROT_NONE
      // reservation, the shape the runtime leaves behind around an aperture
      // -- is absent as far as the GPU is concerned, not merely protected.
      if (vma_end) {
        *vma_end = end;
      }
      answer = permissions[1] == 'w'   ? PageWritability::Writable
               : permissions[0] == 'r' ? PageWritability::ReadOnly
                                       : PageWritability::Inaccessible;
      reading = false;
      break;
    }
    pending.erase(0, line_begin);
  }
  return answer;
}

PageWritability LegacyAddressSpace::host_page_writability(const uint8_t *page, uintptr_t *vma_end) {
  if (page == nullptr) {
    return PageWritability::Inaccessible;
  }
  if (proc_maps_open_failure_for_test_.load(std::memory_order_relaxed)) {
    return PageWritability::Indeterminate;
  }
  const auto address = reinterpret_cast<uintptr_t>(page);
  auto access = PageWritability::Indeterminate;
  const int error = rocjitsu::read_vm_maps([&](ProcReader fd) {
    access = query_writability(fd, address, vma_end);
    return 0;
  });
  if (error == EMFILE || error == EBUSY) {
    // A close under an unlocked swap can deny a procfs reader despite
    // ample capacity. Ask Linux to fault in just this page for writing.
    // Success proves write access without changing application bytes.
    // It can break COW. Failure proves nothing about the permissions.
    const auto size = static_cast<uintptr_t>(getpagesize());
    const auto start = address - address % size;
    constexpr int populate_write = 23; // MADV_POPULATE_WRITE since Linux 5.14.
    if (syscall(SYS_madvise, start, size, populate_write) == 0) {
      if (vma_end) {
        *vma_end = start + size;
      }
      return PageWritability::Writable;
    }
  }
  return access;
}

} // namespace rocjitsu::amdgpu
