// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file memory_backing.h
/// @brief Shared backing descriptors, either native memfds or opaque socket tokens.
/// @details Descriptors retain their storage across dup, fork, and SCM_RIGHTS.
/// Tokens additionally depend on their creating keeper; native memfds do not.
/// Keeper loss invalidates tokens; new
/// mappings and reopens report ESTALE. Existing mapped views remain usable.
/// Callers own returned descriptors and must use these adapters for mapping and
/// metadata; tokens do not support file I/O. Failures use errno. Ordinary file
/// descriptors retain host behavior where an operation supports both forms.

#include "rocjitsu/kmd/linux/device_backing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

namespace rocjitsu {

/// @brief Flags shared by token mapping and the public VM mapper.
/// @details MAP_SHARED is required; the placement flags are optional.
inline constexpr uint32_t kMemoryBackingMappingFlags = MAP_SHARED | MAP_FIXED | MAP_FIXED_NOREPLACE
#ifdef MAP_32BIT
                                                       | MAP_32BIT
#endif
    ;

inline constexpr char kMemoryBackingDefaultName[] = "rocjitsu_backing";

/// @brief Pin private-helper discovery to an authoritative executable path.
/// @details The CLI passes `/proc/self/exe` before resource discovery so a PATH
/// launch cannot make a working-directory file look like the executable.
/// @returns True when @p module_path names an existing object.
bool prepare_memory_keeper_origin(const char *module_path);

/// @brief Prepare the private memory keeper with the current resource limits.
/// @details The interposer calls this before application code can lower its
/// hard limits. It validates the initial handshake or checks an existing lease.
/// @returns Zero after preparation or -1 with errno set on startup failure.
int prepare_memory_keeper();

/// @brief Create fixed-size shared RAM, independent of RLIMIT_FSIZE.
/// @details Preallocation is best effort for native memfds; token storage stays
/// sparse. RJ_TEST_FORCE_TOKEN_BACKING=1 selects tokens for integration testing
/// without affecting ordinary metadata files or changing application limits.
/// An export of a native memfd whose user xattrs are unsupported receives a
/// separate token retaining the same file and its export policy.
/// The name controls classification: names beginning with kmd::kDeviceBackingNamePrefix
/// select device backing for both memfds and tokens. All names without that prefix
/// select ordinary host backing, including kMemoryBackingDefaultName and custom
/// diagnostic names such as "rocjitsu_alloc" or "rocjitsu_userptr".
/// Device tokens falling back to IPC_PRIVATE retain
/// that classification but lose the ROCr GPU-core maps marker, as described in
/// docs/memory-backing.md under "GPU core dump classification".
int create_memory_backing(size_t size, bool preallocate = false,
                          const char *name = kMemoryBackingDefaultName);

/// @brief Populate a newly created metadata file using the keeper's inherited hard limit.
/// @details The caller owns this unpublished regular file; its offset is unchanged.
/// Unlike GPU backing, metadata files must fit the keeper's inherited hard file limit.
/// Reserve storage before copying into a snapshot mapping on capacity-limited tmpfs.
int populate_backing_file(int fd, const void *data, size_t size, bool reserve_space = false);

class PrivateKfdFd;
/// Publish a read-only maps image when only standard slots are available.
int publish_private_snapshot(PrivateKfdFd &output, const void *data, size_t size);

/// Consume the pinned input and obtain write access for a private GEM handle.
int make_prime_writable(int captured, uint32_t flags, uint32_t gpu_id);

/// Confirm the keeper grants GEM write access to a read-only System V token.
/// Returns an errno value. A receiver must verify the grant independently.
int authorize_gem_token(int fd);

/// Map an authorized GEM backing. Public aliases use map_memory_backing.
void *map_gem_backing(void *addr, size_t length, int prot, int flags, int fd, off_t offset);

/// @brief An unpublished metadata file and its individual creation/population error.
struct BackingFile {
  std::string path;
  std::string contents;
  int error = 0;
};

/// @brief Create metadata files in order, sharing a keeper connection for each run of nonempty
/// files.
/// @details Create paths with mode 0666 and truncate existing files. Empty entries are handled
/// locally. Keep the files unpublished until this call returns. Each entry reports zero on success
/// or its errno on failure.
void create_backing_files(std::span<BackingFile> files);

/// @brief Recognize a shared-RAM descriptor without consulting process-local state.
bool is_memory_backing_token(int fd);
/// Whether mapping or seal queries require a private keeper connection.
bool is_file_backing_token(int fd);

/// @brief Map shared RAM, or pass a non-backing descriptor to the host mmap.
/// @details The caller must hold the host mapping lock when replacing mappings
/// visible to the simulator. Ordinary munmap/mprotect/mremap work on the result.
/// System V token attachments enforce current IPC permissions; retaining one
/// across an effective UID change does not grant new mapping authority (EACCES).
/// A token whose keeper has exited fails with ESTALE.
/// Tokens accept only kMemoryBackingMappingFlags; other flags fail with EINVAL.
void *map_memory_backing(void *addr, size_t length, int prot, int flags, int fd, off_t offset,
                         int resolved_file = -1);

/// Resolve a keeper file token in an independent file table. The
/// table owns the returned file until worker exit.
int resolve_isolated_file_token(int fd);

struct FixedMappingExtent {
  size_t length;
  bool hugetlb;
};

/// @brief Kernel-rounded replacement size, resolving keeper file tokens first.
std::optional<FixedMappingExtent> fixed_mapping_extent(size_t length, int flags, int fd);

/// @brief Inspect RAM size and identity, or pass through for ordinary files.
int stat_memory_backing(int fd, struct stat *result);
/// @brief Overlay token metadata on an already obtained host stat result.
/// @details Returns false for ordinary descriptors; callers can skip non-sockets.
bool stat_memory_backing_token(int fd, struct stat *result);

/// @brief Apply dma-buf seek semantics to a token, returning false for other fds.
/// @details The result is -1 with errno set for unsupported token seek operations.
bool seek_memory_backing_token(int fd, off_t offset, int whence, off_t &result);

/// @brief Query backing metadata or forward a descriptor command to the host.
/// @details Tokens synthesize F_GETFL. System V tokens synthesize F_GET_SEALS
/// and reject F_ADD_SEALS with EPERM. File tokens apply both seal operations
/// to their retained file. Other commands use the socket descriptor.
int fcntl_memory_backing(int fd, int command, uintptr_t argument = 0);

/// @brief Reopen a backing with an independently retained access mode.
int reopen_memory_backing(int fd, int access_mode);

/// @brief Retain a KFD export's effective GPU allocation flags with its backing.
/// @details The policy follows native memfds and keeper tokens across descriptor
/// transfers and outlives the original KFD allocation. A second, different
/// policy for the same backing fails instead of replacing the first export's.
/// A nonzero gpu_id identifies the original VRAM exporter. A flags-only
/// caller preserves an owner already retained on the backing.
int set_memory_backing_alloc_flags(int fd, uint32_t flags, uint32_t gpu_id = 0);

/// @brief Retain export flags and replace a native descriptor when xattrs are unsupported.
/// @details On success, a replacement closes the old descriptor and preserves
/// its access mode and close-on-exec setting. The caller owns the resulting fd.
int retain_memory_backing_export_policy(int &fd, uint32_t flags, uint32_t gpu_id = 0);

/// @brief Prepare to tag a socket export after delivery. If the native file
/// lacks xattrs, replace the alias with a keeper token with no assigned policy.
int prepare_memory_backing_export(int &fd);

/// @brief Read retained export flags; return 1 if present, 0 if absent, or -1 on error.
/// @details An absent policy is valid for ordinary imported files. Malformed
/// rocjitsu metadata fails rather than silently choosing a default PTE policy.
/// If requested, gpu_id receives zero for a legacy flags-only policy.
int get_memory_backing_alloc_flags(int fd, uint32_t *flags, uint32_t *gpu_id = nullptr);

/// @brief Verify that existing backing covers a requested mapping, without growing a file.
int check_memory_backing_size(int fd, size_t size);

/// @brief Copy the resident host pages of a mapping that is about to be replaced.
/// @details mincore() reports residency per host page, so the page size comes from
/// sysconf(_SC_PAGESIZE). Non-resident pages are skipped: reading them would fault
/// them in and copy zeros. @p source must be host-page aligned.
/// @returns Zero, or -1 with errno set by mincore(); nothing is copied on failure.
int copy_resident_host_pages(void *destination, const void *source, size_t length);

/// @brief Copy the pages of @p source that @p resident marks present.
/// @details @p resident holds one mincore() entry per @p page_size page of
/// [source, source + length); only bit 0 of each entry is significant.
void copy_resident_pages(void *destination, const void *source, size_t length, size_t page_size,
                         std::span<const uint8_t> resident);

} // namespace rocjitsu

namespace rocjitsu::kmd {

/// @brief Recognize device backing independently of a descriptor's number.
/// @details SCM_RIGHTS and DMA-BUF export create independent descriptor numbers for the
/// same backing. Its name preserves the device identity across those transfers.
/// Only allocations associated with published topology carry this marker and
/// receive device dump policy. Standalone allocations made before topology is
/// published retain ordinary host dump eligibility through every alias.
bool is_device_memory_backing(int fd);

} // namespace rocjitsu::kmd
