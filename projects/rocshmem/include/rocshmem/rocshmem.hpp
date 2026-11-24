/******************************************************************************
 * Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 *****************************************************************************/

#ifndef LIBRARY_INCLUDE_ROCSHMEM_HPP
#define LIBRARY_INCLUDE_ROCSHMEM_HPP

#include <hip/hip_runtime.h>

#include "rocshmem_config.h"
#include "rocshmem_common.hpp"
#include "rocshmem_RMA.hpp"
#include "rocshmem_AMO.hpp"
#include "rocshmem_SIG_OP.hpp"
#include "rocshmem_COLL.hpp"
#include "rocshmem_P2P_SYNC.hpp"
#include "rocshmem_RMA_X.hpp"
#include "rocshmem_TILE.hpp"
#if defined(HAVE_EXTERNAL_MPI)
#include <mpi.h>
#endif

/**
 * @file rocshmem.hpp
 * @brief Public header for rocSHMEM device and host libraries.
 *
 * This file contains all the callable functions and data structures for both
 * the device-side runtime and host-side runtime.
 *
 * The comments on these functions are sparse, but the semantics are the same
 * as those implemented in OpenSHMEM unless otherwise documented. Please see
 * the OpenSHMEM 1.4 standards documentation for more details:
 *
 * http://openshmem.org/site/sites/default/site_files/OpenSHMEM-1.4.pdf
 */

namespace rocshmem {

#define ROCSHMEM_MAJOR_VERSION 1
#define ROCSHMEM_MINOR_VERSION 4
#define ROCSHMEM_MAX_NAME_LEN  64

constexpr char VERSION[] = ROCSHMEM_VERSION;

/******************************************************************************
 **************************** HOST INTERFACE **********************************
 *****************************************************************************/
#if defined(HAVE_EXTERNAL_MPI)
/**
 * @brief Initialize the rocSHMEM runtime and underlying transport layer.
 *
 * @param[in] comm      MPI Communicator that rocSHMEM will be using
 *                      If MPI_COMM_NULL, rocSHMEM will be using MPI_COMM_WORLD
 */
[[deprecated]] __host__ void rocshmem_init(MPI_Comm comm);
#endif

/**
 * @brief Initialize the rocSHMEM runtime and underlying transport layer.
 *        This is equivalent to the previous function, using implicitly
 *        MPI_COMM_WORLD for initialization
 */
__host__ void rocshmem_init(void);


/**
 * @brief Query rocSHMEM context from host API (DEPRECATED)
 *
 * @deprecated This API is deprecated. Use rocshmem_hipmodule_init() instead,
 *             which provides better CUDA graph compatibility and automatic
 *             module initialization.
 *
 * @param[out] ctx      Returns ROCSHMEM_CTX_DEFAULT device pointer that users
 *                      can query from one instance of rocshmem host library and
 *                      use later for dynamic module initialization in
 *                      kernel bitcode device library in the same application
 */
[[deprecated("Use rocshmem_hipmodule_init() instead")]]
__host__ void * rocshmem_get_device_ctx();

/**
 * @brief Initialize rocSHMEM device context for a specific HIP module
 *
 * This function queries the ROCSHMEM_CTX_DEFAULT symbol from the provided
 * HIP module and initializes it with the host-side context using stream-ordered
 * memory operations. This is required for CUDA graph compatibility.
 *
 * @param[in] module    HIP module containing rocSHMEM device code
 * @param[in] stream    HIP stream to use for context initialization (optional,
 *                      uses hipStreamPerThread if nullptr)
 *
 * @return int          0 on success, non-zero on failure
 *
 * @note This function does not synchronize the stream, allowing it to be
 *       used in CUDA graph capture contexts. The caller is responsible for
 *       synchronization if needed.
 */
__host__ int rocshmem_hipmodule_init(hipModule_t module, hipStream_t stream = nullptr);

/**
 * @brief Query rocSHMEM remote symmetric heap pointer
 *
 * @param[in]  dest     local symmetric heap allocation pointer for current pe/device
 *
 * @param[in]  pe       remote PE
 *
 * @param[out] ptr      Returns remote symmetric heap device pointer from host-side API.
 *                      This can be used to issue load/store from custom kernels
 *                      instead of using rocshmem device side get/put APIs for RMA operations.
 */
__host__ void* rocshmem_ptr(const void *dest, int pe);
__device__ ATTR_NO_INLINE void* rocshmem_ptr(const void *dest, int pe);

#if defined(HAVE_EXTERNAL_MPI)
/**
 * @brief Initialize the rocSHMEM runtime and underlying transport layer
 *        with an attempt to enable the requested thread support.
 *
 * @param[in] requested Requested thread mode (from rocshmem_thread_ops)
 *                      for host-facing functions.
 * @param[out] provided Thread mode selected by the runtime. May not be equal
 *                      to requested thread mode.
 * @param[in] comm      (Optional) MPI Communicator that rocSHMEM will be using
 *                      If MPI_COMM_NULL, rocSHMEM will be using MPI_COMM_WORLD
 *
 * @return int          returns 0 upon success; otherwise, it returns a nonzero
 *                      value
 */
[[deprecated]] __host__ int rocshmem_init_thread(int requested, int *provided,
                                                 MPI_Comm comm);
#endif

/**
 * @brief Initialize the rocSHMEM runtime and underlying transport layer
 *        using the provided mode and attributes
 *
 * @param[in] flags   initialization method to be used.
 *                    Valid values are ROCSHMEM_INIT_WITH_UNIQUEID and
 *                    ROCSHMEM_INIT_WITH_MPI_COMM
 * @param[in] attr    attribute structure specifying input characteristics
 *
 * @return int        returns 0 upon success; otherwise, it returns a nonzero
 *                    value
 */
__host__ int rocshmem_init_attr(unsigned int flags, rocshmem_init_attr_t *attr);

/**
 * @brief Return a uniqueID
 *
 * @return int        returns 0 upon success; otherwise, it returns a nonzero
 *                    value
 */
__host__ int rocshmem_get_uniqueid(rocshmem_uniqueid_t *uid);

/**
 * @brief Initializes the rocshmem_init_attr_t struct
 *
 * @param[in] rank     rank of the calling process
 * @param[in] nranks   number of pes
 * @param[in] uid      unique ID used to identify the group processes.
 *                     All processes that
 * @param[out] attr    attribute structure to be passed to rocshmem_init_attr
 *
 * @return int         returns 0 upon success; otherwise, it returns a nonzero
 *                     value
 */
__host__ int rocshmem_set_attr_uniqueid_args(int rank, int nranks,
                                             rocshmem_uniqueid_t *uid,
                                             rocshmem_init_attr_t *attr);

/**
 * @brief Authenticate and encrypt the TCP bootstrap with a pre-shared key
 *
 * With ROCSHMEM_ENCRYPTION_MODE_PSK, every TCP bootstrap connection made by
 * rocshmem_init_attr(ROCSHMEM_INIT_WITH_UNIQUEID, ...) runs TLS 1.3 keyed by
 * config->psk, and a peer that cannot prove it holds the same key is refused.
 * Every rank must set the same key. ROCSHMEM_ENCRYPTION_MODE_NONE (the
 * default) restores the plaintext bootstrap.
 *
 * This covers the bootstrap only. MPI-based initialization does not use the
 * TCP bootstrap, and the RDMA / GPU-to-GPU data path is not encrypted or
 * authenticated by this setting. Requires a build with
 * ROCSHMEM_TLS_BACKEND=OPENSSL3 and libssl.so.3 at runtime.
 *
 * @param[in] config  initialized with ROCSHMEM_ENCRYPTION_CONFIG_INITIALIZER;
 *                    nullptr is equivalent to ROCSHMEM_ENCRYPTION_MODE_NONE
 *
 * @return ROCSHMEM_SUCCESS, or ROCSHMEM_ERROR if the configuration is invalid,
 *         TLS is unavailable, or rocSHMEM is already initialized (the key must
 *         be set before rocshmem_init_attr)
 */
__host__ int rocshmem_set_encryption(const rocshmem_encryption_config_t *config);

/**
 * @brief Query whether bootstrap encryption can be used in this process
 *
 * When this returns ROCSHMEM_ENCRYPTION_SUPPORTED, rocshmem_set_encryption()
 * with a valid key succeeds if called before initialization.
 *
 * May be called at any time and never logs an error, so applications can use
 * it to decide whether to request encryption. Loads the OpenSSL libraries on
 * first call when they are present.
 *
 * Note that ROCSHMEM_ENCRYPTION_SUPPORTED is 0: compare the result with the
 * named constants rather than testing it as a boolean.
 *
 * @return a rocshmem_encryption_support_t value:
 *         ROCSHMEM_ENCRYPTION_SUPPORTED (0): TLS 1.3 bootstrap encryption is available;
 *         ROCSHMEM_ENCRYPTION_NOT_BUILT (1): built without ROCSHMEM_TLS_BACKEND=OPENSSL3;
 *         ROCSHMEM_ENCRYPTION_RUNTIME_UNAVAILABLE (2): the OpenSSL 3 runtime
 *         libraries (libssl.so.3, libcrypto.so.3) cannot be loaded or used on this node.
 */
__host__ int rocshmem_encryption_supported();
/**
 * @brief Query the thread mode used by the runtime.
 *
 * @param[out] provided Thread mode the runtime is operating in.
 *
 * @return void.
 */
__host__ void rocshmem_query_thread(int *provided);

/**
 * @brief Dynamic LDS bytes the LDS-staged copy fast path wants for
 * work-group/wave put/get; size rocshmem_set_lds_stage()'s buffer with
 * this. Reflects ROCSHMEM_LDS_STAGE_TILE_BYTES (doubled). 0 if unbuilt
 * (no USE_LDS_STAGE/USE_TDM).
 *
 * @return Number of bytes of dynamic LDS required.
 */
__host__ size_t rocshmem_query_lds_stage_bytes();

/**
 * @brief Deprecated: Use rocshmem_query_lds_stage_bytes() instead.
 * Queries bytes of dynamic LDS the LDS-staged copy fast path wants.
 *
 * @deprecated Use rocshmem_query_lds_stage_bytes() instead. This function
 * will be removed in a future release.
 *
 * @return Number of bytes of dynamic LDS required.
 */
[[deprecated("Use rocshmem_query_lds_stage_bytes() instead")]]
__host__ size_t rocshmem_query_tdm_lds_bytes();

/**
 * @brief Function that dumps internal stats to stdout.
 */
__host__ void rocshmem_dump_stats();

/**
 * @brief Reset all internal stats.
 */
__host__ void rocshmem_reset_stats();

/**
 * @brief Finalize the rocSHMEM runtime.
 */
__host__ void rocshmem_finalize();

/**
 * @brief Allocate memory of \p size bytes from the symmetric heap.
 * This is a collective operation and must be called by all PEs.
 *
 * @param[in] size Memory allocation size in bytes.
 *
 * @return A pointer to the allocated memory on the symmetric heap.
 *
 * @todo Return error code instead of ptr.
 */
__host__ void *rocshmem_malloc(size_t size);

/**
 * @brief Allocate memory of \p size bytes from the symmetric heap with the
 * requested \p alignment. This is a collective operation and must be called by
 * all PEs with identical \p alignment and \p size arguments.
 *
 * The returned pointer (and, by symmetry, every peer's pointer for the same
 * collective call) is aligned to \p alignment bytes.
 *
 * Constraints on @p alignment (matching OpenSHMEM ``shmem_align`` and POSIX
 * ``posix_memalign`` semantics):
 *   - \p alignment must be a power of two.
 *   - \p alignment must be a multiple of ``sizeof(void *)``.
 *
 *   In practice, any power of two that is at least ``sizeof(void *)`` (i.e.
 *   \c 8 on a 64-bit build) satisfies both rules. Therefore the smallest
 *   accepted value is ``sizeof(void *)`` and accepted values are
 *   ``sizeof(void *), 2*sizeof(void *), 4*sizeof(void *), ...``.
 *
 *   If \p alignment violates either rule (including \c 0, \c 1, \c 2, \c 4 on
 *   64-bit, or any non power-of-two), this routine returns \c NULL and emits
 *   a warning. The collective barrier is still entered so other PEs do not
 *   deadlock.
 *
 *   \p alignment values less than or equal to the default symmetric-heap
 *   alignment (128 bytes) yield a 128-byte aligned pointer (identical to
 *   ::rocshmem_malloc).
 *
 * @param[in] alignment Required pointer alignment in bytes. Must be a power
 *                      of two and a multiple of ``sizeof(void *)``.
 * @param[in] size      Memory allocation size in bytes.
 *
 * @return A pointer to the allocated memory on the symmetric heap, or
 *         \c NULL if \p alignment is invalid or the allocation cannot be
 *         satisfied.
 */
__host__ void *rocshmem_align(size_t alignment, size_t size);

/**
 * @brief Allocate memory for an array of \p count elements of \p size bytes
 * each from the symmetric heap and zero-initialize the allocation. This is a
 * collective operation and must be called by all PEs with identical \p count
 * and \p size arguments.
 *
 * Mirrors OpenSHMEM ``shmem_calloc`` semantics: the returned buffer holds
 * ``count * size`` bytes, every byte set to ``0``. The pointer satisfies the
 * same default symmetric-heap alignment as ::rocshmem_malloc.
 *
 * Returns ``NULL`` when:
 *   - \p count is \c 0,
 *   - \p size is \c 0,
 *   - ``count * size`` would overflow ``size_t`` (a warning is emitted in
 *     this case), or
 *   - the underlying allocation cannot be satisfied.
 *
 * The collective barrier is still entered on the NULL-return paths so that
 * other PEs do not deadlock.
 *
 * @param[in] count Number of elements to allocate.
 * @param[in] size  Size of each element in bytes.
 *
 * @return A pointer to the zero-initialized allocation on the symmetric
 *         heap, or \c NULL on the failure conditions described above.
 */
__host__ void *rocshmem_calloc(size_t count, size_t size);

/**
 * @brief Free a memory allocation from the symmetric heap.
 * This is a collective operation and must be called by all PEs.
 *
 * @param[in] ptr Pointer to previously allocated memory on the symmetric heap.
 */
__host__ void rocshmem_free(void *ptr);

/**
 * @brief Registers a non-symmetric buffer
 *
 * @param[in] addr Pointer to previously allocated user memory
 * @param[in] length Length of addr
 */
__host__ int rocshmem_buffer_register(void *addr, size_t length);

/**
 * @brief Deregisters previously registered user memory
 *
 * @param[in] addr Pointer to previously registered memory
 */
__host__ int rocshmem_buffer_unregister(void *addr);

/**
 * @brief Deregisters all previously registered user memory
 */
__host__ void rocshmem_buffer_unregister_all();

/**
 * @brief Registers a symmetric user buffer so it can be used as the remote
 * target of RMA operations.
 *
 * Unlike rocshmem_buffer_register(), this is a *collective* operation that
 * must be called by all PEs with a buffer of the same length. The call maps
 * the user's buffer to a fresh rocSHMEM-managed virtual address and returns
 * it; that returned address (not @p addr) is what the caller must use as the
 * symmetric target for RMA routines and must pass to
 * rocshmem_buffer_unregister_symmetric().
 *
 * @note This routine is currently restricted to memory allocated through the
 *       HIP Virtual Memory Management (VMM) APIs (ROCm 7.2 or newer). Passing
 *       a non-VMM pointer returns nullptr.
 *
 * @param[in] addr   Pointer to previously allocated VMM memory.
 * @param[in] length Length of addr in bytes.
 *
 * @return The rocSHMEM-managed symmetric address on success, nullptr otherwise.
 */
__host__ void *rocshmem_buffer_register_symmetric(void *addr, size_t length);

/**
 * @brief Deregisters a previously registered symmetric user buffer.
 *
 * This is a collective operation that must be called by all PEs that
 * participated in the matching rocshmem_buffer_register_symmetric() call.
 *
 * @param[in] addr The symmetric address returned by
 *                 rocshmem_buffer_register_symmetric().
 *
 * @return ROCSHMEM_SUCCESS on success, ROCSHMEM_ERROR otherwise.
 */
__host__ int rocshmem_buffer_unregister_symmetric(void *addr);

/**
 * @brief Query for the number of PEs.
 *
 * @return Number of PEs.
 */
__host__ int rocshmem_n_pes();

/**
 * @brief Query the PE ID of the caller.
 *
 * @return PE ID of the caller.
 */
__host__ int rocshmem_my_pe();

/**
 * @brief Query the OpenSHMEM specification version this library implements.
 *
 * @param[out] major  ROCSHMEM_MAJOR_VERSION.
 * @param[out] minor  ROCSHMEM_MINOR_VERSION.
 */
__host__ void rocshmem_info_get_version(int *major, int *minor);

/**
 * @brief Returns the vendor-defined string identifying this library.
 *
 * Copies ROCSHMEM_VENDOR_STRING into @p name. The caller must provide
 * a buffer of at least ROCSHMEM_MAX_NAME_LEN bytes.
 *
 * @param[out] name  Buffer to receive the vendor string.
 */
__host__ void rocshmem_info_get_name(char *name);

/**
 * @brief Returns the vendor-specific library version of rocSHMEM.
 *
 * Writes ROCSHMEM_VENDOR_MAJOR_VERSION into @p major,
 * ROCSHMEM_VENDOR_MINOR_VERSION into @p minor, and
 * ROCSHMEM_VENDOR_PATCH_VERSION into @p patch.
 *
 * @param[out] major  Vendor major version.
 * @param[out] minor  Vendor minor version.
 * @param[out] patch  Vendor patch version.
 */
__host__ void rocshmem_vendor_get_version_info(int *major, int *minor,
                                               int *patch);

/**
 * @brief Creates an OpenSHMEM context.
 *
 * @param[in] options Options for context creation. Ignored in current design.
 * @param[out] ctx    Context handle.
 *
 * @return Zero on success and nonzero otherwise.
 */
__host__ int rocshmem_ctx_create(int64_t options, rocshmem_ctx_t *ctx);

/**
 * @brief Destroys an OpenSHMEM context.
 *
 * @param[out] ctx    Context handle.
 *
 * @return void.
 */
__host__ void rocshmem_ctx_destroy(rocshmem_ctx_t ctx);

/**
 * @brief Translate the PE in src_team to that in dest_team.
 *
 * @param[in] src_team  Handle of the team from which to translate
 * @param[in] src_pe    PE-of-interest's index in src_team
 * @param[in] dest_team Handle of the team to which to translate
 *
 * @return PE of src_pe in dest_team. If any input is invalid
 *         or if src_pe is not in both source and destination
 *         teams, a value of -1 is returned.
 */
__host__ int rocshmem_team_translate_pe(rocshmem_team_t src_team, int src_pe,
                                         rocshmem_team_t dest_team);

/**
 * @brief Query the number of PEs in a team.
 *
 * @param[in] team The team to query the number of PEs from.
 *
 * @return Number of PEs in the provided team.
 */
__host__ int rocshmem_team_n_pes(rocshmem_team_t team);

/**
 * @brief Query the PE ID of the caller in a team.
 *
 * @param[in] team The team to query PE ID in.
 *
 * @return PE ID of the caller in the provided team.
 */
__host__ int rocshmem_team_my_pe(rocshmem_team_t team);

/**
 * @brief Splits a parent team into two sets of non-overlapping teams based on a
 *        2D Cartesian decomposition. Must be called by all PEs in the parent team.
 *        After the split, each of the x-axis teams will contain all the PEs with the same
 *        y-coordinate, and each of the y-axis teams will contain all the PEs with
 *        the same x-coordinate.
 *
 * @param[in] parent_team    The team to be split.
 * @param[in] xrange         Number of PEs per row.
 * @param[in] xaxis_config   Pointer to a team configuration struct for the x-axis.
 * @param[in] xaxis_mask     Bitmask representing the set of configuration parameters
 *                           to use from @p xaxis_config. A zero mask indicates all fields use defaults.
 * @param[out] xaxis_team    Output handle for the calling PE's x-axis team.
 * @param[in] yaxis_config   Pointer to a team configuration struct for the y-axis.
 * @param[in] yaxis_mask     Bitmask representing the set of configuration parameters
 *                           to use from @p yaxis_config. A zero mask indicates all fields use defaults.
 * @param[out] yaxis_team    Output handle for the calling PE's y-axis team.
 *
 * @return Zero on success; non-zero on failure.
 */
__host__ int rocshmem_team_split_2d(rocshmem_team_t parent_team, int xrange,
                                    const rocshmem_team_config_t *xaxis_config, long xaxis_mask,
                                    rocshmem_team_t *xaxis_team,
                                    const rocshmem_team_config_t *yaxis_config, long yaxis_mask,
                                    rocshmem_team_t *yaxis_team);


/**
 * @brief Create a new a team of PEs. Must be called by all PEs
 * in the parent team.
 *
 * @param[in] parent_team The team to split from.
 * @param[in] start       The lowest PE number of the subset of the PEs
 *                        from the parent team that will form the new
 *                        team.
 * @param[in] stide       The stride between team PE members in the
 *                        parent team that comprise the subset of PEs
 *                        that will form the new team.
 * @param[in] size        The number of PEs in the new team.
 * @param[in] config      Pointer to the config parameters for the new
 *                        team.
 * @param[in] config_mask Bitwise mask representing parameters to use
 *                        from config
 * @param[out] new_team   Pointer to the newly created team. If an error
 *                        occurs during team creation, or if the PE in
 *                        the parent team is not in the new team, the
 *                        value will be ROCSHMEM_TEAM_INVALID.
 *
 * @return Zero upon successful team creation; non-zero if erroneous.
 */
__host__ int rocshmem_team_split_strided(rocshmem_team_t parent_team,
                                          int start, int stride, int size,
                                          const rocshmem_team_config_t *config,
                                          long config_mask,
                                          rocshmem_team_t *new_team);

/**
 * @brief Destroy a team. Must be called by all PEs in the team.
 * The user must destroy all private contexts created in the
 * team before destroying this team. Otherwise, the behavior
 * is undefined. This call will destroy only the shareable contexts
 * created from the referenced team.
 *
 * @param[in] team The team to destroy.
 *                 ROCSHMEM_TEAM_INVALID, ROCSHMEM_TEAM_WORLD, and
 *                 ROCSHMEM_TEAM_SHARED are silently ignored (no-op).
 *                 Passing a handle that was already destroyed or
 *                 never created results in undefined behavior.
 *
 * @return None.
 */
__host__ void rocshmem_team_destroy(rocshmem_team_t team);

/**
 * @brief Guarantees order between messages in this context in accordance with
 * OpenSHMEM semantics.
 *
 * @param[in] ctx     Context with which to perform this operation.
 *
 * @return void.
 */
__host__ void rocshmem_ctx_fence(rocshmem_ctx_t ctx);

__host__ void rocshmem_fence();

/**
 * @brief Completes all previous operations posted on the host.
 *
 * @param[in] ctx     Context with which to perform this operation.
 *
 * @return void.
 */
__host__ void rocshmem_ctx_quiet(rocshmem_ctx_t ctx);

__host__ void rocshmem_quiet();

/**
 * @brief enqueues a quiet operation on given stream.
 *
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_quiet_on_stream(hipStream_t stream);

/**
 * @brief perform a collective barrier between all PEs in the system.
 * The caller is blocked until the barrier is resolved.
 *
 * @return void
 */
__host__ void rocshmem_barrier_all();

/**
 * @brief perform a collective barrier across all PEs in \p team.
 * The caller is blocked until the barrier is resolved.
 *
 * Passing ROCSHMEM_TEAM_INVALID is a no-op.
 *
 * @param[in] team Team participating in the barrier.
 *
 * @return void
 */
__host__ void rocshmem_barrier(rocshmem_team_t team);

/**
 * @brief enqueues a collective barrier on given stream.
 *
 * @return void
 */
__host__ void rocshmem_barrier_all_on_stream(hipStream_t stream);

/**
 * @brief enqueues a collective barrier across all PEs in \p team on given
 * stream.
 *
 * Passing ROCSHMEM_TEAM_INVALID is a no-op.
 *
 * @param[in] team    Team participating in the barrier.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_barrier_on_stream(rocshmem_team_t team,
                                         hipStream_t stream);

/**
 * @brief enqueues a sync_all operation on given stream.
 *
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_sync_all_on_stream(hipStream_t stream);

/**
 * @brief enqueues a team-scoped sync across all PEs in \p team on given stream.
 *
 * In contrast with rocshmem_barrier_on_stream, rocshmem_team_sync_on_stream
 * only ensures completion and visibility of previously issued memory stores and
 * does not ensure completion of remote memory updates issued via OpenSHMEM
 * routines. The sync is stream-ordered. Passing ROCSHMEM_TEAM_INVALID is a
 * no-op (nothing is enqueued).
 *
 * @param[in] team    Team participating in the sync.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_team_sync_on_stream(rocshmem_team_t team,
                                           hipStream_t stream);

/**
 * @brief enqueues an alltoall collective operation on given stream.
 *
 * @param[in] team    The team participating in the collective.
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] size    Number of bytes to transfer per pair of PEs.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_alltoallmem_on_stream(rocshmem_team_t team, void *dest,
                                             const void *source, size_t size,
                                             hipStream_t stream);

/**
 * @brief enqueues a broadcast collective operation on given stream.
 *
 * @param[in] team    The team participating in the collective.
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] nelems  Number of bytes to broadcast.
 * @param[in] pe_root Root PE (relative to team) from which to broadcast.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_broadcastmem_on_stream(rocshmem_team_t team, void *dest,
                                              const void *source, size_t nelems,
                                              int pe_root, hipStream_t stream);

/**
 * @brief enqueues a getmem RMA operation on given stream.
 *
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] nelems  Size of the transfer in bytes.
 * @param[in] pe      PE of the remote process.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_getmem_on_stream(void *dest, const void *source,
                                        size_t nelems, int pe,
                                        hipStream_t stream);

/**
 * @brief enqueues a putmem RMA operation on given stream.
 *
 * @param[in] dest    Destination address. Must be an address on the symmetric
 *                    heap.
 * @param[in] source  Source address. Must be an address on the symmetric heap.
 * @param[in] nelems  Size of the transfer in bytes.
 * @param[in] pe      PE of the remote process.
 * @param[in] stream  HIP stream on which to enqueue the operation.
 *
 * @return void
 */
__host__ void rocshmem_putmem_on_stream(void *dest, const void *source,
                                        size_t nelems, int pe,
                                        hipStream_t stream);

/**
 * @brief Perform a put operation with signal on a HIP stream.
 *
 * This routine initiates a remote memory transfer on a specified HIP stream.
 * The source data is copied from the local PE to the remote PE's destination
 * address. After the put operation completes, a signal operation is performed
 * on a remote symmetric signal variable.
 *
 * @param[in] dest      Destination address on the remote PE
 * @param[in] source    Source address on the local PE
 * @param[in] nelems    Size of the transfer in bytes
 * @param[in] sig_addr  Address of signal variable on the remote PE
 * @param[in] signal    Signal value to be written
 * @param[in] sig_op    Signal operation (ROCSHMEM_SIGNAL_SET or
 * ROCSHMEM_SIGNAL_ADD)
 * @param[in] pe        PE number of the remote PE
 * @param[in] stream    HIP stream on which to enqueue the operation
 *
 * @return void
 */
__host__ void rocshmem_putmem_signal_on_stream(void *dest, const void *source,
                                               size_t nelems,
                                               uint64_t *sig_addr,
                                               uint64_t signal, int sig_op,
                                               int pe, hipStream_t stream);

/**
 * @brief Enqueue a signal add operation on a HIP stream.
 *
 * Atomically adds \p signal to the signal data object at \p sig_addr on PE
 * \p pe after all previously enqueued work on \p stream completes. Use
 * rocshmem_quiet_on_stream to ensure completion of the update.
 *
 * @param[in] sig_addr  Symmetric address of the signal data object on the
 *                      remote PE
 * @param[in] signal    Value to add to the signal data object
 * @param[in] pe        PE number of the remote PE
 * @param[in] stream    HIP stream on which to enqueue the operation
 *
 * @return void
 */
__host__ void rocshmem_signal_add_on_stream(uint64_t *sig_addr, uint64_t signal,
                                            int pe, hipStream_t stream);

/**
 * @brief Enqueue a signal set operation on a HIP stream.
 *
 * Atomically sets the signal data object at \p sig_addr on PE \p pe to
 * \p signal after all previously enqueued work on \p stream completes. Use
 * rocshmem_quiet_on_stream to ensure completion of the update.
 *
 * @param[in] sig_addr  Symmetric address of the signal data object on the
 *                      remote PE
 * @param[in] signal    Value to store in the signal data object
 * @param[in] pe        PE number of the remote PE
 * @param[in] stream    HIP stream on which to enqueue the operation
 *
 * @return void
 */
__host__ void rocshmem_signal_set_on_stream(uint64_t *sig_addr, uint64_t signal,
                                            int pe, hipStream_t stream);

/**
 * @brief Wait on a signal variable until it satisfies the specified condition,
 * with the operation enqueued on a HIP stream.
 *
 * This function does not block the calling thread. Work enqueued on
 * \p stream after this call does not start until the signal variable at
 * \p sig_addr satisfies the comparison condition (* \p sig_addr \p cmp
 * \p cmp_value).
 *
 * @param[in] sig_addr  Address of the signal variable on the symmetric heap
 * @param[in] cmp       Comparison operator (e.g., ROCSHMEM_CMP_EQ,
 * ROCSHMEM_CMP_GE, ROCSHMEM_CMP_NE, etc.)
 * @param[in] cmp_value Value to compare against
 * @param[in] stream    HIP stream on which to enqueue the operation
 *
 * @return void
 */
__host__ void rocshmem_signal_wait_until_on_stream(uint64_t *sig_addr, int cmp,
                                                   uint64_t cmp_value,
                                                   hipStream_t stream);

/**
 * @brief registers the arrival of a PE at a barrier.
 * The caller is blocked until the synchronization is resolved.
 *
 * In contrast with the shmem_barrier_all routine, shmem_sync_all only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * @return void
 */
__host__ void rocshmem_sync_all();

/**
 * @brief registers the arrival of a PE at a team-scoped sync.
 * The caller is blocked until synchronization is resolved across \p team.
 *
 * In contrast with rocshmem_barrier, rocshmem_team_sync only ensures
 * completion and visibility of previously issued memory stores and does not
 * ensure completion of remote memory updates issued via OpenSHMEM routines.
 *
 * Passing ROCSHMEM_TEAM_INVALID is a no-op.
 *
 * @param[in] team Team participating in the sync.
 *
 * @return void
 */
__host__ void rocshmem_team_sync(rocshmem_team_t team);

/**
 * @brief allows any PE to force the termination of an entire program.
 *
 * @param[in] status    The exit status from the main program.
 *
 * @return void
 */
__host__ void rocshmem_global_exit(int status);

/******************************************************************************
 **************************** DEVICE INTERFACE ********************************
 *****************************************************************************/

/**
 * @brief Initializes device-side rocSHMEM resources. Must be called before
 * any threads in this work-group invoke other rocSHMEM functions.
 *
 * Must be called collectively by all threads in the work-group.
 *
 * @return void.
 */
[[deprecated]] __device__ void rocshmem_wg_init();

/**
 * @brief Finalizes device-side rocSHMEM resources. Must be called before
 * work-group completion if the work-group also called rocshmem_wg_init().
 *
 * Must be called collectively by all threads in the work-group.
 *
 * @return void.
 */
[[deprecated]] __device__ void rocshmem_wg_finalize();

/**
 * @brief Initializes device-side rocSHMEM resources. Must be called before
 * any threads in this work-group invoke other rocSHMEM functions. This is
 * a variant of rocshmem_wg_init that allows the caller to request a
 * threading mode.
 *
 * @param[in] requested Requested thread mode from rocshmem_thread_ops.
 * @param[out] provided Thread mode selected by the runtime. May not be equal
 *                      to requested thread mode.
 *
 * Must be called collectively by all threads in the work-group.
 *
 * @return void.
 */
[[deprecated]] __device__ void rocshmem_wg_init_thread(int requested, int *provided);

/**
 * @brief Query the thread mode used by the runtime.
 *
 * @param[out] provided Thread mode the runtime is operating in.
 *
 * @return void.
 */
__device__ void rocshmem_query_thread(int *provided);

/**
 * @brief Dynamic LDS bytes the LDS-staged copy fast path wants for
 * work-group/wave put/get; size rocshmem_set_lds_stage()'s buffer with
 * this. Reflects ROCSHMEM_LDS_STAGE_TILE_BYTES (doubled). 0 if unbuilt
 * (no USE_LDS_STAGE/USE_TDM).
 *
 * @return Number of bytes of dynamic LDS required.
 */
__device__ size_t rocshmem_query_lds_stage_bytes();

/**
 * @brief Deprecated: Use rocshmem_query_lds_stage_bytes() instead.
 * Queries bytes of dynamic LDS the LDS-staged copy fast path wants.
 *
 * @deprecated Use rocshmem_query_lds_stage_bytes() instead. This function
 * will be removed in a future release.
 *
 * @return Number of bytes of dynamic LDS required.
 */
[[deprecated("Use rocshmem_query_lds_stage_bytes() instead")]]
__device__ size_t rocshmem_query_tdm_lds_bytes();

/**
 * @brief Registers the LDS buffer this work-group lets rocSHMEM use for
 * its LDS-staged copy fast path, for both work-group and wave
 * put/get. Publishes to the block via an internal barrier before
 * returning. Reset to "unregistered" on rocshmem_wg_ctx_create(); a
 * work-group that never calls this never uses the fast path.
 *
 * Work-group put/get uses the whole buffer; wave put/get splits it one
 * slice per wave, so concurrent waves don't share LDS bytes.
 *
 * @param[in] lds        Workgroup-shared LDS buffer at least lds_bytes long.
 *                       At least 8-byte aligned; 256-byte recommended.
 * @param[in] lds_bytes  Size of \p lds in bytes. See
 *                       rocshmem_query_lds_stage_bytes(); 0 disables this
 *                       fast path.
 */
__device__ void rocshmem_set_lds_stage(void *lds, size_t lds_bytes);

/**
 * @brief Deprecated: Use rocshmem_set_lds_stage() instead.
 * Registers the LDS buffer for the LDS-staged copy fast path.
 *
 * @deprecated Use rocshmem_set_lds_stage() instead. This function
 * will be removed in a future release.
 *
 * @param[in] lds        Workgroup-shared LDS buffer at least lds_bytes long.
 * @param[in] lds_bytes  Size of \p lds in bytes.
 */
[[deprecated("Use rocshmem_set_lds_stage() instead")]]
__device__ void rocshmem_set_tdm_lds(void *lds, size_t lds_bytes);

/**
 * @brief Creates an OpenSHMEM context. By design, the context is private
 * to the calling work-group.
 *
 * Must be called collectively by all threads in the work-group.
 *
 * @param[in] options Options for context creation. Ignored in current design.
 * @param[out] ctx    Context handle.
 *
 * @return All threads returns 0 if the context was created successfully. If any
 * thread returns non-zero value, the operation failed and a higher number of
 * `ROCSHMEM_MAX_NUM_CONTEXTS` is required.
 */
__device__ ATTR_NO_INLINE int rocshmem_wg_ctx_create(int64_t options,
                                                      rocshmem_ctx_t *ctx);

__device__ ATTR_NO_INLINE int rocshmem_wg_team_create_ctx(
    rocshmem_team_t team, long options, rocshmem_ctx_t *ctx);

/**
 * @brief Destroys an OpenSHMEM context.
 *
 * Must be called collectively by all threads in the work-group.
 *
 * @param[in] The context to destroy.
 *
 * @return void.
 */
__device__ ATTR_NO_INLINE void rocshmem_wg_ctx_destroy(rocshmem_ctx_t *ctx);

/**
 * @brief Guarantees order between messages in this context in accordance with
 * OpenSHMEM semantics.
 *
 * This function can be called from divergent control paths at per-thread
 * granularity. However, performance may be improved if the caller can
 * coalesce contiguous messages and elect a leader thread to call into the
 * rocSHMEM function.
 *
 * @param[in] ctx Context with which to perform this operation.
 *
 * @return void.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_fence(rocshmem_ctx_t ctx);

__device__ ATTR_NO_INLINE void rocshmem_fence();

/**
 * @brief Guarantees order between messages in this context in accordance with
 * OpenSHMEM semantics.
 *
 * This function  is an extension as it is per PE. has same semantics as default
 * API but it is per PE
 *
 * @param[in] ctx Context with which to perform this operation.
 * @param[in] pe destination pe.
 *
 * @return void.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_fence(rocshmem_ctx_t ctx, int pe);

__device__ ATTR_NO_INLINE void rocshmem_fence(int pe);

/**
 * @brief Completes all previous operations posted to this context.
 *
 * This function can be called from divergent control paths at per-thread
 * granularity. However, performance may be improved if the caller can
 * coalesce contiguous messages and elect a leader thread to call into the
 * rocSHMEM function.
 *
 * @param[in] ctx Context with which to perform this operation.
 *
 * @return void.
 */
__device__ ATTR_NO_INLINE void rocshmem_ctx_quiet(rocshmem_ctx_t ctx);

__device__ ATTR_NO_INLINE void rocshmem_quiet();

/**
 * @brief Completes all previous operations posted to this context for PEs in the
 *        `target_pes` array.
 *
 * @param[in] ctx Context with which to perform this operation.
 *
 * @param[in] target_pes Address of target PE array where the operations need to be completed.
 *
 * @param[in] npes The number of PEs in the target PE array.
 *
 * @return void.
 */

__device__ ATTR_NO_INLINE void rocshmem_ctx_pe_quiet(rocshmem_ctx_t ctx, const int *target_pes, size_t npes);

__device__ ATTR_NO_INLINE void rocshmem_pe_quiet(const int *target_pes, size_t npes);

/**
 * @brief Query the total number of PEs.
 *
 * Can be called per thread with no performance penalty.
 *
 * @param[in] ctx GPU side handle.
 *
 * @return Total number of PEs.
 */
__device__ int rocshmem_ctx_n_pes(rocshmem_ctx_t ctx);

/**
 * @brief Query for the number of PEs.
 *
 * @return Number of PEs.
 */
__device__ int rocshmem_n_pes();

/**
 * @brief Query the PE ID of the caller.
 *
 * Can be called per thread with no performance penalty.
 *
 * @param[in] ctx GPU side handle
 *
 * @return PE ID of the caller.
 */
__device__ int rocshmem_ctx_my_pe(rocshmem_ctx_t ctx);

/**
 * @brief Query the PE ID of the caller.
 *
 * @return PE ID of the caller.
 */
__device__ int rocshmem_my_pe();

/**
 * @brief Query the number of PEs in a team.
 *
 * @param[in] team The team to query the number of PEs from.
 *
 * @return Number of PEs in the provided team.
 */
__device__ int rocshmem_team_n_pes(rocshmem_team_t team);

/**
 * @brief Query the PE ID of the caller in a team.
 *
 * @param[in] team The team to query PE ID in.
 *
 * @return PE ID of the caller in the provided team.
 */
__device__ int rocshmem_team_my_pe(rocshmem_team_t team);

/**
 * @brief Translate the PE in src_team to that in dest_team.
 *
 * @param[in] src_team  Handle of the team from which to translate
 * @param[in] src_pe    PE-of-interest's index in src_team
 * @param[in] dest_team Handle of the team to which to translate
 *
 * @return PE of src_pe in dest_team. If any input is invalid
 *         or if src_pe is not in both source and destination
 *         teams, a value of -1 is returned.
 */
__device__ int rocshmem_team_translate_pe(rocshmem_team_t src_team,
                                           int src_pe,
                                           rocshmem_team_t dest_team);

__device__ ATTR_NO_INLINE void rocshmem_ctx_threadfence_system(
    rocshmem_ctx_t ctx);

__device__ ATTR_NO_INLINE void rocshmem_threadfence_system();

}  // namespace rocshmem

#endif  // LIBRARY_INCLUDE_ROCSHMEM_HPP
