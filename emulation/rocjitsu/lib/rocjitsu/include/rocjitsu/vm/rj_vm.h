// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rj_vm.h
/// @brief Public C API for creating and running a rocjitsu virtual machine.

#ifndef ROCJITSU_VM_RJ_VM_H_
#define ROCJITSU_VM_RJ_VM_H_

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/base/rj_status.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// @addtogroup vm
/// @{

/// @brief Opaque VM handle.
///
/// @details Represents a fully configured virtual machine including topology,
/// memory, loaded programs, and pending dispatches. All configuration is driven
/// by the JSON config passed to rj_vm_create or rj_vm_create_from_string.
///
/// On Linux, a native embedding host can leave descriptors 0 through 2
/// vacant. VM operations that acquire files temporarily occupy vacancies
/// with non-writable guards. Serialize closes and redirects into vacant
/// slots with these operations. Native dup2/dup3 can redirect a slot
/// that stays occupied.
typedef struct rj_vm_t rj_vm_t;

/// @brief Platform-specific handle type (fd on Linux, HANDLE on Windows).
typedef int rj_handle_t;

/// @brief Connecting client's process ID, in fixed-width form.
/// @details Kept ABI-stable and OS agnostic so we don't depend on the
/// platform width of a process ID.
typedef int32_t rj_client_pid_t;

/// @brief VM creation mode.
typedef enum rj_vm_mode_t {
  /// @brief Standalone simulation. Engine runs with configured tick limit.
  /// Topology and driver are not initialized — the caller drives the
  /// simulation via rj_vm_step or rj_vm_run.
  RJ_VM_MODE_DEFAULT = 0,
  /// @brief Single-process serving through the C API or LD_PRELOAD interposer.
  /// Topology is generated, the driver is opened for in-process KFD commands,
  /// and the engine's tick limit is removed. Creation does not start execution:
  /// a C API host drives the engine through rj_vm_step or rj_vm_run.
  /// The interposer is not required for C API use.
  RJ_VM_MODE_LOCAL = 1,
  /// @brief Multi-process serving (daemon). Same as LOCAL, plus all GPU
  /// allocations have shareable backing handles (memfds or opaque tokens)
  /// transferable via SCM_RIGHTS. Map them with rj_vm_map_shared_mem.
  /// Used by the rocjitsu CLI in daemon mode to host the
  /// simulator on behalf of remote client processes.
  RJ_VM_MODE_DAEMON = 2,
} rj_vm_mode_t;

/// @brief Device command descriptor for rj_vm_execute.
/// @details Map shared_handle with rj_vm_map_shared_mem; it may be an opaque
/// token rather than a memfd. The VM owns the handle; the caller must not close it.
typedef struct rj_vm_cmd_t {
  uint32_t cmd;               ///< Platform-specific command number.
  void *buf;                  ///< Command arguments buffer (with inlined arrays).
  size_t buf_size;            ///< Total size of the arguments buffer.
  int32_t result;             ///< [out] Return code (0 on success, negative errno on failure).
  rj_handle_t shared_handle;  ///< [out] Borrowed backing handle, or -1; owned by the VM.
  rj_handle_t in_handle;      ///< [in,out] Client-provided fd (e.g. debugger notifier), or -1.
  rj_handle_t in_mem_handle;  ///< [in,out] Debugger-authorized target /proc/pid/mem fd, or -1.
  rj_handle_t in_proc_handle; ///< [in] Pinned target /proc/pid directory fd, or -1.
} rj_vm_cmd_t;

/// @brief Device memory mapping descriptor.
typedef struct rj_vm_map_t {
  uint64_t addr;   ///< Requested mapping address.
  uint64_t length; ///< Length in bytes to map.
  /// Platform/KFD-encoded offset for rj_vm_device_map{,_as}; page-aligned byte
  /// offset within the backing for rj_vm_map_shared_mem.
  int64_t offset;
  uint32_t prot;        ///< Memory protection flags.
  uint32_t flags;       ///< Mapping flags.
  uint64_t mapped_addr; ///< [out] Address the mapping was placed at.
  int32_t map_errno;    ///< [out] errno captured at the failing mmap (0 on success).
} rj_vm_map_t;

/// @brief Device memory unmapping descriptor.
typedef struct rj_vm_unmap_t {
  uint64_t addr;   ///< Address of the mapping to unmap.
  uint64_t length; ///< Length in bytes to unmap.
} rj_vm_unmap_t;

/// @brief Simulated GPU metadata needed by daemon clients.
typedef struct rj_vm_gpu_info_t {
  uint32_t present; ///< Non-zero when this payload was populated.

  uint32_t gpu_id;
  uint32_t gfx_target_version;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t family_id;
  uint64_t unique_id;
  uint32_t location_id;
  uint32_t domain;
  uint64_t hive_id;
  uint32_t drm_render_minor;
  uint32_t revision_id;
  uint32_t pci_revision_id;

  uint32_t simd_count;
  uint32_t max_waves_per_simd;
  uint32_t num_shader_engines;
  uint32_t num_shader_arrays_per_engine;
  uint32_t num_cu_per_sh;
  uint32_t simd_per_cu;
  uint32_t wave_front_size;
  uint32_t num_xcc;
  uint32_t max_slots_scratch_cu;

  uint64_t local_mem_size;
  uint64_t visible_vram_size;
  uint32_t control_stack_size;
  uint32_t context_save_size;
  uint32_t vram_type;
  uint32_t lds_size_kb;
  uint32_t mem_width;
  uint32_t mem_clk_max;

  uint32_t l1_size_kb;
  uint32_t l1_line_size;
  uint32_t l1_assoc;
  uint32_t l2_size_kb;
  uint32_t l2_line_size;
  uint32_t l2_assoc;

  uint32_t num_sdma_engines;
  uint32_t num_sdma_xgmi_engines;
  uint32_t num_cp_queues;
  uint32_t max_engine_clk_fcompute;

  uint32_t capability;
  uint32_t capability2;
  uint64_t debug_prop;

  uint32_t fw_version;
  uint32_t sdma_fw_version;

  char marketing_name[128];
} rj_vm_gpu_info_t;

/// @brief Create a VM from a JSON configuration file.
///
/// @details Parses the JSON against the embedded FlatBuffers schema, constructs
/// the full component hierarchy, and loads any program binaries. The mode
/// parameter controls initialization depth — see rj_vm_mode_t.
/// @param[in] json_path Path to the JSON config file.
/// @param[in] mode VM creation mode (DEFAULT, LOCAL, or DAEMON).
/// @param[out] vm The newly created VM handle.
/// @retval ROCJITSU_STATUS_SUCCESS VM was created successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL.
/// @retval ROCJITSU_STATUS_INVALID_FILE The file could not be opened or read,
/// config parsing or validation failed, or an exception was caught during VM creation.
/// @retval ROCJITSU_STATUS_ERROR The loaded configuration does not contain a SoC.
RJ_API_EXPORT rj_status_t rj_vm_create(const char *json_path, rj_vm_mode_t mode, rj_vm_t **vm);

/// @brief Create a VM from only one named system node in a JSON file.
/// @details The node must exist and must agree with `local_node` in the file,
/// when present. A NULL or empty node uses JSON `local_node`; if neither
/// selects a node, the graph must contain exactly one node.
RJ_API_EXPORT rj_status_t rj_vm_create_for_node(const char *json_path, const char *node_id,
                                                rj_vm_mode_t mode, rj_vm_t **vm);

/// @brief Create a VM from a JSON configuration string.
///
/// @param[in] json JSON configuration string.
/// @param[in] mode VM creation mode (DEFAULT, LOCAL, or DAEMON).
/// @param[out] vm The newly created VM handle.
/// @retval ROCJITSU_STATUS_SUCCESS VM was created successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL, config parsing
/// or validation failed, or an exception was caught during VM creation.
/// @retval ROCJITSU_STATUS_ERROR The loaded configuration does not contain a SoC.
RJ_API_EXPORT rj_status_t rj_vm_create_from_string(const char *json, rj_vm_mode_t mode,
                                                   rj_vm_t **vm);

/// @brief Create a VM from one named system node in a JSON string.
RJ_API_EXPORT rj_status_t rj_vm_create_from_string_for_node(const char *json, const char *node_id,
                                                            rj_vm_mode_t mode, rj_vm_t **vm);

/// @brief Load and attach the execution plugins declared in a config to a VM.
///
/// @details Parses the `plugins` and `sinks` sections of the
/// config and attaches the resulting plugin group to the VM's SoC. This is the
/// C-API equivalent of what the LD_PRELOAD interposer and the rocjitsu CLI do
/// through the C++ PluginLoader, so a C-API host (e.g. the mirage daemon) can
/// enable plugins without linking the simulator's C++ ABI. Call after
/// rj_vm_create / rj_vm_create_from_string; repeated calls are allowed before
/// the first rj_vm_step or rj_vm_run. A config with
/// no `plugins` clears the user plugins; the built-in statistics adapter remains
/// active when execution metrics are selected. Plugin load failures are
/// best-effort unless the config sets the top-level
/// `require_all_plugins` boolean to true. This function must complete before the
/// first rj_vm_step or rj_vm_run call and must not overlap either call; that
/// ordering keeps plugin initialization and replacement outside the
/// simulation-callback interval. Admission failures preserve the installed group
/// and its active state. Register-hazard observers require ordinary wait checking
/// enabled and XCNT checking disabled on every CU.
/// Exceptions during shutdown, replacement, or initialization
/// are translated to errors without a state-preservation guarantee. To reconfigure
/// a single-instance plugin such as Perfsim, first pass an empty string to remove
/// the user plugins, then load the new config. This removes the old user plugins
/// before the replacement is validated; a rejected replacement leaves no user
/// plugins, while the selected built-in statistics adapter remains active.
/// @param[in] vm VM handle from rj_vm_create / rj_vm_create_from_string.
/// @param[in] config_json The full config-file JSON containing the plugin
///            configuration; it may differ from the text used to create the VM.
///            Never NULL. An empty string removes the user plugins while retaining
///            the built-in statistics adapter when execution metrics are selected.
///            A non-empty config must be a JSON object.
/// @param[in] plugin_dir Trusted directory to load plugin shared objects from
///            by explicit path — required in daemon mode, where the process is
///            not re-exec'd and cannot rely on a launcher-populated
///            LD_LIBRARY_PATH. NULL or empty first checks for the exact plugin
///            soname beside the library; an adjacent file wins even when it
///            cannot be loaded. Only when no adjacent file exists does lookup
///            fall back to the dynamic-linker search path. Pass an explicit
///            directory to select a different plugin version.
/// @retval ROCJITSU_STATUS_SUCCESS Plugins were configured (or none declared).
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL, or plugin
///            admission rejected the config (invalid JSON/object/options or a
///            required plugin could not be loaded). The installed group and its
///            active state are unchanged.
/// @retval ROCJITSU_STATUS_ERROR The VM has no SoC, or an exception occurred during
///            configuration, replacement, or initialization. The installed group
///            and active state may have changed.
RJ_API_EXPORT rj_status_t rj_vm_load_plugins(rj_vm_t *vm, const char *config_json,
                                             const char *plugin_dir);

/// @brief Increment the VM's reference count.
///
/// @details Use this to share a VM handle across multiple owners. Each call
/// must be balanced by a corresponding rj_vm_release.
/// @param[in] vm VM handle (may be NULL, in which case this is a no-op).
RJ_API_EXPORT void rj_vm_retain(rj_vm_t *vm);

/// @brief Decrement the VM's reference count.
///
/// @details If the VM has been destroyed (via rj_vm_destroy) and the reference
/// count reaches 0, the backing memory is freed.
/// @param[in] vm VM handle (may be NULL, in which case this is a no-op).
RJ_API_EXPORT void rj_vm_release(rj_vm_t *vm);

/// @brief Close all processes and mark a VM for destruction only on success.
///
/// @details The host must first stop and join an asynchronous rj_vm_run call.
/// If a final process writeback fails, the VM, plugins, and reference-count
/// state remain intact. The caller retains the same handle and may retry.
/// @param[in] vm VM to destroy (may be NULL).
/// @retval ROCJITSU_STATUS_SUCCESS All process closes completed and the VM was
/// marked for destruction.
/// @retval ROCJITSU_STATUS_ERROR A process close failed; errno holds the driver
/// error and the handle remains valid for retry.
RJ_API_EXPORT rj_status_t rj_vm_destroy_checked(rj_vm_t *vm);

/// @brief Compatibility wrapper for rj_vm_destroy_checked.
///
/// @details If the reference count is already 0, frees immediately. Otherwise,
/// the VM is freed when the last rj_vm_release drops the reference count to 0.
/// No rj_vm_step or rj_vm_run call may be active. An asynchronous host must call
/// rj_vm_request_exit and wait for rj_vm_run to return before destroying the VM;
/// this ensures plugin shutdown cannot overlap simulation callbacks. If final
/// process close fails, this void wrapper retains the VM and logs a diagnostic;
/// callers that need completion or retry must use rj_vm_destroy_checked.
/// @param[in] vm VM to destroy (may be NULL).
RJ_API_EXPORT void rj_vm_destroy(rj_vm_t *vm);

/// @brief Step the entire VM by one tick.
///
/// @details Processes all simulation events at the next timestamp, advancing the
/// simulation by one tick. Stepping is supported only for single-partition VMs;
/// use rj_vm_run() when the configuration has multiple engine partitions. This
/// call must not overlap rj_vm_load_plugins or rj_vm_destroy.
/// @param[in] vm VM handle.
/// @param[out] active Non-zero if any wavefront is still executing. Written only
/// on success.
/// @retval ROCJITSU_STATUS_SUCCESS Step completed successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT @p vm is NULL.
/// @retval ROCJITSU_STATUS_ERROR The VM has no SoC or execution failed.
/// @retval ROCJITSU_STATUS_UNSUPPORTED The VM has multiple engine partitions.
RJ_API_EXPORT rj_status_t rj_vm_step(rj_vm_t *vm, int *active);

/// @brief Run the VM to completion or until its finite horizon stops it.
///
/// @details Runs the simulation to completion. Terminates when all primary
/// components signal completion, the tick limit from the configuration is
/// reached, or quiescence is detected. A finite run also terminates at the last
/// processed tick when a primary remains active but no work is queued; an
/// unlimited run continues waiting for future async work. This call must not
/// overlap rj_vm_load_plugins or rj_vm_destroy.
/// @param[in] vm VM handle.
/// @param[out] ticks_executed Number of ticks actually executed (may be NULL).
/// @retval ROCJITSU_STATUS_SUCCESS Simulation completed successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT @p vm is NULL.
RJ_API_EXPORT rj_status_t rj_vm_run(rj_vm_t *vm, uint64_t *ticks_executed);

/// @brief Save a VM checkpoint to disk.
/// @param[in] vm VM handle.
/// @param[in] path Output file path for the checkpoint.
/// @param[in] tick Simulation tick to record as the checkpoint timestamp.
/// @retval ROCJITSU_STATUS_SUCCESS Checkpoint saved successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT @p vm or @p path is NULL.
/// @retval ROCJITSU_STATUS_UNSUPPORTED The VM has multiple GPUs.
/// @retval ROCJITSU_STATUS_ERROR Serialization or I/O failed.
RJ_API_EXPORT rj_status_t rj_vm_save_checkpoint(const rj_vm_t *vm, const char *path, uint64_t tick);

/// @brief Restore a VM from a checkpoint file.
/// @param[in] path Path to the checkpoint file.
/// @param[out] vm The restored VM handle.
/// @retval ROCJITSU_STATUS_SUCCESS VM restored successfully.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL.
/// @retval ROCJITSU_STATUS_INVALID_FILE The checkpoint file could not be opened, read, or
/// deserialized, or contains invalid execution-thread allocation metadata.
/// @retval ROCJITSU_STATUS_ERROR The restored configuration does not contain a SoC.
RJ_API_EXPORT rj_status_t rj_vm_restore_checkpoint(const char *path, rj_vm_t **vm);

/// @brief Execute a device command (local mode — uses the local process).
/// @param[in] vm VM handle.
/// @param[in,out] cmd Command descriptor.
RJ_API_EXPORT rj_status_t rj_vm_execute(rj_vm_t *vm, rj_vm_cmd_t *cmd);

/// @brief Execute a device command for a specific process (daemon mode).
///
/// @details In daemon mode, if @p cmd carries a client-provided input fd in
/// cmd->in_handle (e.g. the debugger's notifier pipe for AMDKFD_IOC_DBG_TRAP
/// ENABLE), the VM substitutes it into the command payload and, on success,
/// adopts it — clearing cmd->in_handle to -1 so the caller does not close the
/// descriptor. If the command does not consume the fd, cmd->in_handle is left
/// unchanged for the caller to reclaim. Set cmd->in_handle to -1 when there is
/// no fd to transfer.
/// @param[in] vm VM handle.
/// @param[in] process_id The target process ID.
/// @param[in,out] cmd Command descriptor.
RJ_API_EXPORT rj_status_t rj_vm_execute_as(rj_vm_t *vm, uint32_t process_id, rj_vm_cmd_t *cmd);

/// @brief Open the VM's simulated device and create (or reuse) a KFD process.
/// @param[in] vm VM handle.
/// @param[in] client_pid Connecting client's OS PID for daemon mode (enables
///   cross-process memory access and process reuse); pass 0 in local mode where
///   there is no separate client process. If a process already exists for a
///   nonzero client_pid, it is reused.
/// @param[out] process_id The simulator's process handle (may be NULL).
RJ_API_EXPORT rj_status_t rj_vm_device_open(rj_vm_t *vm, rj_client_pid_t client_pid,
                                            uint32_t *process_id);

/// @brief Close a specific KFD process by ID.
/// @param[in] vm VM handle.
/// @param[in] process_id The process ID to close (0 closes the local process).
/// @return ROCJITSU_STATUS_SUCCESS on completion, or ROCJITSU_STATUS_ERROR with
/// errno set to the driver's failure code. A failed final close remains retryable
/// with the same process ID while the VM remains alive.
RJ_API_EXPORT rj_status_t rj_vm_device_close(rj_vm_t *vm, uint32_t process_id);

/// @brief Close every registered KFD process, waking any parked event waiters.
/// @details Daemon-teardown helper: closes all live processes so client threads
/// blocked in an infinite-timeout WAIT_EVENTS unblock and can be joined. It also
/// retries pending final closes and reports the first failure after visiting all
/// processes.
/// @param[in] vm VM handle.
/// @return ROCJITSU_STATUS_SUCCESS when all closes complete, or
/// ROCJITSU_STATUS_ERROR with errno set to the first driver's failure code.
RJ_API_EXPORT rj_status_t rj_vm_close_all_devices(rj_vm_t *vm);

/// @brief Map device memory (local mode).
/// @param[in] vm VM handle.
/// @param[in,out] map Mapping descriptor; mapped_addr is set on success.
RJ_API_EXPORT rj_status_t rj_vm_device_map(rj_vm_t *vm, rj_vm_map_t *map);

/// @brief Map device memory for a specific process (daemon mode).
RJ_API_EXPORT rj_status_t rj_vm_device_map_as(rj_vm_t *vm, uint32_t process_id, rj_vm_map_t *map);

/// @brief Unmap device memory (local mode).
/// @param[in] vm VM handle.
/// @param[in] unmap Unmapping descriptor.
/// @return ROCJITSU_STATUS_SUCCESS on completion, or ROCJITSU_STATUS_ERROR with
/// errno from the driver when unmapping fails.
RJ_API_EXPORT rj_status_t rj_vm_device_unmap(rj_vm_t *vm, rj_vm_unmap_t *unmap);

/// @brief Unmap device memory for a specific process (daemon mode).
/// @return ROCJITSU_STATUS_SUCCESS on completion, or ROCJITSU_STATUS_ERROR with
/// errno from the driver when unmapping fails.
RJ_API_EXPORT rj_status_t rj_vm_device_unmap_as(rj_vm_t *vm, uint32_t process_id,
                                                rj_vm_unmap_t *unmap);

/// @brief Get the KFD gpu_id for the simulated device.
/// @param[in] vm VM handle.
/// @param[out] gpu_id The gpu_id value.
RJ_API_EXPORT rj_status_t rj_vm_gpu_id(rj_vm_t *vm, uint32_t *gpu_id);

/// @brief Get the sysfs topology directory path.
/// @param[in] vm VM handle.
/// @param[out] path Pointer to the topology path string (owned by the VM).
RJ_API_EXPORT rj_status_t rj_vm_topology_path(rj_vm_t *vm, const char **path);

/// @brief Get the DRM sysfs directory path.
/// @param[in] vm VM handle.
/// @param[out] path Pointer to the DRM path string (owned by the VM).
RJ_API_EXPORT rj_status_t rj_vm_drm_path(rj_vm_t *vm, const char **path);

/// @brief Get simulated GPU metadata.
/// @param[in] vm VM handle.
/// @param[out] info Simulated GPU metadata.
RJ_API_EXPORT rj_status_t rj_vm_gpu_info(rj_vm_t *vm, rj_vm_gpu_info_t *info);

/// @brief Get the number of node-local GPUs published by this VM.
RJ_API_EXPORT rj_status_t rj_vm_gpu_count(rj_vm_t *vm, uint32_t *count);

/// @brief Get metadata for one node-local GPU ordinal.
RJ_API_EXPORT rj_status_t rj_vm_gpu_info_at(rj_vm_t *vm, uint32_t ordinal, rj_vm_gpu_info_t *info);

/// @brief Get the borrowed backing memory handle (local mode).
/// @details The VM retains ownership; the caller must not close the handle.
/// The handle may be an opaque token; use rj_vm_map_shared_mem rather than
/// assuming it supports host mmap or file I/O. Returns -1 when no backing exists.
RJ_API_EXPORT rj_status_t rj_vm_get_shared_mem(rj_vm_t *vm, int64_t offset, rj_handle_t *handle);

/// @brief Get the borrowed backing memory handle for a specific process (daemon mode).
/// @details The VM retains ownership; the caller must not close the handle.
/// Mapping and lifetime rules are the same as for rj_vm_get_shared_mem.
RJ_API_EXPORT rj_status_t rj_vm_get_shared_mem_as(rj_vm_t *vm, uint32_t process_id, int64_t offset,
                                                  rj_handle_t *handle);

/// @brief Map a shared backing handle into the calling process without preloading.
/// @details Accepts handles from rj_vm_get_shared_mem{,_as}, rj_vm_cmd_t::shared_handle,
/// or their dup/SCM_RIGHTS aliases. The handle is borrowed and is not closed.
/// Retain the allocation size separately and transfer it alongside the descriptor
/// with SCM_RIGHTS. Non-preloaded host fstat/lseek cannot query a token's backing
/// size; map->length comes from that retained size and the requested view.
/// map->offset is a byte offset within the backing, not a KFD mmap offset.
/// Use MAP_SHARED, a nonnegative page-aligned offset, and a nonempty range
/// within the allocation. Supported flags are MAP_SHARED with optional MAP_FIXED,
/// MAP_FIXED_NOREPLACE, and MAP_32BIT where available. All other flags (including
/// MAP_PRIVATE, MAP_ANONYMOUS, and MAP_LOCKED) and invalid ranges fail with EINVAL
/// for both backing forms. Opaque tokens do not support file I/O.
/// Token mappings require a live creating keeper, the same IPC namespace, and current System V IPC
/// permissions; failures report ESTALE, EXDEV, or EACCES respectively.
/// On success the caller owns the view and may use host munmap/mprotect.
/// Views outlive handles, but the caller must stop simulator access before
/// unmapping or changing protections. Keep librocjitsu loaded while using this API.
/// @param[in] handle Backing descriptor, valid for the duration of this call.
/// @param[in,out] map Host mapping parameters and result.
/// @retval ROCJITSU_STATUS_SUCCESS Mapping succeeded; map_errno is zero.
/// @retval ROCJITSU_STATUS_ERROR Mapping failed; mapped_addr is MAP_FAILED and
/// map_errno contains the host error.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT map is NULL.
RJ_API_EXPORT rj_status_t rj_vm_map_shared_mem(rj_handle_t handle, rj_vm_map_t *map);
/// @brief Duplicate a process backing handle for transfer to another process.
/// @details The caller owns and must close a nonnegative handle. Returns
/// ROCJITSU_STATUS_SUCCESS with -1 in @p handle when no backing exists, or
/// ROCJITSU_STATUS_ERROR with -1 when duplication fails.
RJ_API_EXPORT rj_status_t rj_vm_dup_shared_mem_as(rj_vm_t *vm, uint32_t process_id, int64_t offset,
                                                  rj_handle_t *handle);

/// @brief Request the simulation engine to stop.
///
/// @details Thread-safe. Signals the engine's run() loop to exit at the next
/// opportunity. Use this before joining an engine thread to ensure clean
/// shutdown without use-after-free.
/// @param[in] vm VM handle.
/// @param[in] reason Human-readable reason for stopping (may be NULL).
RJ_API_EXPORT void rj_vm_request_exit(rj_vm_t *vm, const char *reason);

/// @}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // ROCJITSU_VM_RJ_VM_H_
