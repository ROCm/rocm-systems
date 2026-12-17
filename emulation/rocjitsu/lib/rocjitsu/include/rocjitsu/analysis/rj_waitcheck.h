// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file rj_waitcheck.h
/// @brief Experimental C API for synchronous wait-hazard analysis of AMDGPU code objects.
///
/// @warning This API may change or be removed without notice. Source and
/// binary compatibility across releases are not guaranteed.
///
/// @details The dedicated `librocjitsu_waitcheck.so.1` implements this API
/// without initializing ROCR or the rocjitsu VM or starting background threads.
/// Once all calls and callbacks return, callers may discard borrowed pointers
/// and unload the library. The library retains no analysis state across calls.
/// The full `librocjitsu.so` also exports these symbols. Only the dedicated
/// library supports unloading.
///
/// Callbacks must not throw. Like the other rocjitsu code object APIs, the
/// checker runs with exceptions disabled. Allocation failure is fatal.
/// C clients must use a compiler ABI with 32-bit enums.

#ifndef ROCJITSU_ANALYSIS_RJ_WAITCHECK_H_
#define ROCJITSU_ANALYSIS_RJ_WAITCHECK_H_

#include "rocjitsu/base/rj_compiler.h"
#include "rocjitsu/base/rj_status.h"
#include "rocjitsu/code/rj_code.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// @addtogroup code
/// @{

/// @brief Current layout version of the experimental waitcheck C structures.
#define ROCJITSU_EXPERIMENTAL_WAITCHECK_ABI_VERSION 1U

/// @brief Machine-readable waitcheck diagnostic code.
///
/// @details The counter, access and register fields provide instruction-specific detail.
#ifdef __cplusplus
typedef enum rj_experimental_waitcheck_diagnostic_code_e : uint32_t {
#else
typedef enum rj_experimental_waitcheck_diagnostic_code_e {
#endif
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_UNKNOWN = 0,
  /// @brief An ordinary wait counter was missing or too weak.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_WAIT_COUNTER = 1,
  /// @brief An SGPR dependency requires an s_wait_alu depctr wait.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_SGPR_DEPCTR = 2,
  /// @brief depctr_vm_vsrc(0) is required immediately before async barrier arrival.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_PRE_WAIT = 3,
  /// @brief depctr_vm_vsrc(0) is required immediately after async barrier arrival.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_ASYNC_BARRIER_POST_WAIT = 4,
  /// @brief The encoded wait_va_vdst value is too weak.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_DIAGNOSTIC_VA_VDST = 5
} rj_experimental_waitcheck_diagnostic_code_t;

/// @brief Hardware wait counter associated with a diagnostic.
/// @details Interpret this field together with the result target. On gfx90a,
/// gfx942, and gfx950, LOAD is vmcnt, DS is lgkmcnt, and EXP is expcnt; stores,
/// image samples, and BVH operations share vmcnt rather than a separate STORE,
/// SAMPLE, or BVH counter. On gfx1100, gfx1150, and gfx1151, LOAD is vmcnt,
/// STORE is vscnt, DS is lgkmcnt, and EXP is expcnt. In particular, scalar
/// memory and LDS both use DS on these legacy targets. On gfx1200 and newer,
/// LOAD, STORE, DS, KM, SAMPLE, BVH, and EXP name their separate wait fields.
/// A counter value identifies the hardware wait field, not the operation class.
typedef enum rj_experimental_waitcheck_counter_e {
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_LOAD = 0,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_STORE,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_DS,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_KM,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_SAMPLE,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_BVH,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_EXP,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_X,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_ASYNC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_TENSOR,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_VM_VSRC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_VA_VDST,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_DEPCTR,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_INVALID
} rj_experimental_waitcheck_counter_t;

/// @brief How an instruction conflicts with an outstanding operation.
typedef enum rj_experimental_waitcheck_access_e {
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_USE = 0,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_DEF,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_MEMORY_ORDER,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_PROGRAM_END,
  /// @brief An outstanding SGPR dependency reaches a call, return, or indirect branch.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_CONTROL_TRANSFER,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_ACCESS_INVALID
} rj_experimental_waitcheck_access_t;

/// @brief ISA register file associated with a diagnostic.
typedef enum rj_experimental_waitcheck_register_class_e {
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_SGPR = 0,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_VGPR,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_ACC_VGPR,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_EXEC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_VCC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_SCC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_M0,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_FLAT_SCRATCH,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_TTMP,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_PC,
  ROCJITSU_EXPERIMENTAL_WAITCHECK_REGISTER_INVALID
} rj_experimental_waitcheck_register_class_t;

/// @brief Contiguous register range implicated in a diagnostic.
typedef struct rj_experimental_waitcheck_register_s {
  rj_experimental_waitcheck_register_class_t register_class;
  uint16_t index;
  /// @brief Width in 32-bit register lanes.
  uint8_t width;
} rj_experimental_waitcheck_register_t;

/// @brief One missing or too-weak wait diagnostic.
///
/// @details String pointers are borrowed and remain valid only for the duration
/// of the diagnostic callback.
typedef struct rj_experimental_waitcheck_diagnostic_s {
  /// @brief Size of this structure supplied by the library.
  size_t struct_size;
  /// @brief ABI version used to populate this structure.
  uint32_t abi_version;
  /// @brief Nonzero when this diagnostic is attributed to a kernel descriptor.
  uint32_t has_kernel;
  /// @brief Kernel symbol name, or NULL when no kernel identity is available.
  const char *kernel_name;
  /// @brief Kernel entry-point byte offset in `.text`.
  uint64_t kernel_entry_offset;
  rj_experimental_waitcheck_counter_t counter;
  rj_experimental_waitcheck_access_t access;
  rj_experimental_waitcheck_register_t reg;
  const char *section_name;
  uint64_t section_offset;
  uint64_t file_offset;
  const char *instruction;
  uint64_t producer_section_offset;
  uint64_t producer_file_offset;
  const char *producer_instruction;
  uint32_t required_count;
  const char *message;
  /// @brief Machine-readable diagnostic code.
  rj_experimental_waitcheck_diagnostic_code_t code;
  /// @brief Always zero. Occupies the tail padding of the original layout so
  /// that fields after it lie beyond the struct_size of older libraries.
  uint32_t reserved0;
  /// @brief Nonzero when a path search for this diagnostic was inconclusive.
  /// @details The analysis could neither confirm nor rule out a path that
  /// reaches the consumer with the operation pending, and reports the
  /// diagnostic conservatively. A search can reach its state limit, or meet
  /// state it does not model, such as a vector-skip mode set from an unknown
  /// SGPR value. Read only when struct_size is at least
  /// offsetof(rj_experimental_waitcheck_diagnostic_t, path_search_incomplete) +
  /// sizeof(uint32_t).
  uint32_t path_search_incomplete;
} rj_experimental_waitcheck_diagnostic_t;

/// @brief Receives one wait-hazard diagnostic during a synchronous analysis call.
typedef void (*rj_experimental_waitcheck_diagnostic_callback_t)(
    const rj_experimental_waitcheck_diagnostic_t *diagnostic, void *user_data);

/// @brief Classification for emitted-wait counter-parity findings.
#ifdef __cplusplus
typedef enum rj_experimental_waitcheck_counter_parity_kind_e : uint32_t {
#else
typedef enum rj_experimental_waitcheck_counter_parity_kind_e {
#endif
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNKNOWN = 0,
  /// @brief Waitcheck modeled a dependency, but its required N was greater
  /// than the compiler-emitted M.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_MODELED_UNDERACCOUNTING = 1,
  /// @brief The compiler emitted a non-sentinel wait, but waitcheck modeled no
  /// dependency for that counter before the guarded instruction.
  ROCJITSU_EXPERIMENTAL_WAITCHECK_COUNTER_PARITY_UNMODELED_EMITTED_WAIT = 2
} rj_experimental_waitcheck_counter_parity_kind_t;

/// @brief One compiler-emitted wait field stronger than waitcheck's requirement.
///
/// @details Lower counter values are stronger. Therefore required_count greater
/// than emitted_count is a false-negative candidate. String pointers are
/// borrowed and remain valid only for the duration of the callback.
typedef struct rj_experimental_waitcheck_counter_parity_diagnostic_s {
  size_t struct_size;
  uint32_t abi_version;
  rj_experimental_waitcheck_counter_parity_kind_t kind;
  uint32_t has_kernel;
  const char *kernel_name;
  uint64_t kernel_entry_offset;
  rj_experimental_waitcheck_counter_t counter;
  uint32_t emitted_count;
  uint32_t required_count;
  uint32_t has_required_dependency;
  rj_experimental_waitcheck_access_t access;
  rj_experimental_waitcheck_register_t reg;
  const char *section_name;
  uint64_t wait_section_offset;
  uint64_t wait_file_offset;
  const char *wait_instruction;
  uint64_t consumer_section_offset;
  uint64_t consumer_file_offset;
  const char *consumer_instruction;
  uint64_t producer_section_offset;
  uint64_t producer_file_offset;
  const char *producer_instruction;
  const char *message;
} rj_experimental_waitcheck_counter_parity_diagnostic_t;

/// @brief Receives one counter-parity finding during synchronous analysis.
typedef void (*rj_experimental_waitcheck_counter_parity_callback_t)(
    const rj_experimental_waitcheck_counter_parity_diagnostic_t *diagnostic, void *user_data);

/// @brief Receives a human-readable explanation when analysis cannot complete.
///
/// @details The message pointer is borrowed and remains valid only for the
/// duration of the callback.
typedef void (*rj_experimental_waitcheck_error_callback_t)(const char *message, void *user_data);

/// @brief Options for one synchronous waitcheck analysis.
typedef struct rj_experimental_waitcheck_options_s {
  /// @brief Caller allocation size, initialized by rj_experimental_waitcheck_options_init().
  size_t struct_size;
  /// @brief ABI version, initialized by rj_experimental_waitcheck_options_init().
  uint32_t abi_version;
  /// @brief Maximum diagnostic callbacks. Zero suppresses callbacks while
  /// preserving the observed count; initialization selects an unlimited cap.
  size_t max_diagnostics;
  /// @brief Reachability-cache budget in bytes. Zero selects the library default.
  size_t max_reachability_cache_bytes;
  /// @brief Stop analysis after the first observed hazard when nonzero.
  uint32_t stop_after_first_diagnostic;
  /// @brief Optional diagnostic receiver.
  rj_experimental_waitcheck_diagnostic_callback_t diagnostic_callback;
  /// @brief Optional receiver for an analysis-error explanation.
  rj_experimental_waitcheck_error_callback_t error_callback;
  /// @brief Opaque value passed to all callbacks.
  void *user_data;
  /// @brief Enable intact emitted-wait counter-parity auditing when nonzero.
  ///
  /// @details Audits the wait-counter fields modeled for the code object's target.
  /// Findings are reported separately from the hazard-only passed field.
  uint32_t check_counter_parity;
  /// @brief Maximum counter-parity callbacks. Zero suppresses callbacks while
  /// preserving the observed count; initialization selects an unlimited cap.
  size_t max_counter_parity_diagnostics;
  /// @brief Optional receiver for counter-parity findings.
  rj_experimental_waitcheck_counter_parity_callback_t counter_parity_callback;
  /// @brief Wave size for entries without descriptors. Zero selects the target default
  /// for provisional analysis. An explicit 32 or 64 permits decoding a selected
  /// descriptorless entry, but its result remains incomplete without VGPR allocation.
  /// Descriptor-backed entries use their own wave size.
  uint32_t fallback_wavefront_size;
} rj_experimental_waitcheck_options_t;

/// @brief Aggregate result of one successful waitcheck analysis.
typedef struct rj_experimental_waitcheck_result_s {
  /// @brief Caller allocation size, initialized by rj_experimental_waitcheck_result_init().
  size_t struct_size;
  /// @brief ABI version used to populate this structure.
  uint32_t abi_version;
  /// @brief Target from the ELF machine flags, or ROCJITSU_CODE_TARGET_INVALID.
  /// @details The target is preserved even when waitcheck does not support it.
  rj_code_target_id_t target;
  size_t instructions_analyzed;
  size_t memory_events_tracked;
  size_t kernels_discovered;
  size_t kernels_analyzed;
  /// @brief Exact count on completed analysis, independent of callback limits.
  /// A lower bound when analysis is incomplete or stopped_early is nonzero.
  size_t diagnostics_observed;
  /// @brief Number of times diagnostic_callback was invoked.
  size_t diagnostics_reported;
  /// @brief Nonzero when analysis completed without any observed wait hazards.
  uint32_t passed;
  /// @brief Nonzero when diagnostic details were omitted because callbacks
  /// were disabled or limited, or analysis stopped early. Callback limits
  /// leave diagnostics_observed unchanged.
  uint32_t diagnostics_truncated;
  /// @brief Nonzero when stop_after_first_diagnostic ended analysis early.
  uint32_t stopped_early;
  size_t counter_parity_wait_groups;
  size_t counter_parity_fields_checked;
  size_t counter_parity_exact;
  /// Modeled counter under-accounting findings, excluding unmodeled waits.
  size_t counter_underaccounting_observed;
  size_t counter_unmodeled_wait_observed;
  size_t counter_parity_indeterminate_groups;
  /// @brief Number of times counter_parity_callback was invoked.
  size_t counter_parity_diagnostics_reported;
  /// @brief Nonzero when counter-parity detail callbacks were omitted or limited.
  uint32_t counter_parity_diagnostics_truncated;
  /// @brief Nonzero when the requested counter-parity model was available and ran.
  uint32_t counter_parity_evaluated;
} rj_experimental_waitcheck_result_t;

/// @brief Initialize waitcheck options to their defaults.
///
/// @details The defaults retain an implementation-defined reachability cache,
/// report every diagnostic, and do not stop early. Call this initializer with
/// the size of the allocated options structure before analysis.
///
/// @retval ROCJITSU_STATUS_SUCCESS The structure was initialized.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT @p options is NULL or
/// @p options_size is too small or truncates an option field.
RJ_API_EXPORT rj_status_t rj_experimental_waitcheck_options_init(
    rj_experimental_waitcheck_options_t *options, size_t options_size);

/// @brief Initialize a caller-owned result before analysis.
///
/// @details Callers must pass their allocation size and call this initializer
/// before each result is first used. The analysis functions reset the result
/// while preserving its caller-supplied allocation size.
///
/// @retval ROCJITSU_STATUS_SUCCESS The structure was initialized.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT @p result is NULL or
/// @p result_size is too small for this ABI version.
RJ_API_EXPORT rj_status_t rj_experimental_waitcheck_result_init(
    rj_experimental_waitcheck_result_t *result, size_t result_size);

/// @brief Return the lowercase name of a registered AMDGPU code target.
///
/// @details The returned static string is owned by the library. Unknown enum
/// values return `"unknown"`. Copy it before unloading the library if it must
/// outlive the call sequence.
RJ_API_EXPORT const char *rj_experimental_waitcheck_target_name(rj_code_target_id_t target);

/// @brief Return the lowercase spelling of a diagnostic code.
///
/// @details The returned static string is owned by the library. Unknown enum
/// values return `"unknown"`. Copy it before unloading the library if it must
/// outlive the call sequence.
RJ_API_EXPORT const char *
rj_experimental_waitcheck_diagnostic_code_name(rj_experimental_waitcheck_diagnostic_code_t code);

/// @brief Return the lowercase spelling of a counter-parity kind.
///
/// @details The returned static string is owned by the library. Unknown enum
/// values return `"unknown"`.
RJ_API_EXPORT const char *rj_experimental_waitcheck_counter_parity_kind_name(
    rj_experimental_waitcheck_counter_parity_kind_t kind);

/// @brief Synchronously analyze every kernel in an in-memory AMDGPU HSA code object.
///
/// @details The target is inferred from the ELF header. The function copies any
/// bytes it needs before returning, invokes callbacks on the calling thread, and
/// does not create worker threads. Independent calls are reentrant and may run
/// concurrently on different threads; each call invokes its callbacks on its
/// calling thread. Callers must externally synchronize any state shared between
/// calls. The input buffer need only remain valid until the function returns.
/// A complete analysis that finds a hazard returns SUCCESS with passed set to
/// zero. If analysis is incomplete or stops early, the result retains the
/// observed hazards. Unchecked paths could reach the same waits, so all
/// encountered parity groups are indeterminate and no parity callback runs.
///
/// @param[in] code_object AMDGPU HSA ELF image in memory.
/// @param[in] code_object_size Size of @p code_object in bytes.
/// @param[in] options Initialized analysis options, or NULL for defaults.
/// @param[in,out] result Initialized aggregate analysis result. The inferred
/// target is retained when parsing succeeds but later analysis fails.
/// @retval ROCJITSU_STATUS_SUCCESS Analysis completed, with or without hazards.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL or a
/// caller-owned structure was not initialized for this ABI version.
/// @retval ROCJITSU_STATUS_INVALID_CODE_OBJECT The buffer is malformed, is not a
/// final AMDGPU HSA code object, targets an unsupported architecture, cannot be
/// decoded completely, has loader writes into executable text or descriptors,
/// has an unresolved reachable successor, or exceeds a configured analysis limit. The result
/// preserves observed counts and sets passed to zero. Diagnostic callback limits still apply.
RJ_API_EXPORT rj_status_t rj_experimental_waitcheck_analyze(
    const void *code_object, size_t code_object_size,
    const rj_experimental_waitcheck_options_t *options, rj_experimental_waitcheck_result_t *result);

/// @brief Synchronously analyze one kernel in an in-memory AMDGPU HSA code object.
///
/// @details This has the same ownership, callback, target-inference, result, and
/// status semantics as rj_experimental_waitcheck_analyze(). It restricts
/// analysis to the entry at the supplied `.text` byte offset, including each
/// wave mode.
/// Descriptors sharing that entry and wave mode are merged conservatively
/// because their allocation bounds can differ at dispatch.
/// Counter parity covers only paths from this entry. Use
/// rj_experimental_waitcheck_analyze() before weakening a wait that other
/// entries can also reach.
/// A descriptorless entry requires an explicit fallback_wavefront_size of 32 or
/// 64 in @p options to decode the selected entry. Without VGPR allocation, the
/// result remains incomplete and returns ROCJITSU_STATUS_INVALID_CODE_OBJECT.
///
/// @param[in] code_object AMDGPU HSA ELF image in memory.
/// @param[in] code_object_size Size of @p code_object in bytes.
/// @param[in] kernel_entry_offset Kernel entry-point byte offset in `.text`.
/// Offset zero is valid. This is neither the signed descriptor-relative
/// kernel_code_entry_byte_offset nor the ELF virtual address. Diagnostic
/// kernel_entry_offset values use this same section-relative unit.
/// @param[in] options Initialized analysis options, or NULL for defaults.
/// @param[in,out] result Initialized aggregate analysis result. The inferred
/// target is retained when parsing succeeds but later analysis fails.
/// @retval ROCJITSU_STATUS_SUCCESS Analysis completed, with or without hazards.
/// @retval ROCJITSU_STATUS_INVALID_ARGUMENT A required argument is NULL or
/// @p kernel_entry_offset is not present.
/// @retval ROCJITSU_STATUS_INVALID_CODE_OBJECT The buffer is malformed, is not a
/// final AMDGPU HSA code object, targets an unsupported architecture, cannot be
/// decoded completely, has loader writes into executable text or descriptors,
/// has an unresolved reachable successor, or exceeds a configured analysis limit. The result
/// preserves observed counts and sets passed to zero. Diagnostic callback limits still apply.
RJ_API_EXPORT rj_status_t rj_experimental_waitcheck_analyze_kernel(
    const void *code_object, size_t code_object_size, uint64_t kernel_entry_offset,
    const rj_experimental_waitcheck_options_t *options, rj_experimental_waitcheck_result_t *result);

/// @}

#ifdef __cplusplus
} // extern "C"
#endif

#endif // ROCJITSU_ANALYSIS_RJ_WAITCHECK_H_
