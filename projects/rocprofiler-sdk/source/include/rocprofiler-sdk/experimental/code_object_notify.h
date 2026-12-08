// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#pragma once

#include <rocprofiler-sdk/defines.h>
#include <rocprofiler-sdk/fwd.h>

#include <stdint.h>

ROCPROFILER_EXTERN_C_INIT

/**
 * @addtogroup CALLBACK_TRACING_SERVICE
 * @{
 */

/**
 * @brief Kernel symbol descriptor supplied by a non-ROCr GPU runtime when
 * notifying rocprofiler-sdk of a loaded code object.
 *
 * Callers must set @c size to @c sizeof(rocprofiler_external_kernel_symbol_t)
 * and @c reserved to 0.
 */
typedef struct rocprofiler_external_kernel_symbol_t
{
    uint64_t    size;                  ///< sizeof(rocprofiler_external_kernel_symbol_t)
    const char* kernel_name;           ///< NUL-terminated symbol name (e.g. "<mangled>.kd")
    uint64_t    kernel_object;         ///< GPU VA of kernel descriptor (.kd)
    uint64_t    kernel_entry_address;  ///< GPU VA of first instruction
    int64_t     kernel_code_entry_byte_offset;  ///< kernel_entry_address - kernel_object
    uint32_t    kernarg_segment_size;           ///< Kernarg segment size in bytes
    uint32_t    kernarg_segment_alignment;      ///< Kernarg segment alignment in bytes
    uint32_t    group_segment_size;             ///< Static LDS (group segment) size in bytes
    uint32_t    private_segment_size;           ///< Static private (scratch) segment size in bytes
    uint32_t    sgpr_count;                     ///< Allocated SGPR count
    uint32_t    arch_vgpr_count;                ///< Allocated architectural VGPR count
    uint32_t    accum_vgpr_count;               ///< Allocated accumulator VGPR (AGPR) count
    uint32_t    reserved;                       ///< Reserved for 8-byte alignment (must be 0)
} rocprofiler_external_kernel_symbol_t;

/**
 * @brief Loaded code object descriptor supplied by a non-ROCr GPU runtime.
 *
 * All caller-supplied pointers (@c memory_base, @c uri, @c symbols, each
 * @c symbols[i], and each @c symbols[i]->kernel_name) only need to remain valid
 * for the duration of the ::rocprofiler_notify_code_object_load() call.
 *
 * @c symbols is an array of @c symbol_count pointers to
 * ::rocprofiler_external_kernel_symbol_t descriptors. Passing pointers rather
 * than a flat struct array allows each descriptor's @c size field to evolve
 * across ABI revisions without breaking element indexing.
 */
typedef struct rocprofiler_external_code_object_load_t
{
    uint64_t    size;              ///< sizeof(rocprofiler_external_code_object_load_t)
    uint32_t    drm_render_minor;  ///< Linux DRM render minor (matches rocprofiler_agent_t)
    uint32_t    reserved;          ///< Reserved for 8-byte alignment (must be 0)
    uint64_t    load_base;         ///< GPU VA of lowest loaded segment
    uint64_t    load_size;         ///< Contiguous loaded GPU VA extent in bytes
    int64_t     load_delta;        ///< load_base - ELF virtual_base
    const void* memory_base;       ///< Optional host pointer to raw ELF/HSACO image bytes
    uint64_t    memory_size;       ///< Byte length of raw ELF/HSACO image (0 if none)
    const char* uri;               ///< Optional URI (synthesized if NULL or empty)
    const rocprofiler_external_kernel_symbol_t**
             symbols;       ///< Array of @c symbol_count symbol pointers
    uint64_t symbol_count;  ///< Number of entries in @c symbols
} rocprofiler_external_code_object_load_t;

/**
 * @brief (experimental) Notify rocprofiler-sdk that a non-ROCr runtime loaded a GPU code object.
 *
 * Publishes ::ROCPROFILER_CODE_OBJECT_LOAD and
 * ::ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER callbacks and triggers
 * device thread-trace code-object registration / lazy initialization.
 *
 * @param [in] info Descriptor for the loaded code object and its kernel symbols.
 * @param [out] out_code_object_id Optional output receiving the assigned code object ID
 * (zeroed on entry and left 0 on failure).
 * @return ::rocprofiler_status_t
 * @retval ::ROCPROFILER_STATUS_SUCCESS Code object was registered and callbacks were delivered.
 * @retval ::ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT @p info is NULL, @c reserved is non-zero,
 * @c memory_size > 0 with NULL @c memory_base, or a symbol pointer / @c kernel_name is NULL.
 * @retval ::ROCPROFILER_STATUS_ERROR_INCOMPATIBLE_ABI @c info->size or any @c symbols[i]->size is
 * smaller than the struct size expected by this build of rocprofiler-sdk.
 * @retval ::ROCPROFILER_STATUS_ERROR_AGENT_NOT_FOUND No GPU agent matches @c
 * info->drm_render_minor.
 * @retval ::ROCPROFILER_STATUS_ERROR_FINALIZED rocprofiler-sdk has already finalized.
 */
ROCPROFILER_SDK_EXPERIMENTAL rocprofiler_status_t
rocprofiler_notify_code_object_load(const rocprofiler_external_code_object_load_t* info,
                                    uint64_t* out_code_object_id) ROCPROFILER_API;

/**
 * @brief (experimental) Notify rocprofiler-sdk that a previously registered external code object
 * is being unloaded.
 *
 * If rocprofiler-sdk has already finalized (which delivers unload callbacks for any
 * still-loaded external code objects), this function is a no-op and returns
 * ::ROCPROFILER_STATUS_SUCCESS.
 *
 * @param [in] code_object_id Code object ID previously returned by
 * ::rocprofiler_notify_code_object_load().
 * @return ::rocprofiler_status_t
 * @retval ::ROCPROFILER_STATUS_SUCCESS Code object was unregistered (or SDK already finalized).
 * @retval ::ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT @p code_object_id is 0 or does not match
 * a currently loaded external code object.
 */
ROCPROFILER_SDK_EXPERIMENTAL rocprofiler_status_t
rocprofiler_notify_code_object_unload(uint64_t code_object_id) ROCPROFILER_API;

/** @} */

ROCPROFILER_EXTERN_C_FINI
