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
 * @brief Kernel symbol descriptor supplied by a non-ROCr GPU runtime when
 * notifying rocprofiler-sdk of a loaded code object.
 */
typedef struct rocprofiler_external_kernel_symbol_t
{
    uint64_t    size;                           ///< sizeof(rocprofiler_external_kernel_symbol_t)
    const char* kernel_name;                    ///< NUL-terminated symbol name (e.g. "<mangled>.kd")
    uint64_t    kernel_object;                  ///< GPU VA of kernel descriptor (.kd)
    uint64_t    kernel_entry_address;           ///< GPU VA of first instruction
    int64_t     kernel_code_entry_byte_offset;  ///< kernel_entry_address - kernel_object
    uint32_t    kernarg_segment_size;
    uint32_t    kernarg_segment_alignment;
    uint32_t    group_segment_size;
    uint32_t    private_segment_size;
    uint32_t    sgpr_count;
    uint32_t    arch_vgpr_count;
    uint32_t    accum_vgpr_count;
} rocprofiler_external_kernel_symbol_t;

/**
 * @brief Loaded code object descriptor supplied by a non-ROCr GPU runtime.
 *
 * The memory_base buffer only needs to remain valid for the duration of the
 * rocprofiler_notify_code_object_load() call. All elements of @p symbols must
 * have uniform stride equal to `symbols[0].size` (>= sizeof(rocprofiler_external_kernel_symbol_t)).
 */
typedef struct rocprofiler_external_code_object_load_t
{
    uint64_t    size;              ///< sizeof(rocprofiler_external_code_object_load_t)
    uint32_t    drm_render_minor;  ///< Linux DRM render minor (matches rocprofiler_agent_t)
    uint32_t    reserved;          ///< Must be 0
    uint64_t    load_base;         ///< GPU VA of lowest loaded segment
    uint64_t    load_size;         ///< Contiguous loaded GPU VA extent in bytes
    int64_t     load_delta;        ///< load_base - ELF virtual_base
    const void* memory_base;       ///< Host pointer to raw ELF/HSACO image bytes
    uint64_t    memory_size;       ///< Byte length of raw ELF/HSACO image
    const char* uri;               ///< Optional URI (synthesized if NULL)
    const rocprofiler_external_kernel_symbol_t* symbols;
    uint64_t                                    symbol_count;
} rocprofiler_external_code_object_load_t;

/**
 * @brief Notify rocprofiler-sdk that a non-ROCr runtime loaded a GPU code object.
 *
 * Publishes ROCPROFILER_CODE_OBJECT_LOAD and
 * ROCPROFILER_CODE_OBJECT_DEVICE_KERNEL_SYMBOL_REGISTER callbacks and triggers
 * device thread-trace code-object registration / lazy initialization.
 */
rocprofiler_status_t
rocprofiler_notify_code_object_load(const rocprofiler_external_code_object_load_t* info,
                                    uint64_t* out_code_object_id) ROCPROFILER_API;

/**
 * @brief Notify rocprofiler-sdk that a previously registered external code object
 * is being unloaded.
 */
rocprofiler_status_t
rocprofiler_notify_code_object_unload(uint64_t code_object_id) ROCPROFILER_API;

ROCPROFILER_EXTERN_C_FINI
