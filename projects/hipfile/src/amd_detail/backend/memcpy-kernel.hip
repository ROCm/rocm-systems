/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hipfile.h"
#include "io.h"
#include "memcpy-kernel.h"

#include <cerrno>
#include <cstdint>

namespace hipFile {

// A machine word with no alignment requirement. The device region can start at any byte, since buffer
// offsets and chunk sizes are in bytes, so it can't be accessed as size_t.
typedef size_t __attribute__((aligned(1))) unaligned_word_t;

__global__ void
hipFileMemcpyKernel(AsyncOpFallback *op)
{
    // Expects to be called with a single block
    const size_t  start_idx                  = threadIdx.x;
    const ssize_t bytes_transferred_internal = op->bytes_transferred_internal;

    if (bytes_transferred_internal < 0)
        return;

    IoType io_type = op->io_type;

    size_t *size_p = std::get_if<size_t>(&op->size);
    if (!size_p) {
        if (start_idx == 0) {
            op->bytes_transferred_internal = -hipFileInvalidValue;
        }
        return;
    }
    const size_t bytes_completed = static_cast<size_t>(bytes_transferred_internal);

    const hoff_t *buffer_offset_p = std::get_if<const hoff_t>(&op->buffer_offset);
    if (!buffer_offset_p) {
        if (start_idx == 0) {
            op->bytes_transferred_internal = -hipFileInvalidValue;
        }
        return;
    }
    const hoff_t buffer_offset = *buffer_offset_p;

    size_t *const cpu_buffer = reinterpret_cast<size_t *>(op->bounce_buffer_dev_ptr);
    if (!cpu_buffer) {
        if (start_idx == 0) {
            op->bytes_transferred_internal = -hipFileInvalidValue;
        }
        return;
    }

    void *const gpu_buffer = op->gpu_buffer;
    if (!gpu_buffer) {
        if (start_idx == 0) {
            op->bytes_transferred_internal = -hipFileInvalidValue;
        }
        return;
    }
    // Read consumes the chunk cpu_copy already staged in the bounce buffer; Write sizes the chunk
    // here and publishes it so cpu_copy knows how much to flush.
    const size_t remaining = *size_p - bytes_completed;
    const size_t size      = io_type == IoType::Read
                                 ? op->chunk_bytes_copied
                                 : (op->bounce_buffer_size < remaining ? op->bounce_buffer_size : remaining);
    if (io_type == IoType::Write && start_idx == 0) {
        op->chunk_bytes_copied = size;
    }

    unaligned_word_t *const gpu_buffer_region = reinterpret_cast<unaligned_word_t *>(
        reinterpret_cast<uintptr_t>(op->gpu_buffer) + static_cast<uintptr_t>(buffer_offset) + bytes_completed);
    const size_t num_chunks = size / sizeof(size_t);

    switch (io_type) {
        case IoType::Read:
            for (size_t idx = start_idx; idx < num_chunks; idx += blockDim.x) {
                gpu_buffer_region[idx] = cpu_buffer[idx];
            }
            break;
        case IoType::Write:
            for (size_t idx = start_idx; idx < num_chunks; idx += blockDim.x) {
                cpu_buffer[idx] = gpu_buffer_region[idx];
            }
            break;
        default:
            if (start_idx == 0)
                op->bytes_transferred_internal = -hipFileInvalidValue;
            return;
    }

    if (start_idx == 0) {
        uint8_t *const cpu_buffer_bytes        = reinterpret_cast<uint8_t *>(cpu_buffer);
        uint8_t *const gpu_buffer_region_bytes = reinterpret_cast<uint8_t *>(gpu_buffer_region);
        const size_t   remaining_start         = num_chunks * sizeof(size_t);

        switch (io_type) {
            case IoType::Read:
                for (size_t idx = remaining_start; idx < size; idx++) {
                    gpu_buffer_region_bytes[idx] = cpu_buffer_bytes[idx];
                }
                break;
            case IoType::Write:
                for (size_t idx = remaining_start; idx < size; idx++) {
                    cpu_buffer_bytes[idx] = gpu_buffer_region_bytes[idx];
                }
                break;
            default:
                op->bytes_transferred_internal = -hipFileInvalidValue;
                return;
        }
    }
}

}
