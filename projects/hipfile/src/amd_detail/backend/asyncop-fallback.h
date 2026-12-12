/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "async.h"
#include "hipfile.h"

#include <memory>
#include <sys/types.h>

namespace hipFile {
class IBuffer;
}
namespace hipFile {
class IFile;
}
namespace hipFile {
class IStream;
}
namespace hipFile {
enum class IoType;
}
namespace hipFile {
class StatsIoTracker;
}

namespace hipFile {

struct AsyncOpFallback : AsyncOp {
    size_t      chunk_bytes_copied;
    void *const gpu_buffer;
    void       *bounce_buffer_host_ptr;
    void       *bounce_buffer_dev_ptr;
    size_t      bounce_buffer_size;

    // File IO stages still to run. Only host functions touch it. Zero if the op wasn't queued by
    // Fallback::enqueueAsyncIo().
    size_t chunks_left{0};
    // Set by a file IO stage's host function for its pool task: flush the file after this chunk.
    bool flush_after_chunk{false};

    // Times the transfer for the stats, from its first file IO stage to cleanup. Null until then, and
    // for a fallback op whose fastpath transfer succeeded. Only host functions touch it.
    std::unique_ptr<StatsIoTracker> io_tracker;

    AsyncOpFallback(IoType ioType, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer,
                    std::shared_ptr<IStream> stream, size_t *size, hoff_t *fileOffset, hoff_t *bufferOffset,
                    ssize_t *bytesTransferred);

    void *devPtr();

    /// @brief Start timing the transfer, once its parameters are bound. Does nothing if already started.
    /// @return False if the record couldn't be made. The transfer then isn't counted in the stats.
    /// @note A stream host function calls this, so it must not throw.
    bool startStats() noexcept;
    void finish() override;

    virtual ~AsyncOpFallback() override;
    void  operator delete(void *ptr) noexcept;
    void *operator new(size_t size);
};

}
