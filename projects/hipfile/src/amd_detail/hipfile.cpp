/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend.h"
#include "backend/fallback.h"
#include "batch/batch.h"
#include "buffer.h"
#include "context.h"
#include "device-guard.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "hipfile-private.h"
#include "hipfile-span.h"
#include "hipfile-warnings.h"
#include "api_trace/api-trace-internal.h"
#include "io.h"
#include "state.h"
#include "stats.h"
#include "sys.h"
#include "util.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <format>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <sys/types.h>
#include <syslog.h>
#include <system_error>

using namespace std;

namespace hipFile {

/// Catch C++ exceptions from the hipFile code and convert
/// them into error values that can be returned from public
/// C API calls.
static inline hipFileError_t
handle_exception() noexcept
try {
    throw;
}
catch (const Hip::RuntimeError &e) {
    return {hipFileHipDriverError, e.error};
}
catch (const std::system_error &err) {
    int err_no = err.code().value();
    if (err_no == EMFILE || err_no == ENFILE) {
        return {hipFileGetNewFDFailed, hipSuccess};
    }
    return {hipFileInternalError, hipSuccess};
}
catch (...) {
    return {hipFileInternalError, hipSuccess};
}

static void
checkNull(std::initializer_list<void *> ptrs)
{
    for (auto ptr : ptrs) {
        if (!ptr) {
            throw std::invalid_argument("A required pointer argument is null");
        }
    }
}

// Ensures that the driver is initialized without incrementing the reference
// count if the driver is already initialized. Used by hipFile to ensure its
// behaviour is consistent on AMD and NVIDIA
static inline void
ensureDriverInit()
{
    hipFile::Context<hipFile::DriverState>::get()->ensureInitialized();
}

hipFileError_t
hipFileHandleRegister(hipFileHandle_t *fh, hipFileDescr_t *descr)
try {
    hipFileInit();
    if (fh == nullptr || descr == nullptr) {
        return {hipFileInvalidValue, hipSuccess};
    }

    // A C caller may pass a type outside the enum's valid range, and an
    // lvalue-to-rvalue load of such a value as the enum type is undefined
    // behavior. Read the bits as the underlying integer type instead.
    auto type = enumBits(descr->type);
    switch (type) {
        case hipFileHandleTypeOpaqueFD: {
            UnregisteredFile uf{descr->handle.fd};
            *fh = Context<DriverState>::get()->registerFile(std::move(uf));
            Context<StatsCollection>::get()->fileRegistration();
            return {hipFileSuccess, hipSuccess};
        }
        case hipFileHandleTypeOpaqueWin32:
        case hipFileHandleTypeUserspaceFS:
        default:
            return {hipFileIONotSupported, hipSuccess};
    }
}
catch (const FileAlreadyRegistered &) {
    return {hipFileHandleAlreadyRegistered, hipSuccess};
}
catch (const InvalidFileType &) {
    return {hipFileInvalidFileType, hipSuccess};
}
catch (const InvalidFileOpenFlag &) {
    return {hipFileInvalidFileOpenFlag, hipSuccess};
}
catch (...) {
    return handle_exception();
}

void
hipFileHandleDeregister(hipFileHandle_t fh)
try {
    hipFileInit();
    if (fh == nullptr) {
        return;
    }

    Context<DriverState>::get()->deregisterFile(fh);
    return;
}
catch (...) {
    return;
}

hipFileError_t
hipFileBufRegister(const void *buffer_base, size_t length, int flags)
try {
    hipFileInit();
    Context<DriverState>::get()->registerBuffer(buffer_base, length, flags);
    Context<StatsCollection>::get()->bufferRegistration();
    return {hipFileSuccess, hipSuccess};
}
catch (const BufferAlreadyRegistered &) {
    return {hipFileMemoryAlreadyRegistered, hipSuccess};
}
catch (const InvalidMemoryType &) {
    return {hipFileHipMemoryTypeInvalid, hipSuccess};
}
catch (const InvalidPointerRange &) {
    return {hipFileHipPointerRangeError, hipSuccess};
}
catch (const Hip::RuntimeError &e) {
    if (e.error == hipErrorInvalidValue) {
        return {hipFileInvalidValue, hipSuccess};
    }
    return handle_exception();
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileBufDeregister(const void *buffer_base)
try {
    hipFileInit();
    Context<DriverState>::get()->deregisterBuffer(buffer_base);
    return {hipFileSuccess, hipSuccess};
}
catch (const DriverNotInitialized &) {
    // Mimic cuFile and return hipFileDriverClosing instead
    // of hipFileDriverNotInitialized
    return {hipFileDriverClosing, hipSuccess};
}
catch (const BufferNotRegistered &) {
    return {hipFileMemoryNotRegistered, hipSuccess};
}
catch (const BufferOperationsOutstanding &) {
    return {hipFileInternalError, hipSuccess};
}
catch (...) {
    return handle_exception();
}

/// @brief Get the cached list of backends obtained from DriverState
static const vector<shared_ptr<Backend>> &
getCachedBackends()
{
    HIPFILE_WARN_NO_EXIT_DTOR_OFF
    static const auto backends{Context<DriverState>::get()->getBackends()};
    HIPFILE_WARN_NO_EXIT_DTOR_ON
    return backends;
}

/// @brief Throw std::invalid_argument if an IO doesn't fit in its buffer
///
/// The size is capped at MAX_RW_COUNT first, as the backends cap it, so this
/// rejects only IO that every backend would reject. Checking before
/// selectBackend() means that no backend scores an invalid IO.
static void
checkIoParams(const shared_ptr<IBuffer> &buffer, size_t size, hoff_t file_offset, hoff_t buffer_offset)
{
    if (!paramsValid(buffer, std::min(size, getMaxRwCount()), file_offset, buffer_offset)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }
}

static shared_ptr<Backend>
selectBackend(const vector<shared_ptr<Backend>> &backends, const shared_ptr<IFile> &file,
              const shared_ptr<IBuffer> &buffer, size_t size, hoff_t file_offset, hoff_t buffer_offset)
{
    int                      score{-1};
    std::shared_ptr<Backend> backend{};

    for (const auto &_backend : backends) {
        auto _score = _backend->score(file, buffer, size, file_offset, buffer_offset);
        if (score < _score) {
            score   = _score;
            backend = _backend;
        }
    }

    if (!backend) {
        if (backends.size() == 0) {
            throw std::runtime_error("No available backends for IO request");
        }
        else {
            throw std::runtime_error("All backends refused IO request");
        }
    }

    return backend;
}

ssize_t
hipFileIo(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer, size_t size,
          hoff_t file_offset, hoff_t buffer_offset, const vector<shared_ptr<Backend>> &backends)
try {
    if (file_offset < 0 || buffer_offset < 0) {
        throw std::system_error(EINVAL, std::generic_category());
    }

    checkIoParams(buffer, size, file_offset, buffer_offset);

    std::shared_ptr<Backend> backend{selectBackend(backends, file, buffer, size, file_offset, buffer_offset)};

    return backend->io(type, std::move(file), std::move(buffer), size, file_offset, buffer_offset);
}
catch (const Hip::RuntimeError &) {
    throw;
}
catch (const std::system_error &e) {
    errno = e.code().value();
    return -1;
}
catch (const std::invalid_argument &) {
    return -hipFileInvalidValue;
}
catch (...) {
    return -hipFileInternalError;
}

ssize_t
hipFileIo(IoType type, hipFileHandle_t fh, const void *buffer_base, size_t size, hoff_t file_offset,
          hoff_t buffer_offset, const vector<shared_ptr<Backend>> &backends)
try {
    auto [file, buffer] = Context<DriverState>::get()->getFileAndBuffer(fh, buffer_base);
    return hipFileIo(type, std::move(file), std::move(buffer), size, file_offset, buffer_offset, backends);
}
catch (const DriverNotInitialized &) {
    return -hipFileDriverNotInitialized;
}
catch (const InvalidMemoryType &) {
    return -hipFileHipMemoryTypeInvalid;
}
catch (const std::invalid_argument &) {
    return -hipFileInvalidValue;
}
catch (const FileNotRegistered &) {
    return -hipFileHandleNotRegistered;
}
catch (const Hip::RuntimeError &) {
    return -hipFileHipDriverError;
}
catch (...) {
    return -hipFileInternalError;
}

ssize_t
hipFileRead(hipFileHandle_t fh, void *buffer_base, size_t size, hoff_t file_offset, hoff_t buffer_offset)
try {
    hipFileInit();
    auto result =
        hipFileIo(IoType::Read, fh, buffer_base, size, file_offset, buffer_offset, getCachedBackends());

    if (result == -hipFileDriverNotInitialized) {
        // Match cuFile behaviour
        errno  = EINVAL;
        result = -1;
    }
    return result;
}
catch (...) {
    hipFileError_t err = handle_exception();
    return -err.err;
}

ssize_t
hipFileWrite(hipFileHandle_t fh, const void *buffer_base, size_t size, hoff_t file_offset,
             hoff_t buffer_offset)
try {
    hipFileInit();
    auto result =
        hipFileIo(IoType::Write, fh, buffer_base, size, file_offset, buffer_offset, getCachedBackends());

    if (result == -hipFileDriverNotInitialized) {
        // Match cuFile behaviour
        errno  = EINVAL;
        result = -1;
    }
    return result;
}
catch (...) {
    hipFileError_t err = handle_exception();
    return -err.err;
}

hipFileError_t
hipFileDriverOpen()
try {
    hipFileInit();
    Context<DriverState>::get()->incrRefCount();

    return {hipFileSuccess, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileDriverClose()
try {
    hipFileInit();
    Context<DriverState>::get()->decrRefCount();
    return {hipFileSuccess, hipSuccess};
}
catch (const DriverNotInitialized &) {
    return {hipFileDriverNotInitialized, hipSuccess};
}
catch (...) {
    return handle_exception();
}

int64_t
hipFileUseCount()
try {
    hipFileInit();
    return Context<DriverState>::get()->getRefCount();
}
catch (...) {
    return -1;
}

hipFileError_t
hipFileDriverGetProperties(hipFileDriverProps_t *props)
try {
    hipFileInit();
    (void)props;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileDriverSetPollMode(bool poll, size_t poll_threshold_size)
try {
    hipFileInit();
    (void)poll;
    (void)poll_threshold_size;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileDriverSetMaxDirectIOSize(size_t max_direct_io_size)
try {
    hipFileInit();
    (void)max_direct_io_size;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileDriverSetMaxCacheSize(size_t max_cache_size)
try {
    hipFileInit();
    (void)max_cache_size;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileDriverSetMaxPinnedMemSize(size_t max_pinned_size)
try {
    hipFileInit();
    (void)max_pinned_size;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileBatchIOSetUp(hipFileBatchHandle_t *batch_idp, unsigned max_nr)
try {
    hipFileInit();
    if (batch_idp == nullptr) {
        return {hipFileInvalidValue, hipSuccess};
    }

    *batch_idp = Context<DriverState>::get()->createBatchContext(max_nr);

    return {hipFileSuccess, hipSuccess};
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileBatchIOSubmit(hipFileBatchHandle_t batch_idp, unsigned nr, hipFileIOParams_t *iocbp, unsigned flags)
try {
    hipFileInit();
    (void)flags; // Unused at this time.

    if (nr == 0 || iocbp == nullptr) {
        return {hipFileInvalidValue, hipSuccess};
    }

    std::shared_ptr<IBatchContext> batch_context = Context<DriverState>::get()->getBatchContext(batch_idp);

    // A batch can never hold more than its capacity, so reject an oversized
    // submission before reading the requests or allocating space for them.
    if (nr > batch_context->getCapacity()) {
        return {hipFileBatchFull, hipSuccess};
    }

    const std::span<const hipFileIOParams_t> params = spanFromPointer(iocbp, nr);

    BatchOperations pending_ops{};
    pending_ops.reserve(nr);

    for (const hipFileIOParams_t &param : params) {
        // Make a copy so another thread cannot modify an accepted operation.
        auto param_copy = std::make_unique<const hipFileIOParams_t>(param);
        auto [file, buffer] =
            Context<DriverState>::get()->getFileAndBuffer(param_copy->fh, param_copy->u.batch.devPtr_base);
        pending_ops.push_back(
            std::make_shared<BatchOperation>(std::move(param_copy), std::move(buffer), std::move(file)));
    }

    batch_context->submitOperations(std::move(pending_ops));

    return {hipFileSuccess, hipSuccess};
}
catch (const BatchFull &) {
    return {hipFileBatchFull, hipSuccess};
}
catch (const DriverNotInitialized &) {
    return {hipFileDriverNotInitialized, hipSuccess};
}
catch (const InvalidMemoryType &) {
    return {hipFileHipMemoryTypeInvalid, hipSuccess};
}
catch (const FileNotRegistered &) {
    return {hipFileHandleNotRegistered, hipSuccess};
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileBatchIOGetStatus(hipFileBatchHandle_t batch_idp, unsigned min_nr, unsigned *nr,
                        hipFileIOEvents_t *iocbp, struct timespec *timeout)
try {
    hipFileInit();

    if (iocbp == nullptr || nr == nullptr) {
        return {hipFileInvalidValue, hipSuccess};
    }

    // Read the capacity once, so another thread can't change it after it's checked
    const unsigned capacity = *nr;
    if (capacity == 0 || min_nr > capacity) {
        return {hipFileInvalidValue, hipSuccess};
    }

    const std::span<hipFileIOEvents_t> events = spanFromPointer(iocbp, capacity);

    std::shared_ptr<IBatchContext> batch_context = Context<DriverState>::get()->getBatchContext(batch_idp);
    *nr = batch_context->getStatus(min_nr, events, makeBatchDeadline(timeout));

    return {hipFileSuccess, hipSuccess};
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileBatchIOCancel(hipFileBatchHandle_t batch_idp)
try {
    hipFileInit();

    std::shared_ptr<IBatchContext> batch_context = Context<DriverState>::get()->getBatchContext(batch_idp);
    batch_context->cancelOperations();

    return {hipFileSuccess, hipSuccess};
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

void
hipFileBatchIODestroy(hipFileBatchHandle_t batch_idp)
try {
    hipFileInit();

    Context<DriverState>::get()->destroyBatchContext(batch_idp);
}
catch (...) {
    return;
}

// The default streams (the null stream, hipStreamPerThread, and hipStreamLegacy) run the transfer
// synchronously, as cuFile does: the stream is drained, then the IO runs before the call returns.
static void
defaultStreamIo(IoType io_type, shared_ptr<IFile> file, shared_ptr<IBuffer> buffer, const size_t *size_p,
                const hoff_t *file_offset_p, const hoff_t *buffer_offset_p, ssize_t *bytes_transferred_p,
                hipStream_t hip_stream, const vector<shared_ptr<Backend>> &backends)
{
    if (buffer->getType() == hipMemoryTypeHost) {
        throw AsyncHostBufferNotSupported{};
    }
    // Reject a request that is already invalid, so the caller gets an error and nothing runs.
    const size_t submitted_size = std::min(*size_p, hipFile::getMaxRwCount());
    if (!paramsValid(buffer, submitted_size, *file_offset_p, *buffer_offset_p)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    // hipStreamLegacy names the current device's null stream. hipStreamGetDevice() dereferences it.
    auto hip    = Context<Hip>::get();
    int  device = hip_stream == hipStreamLegacy ? hip->hipGetDevice() : hip->hipStreamGetDevice(hip_stream);
    if (buffer->getGpuId() != device) {
        throw std::invalid_argument("Buffer GPU ID does not match Stream GPU ID");
    }

    *bytes_transferred_p = 0;
    hip->hipStreamSynchronize(hip_stream);

    // Work queued on the stream before this transfer may have set the size and offsets, so read them
    // only now that it has finished. As on other streams, the size may have been lowered, but not raised.
    const size_t size          = std::min(*size_p, hipFile::getMaxRwCount());
    const hoff_t file_offset   = *file_offset_p;
    const hoff_t buffer_offset = *buffer_offset_p;
    if (size > submitted_size || !paramsValid(buffer, size, file_offset, buffer_offset)) {
        *bytes_transferred_p = -hipFileInvalidValue;
        return;
    }

    try {
        *bytes_transferred_p = hipFileIo(io_type, std::move(file), std::move(buffer), size, file_offset,
                                         buffer_offset, backends);
    }
    catch (...) {
        *bytes_transferred_p = -hipFileInternalError;
    }
}

static hipFileError_t
hipFileIOAsync(IoType io_type, hipFileHandle_t fh, void *buffer_base, size_t *size_p, hoff_t *file_offset_p,
               hoff_t *buffer_offset_p, ssize_t *bytes_transferred_p, hipStream_t hipStream,
               const vector<shared_ptr<Backend>> &backends)
try {
    if (Context<DriverState>::get()->getRefCount() == 0) {
        ensureDriverInit();
        return {hipFileInvalidValue, hipSuccess};
    }

    checkNull({buffer_base, size_p, file_offset_p, buffer_offset_p, bytes_transferred_p});

    if (isDefaultStream(hipStream)) {
        auto [file, buffer] = Context<DriverState>::get()->getFileAndBuffer(fh, buffer_base);
        defaultStreamIo(io_type, std::move(file), std::move(buffer), size_p, file_offset_p, buffer_offset_p,
                        bytes_transferred_p, hipStream, backends);
        return {hipFileSuccess, hipSuccess};
    }

    auto [file, buffer, stream] =
        Context<DriverState>::get()->getFileBufferAndStream(fh, buffer_base, hipStream);

    if (buffer->getType() == hipMemoryTypeHost) {
        throw AsyncHostBufferNotSupported{};
    }

    checkIoParams(buffer, *size_p, *file_offset_p, *buffer_offset_p);

    std::shared_ptr<Backend> backend{
        selectBackend(backends, file, buffer, *size_p, *file_offset_p, *buffer_offset_p)};

    // Held while the whole transfer is queued, including a fastpath transfer's fallback stages, so that
    // the stages of two transfers on one HIP stream can't interleave.
    auto stream_lock = stream->getLock();
    // HIP launches kernels only on the current device, which may not be the stream's.
    DeviceGuard device_guard{stream->getHipDevice()};
    backend->async_io(io_type, file, buffer, size_p, file_offset_p, buffer_offset_p, bytes_transferred_p,
                      stream);

    return {hipFileSuccess, hipSuccess};
}
catch (const AsyncHostBufferNotSupported &) {
    return {.err = hipFileAsyncNotSupported, .hip_drv_err = hipSuccess};
}
catch (const std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (const std::bad_alloc &) {
    return {hipFileHipDriverError, hipErrorOutOfMemory};
}
catch (const FileNotRegistered &) {
    return {hipFileHandleNotRegistered, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileReadAsync(hipFileHandle_t fh, void *buffer_base, size_t *size_p, hoff_t *file_offset_p,
                 hoff_t *buffer_offset_p, ssize_t *bytes_read_p, hipStream_t stream)
try {
    hipFileInit();
    return hipFileIOAsync(IoType::Read, fh, buffer_base, size_p, file_offset_p, buffer_offset_p, bytes_read_p,
                          stream, getCachedBackends());
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileWriteAsync(hipFileHandle_t fh, void *buffer_base, size_t *size_p, hoff_t *file_offset_p,
                  hoff_t *buffer_offset_p, ssize_t *bytes_written_p, hipStream_t stream)
try {
    hipFileInit();
    return hipFileIOAsync(IoType::Write, fh, buffer_base, size_p, file_offset_p, buffer_offset_p,
                          bytes_written_p, stream, getCachedBackends());
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileStreamRegister(hipStream_t stream, unsigned flags)
try {
    hipFileInit();
    Context<DriverState>::get()->registerStream(stream, flags);
    return {hipFileSuccess, hipSuccess};
}
catch (std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileStreamDeregister(hipStream_t stream)
try {
    hipFileInit();
    Context<DriverState>::get()->deregisterStream(stream);
    return {hipFileSuccess, hipSuccess};
}
catch (std::invalid_argument &) {
    return {hipFileInvalidValue, hipSuccess};
}
catch (...) {
    return handle_exception();
}

// ***********************************************************************
//  PROPERTIES API
// ***********************************************************************

hipFileError_t
hipFileGetParameterSizeT(hipFileSizeTConfigParameter_t param, size_t *value)
try {
    hipFileInit();
    (void)param;
    (void)value;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileGetParameterBool(hipFileBoolConfigParameter_t param, bool *value)
try {
    hipFileInit();
    (void)param;
    (void)value;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileGetParameterString(hipFileStringConfigParameter_t param, char *desc_str, int len)
try {
    hipFileInit();
    (void)param;
    (void)desc_str;
    (void)len;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileSetParameterSizeT(hipFileSizeTConfigParameter_t param, size_t value)
try {
    hipFileInit();
    (void)param;
    (void)value;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileSetParameterBool(hipFileBoolConfigParameter_t param, bool value)
try {
    hipFileInit();
    (void)param;
    (void)value;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileSetParameterString(hipFileStringConfigParameter_t param, const char *desc_str)
try {
    hipFileInit();
    (void)param;
    (void)desc_str;

    throw std::runtime_error("Not Implemented");
}
catch (...) {
    return handle_exception();
}

hipFileError_t
hipFileGetStatsL1(hipFileStatsLevel1_t *stats)
{
    try {
        if (stats == nullptr) {
            return {hipFileInvalidValue, hipSuccess};
        }
        const Stats *s{Context<IStatsServer>::get()->getStats()};
        if (s == nullptr) {
            return {hipFileInternalError, hipSuccess};
        }

        *stats = {};

        static constexpr IoType       ioTypes[]{IoType::Read, IoType::Write};
        static constexpr StatsBackend backends[]{StatsBackend::Fastpath, StatsBackend::Fallback};

        for (size_t gpuId{}; gpuId < Stats::MaxGpus; ++gpuId) {
            for (const auto &backend : backends) {
                const PerGpuStatsV1 *g{s->getPerGpuStats(gpuId, backend)};
                if (g == nullptr) {
                    continue;
                }
                for (const auto &ioType : ioTypes) {
                    const auto [sizeHist, countHist, timeHist, errorHist] = g->getHistograms(ioType);
                    if (sizeHist == nullptr || countHist == nullptr || timeHist == nullptr ||
                        errorHist == nullptr) {
                        continue;
                    }
                    uint64_t bytes{sizeHist->accumulate()};
                    uint64_t count{countHist->accumulate()};
                    uint64_t timeUs{timeHist->accumulate()};
                    uint64_t errors{errorHist->accumulate()};
                    if (ioType == IoType::Read) {
                        stats->read_ops.ok += count;
                        stats->read_ops.err += errors;
                        stats->read_bytes += bytes;
                        stats->read_lat_sum_us += timeUs;
                    }
                    else {
                        stats->write_ops.ok += count;
                        stats->write_ops.err += errors;
                        stats->write_bytes += bytes;
                        stats->write_lat_sum_us += timeUs;
                    }
                }
            }
        }

        stats->hdl_register_ops.ok = s->getFileRegistrations().load();
        stats->buf_register_ops.ok = s->getBufferRegistrations().load();

        if (stats->read_ops.ok > 0) {
            stats->read_lat_avg_us = stats->read_lat_sum_us / stats->read_ops.ok;
        }
        if (stats->write_ops.ok > 0) {
            stats->write_lat_avg_us = stats->write_lat_sum_us / stats->write_ops.ok;
        }
        // Bandwidth divides by wall-clock busy time (union of overlapping IO
        // intervals), not summed per-IO latency, so concurrent IO is not
        // understated. Latency (above) keeps using the summed durations.
        const BusyWindow *readBusy{s->busyByType(IoType::Read)};
        const BusyWindow *writeBusy{s->busyByType(IoType::Write)};
        uint64_t          nowUs{StatsIoTracker::nowUs()};
        uint64_t          readBusyUs{readBusy ? readBusy->sample(nowUs) : 0};
        uint64_t          writeBusyUs{writeBusy ? writeBusy->sample(nowUs) : 0};
        if (readBusyUs > 0) {
            stats->read_bw_bytes_per_sec = static_cast<uint64_t>(static_cast<double>(stats->read_bytes) *
                                                                 1e6 / static_cast<double>(readBusyUs));
        }
        if (writeBusyUs > 0) {
            stats->write_bw_bytes_per_sec = static_cast<uint64_t>(static_cast<double>(stats->write_bytes) *
                                                                  1e6 / static_cast<double>(writeBusyUs));
        }

        return {hipFileSuccess, hipSuccess};
    }
    catch (...) {
        return handle_exception();
    }
}

hipFileError_t
hipFileGetStatsL2(hipFileStatsLevel2_t *stats)
{
    try {
        if (stats == nullptr) {
            return {hipFileInvalidValue, hipSuccess};
        }
        *stats = {};
        return hipFile::hipFileGetStatsL1(&stats->basic);
    }
    catch (...) {
        return handle_exception();
    }
}

hipFileError_t
hipFileGetStatsL3(hipFileStatsLevel3_t *stats)
{
    try {
        if (stats == nullptr) {
            return {hipFileInvalidValue, hipSuccess};
        }
        const Stats *s{Context<IStatsServer>::get()->getStats()};
        if (s == nullptr) {
            return {hipFileInternalError, hipSuccess};
        }

        *stats = {};

        hipFileError_t err{hipFile::hipFileGetStatsL2(&stats->detailed)};
        if (err.err != hipFileSuccess) {
            return err;
        }

        uint64_t globalBufRegs{s->getBufferRegistrations().load()};

        // The loop below indexes the public array by the internal GPU ID
        static_assert(Stats::MaxGpus == HIPFILE_MAX_GPUS);
        const std::span perGpuStats{stats->per_gpu_stats};

        uint32_t numGpus{};
        uint64_t gpuNowUs{StatsIoTracker::nowUs()};
        for (size_t gpuId{}; gpuId < Stats::MaxGpus; ++gpuId) {
            if (!s->gpuInUse(gpuId)) {
                continue;
            }
            ++numGpus;

            hipFilePerGpuStats_t &g{perGpuStats[gpuId]};

            try {
                hipUUID uuid{Context<Hip>::get()->hipDeviceGetUuid(static_cast<int>(gpuId))};
                static_assert(sizeof(uuid.bytes) == sizeof(g.uuid));
                std::ranges::copy(uuid.bytes, g.uuid);
            }
            catch (const Hip::RuntimeError &e) {
                // The UUID stays zero-filled, as hipfile.h documents
                const std::string msg =
                    std::format("Unable to get the UUID of GPU {} for its stats (HIP error {})", gpuId,
                                static_cast<int>(e.error));
                Context<Sys>::get()->syslog(LOG_WARNING, msg);
            }

            // Fastpath maps to nvfs; fallback maps to posix
            static constexpr StatsBackend backends[]{StatsBackend::Fastpath, StatsBackend::Fallback};
            for (const auto &backend : backends) {
                const PerGpuStatsV1 *pg{s->getPerGpuStats(gpuId, backend)};
                if (pg == nullptr) {
                    continue;
                }

                const auto [rSizeHist, rCountHist, rTimeHist, rErrorHist] = pg->getHistograms(IoType::Read);
                const auto [wSizeHist, wCountHist, wTimeHist, wErrorHist] = pg->getHistograms(IoType::Write);

                uint64_t rBytes{rSizeHist ? rSizeHist->accumulate() : 0};
                uint64_t rCount{rCountHist ? rCountHist->accumulate() : 0};
                uint64_t rTimeUs{rTimeHist ? rTimeHist->accumulate() : 0};
                uint64_t rErrors{rErrorHist ? rErrorHist->accumulate() : 0};

                uint64_t wBytes{wSizeHist ? wSizeHist->accumulate() : 0};
                uint64_t wCount{wCountHist ? wCountHist->accumulate() : 0};
                uint64_t wTimeUs{wTimeHist ? wTimeHist->accumulate() : 0};
                uint64_t wErrors{wErrorHist ? wErrorHist->accumulate() : 0};

                g.read_bytes += rBytes;
                g.read_duration_us += rTimeUs;
                g.n_total_reads += rCount;
                g.n_reads_err += rErrors;
                g.n_unaligned_reads += pg->unalignedCount[static_cast<size_t>(IoType::Read)].load();

                g.write_bytes += wBytes;
                g.write_duration_us += wTimeUs;
                g.n_total_writes += wCount;
                g.n_writes_err += wErrors;
                g.n_unaligned_writes += pg->unalignedCount[static_cast<size_t>(IoType::Write)].load();

                if (backend == StatsBackend::Fastpath) {
                    g.n_nvfs_reads  = rCount;
                    g.n_nvfs_writes = wCount;
                }
                else {
                    g.n_posix_reads  = rCount;
                    g.n_posix_writes = wCount;
                }
            }

            // Per-GPU bandwidth divides by this GPU's wall-clock busy time (union
            // over both backends), not summed per-IO latency, so concurrent IO is
            // not understated. read_duration_us/write_duration_us keep the sums.
            const BusyWindow *readBusy{s->busyByGpuType(gpuId, IoType::Read)};
            const BusyWindow *writeBusy{s->busyByGpuType(gpuId, IoType::Write)};
            uint64_t          readBusyUs{readBusy ? readBusy->sample(gpuNowUs) : 0};
            uint64_t          writeBusyUs{writeBusy ? writeBusy->sample(gpuNowUs) : 0};
            if (readBusyUs > 0) {
                g.read_bw_bytes_per_sec = static_cast<uint64_t>(static_cast<double>(g.read_bytes) * 1e6 /
                                                                static_cast<double>(readBusyUs));
            }
            if (writeBusyUs > 0) {
                g.write_bw_bytes_per_sec = static_cast<uint64_t>(static_cast<double>(g.write_bytes) * 1e6 /
                                                                 static_cast<double>(writeBusyUs));
            }

            // Buffer registrations are a global counter; report it on each active GPU
            // as the best available approximation.
            g.n_mmap    = globalBufRegs;
            g.n_mmap_ok = globalBufRegs;
        }

        stats->num_gpus = numGpus;
        return {hipFileSuccess, hipSuccess};
    }
    catch (...) {
        return handle_exception();
    }
}

} // namespace
