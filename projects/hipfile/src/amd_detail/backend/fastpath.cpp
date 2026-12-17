/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "async.h"
#include "buffer.h"
#include "configuration.h"
#include "context.h"
#include "device-guard.h"
#include "fastpath.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "io.h"
#include "stats.h"
#include "util.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <linux/stat.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <syslog.h>
#include <system_error>

using namespace hipFile;
using namespace std;

static bool
fastpathFallbackEligibleErrno(int err)
{
    // ENOTTY: the KFD does not implement the AIS ioctl.
    return err == ENODEV || err == EREMOTEIO || err == ENOTTY;
}

// Stop trying the fastpath for the rest of the process if the error means it
// can never succeed.
static void
maybeDisableFastpath(int err)
{
    // ENOTTY: the GPU driver has no AIS ioctl.
    if (err == ENOTTY) {
        Context<Configuration>::get()->fastpath(false);
    }
}

/* The fastpath backend is used when:
 *  - Configuration::fastpath() is true. Among other things, this is false when
 *    ROCr is running on WSL2 (/dev/dxg), where AIS is not implemented
 *  - The file has been opened with the O_DIRECT flag
 *  - if statx contains direct io information
 *      - statx indicates the file descriptor supports direct IO (see statx (2))
 *      - file_offset is a multiple of stx_dio_offset_align (see statx (2))
 *      - buffer_offset is a multiple of stx_dio_mem_align (see statx (2))
 *      - size is a multiple of stx_dio_offset_align (see statx (2))
 *  - if statx does not contain direct io information
 *      - file_offset is a multiple of 4096
 *      - buffer_offset is a multiple of 4096
 *      - size is a multiple of 4096
 *  - The buffer type is hipMemoryTypeDevice
 *
 * When using the fastpath the IO flows through the following
 *  - hipFile HIP wrapper (userspace)
 *      - repository: hipFile
 *      - file: hipfile/src/amd_detail/hip.cpp
 *      - methods: Hip::hipAmdFileRead(...), Hip::hipAmdFileWrite(...)
 *      - throws
 *          - std::system_error if status is non-zero (set by kfd)
 *          - Hip::runtime_error if hip runtime does not return hipSuccess or
 *            if hipFile was unable to find hipAmdFileRead/hipAmdFileWrite
 *  - HIP Runtime (userspace)
 *      - repository: rocm-systems
 *      - file: projects/clr/hipamd/src/hip_storage.cpp
 *      - functions: hipAmdFileRead(...), hipAmdFileWrite(...)
 *      - hipAmdFileRead & hipAmdFileWrite are not exposed through a public
 *        header so hipGetProcAddress() is used to lookup each function's function
 *        pointer
 *      - returns
 *          - hipErrorInvalidDevice if unable to lookup current device
 *          - hipErrorUnknown if rocr runtime does not return success
 *      - On ROCm >= 10.3 (HIP 7.18), a failure also sets the thread's last HIP
 *        error (see hipGetLastError()). Fastpath::_io_impl() clears it if the
 *        failure is a POSIX error, which hipFile reports as an errno value
 *  - ROCR Runtime (userspace)
 *      - repository: rocm-systems
 *      - file: projects/clr/rocclr/device/rocm/rocdevice.cpp
 *      - methods: Device::amdFileRead(...), Device::amdFileWrite(...)
 *      - Does not perform any input validation
 *      - Logs on every IO failure
 *      - size_copied and status are never modified
 *      - returns error if HSA does not return HSA_STATUS_SUCCESS
 *  - HSA (userspace)
 *      - repository: rocm-systems
 *      - file: projects/rocr-runtime/runtime/hsa-runtime/core/runtime/hsa_ext_amd.cpp
 *      - hsa_amd_ais_file_read(...), hsa_amd_ais_file_write(...)
 *      - status and size_coppied untouched
 *      - returns
 *          - HSA_STATUS_ERROR_INVALID_ARGUMENT if devicePtr is NULL
 *              - This check should be be removed
 *          - HSA_STATUS_ERROR if hsaKmtAisReadWriteFile(...) does not return success
 *  - Thunk (userspace)
 *      - repository: rocm-systems
 *      - file: projects/rocr-runtime/libhsakmt/src/ais.c
 *      - functions: hsaKmtAisReadWriteFile(...),
 *      - If the buffer pointer, and io_size combination are invalid, return HSAKMT_STATUS_INVALID_PARAMETER
 *          - converts buffer pointer + io_size to a buffer handle (no alignment check)
 *      - size_copied and status are untouched if the call fails before the ioctl
 *      - otherwise, size_copied and status are set from the ioctl
 *          - if the ioctl fails before the AIS handler runs (e.g. ENOTTY when the
 *            KFD does not implement the AIS ioctl), status is set to -errno and
 *            size_copied to 0
 *      - returns
 *          - HSAKMT_STATUS_INVALID_PARAMETER if
 *              - the buffer pointer + size combination are invalid
 *              - if AisFlags (read/write) are invalid
 *          - HSAKMT_STATUS_ERROR if the kfd ioctl does not return success
 *  - KFD (chardev) (kernel)
 *      - repository: ROCm
 *      - file: amdgpu/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c
 *      - function: kfd_ioctl_ais(...)
 *      - returns
 *          - -EINVAL if op != READ or WRITE
 *          - -EINVAL if fd < 0
 *          - -EINVAL if unable to lookup device
 *          - -NODEV if AIS is not initialized on the device
 *          - -ESRCH if unable to bind the process to the device
 *          - -EINVAL if the buffer's domain is not AMDGPU_GEM_DOMAIN_VRAM
 *          - an error if it is unable to pin the buffer object
 *              - error is from amdgpu_amdkfd_gpuvm_pin_bo(...)
 *          - the result of the call to kfd_ais_rw_file(...)
 *      - the value returned is also written to the status variable
 *  - KFD (kernel)
 *      - repository: ROCm
 *      - file: amdgpu/drivers/gpu/drm/amd/amdkfd/kfd_ais.c
 *      - function: kfd_ais_rw_file(...)
 *      - Calls dev_dbg on every successful IO
 *          - May want to remove this
 *      - returns
 *          - -EINVAL if file_offset or size are not page aligned (4K)
 *              - This check should be removed /if/ the IO stack checks for alignment.
 *          - -EBADF unable to lookup the file object
 *          - -ENODEV if unable to lookup the storage device
 *          - -ENODEV if pcie_p2pdma_distance < 0
 *              - This should be changed to return -EREMOTE
 *          - -EINVAL if buffer object domain is not AMDGPU_GEM_DOMAIN_VRAM
 *          - an error if unable to create a sg_table for the buffer object
 *              - error is from amdgpu_amdkfd_gpuvm_get_sg_table(...)
 *          - -ENOMEM if unable to init a bvec
 *          - -EIO on short reads
 *              - Need to confirm & fix
 */

int
Fastpath::score(const shared_ptr<IFile> &file, const shared_ptr<IBuffer> &buffer, size_t size,
                hoff_t file_offset, hoff_t buffer_offset) const
{
    bool accept_io{true};

    accept_io &= Context<Configuration>::get()->fastpath();

    accept_io &= file->unbufferedFd().has_value();

    accept_io &= buffer->getType() == hipMemoryTypeDevice;

    accept_io &= 0 <= file_offset;
    accept_io &= 0 <= buffer_offset;

    bool is_regular_file{file->isRegularFile()};
    bool is_block_device{file->isBlockDevice()};
    bool on_ext4_ordered{file->onExt4Ordered()};
    bool on_xfs{file->onXfs()};
    bool on_nfs_rdma{file->onNfsRdma()};
    bool unsupported_file_systems{Context<Configuration>::get()->unsupportedFileSystems()};
    accept_io &= is_block_device ||
                 (is_regular_file && (unsupported_file_systems || on_ext4_ordered || on_xfs || on_nfs_rdma));

    const uint32_t dio_offset_align{file->dioOffsetAlign()};
    accept_io &= dio_offset_align && !(file_offset & (dio_offset_align - 1));
    accept_io &= dio_offset_align && !(size & (dio_offset_align - 1));

    const uint32_t dio_mem_align{file->dioMemAlign()};
    const auto     mem_addr{reinterpret_cast<uintptr_t>(buffer->getBuffer()) +
                        static_cast<uintptr_t>(buffer_offset)};
    accept_io &= dio_mem_align && !(mem_addr & (dio_mem_align - 1));

    if (!accept_io) {
        Context<StatsCollection>::get()->fastpathRejection();
    }
    return accept_io ? 100 : -1;
}

ssize_t
Fastpath::_io_impl(IoType type, shared_ptr<IFile> file, shared_ptr<IBuffer> buffer, size_t size,
                   hoff_t file_offset, hoff_t buffer_offset)
{
    StatsIoTracker ioTracker{type, StatsBackend::Fastpath, buffer->getGpuId()};
    if (!Context<Configuration>::get()->fastpath()) {
        throw BackendDisabled();
    }

    // score() rejects files without an unbuffered fd, so this only fails if
    // the IO was sent here without being scored
    const optional<int> unbuffered_fd{file->unbufferedFd()};
    if (!unbuffered_fd) {
        throw std::logic_error("Fastpath IO requires an unbuffered file descriptor");
    }

    if (!paramsValid(buffer, size, file_offset, buffer_offset)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    void              *devptr{reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(buffer->getBuffer()) +
                                                       static_cast<uintptr_t>(buffer_offset))};
    hipAmdFileHandle_t handle{};
    size_t             nbytes{};

    handle.fd = *unbuffered_fd;

    // Currently, when IO sizes > MAX_RW_COUNT are submitted to amdgpu/kfd an
    // Illegal Seek error is returned. To avoid this, hipFile limits IO size to
    // MAX_RW_COUNT. When amdgpu/kfd properly handles IO sizes > MAX_RW_COUNT
    // this can be removed.
    size = std::min(size, hipFile::getMaxRwCount());

    // Ensure HIP Runtime is initialized. This is a temporary fix to a SEGFAULT
    // in the HIP Runtime when hipFileRead/hipFileWrite is the first HIP API
    // call of a new thread.
    thread_local bool hip_inited{false};
    if (!hip_inited) {
        Context<Hip>::get()->hipInit();
        hip_inited = true;
    }

    try {
        switch (type) {
            case IoType::Read:
                nbytes = Context<Hip>::get()->hipAmdFileRead(handle, devptr, size, file_offset);
                ioTracker.complete(nbytes);
                break;
            case IoType::Write:
                nbytes = Context<Hip>::get()->hipAmdFileWrite(handle, devptr, size, file_offset);
                ioTracker.complete(nbytes);
                break;
            default:
                throw std::runtime_error("Invalid IoType");
        }
    }
    catch (const std::system_error &e) {
        // Clear the HIP error representing a POSIX error that hipFile can
        // report instead.
        (void)Context<Hip>::get()->hipGetLastError();
        Context<StatsCollection>::get()->error(type, StatsBackend::Fastpath, size, buffer->getGpuId());
        maybeDisableFastpath(e.code().value());
        throw;
    }
    catch (...) {
        // Leave the HIP error set.
        Context<StatsCollection>::get()->error(type, StatsBackend::Fastpath, size, buffer->getGpuId());
        throw;
    }
    return static_cast<ssize_t>(nbytes);
}

void
Fastpath::enqueueAsyncIo(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer,
                         size_t *size_p, hoff_t *file_offset_p, hoff_t *buffer_offset_p,
                         ssize_t *bytes_transferred_p, std::shared_ptr<IStream> stream,
                         std::shared_ptr<AsyncFailoverState> failover)
{
    size_t limited_size = min(*size_p, hipFile::getMaxRwCount());

    if (!paramsValid(buffer, limited_size, *file_offset_p, *buffer_offset_p)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    if (buffer->getGpuId() != stream->getHipDevice()) {
        throw std::invalid_argument("Buffer GPU ID does not match Stream GPU ID");
    }

    *bytes_transferred_p = 0;

    stream->ensureSignalSlot();

    auto op      = std::shared_ptr<AsyncOp>(new AsyncOp(type, std::move(file), buffer, stream, size_p,
                                                        file_offset_p, buffer_offset_p, bytes_transferred_p));
    op->failover = std::move(failover);
    Context<AsyncMonitor>::get()->addOp(op);

    try {
        op->enqueueOffload(async_fastpath_copy, op.get());
        Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_cleanup, op.get());
    }
    catch (...) {
        // The op can't complete. Stop it, so that the stages already queued do no IO and leave the
        // caller's memory alone. The IO itself may already have run.
        op->abandon();
        // If something threw, still try to enqueue cleanup function
        try {
            Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_cleanup, op.get());
        }
        catch (...) {
            Context<Sys>::get()->syslog(LOG_CRIT,
                                        "Unable to enqueue async cleanup function. This will leak memory.");
        }
        throw;
    }
}

bool
Fastpath::is_fallback_eligible(std::exception_ptr e_ptr, ssize_t nbytes) const
{
    (void)nbytes;
    try {
        std::rethrow_exception(e_ptr);
    }
    catch (const std::system_error &sys_err) {
        return fastpathFallbackEligibleErrno(sys_err.code().value());
    }
    catch (const BackendDisabled &) {
        // Configuration::fastpath() can change while an IO is in flight, e.g.
        // another thread hit ENOTTY after score() accepted this IO. Any check
        // of it after score() that finds it off must end in a fallback
        // eligible exception.
        return true;
    }
    catch (...) {
        // Thrown exception not eligible for fallback.
        return false;
    }
}

// Does the fastpath IO with the parameters async_fastpath_copy bound. Runs on a pool thread.
static void
fastpathWork(AsyncOp *op)
{
    const hoff_t buffer_offset = std::get<const hoff_t>(op->buffer_offset);
    const hoff_t file_offset   = std::get<const hoff_t>(op->file_offset);
    const size_t size          = std::get<size_t>(op->size);
    const int    gpu_id        = op->buffer->getGpuId();

    auto request_fallback = [op] {
        if (op->failover) {
            op->failover->fallback_needed = true;
        }
    };

    StatsIoTracker io_tracker{op->io_type, StatsBackend::Fastpath, gpu_id};

    // The fastpath can be turned off after score() accepted this IO, for example when another IO finds
    // that the GPU driver has no AIS ioctl.
    if (!Context<Configuration>::get()->fastpath()) {
        op->bytes_transferred_internal = -hipFileInternalError;
        request_fallback();
        return;
    }

    try {
        // Ensure HIP Runtime is initialized. This is a temporary fix to a SEGFAULT
        // in the HIP Runtime when hipFileRead/hipFileWrite is the first HIP API
        // call of a new thread.
        thread_local bool hip_inited{false};
        if (!hip_inited) {
            Context<Hip>::get()->hipInit();
            hip_inited = true;
        }

        // hipAmdFileRead() and hipAmdFileWrite() act on the calling thread's current device, and a pool
        // thread's current device is not the buffer's.
        DeviceGuard device_guard{gpu_id};

        // score() rejects files without an unbuffered fd, so this only fails if
        // the IO was sent here without being scored
        const optional<int> unbuffered_fd{op->file->unbufferedFd()};
        if (!unbuffered_fd) {
            throw std::logic_error("Fastpath IO requires an unbuffered file descriptor");
        }
        hipAmdFileHandle_t handle{};
        handle.fd = *unbuffered_fd;
        void *devptr =
            reinterpret_cast<void *>(reinterpret_cast<intptr_t>(op->buffer->getBuffer()) + buffer_offset);

        uint64_t nbytes = 0;
        switch (op->io_type) {
            case IoType::Read:
                nbytes = Context<Hip>::get()->hipAmdFileRead(handle, devptr, size, file_offset);
                break;
            case IoType::Write:
                nbytes = Context<Hip>::get()->hipAmdFileWrite(handle, devptr, size, file_offset);
                break;
            default:
                throw std::runtime_error("Invalid IoType");
        }
        io_tracker.complete(nbytes);
        op->bytes_transferred_internal = static_cast<ssize_t>(nbytes);
    }
    catch (const std::system_error &sys_err) {
        // Clear the HIP error the failed IO left on this pool thread, as Fastpath::_io_impl() does.
        (void)Context<Hip>::get()->hipGetLastError();
        Context<StatsCollection>::get()->error(op->io_type, StatsBackend::Fastpath, size, gpu_id);
        maybeDisableFastpath(sys_err.code().value());
        op->bytes_transferred_internal = -hipFileInternalError;
        if (fastpathFallbackEligibleErrno(sys_err.code().value())) {
            request_fallback();
        }
    }
    catch (...) {
        Context<StatsCollection>::get()->error(op->io_type, StatsBackend::Fastpath, size, gpu_id);
        op->bytes_transferred_internal = -hipFileInternalError;
    }
}

extern "C" {
void
async_fastpath_copy(void *userArgs)
{
    auto          op = static_cast<AsyncOp *>(userArgs);
    AsyncCallback callback{*op};
    if (!callback.live()) {
        op->offload(nullptr);
        return;
    }

    // Bind the caller's parameters here, on the stream. The pool must not read the caller's memory.
    // Nothing may escape into the HIP runtime, and offload() below must run to release the stream.
    AsyncOp::Work work = nullptr;
    try {
        const hoff_t buffer_offset = *get_variant_ptr(op->buffer_offset);
        const hoff_t file_offset   = *get_variant_ptr(op->file_offset);
        const size_t size          = std::min(*get_variant_ptr(op->size), hipFile::getMaxRwCount());
        op->buffer_offset.emplace<const hoff_t>(buffer_offset);
        op->file_offset.emplace<const hoff_t>(file_offset);
        op->size = size;

        // The size may have been lowered since the op was submitted, but not raised, as on the fallback
        // path, which this transfer may still fall back to.
        if (size <= op->submitted_size && paramsValid(op->buffer, size, file_offset, buffer_offset)) {
            work = fastpathWork;
        }
        else {
            op->bytes_transferred_internal = -hipFileInvalidValue;
        }
    }
    catch (...) {
        op->bytes_transferred_internal = -hipFileInternalError;
    }

    op->offload(work);
}
}
