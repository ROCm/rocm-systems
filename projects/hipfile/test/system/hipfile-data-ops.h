/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hipfile-span.h"
#include "hipfile-warnings.h"
#include "hipfile.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

struct ScopedHipStream {
    ScopedHipStream()
    {
        assert(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) == hipSuccess);
    }
    ~ScopedHipStream()
    {
        assert(hipStreamDestroy(stream_) == hipSuccess);
    }
    hipStream_t stream() const
    {
        return stream_;
    }

private:
    hipStream_t stream_;
};

struct HipFileDataOps {
    static bool isZero(uint8_t byte)
    {
        return byte == 0;
    }

    static bool isGpuMemory(void *mem)
    {
        hipPointerAttribute_t attrs;
        hipError_t            err = hipPointerGetAttributes(&attrs, mem);

#ifdef __HIP_PLATFORM_NVIDIA__
        // NVIDIA doesn't support pointers allocated outside of runtime
        if (err == hipErrorInvalidValue) {
            return false;
        }
#endif
        assert(err == hipSuccess);
        return attrs.type == hipMemoryTypeDevice;
    }

    static std::vector<uint8_t> copyGpuMemory(void *gpu_mem, hoff_t gpu_mem_offset, size_t region_size)
    {
        std::vector<uint8_t> mem_region(region_size);
        assert(hipMemcpyAsync(mem_region.data(),
                              reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(gpu_mem) +
                                                       static_cast<size_t>(gpu_mem_offset)),
                              region_size, hipMemcpyDeviceToHost, staticHipStream()) == hipSuccess);
        assert(hipStreamSynchronize(staticHipStream()) == hipSuccess);
        return mem_region;
    }

    static void assertMemoryRegionsMatch(void *mem1, hoff_t mem1_offset, void *mem2, hoff_t mem2_offset,
                                         size_t region_size)
    {
        std::vector<uint8_t> mem1_v;
        std::vector<uint8_t> mem2_v;
        assert(mem1_offset >= 0);
        assert(mem2_offset >= 0);
        if (isGpuMemory(mem1)) {
            mem1_v = copyGpuMemory(mem1, mem1_offset, region_size);
            mem1   = mem1_v.data();
        }
        else {
            mem1 = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem1) +
                                            static_cast<uintptr_t>(mem1_offset));
        }
        if (isGpuMemory(mem2)) {
            mem2_v = copyGpuMemory(mem2, mem2_offset, region_size);
            mem2   = mem2_v.data();
        }
        else {
            mem2 = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem2) +
                                            static_cast<uintptr_t>(mem2_offset));
        }
        assert(std::ranges::equal(hipFile::spanFromPointer(static_cast<const uint8_t *>(mem1), region_size),
                                  hipFile::spanFromPointer(static_cast<const uint8_t *>(mem2), region_size)));
    }

    static void assertFileAndMemoryRegionsMatch(void *mem, hoff_t mem_offset, int fd, hoff_t fd_offset,
                                                size_t region_size)
    {
        assert(fd_offset >= 0);
        auto file_region = std::vector<uint8_t>(region_size);

        ssize_t rv = pread(fd, file_region.data(), region_size, fd_offset);
        assert(rv > 0 && static_cast<size_t>(rv) == region_size);

        assertMemoryRegionsMatch(file_region.data(), 0, mem, mem_offset, region_size);
    }

    static void assertZeroedMemRegion(void *mem, hoff_t mem_offset, size_t region_size)
    {
        std::vector<uint8_t> mem_v;
        assert(mem_offset >= 0);
        if (isGpuMemory(mem)) {
            mem_v = copyGpuMemory(mem, mem_offset, region_size);
            mem   = mem_v.data();
        }
        else {
            mem = reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem) +
                                           static_cast<uintptr_t>(mem_offset));
        }
        assert(std::ranges::all_of(hipFile::spanFromPointer(static_cast<const uint8_t *>(mem), region_size),
                                   isZero));
    }

    static void assertZeroedFileRegion(int fd, hoff_t fd_offset, size_t region_size)
    {
        assert(fd_offset >= 0);
        auto    file_region = std::vector<uint8_t>(region_size);
        ssize_t rv          = pread(fd, file_region.data(), region_size, fd_offset);
        assert(rv > 0 && static_cast<size_t>(rv) == region_size);
        assert(std::ranges::all_of(file_region, isZero));
    }

    static void randomizeMemoryRegion(void *mem, hoff_t offset, size_t region_size)
    {
        ssize_t rv;
        int     rand_fd = open("/dev/urandom", O_RDONLY);
        assert(rand_fd != -1);
        if (isGpuMemory(mem)) {
            std::vector<uint8_t> mem_v(region_size);
            rv = read(rand_fd, mem_v.data(), region_size);
            assert(rv > 0 && static_cast<size_t>(rv) == region_size);
            assert(
                hipMemcpyAsync(
                    reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem) + static_cast<size_t>(offset)),
                    mem_v.data(), region_size, hipMemcpyHostToDevice, staticHipStream()) == hipSuccess);
            assert(hipStreamSynchronize(staticHipStream()) == hipSuccess);
        }
        else {
            rv =
                read(rand_fd,
                     reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem) + static_cast<size_t>(offset)),
                     region_size);
            assert(rv > 0 && static_cast<size_t>(rv) == region_size);
        }
        assert(close(rand_fd) == 0);
    }

    static void zeroMemoryRegion(void *mem, hoff_t offset, size_t region_size)
    {
        if (isGpuMemory(mem)) {
            assert(hipMemsetAsync(reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(mem) +
                                                           static_cast<size_t>(offset)),
                                  0, region_size, staticHipStream()) == hipSuccess);
            assert(hipStreamSynchronize(staticHipStream()) == hipSuccess);
        }
        else {
            const size_t start{static_cast<size_t>(offset)};
            std::ranges::fill(
                hipFile::spanFromPointer(static_cast<uint8_t *>(mem), start + region_size).subspan(start),
                uint8_t{0});
        }
    }

    static void zeroFileRegion(int fd, size_t size, hoff_t offset = 0)
    {
        auto    vec = std::vector<uint8_t>(size, 0);
        ssize_t rv  = pwrite(fd, vec.data(), size, offset);
        assert(rv > 0 && static_cast<size_t>(rv) == size);
    }

    static void randomizeFileRegion(int fd, size_t size, hoff_t offset = 0)
    {
        auto vec = std::vector<uint8_t>(size, 0);
        randomizeMemoryRegion(vec.data(), 0, size);
        ssize_t rv = pwrite(fd, vec.data(), size, offset);
        assert(rv > 0 && static_cast<size_t>(rv) == size);
    }

    static hipStream_t staticHipStream()
    {
        HIPFILE_WARN_NO_EXIT_DTOR_OFF
        static ScopedHipStream s;
        HIPFILE_WARN_NO_EXIT_DTOR_ON
        return s.stream();
    }
};
