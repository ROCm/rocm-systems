/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Test hipFile batch operations
 *
 * This is a temporary test until we get proper testing
 * set up.
 */

#include "hipfile.h"

#include "hipfile-span.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <format>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <sys/stat.h>

#define MAX_BATCH_IO_OPS 16
#define MAX_BUFFER_SIZE  4096

#define LOG_DEBUG 1

static void
debug_print(std::string_view text)
{
    if constexpr (LOG_DEBUG) {
        std::cout << text;
    }
}

int
main(int argc, char *argv[])
{
    const std::span<char *> args{hipFile::argSpan(argc, argv)};

    // Zero-initialize the arrays to make cleanup more reliable.
    std::array<void *, MAX_BATCH_IO_OPS>            dbufs{};
    std::array<hipFileHandle_t, MAX_BATCH_IO_OPS>   fh{};
    std::array<hipFileDescr_t, MAX_BATCH_IO_OPS>    fd{};
    std::array<hipFileIOParams_t, MAX_BATCH_IO_OPS> batch_params{};
    std::array<hipFileIOEvents_t, MAX_BATCH_IO_OPS> batch_events{};
    hipFileBatchHandle_t                            batch_handle;
    hipFileError_t                                  err;
    hipError_t                                      hip_err;
    unsigned                                        batch_flags = 0;
    unsigned                                        batch_size;
    int                                             input_batch_size{};
    const char                                     *fin_path;
    const char                                     *fout_path;
    struct stat                                     fstat;
    int                                             rc               = 0;
    unsigned                                        events_completed = 0;

    if (args.size() != 4) {
        std::cerr << std::format("Usage: {} FILE_IN FILE_OUT BATCH_SIZE\n",
                                 args.empty() ? "test-hipfile-batch" : args[0]);
        exit(1);
    }

    fin_path = args[1];
    if (stat(fin_path, &fstat)) {
        std::cerr << std::format("Could not stat {}: {}\n", fin_path, strerror(errno));
        return 1;
    }

    fout_path = args[2];

    const std::string_view       batch_size_text{args[3]};
    const char                  *batch_size_end{std::to_address(batch_size_text.end())};
    const std::from_chars_result parsed{
        std::from_chars(batch_size_text.data(), batch_size_end, input_batch_size)};
    if (parsed.ec != std::errc{} || parsed.ptr != batch_size_end || input_batch_size <= 0 ||
        input_batch_size > MAX_BATCH_IO_OPS) {
        std::cerr << std::format("batch_size must be in the range [1,{}], not {}.\n", MAX_BATCH_IO_OPS,
                                 args[3]);
        return 1;
    }
    batch_size = static_cast<unsigned>(input_batch_size);

    for (unsigned i = 0; i < batch_size; i++) {
        fd[i].handle.fd = -1;
    }

    // Allocate buffers for GPU IO
    for (unsigned i = 0; i < batch_size; i++) {
        debug_print(std::format("hipMalloc {}\n", i));
        hip_err = hipMalloc(&dbufs[i], MAX_BUFFER_SIZE);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "Could not allocate buffer: %d.\n", hip_err);
            return 1;
        }
        hip_err = hipMemset(dbufs[i], 0, MAX_BUFFER_SIZE);
        if (hip_err != hipSuccess) {
            fprintf(stderr, "Could not zero-out buffer: %d\n", hip_err);
            rc = 1;
            goto free_dbufs;
        }
        debug_print(std::format("hipFileBufRegister {}\n", i));
        err = hipFileBufRegister(dbufs[i], MAX_BUFFER_SIZE, 0);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to register GPU buffer.\n");
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            rc = 1;
            goto free_dbufs;
        }
    }

    debug_print("hipFileDriverOpen\n");
    err = hipFileDriverOpen();
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to open GPU IO Driver.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
        goto free_dbufs;
    }

    // Setup Batch FD's.
    for (unsigned i = 0; i < batch_size; i++) {
        debug_print(std::format("open {}\n", i));
        fd[i].handle.fd = open(fin_path, O_RDONLY | O_DIRECT);
        if (fd[i].handle.fd < 0) {
            std::cerr << std::format("Could not open {}: {}\n", fin_path, strerror(errno));
            rc = 1;
            goto close_files;
        }
        fd[i].type = hipFileHandleTypeOpaqueFD;

        debug_print(std::format("hipFileHandleRegister {}\n", i));
        err = hipFileHandleRegister(&fh[i], &fd[i]);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to register fd[%u].\n", i);
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            rc = 1;
            goto close_files;
        }

        // Setup the Batch IO Params to first read from the file.
        batch_params[i].mode                  = hipFileBatch;
        batch_params[i].fh                    = fh[i];
        batch_params[i].u.batch.devPtr_base   = dbufs[i];
        batch_params[i].u.batch.file_offset   = i * 16;
        batch_params[i].u.batch.devPtr_offset = 0;
        batch_params[i].u.batch.size          = 16;
        batch_params[i].opcode                = hipFileBatchRead;
        batch_params[i].cookie                = &batch_params[i];
    }

    // Setup and Execute our Batch Read operation.
    debug_print("hipFileBatchIOSetup\n");
    err = hipFileBatchIOSetUp(&batch_handle, batch_size);
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to setup Read Batch IO.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
        goto close_files;
    }
    debug_print("hipFileBatchIOSubmit\n");
    err = hipFileBatchIOSubmit(batch_handle, batch_size, batch_params.data(), batch_flags);
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to submit Read Batch IO.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
        goto close_files;
    }

    // Get Batch Events to confirm data read successfully.
    events_completed = 0;
    while (events_completed != batch_size) {
        batch_events.fill(hipFileIOEvents_t{});
        unsigned num_events_reported = batch_size;
        err = hipFileBatchIOGetStatus(batch_handle, batch_size, &num_events_reported, batch_events.data(),
                                      nullptr);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to fetch Read Batch IO status.\n");
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            goto finish_batch_io;
        }
        debug_print(std::format("Received {} Batch IO Events.\n", num_events_reported));
        events_completed += num_events_reported;
        for (unsigned i = 0; i < num_events_reported; i++) {
            // At this point the example copies the data into a Host buffer.
            // For this, we are just going to perform a nominal check on the
            // members within hipFileIOEvents_t.
            hipFileIOEvents_t event = batch_events[i];
            fprintf(stderr, "hipFileIOEvent #%u\n", i);
            fprintf(stderr, "Status: %d -- Return Value: %zu\n", event.status, event.ret);
            fprintf(stderr, "Cookie: %p\n", event.cookie);
            bool match = (event.cookie == &batch_params[i]);
            std::cerr << std::format("Cookie ?= hipFileIOParams: {} ?= {} : {}\n", event.cookie,
                                     static_cast<void *>(&batch_params[i]), match);
        }
    }

    hipFileBatchIODestroy(batch_handle);
    // Ideally we can write-back the data here to an output file.
    // Setup Write Batch FD's.

    // Setup Write Batch FD's.
    // We are reusing our previous data structures. So we will free and
    // reinitialize for the write step.
    for (unsigned i = 0; i < batch_size; i++) {
        debug_print(std::format("hipFileHandleDeregister {}\n", i));
        hipFileHandleDeregister(fh[i]);

        debug_print(std::format("close {}\n", i));
        close(fd[i].handle.fd);

        debug_print(std::format("open output file {}\n", i));
        fd[i].handle.fd = open(fout_path, O_RDWR | O_CREAT | O_DIRECT, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
        if (fd[i].handle.fd < 0) {
            std::cerr << std::format("Could not open {}: {}\n", fout_path, strerror(errno));
            rc = 1;
            goto close_files;
        }
        fd[i].type = hipFileHandleTypeOpaqueFD;

        debug_print(std::format("hipFileHandleRegister {}\n", i));
        err = hipFileHandleRegister(&fh[i], &fd[i]);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to register fd[%u].\n", i);
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            rc = 1;
            goto close_files;
        }

        // Setup the Batch IO Params to write to the file.
        batch_params[i].mode                  = hipFileBatch;
        batch_params[i].fh                    = fh[i];
        batch_params[i].u.batch.devPtr_base   = dbufs[i];
        batch_params[i].u.batch.file_offset   = i * 16;
        batch_params[i].u.batch.devPtr_offset = 0;
        batch_params[i].u.batch.size          = 16;
        batch_params[i].opcode                = hipFileBatchWrite;
    }

    // Setup and Execute our Batch Write operation.
    debug_print("hipFileBatchIOSetup\n");
    err = hipFileBatchIOSetUp(&batch_handle, batch_size);
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to setup Write Batch IO.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
        goto close_files;
    }
    debug_print("hipFileBatchIOSubmit\n");
    err = hipFileBatchIOSubmit(batch_handle, batch_size, batch_params.data(), batch_flags);
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to submit Write Batch IO.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
        goto close_files;
    }

    // Get Batch Events to confirm data read successfully.
    events_completed = 0;
    while (events_completed != batch_size) {
        batch_events.fill(hipFileIOEvents_t{});
        unsigned num_events_reported = batch_size;
        err = hipFileBatchIOGetStatus(batch_handle, batch_size, &num_events_reported, batch_events.data(),
                                      nullptr);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to fetch Write Batch IO status.\n");
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            goto finish_batch_io;
        }
        debug_print(std::format("Received {} Batch IO Events.\n", num_events_reported));
        events_completed += num_events_reported;
        for (unsigned i = 0; i < num_events_reported; i++) {
            // At this point the example copies the data into a Host buffer.
            // For this, we are just going to perform a nominal check on the
            // members within hipFileIOEvents_t.
            hipFileIOEvents_t event = batch_events[i];
            fprintf(stderr, "hipFileIOEvent #%u\n", i);
            fprintf(stderr, "Status: %d -- Return Value: %zu\n", event.status, event.ret);
        }
    }

finish_batch_io:
    // Only needs to be run if hipFileBatchIOSubmit was successful.
    debug_print("hipFileBatchIODestroy\n");
    hipFileBatchIODestroy(batch_handle);

close_files:
    for (unsigned i = 0; i < batch_size; i++) {
        if (fd[i].handle.fd >= 0) {
            if (fh[i] != nullptr) {
                debug_print(std::format("hipFileHandleDeregister {}\n", i));
                hipFileHandleDeregister(fh[i]);
                if (err.err != hipFileSuccess) {
                    fprintf(stderr, "Failed to deregister fd[%u].\n", i);
                    fprintf(stderr, "hipFileError: %d\n", err.err);
                    fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
                    rc = 1;
                }
            }
            debug_print(std::format("close {}\n", i));
            int close_status = close(fd[i].handle.fd);
            if (close_status) {
                std::cerr << std::format("Failed to close fd[{}]: {}\n", i, strerror(errno));
                rc = 1;
            }
        }
    }

    debug_print("hipFileDriverClose\n");
    err = hipFileDriverClose();
    if (err.err != hipFileSuccess) {
        fprintf(stderr, "Failed to close GPU IO Driver.\n");
        fprintf(stderr, "hipFileError: %d\n", err.err);
        fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
        rc = 1;
    }

free_dbufs:
    for (unsigned i = 0; i < batch_size; i++) {
        debug_print(std::format("hipFileBufDeregister {}\n", i));
        err = hipFileBufDeregister(dbufs[i]);
        if (err.err != hipFileSuccess) {
            fprintf(stderr, "Failed to deregister GPU buffer %u.\n", i);
            fprintf(stderr, "hipFileError: %d\n", err.err);
            fprintf(stderr, "hipError: %d\n", err.hip_drv_err);
            rc = 1;
        }

        if (dbufs[i] != nullptr) {
            debug_print(std::format("hipFree {}\n", i));
            hip_err = hipFree(dbufs[i]);
            if (hip_err != hipSuccess) {
                fprintf(stderr, "Could not free device buffer %u\n", i);
                rc = 1;
            }
        }
    }

    return rc;
}
