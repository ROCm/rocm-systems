/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// A fastpath hipFileRead returns before the last of the drive's data can be
// read from VRAM. One work-item is already running and spins on a flag in host
// memory; the host reads 4 KiB from the drive into VRAM and stores the flag
// the moment hipFileRead returns; the work-item then loads the last word of
// the 4 KiB and finds the data of the read before.
//
//   usage: 12-read-returns-before-data DIRECTORY [FIX]
//
// What crosses PCIe in one iteration, in order. "Posted" means a memory write
// (MWr): nothing answers it, so its sender never learns when it arrived.
//
//   1. hipFileRead -> KFD ioctl -> NVMe driver. The CPU stores the command in
//      the submission queue (host memory, no PCIe), then writes the queue's
//      doorbell: MWr, CPU -> drive.
//   2. The drive sends the data: MWr, drive -> GPU framebuffer BAR, peer to
//      peer. Posted, so the drive is done once the last one has left it.
//   3. The drive sends its completion entry: MWr, drive -> host memory, and
//      then the interrupt: MWr (MSI-X), drive -> host. An NVMe completion is
//      not a PCIe completion: it is two more posted writes, to another
//      destination. They stay behind the data only as far as the two share a
//      path (PCIe rule A2a: a posted write must not pass a posted write).
//      Where the data turns towards the GPU and the completion towards the
//      host, nothing orders them any more.
//   4. Interrupt handler -> the ioctl wakes up -> hipFileRead returns. Nothing
//      on this path touches the GPU.
//   5. The host stores the flag: host memory, no PCIe.
//   6. The work-item's load of the flag: a read request (MRd), GPU -> host,
//      answered by a completion with data (CplD), host -> GPU. Rule D2a says
//      this completion must not pass a posted write, but that holds only
//      where both are queued at the same port, and rule D2b lets a
//      completion with the Relaxed Ordering attribute pass. Relaxed Ordering
//      is enabled on every device on the path of both machines tested;
//      whether the GPU sets the attribute on its reads was not captured.
//   7. The work-item's load of the last word: no PCIe. It reads VRAM, which
//      the data of step 2 reaches through the GPU's host data path.
//
// Nothing ties step 2's arrival in VRAM to step 3, 4, 5 or 6, so step 7 can
// come first. It does on RX 6800 XT, in about 1 read in 1000, and the data is
// there within 3 us. It does not on MI300X: there the data can be read about
// 1 to 5 us before hipFileRead returns. See README.md for the numbers, and
// 12-read-returns-before-data-stress.cpp for the same check under load, and
// with other observers: a kernel launched after hipFileRead returns, a
// hipMemcpy, a CPU load, and a kernel queued on a stream behind a
// hipFileReadAsync. None of those four has read wrong data.
//
// - wait-10us: FIX. The host spins 10 us before it stores the flag. 3 us is
//   enough on RX 6800 XT.
// - bar-read: FIX. The CPU loads one word of the buffer through the BAR
//   before it stores the flag: a read request, CPU -> GPU, which may not pass
//   the posted writes ahead of it (rule B2a), and whose answer the CPU waits
//   for.

#include "repro-common.h"

#include <chrono>

constexpr size_t IO_SIZE{4 * repro::KiB};
// The file's blocks; every word of block b holds b + 1
constexpr uint32_t BLOCKS{64};
// Value of Shared::returned that makes the kernel return
constexpr uint32_t STOP{UINT32_MAX};
constexpr uint32_t MAX_ITERATIONS{2000000};
// Stop after this many wrong iterations or seconds
constexpr size_t MAX_FAILED{10};
constexpr auto   MAX_TIME{std::chrono::seconds{60}};

/// @brief What the host and the kernel tell each other, in host memory
struct Shared {
    /// @brief The flag: the iteration whose hipFileRead has returned, or STOP
    alignas(64) uint32_t returned;
    /// @brief The iteration the kernel has checked
    alignas(64) uint32_t checked;
    /// @brief What the last word held when the kernel first loaded it
    uint32_t value;
    /// @brief More loads it took until the last word held the new data
    uint32_t looks;
};

/// @brief What every word of the block that an iteration reads holds
__host__ __device__ inline uint32_t
dataOf(uint32_t iteration)
{
    return (iteration - 1) % BLOCKS + 1;
}

/// @brief One work-item, launched once. Its loads are atomic, at system
/// scope: they bypass the GPU's caches, so what it reads is what VRAM holds.
static __global__ void
watchLastWord(const uint32_t *last_word, Shared *shared)
{
    for (uint32_t iteration{1};; iteration++) {
        // Step 6
        for (;;) {
            const uint32_t returned{
                __hip_atomic_load(&shared->returned, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
            if (returned == STOP) {
                return;
            }
            if (returned == iteration) {
                break;
            }
        }
        // Step 7
        const uint32_t value{__hip_atomic_load(last_word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
        // Late or lost? Load it again until it holds the new data.
        uint32_t looks{0};
        for (uint32_t again{value}; again != dataOf(iteration) && looks < 1000000; looks++) {
            again = __hip_atomic_load(last_word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        shared->value = value;
        shared->looks = looks;
        __hip_atomic_store(&shared->checked, iteration, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

int
main(int argc, char **argv)
{
    const repro::Args args{argc, argv, {"wait-10us", "bar-read"}};
    repro::fastpathOnly();

    const size_t word_count{IO_SIZE / sizeof(uint32_t)};
    void        *buffer{nullptr};
    void        *host_memory{nullptr};
    hipStream_t  stream{nullptr};
    // Uncached, so that no GPU cache is between the kernel and VRAM
    HIP_OK(hipExtMallocWithFlags(&buffer, IO_SIZE, hipDeviceMallocUncached));
    HIP_OK(hipHostMalloc(&host_memory, sizeof(Shared), hipHostMallocCoherent));
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    auto *shared{new (host_memory) Shared{}};
    auto *last_word{static_cast<uint32_t *>(buffer) + word_count - 1};

    uint32_t *host{repro::hostWords(BLOCKS * IO_SIZE)};
    for (uint32_t block{0}; block < BLOCKS; block++) {
        repro::fill(host + block * word_count, IO_SIZE, dataOf(block + 1));
    }
    const repro::File file{repro::createFile(args.directory, BLOCKS * IO_SIZE)};
    repro::writeToStorage(file, host, BLOCKS * IO_SIZE);

    watchLastWord<<<1, 1, 0, stream>>>(last_word, shared);

    const auto   start{std::chrono::steady_clock::now()};
    repro::Tally tally;
    for (uint32_t iteration{1}; iteration <= MAX_ITERATIONS && tally.failed < MAX_FAILED &&
                                std::chrono::steady_clock::now() - start < MAX_TIME;
         iteration++) {
        // Steps 1 to 4
        repro::transferred(hipFileRead(file.handle, buffer, IO_SIZE, ((iteration - 1) % BLOCKS) * IO_SIZE, 0),
                           IO_SIZE, "hipFileRead");

        if (args.fix == "wait-10us") {
            const auto until{std::chrono::steady_clock::now() + std::chrono::microseconds{10}};
            while (std::chrono::steady_clock::now() < until) {
            }
        }
        if (args.fix == "bar-read") {
            (void)static_cast<volatile uint32_t *>(buffer)[0];
        }

        // Step 5
        std::atomic_ref<uint32_t>{shared->returned}.store(iteration, std::memory_order_release);

        while (std::atomic_ref<uint32_t>{shared->checked}.load(std::memory_order_acquire) != iteration) {
        }
        const bool wrong{shared->value != dataOf(iteration)};
        tally.record(wrong ? 1 : 0, 1, shared->value, dataOf(iteration));
        if (wrong && tally.failed <= 3) {
            printf("    it held the new data %u loads later\n", shared->looks);
        }
    }
    std::atomic_ref<uint32_t>{shared->returned}.store(STOP, std::memory_order_release);
    HIP_OK(hipStreamSynchronize(stream));
    printf("ran for %.1f s\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return tally.finish(args);
}
