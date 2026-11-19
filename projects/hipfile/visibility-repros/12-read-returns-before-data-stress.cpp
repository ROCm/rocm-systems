/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// Stress test for one question: can a fastpath hipFileRead return before the
// drive's data is in VRAM?
//
// Each reader thread owns a small piece of one VRAM buffer and a file whose
// blocks all differ. It reads block after block into its piece, and as soon as
// hipFileRead returns, an OBSERVER checks the last 64 bytes of the piece.
// Background threads add peer-to-peer traffic from the drives and CPU stores
// through the BAR into the same GPU.
//
// The block layer splits a large read into several NVMe commands, which
// complete in any order, so late data could be wherever a command ends. With
// --check-stride the observer checks the last 64 bytes of every stride of the
// piece: its TAILS, numbered from 0, the last being the last 64 bytes of the
// piece.
//
//   usage: 12-read-returns-before-data-stress [OPTION...] DIRECTORY [DIRECTORY...]
//
//   --observer NAME   what checks the last 64 bytes after hipFileRead returns:
//        watcher    a kernel that is already running, told through a flag in
//                   host memory (default)
//        timeline   a kernel that is already running polls the data itself and
//                   reports when the new data appears; the host compares that
//                   time with the time hipFileRead returned. No flag.
//        launch     a kernel launched after hipFileRead returns
//        memcpy     hipMemcpy of the 64 bytes to the host
//        bar-read   the CPU, loading through the BAR
//        async      the read is a hipFileReadAsync on a stream, and the kernel
//                   that checks is queued on the same stream behind it, before
//                   the read has run
//   --readers N      reader threads (default 4), spread over the directories
//   --io-size BYTES   size of each hipFileRead (default 4096)
//   --check-stride BYTES
//                     the observer checks the last 64 bytes of every BYTES of
//                     the piece, not only of the whole piece. BYTES divides
//                     --io-size and is a multiple of 4096. A kernel checks
//                     the tails in parallel, up to 256 at once, and the CPU
//                     one after another, in both cases the last tail first.
//                     Observers watcher, launch and bar-read only (default:
//                     --io-size, which is one tail)
//   --seconds N       how long to run (default 20)
//   --bar-writers N   background threads storing through the BAR (default 0)
//   --bar-chunk BYTES size of each background store (default 65536)
//   --p2p-readers N   background threads doing large fastpath reads (default 0)
//   --p2p-size BYTES  size of each background read (default 4194304)
//   --p2p-dir DIR     directory for the background reads' files; may be given
//                     more than once, and the background threads are spread
//                     over them (default: the DIRECTORY arguments)
//   --gpu-load N      a background kernel of N workgroups of 256 work-items,
//                     launched again and again for the whole run, that copies
//                     host memory to VRAM and VRAM to VRAM (default 0: none)
//   --memory KIND     uncached (default), fine or coarse
//   --wait-ns N       the host spins this long after hipFileRead returns
//   --fix-bar-read    the CPU loads one word of the piece through the BAR
//                     after hipFileRead returns, before the observer
//   --flag-first      positive control for the watcher: the host stores the
//                     flag before it calls hipFileRead, so every iteration is
//                     wrong, and the looks it takes until the data is right
//                     span one hipFileRead
//
// Every word of block b of reader r's file holds (r + 1) << 24 | (b + 1), so
// no two consecutive reads bring the same data, and the observer knows what
// every tail must hold from the iteration number alone.

#include "repro-common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <thread>
#include <vector>

namespace {

/// @brief Value of Slot::go that makes the kernel return
constexpr uint32_t STOP{UINT32_MAX};
/// @brief The last 64 bytes of a piece or of a stride of it, in 32-bit words
constexpr uint32_t TAIL_WORDS{16};
/// @brief Most work-items in the workgroup that checks one piece's tails
constexpr uint32_t MAX_WORK_ITEMS{256};
/// @brief Most buckets in a histogram of tail indices
constexpr uint32_t TAIL_BUCKETS{16};
/// @brief Wrong iterations of each reader whose time is logged, from its first
constexpr uint32_t WRONG_LOGGED{24};
/// @brief Blocks in each reader's file
constexpr uint32_t GENERATIONS{64};
/// @brief Times an observer that found wrong data looks again
constexpr uint32_t REPOLLS{1000000};

/// @brief What one reader and the kernel tell each other, in host memory
struct Slot {
    /// @brief watcher: the iteration whose hipFileRead has returned.
    /// timeline: the iteration the host is about to read. Or STOP.
    alignas(64) uint32_t go;
    /// @brief timeline: the iteration the kernel is polling the data for
    alignas(64) uint32_t armed;
    /// @brief timeline: 1 if the new data was there before the read was issued
    uint32_t early;
    /// @brief timeline, launch: the iteration whose data the kernel has seen
    alignas(64) uint32_t seen;
    /// @brief The iteration the kernel has finished checking
    alignas(64) uint32_t done;
    /// @brief Words of the tails that were wrong at the first look
    uint32_t wrong;
    /// @brief What one wrong word held
    uint32_t observed;
    /// @brief Looks it took the work-item that needed the most until all 16
    /// words of each of its tails were right; REPOLLS if never
    uint32_t polls;
    /// @brief Tails that were wrong at the first look. The kernel stores this
    /// and the three fields after it only for a wrong iteration of a piece
    /// with more than one tail.
    uint32_t wrong_tails;
    /// @brief The lowest index among them
    uint32_t lowest_wrong_tail;
    /// @brief The highest index among them
    uint32_t highest_wrong_tail;
    /// @brief If polls is REPOLLS, a tail that never became right
    uint32_t never_tail;
};

/// @brief What a kernel's work-item found in its tails in one iteration, and,
/// in LDS, what all the work-items of its workgroup found
struct Found {
    /// @brief Words of the tails that were wrong at the first look
    uint32_t wrong;
    /// @brief What one wrong word held
    uint32_t observed;
    /// @brief Tails that were wrong at the first look
    uint32_t wrong_tails;
    /// @brief The lowest index among them
    uint32_t lowest_wrong_tail;
    /// @brief The highest index among them
    uint32_t highest_wrong_tail;
    /// @brief Looks it took until every tail was right; REPOLLS if never
    uint32_t polls;
    /// @brief If polls is REPOLLS, a tail that never became right
    uint32_t never_tail;
};

enum class Observer { WATCHER, TIMELINE, LAUNCH, MEMCPY, BAR_READ, ASYNC };

struct Options {
    Observer                 observer{Observer::WATCHER};
    std::string              observer_name{"watcher"};
    unsigned int             readers{4};
    size_t                   io_size{4096};
    size_t                   check_stride{0};
    unsigned int             seconds{20};
    unsigned int             bar_writers{0};
    size_t                   bar_chunk{65536};
    unsigned int             p2p_readers{0};
    size_t                   p2p_size{4 * repro::MiB};
    std::vector<std::string> p2p_directories;
    std::string              memory{"uncached"};
    long                     wait_ns{0};
    bool                     fix_bar_read{false};
    bool                     flag_first{false};
    unsigned int             gpu_load{0};
    std::vector<std::string> directories;
};

/// @brief What every word of the block that iteration seq reads holds
__host__ __device__ inline uint32_t
patternOf(uint32_t reader, uint32_t seq)
{
    return ((reader + 1) << 24) | ((seq - 1) % GENERATIONS + 1);
}

/// @brief A load that bypasses the GPU's caches
__device__ inline uint32_t
loadSystem(const uint32_t *where)
{
    return __hip_atomic_load(where, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ inline void
storeSystem(uint32_t *where, uint32_t value)
{
    __hip_atomic_store(where, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

/// @brief Counts the words of the last 64 bytes that do not hold expected
__device__ inline uint32_t
countWrong(const uint32_t *tail, uint32_t expected, uint32_t *observed)
{
    uint32_t wrong{0};
    for (uint32_t i{0}; i < TAIL_WORDS; i++) {
        const uint32_t value{loadSystem(tail + i)};
        if (value != expected) {
            wrong++;
            *observed = value;
        }
    }
    return wrong;
}

/// @brief Where a tail of a piece is: the last 64 bytes of stride number tail
__host__ __device__ inline const uint32_t *
tailOf(const uint32_t *piece, size_t stride_words, uint32_t tail)
{
    return piece + (tail + 1) * stride_words - TAIL_WORDS;
}

/// @brief How many tails a work-item checks. Work-item i of n checks tails i,
/// i + n, i + 2n and so on, so with no more tails than work-items each has one.
__device__ inline uint32_t
tailsOf(uint32_t item, uint32_t items, uint32_t tails)
{
    return item < tails ? (tails - 1 - item) / items + 1 : 0;
}

/// @brief A Found that says every tail was right, which is also what the
/// atomics that add a work-item's Found to its workgroup's start from
__device__ inline Found
nothingFound()
{
    return {0, 0, 0, UINT32_MAX, 0, 0, 0};
}

/// @brief Notes the wrong words a work-item counted at its first look at a
/// tail. A work-item looks at its tails from the highest index down.
__device__ inline void
noteFirstLook(Found &mine, uint32_t tail, uint32_t wrong)
{
    if (wrong == 0) {
        return;
    }
    mine.wrong += wrong;
    if (mine.wrong_tails++ == 0) {
        mine.highest_wrong_tail = tail;
    }
    mine.lowest_wrong_tail = tail;
}

/// @brief Adds what a work-item found to what its workgroup found, which is in
/// LDS. A work-item whose tails were all right has nothing to add.
__device__ inline void
addFound(Found &workgroup, const Found &mine)
{
    if (mine.wrong_tails == 0) {
        return;
    }
    atomicAdd(&workgroup.wrong, mine.wrong);
    atomicExch(&workgroup.observed, mine.observed);
    atomicAdd(&workgroup.wrong_tails, mine.wrong_tails);
    atomicMin(&workgroup.lowest_wrong_tail, mine.lowest_wrong_tail);
    atomicMax(&workgroup.highest_wrong_tail, mine.highest_wrong_tail);
    atomicMax(&workgroup.polls, mine.polls);
    atomicMax(&workgroup.never_tail, mine.never_tail);
}

}

/// @brief Observer "watcher": one work-item per reader spins on the reader's
/// flag in host memory, and checks the last 64 bytes the moment the flag says
/// hipFileRead has returned
static __global__ void
watchAfterFlag(const uint32_t *buffer, size_t io_words, Slot *slots)
{
    const uint32_t  reader{blockIdx.x};
    const uint32_t *tail{buffer + (reader + 1) * io_words - TAIL_WORDS};
    Slot           &slot{slots[reader]};

    for (uint32_t seq{1};; seq++) {
        for (;;) {
            const uint32_t go{loadSystem(&slot.go)};
            if (go == STOP) {
                return;
            }
            if (go == seq) {
                break;
            }
        }
        const uint32_t expected{patternOf(reader, seq)};
        uint32_t       observed{0};
        const uint32_t wrong{countWrong(tail, expected, &observed)};
        uint32_t       polls{0};
        if (wrong != 0) {
            // Late or lost? Look again until the data is right.
            uint32_t ignored{0};
            for (polls = 1; polls < REPOLLS && countWrong(tail, expected, &ignored) != 0; polls++) {
            }
        }
        slot.wrong    = wrong;
        slot.observed = observed;
        slot.polls    = polls;
        storeSystem(&slot.done, seq);
    }
}

/// @brief Observer "watcher" of pieces with more than one tail: one workgroup
/// per reader. Its work-item 0 spins on the reader's flag in host memory, and
/// the moment the flag says hipFileRead has returned, every work-item checks
/// its tails.
///
/// This is not watchAfterFlag with more tails: the LDS word and the barrier
/// that release the work-items come between the flag and the first load of the
/// data, and watchAfterFlag has neither.
///
/// Only work-item 0 loads from host memory and stores to it. The others wait
/// at a workgroup barrier, where a wave is parked and loads nothing, until
/// work-item 0 has put the flag in LDS; the work-items of work-item 0's own
/// wave are masked off while it spins. Every work-item passes the same two
/// barriers in every iteration, and when the flag is STOP they all pass the
/// first one and return, so that none is left waiting at a barrier and the
/// kernel ends.
static __global__ void
watchTailsAfterFlag(const uint32_t *buffer, size_t io_words, size_t stride_words, uint32_t tails, Slot *slots)
{
    const uint32_t  reader{blockIdx.x};
    const uint32_t  item{threadIdx.x};
    const uint32_t  items{blockDim.x};
    const uint32_t  own_tails{tailsOf(item, items, tails)};
    const uint32_t *piece{buffer + reader * io_words};
    Slot           &slot{slots[reader]};
    // In LDS: work-item 0's copy of Slot::go for the work-items it releases,
    // and what the workgroup found in this iteration
    __shared__ uint32_t go;
    __shared__ Found    found;

    for (uint32_t seq{1};; seq++) {
        if (item == 0) {
            // No other work-item touches LDS between the second barrier of
            // one iteration and the first barrier of the next
            found = nothingFound();
            for (;;) {
                const uint32_t flag{loadSystem(&slot.go)};
                if (flag == STOP || flag == seq) {
                    go = flag;
                    break;
                }
            }
        }
        // Releases every work-item at once, to check its tails or to return
        __syncthreads();
        if (go == STOP) {
            return;
        }
        const uint32_t expected{patternOf(reader, seq)};
        Found          mine{nothingFound()};
        // The last data to arrive first
        for (uint32_t i{own_tails}; i-- > 0;) {
            const uint32_t tail{item + i * items};
            noteFirstLook(mine, tail,
                          countWrong(tailOf(piece, stride_words, tail), expected, &mine.observed));
        }
        if (mine.wrong_tails != 0) {
            // Late or lost? Look again at each wrong tail until it is right;
            // all the looks of a work-item count towards REPOLLS.
            uint32_t ignored{0};
            mine.polls = 1;
            for (uint32_t tail{mine.highest_wrong_tail};; tail -= items) {
                for (; mine.polls < REPOLLS &&
                       countWrong(tailOf(piece, stride_words, tail), expected, &ignored) != 0;
                     mine.polls++) {
                }
                if (mine.polls >= REPOLLS) {
                    mine.never_tail = tail;
                    break;
                }
                if (tail == mine.lowest_wrong_tail) {
                    break;
                }
            }
        }
        addFound(found, mine);
        // Every work-item has added what it found before work-item 0 reads it
        __syncthreads();
        if (item == 0) {
            slot.wrong    = found.wrong;
            slot.observed = found.observed;
            slot.polls    = found.polls;
            if (found.wrong != 0) {
                slot.wrong_tails        = found.wrong_tails;
                slot.lowest_wrong_tail  = found.lowest_wrong_tail;
                slot.highest_wrong_tail = found.highest_wrong_tail;
                slot.never_tail         = found.never_tail;
            }
            storeSystem(&slot.done, seq);
        }
    }
}

/// @brief Observer "timeline": one work-item per reader polls the last word of
/// the piece and tells the host the moment it holds the new data
static __global__ void
watchData(const uint32_t *buffer, size_t io_words, Slot *slots)
{
    const uint32_t  reader{blockIdx.x};
    const uint32_t *tail{buffer + (reader + 1) * io_words - TAIL_WORDS};
    const uint32_t *last{tail + TAIL_WORDS - 1};
    Slot           &slot{slots[reader]};

    for (uint32_t seq{1};; seq++) {
        for (;;) {
            const uint32_t go{loadSystem(&slot.go)};
            if (go == STOP) {
                return;
            }
            if (go == seq) {
                break;
            }
        }
        const uint32_t expected{patternOf(reader, seq)};
        slot.early = loadSystem(last) == expected ? 1 : 0;
        storeSystem(&slot.armed, seq);
        uint32_t polls{0};
        while (loadSystem(last) != expected) {
            if ((++polls & 0xfffU) == 0 && loadSystem(&slot.go) == STOP) {
                return;
            }
        }
        storeSystem(&slot.seen, seq);
        // The last word is in. Are the 15 before it?
        uint32_t observed{0};
        slot.wrong    = countWrong(tail, expected, &observed);
        slot.observed = observed;
        slot.polls    = polls;
        storeSystem(&slot.done, seq);
    }
}

/// @brief Observer "launch": what an application's own kernel would do, with
/// plain loads
static __global__ void
checkOnce(const uint32_t *tail, uint32_t expected, Slot *slot, uint32_t seq)
{
    uint32_t wrong{0};
    uint32_t observed{0};
    for (uint32_t i{0}; i < TAIL_WORDS; i++) {
        const uint32_t value{tail[i]};
        if (value != expected) {
            wrong++;
            observed = value;
        }
    }
    slot->wrong    = wrong;
    slot->observed = observed;
    storeSystem(&slot->seen, seq);
}

/// @brief Observer "launch" of a piece with more than one tail: one workgroup,
/// whose work-items each check their tails with plain loads; work-item 0 tells
/// the host what they all found.
///
/// This is not checkOnce with more tails. checkOnce loads from one address for
/// the whole wave, which the compiler turns into a scalar load (one
/// s_load_dwordx16). Here every work-item has its own address, so the loads
/// are vector loads (global_load_dwordx4), which go through another cache.
static __global__ void
checkTails(const uint32_t *piece, size_t stride_words, uint32_t tails, uint32_t expected, Slot *slot,
           uint32_t seq)
{
    const uint32_t item{threadIdx.x};
    const uint32_t items{blockDim.x};
    // In LDS: what the workgroup found
    __shared__ Found found;

    Found mine{nothingFound()};
    // The last data to arrive first, and nothing before the loads
    for (uint32_t i{tailsOf(item, items, tails)}; i-- > 0;) {
        const uint32_t  tail{item + i * items};
        const uint32_t *words{tailOf(piece, stride_words, tail)};
        uint32_t        wrong{0};
        for (uint32_t word{0}; word < TAIL_WORDS; word++) {
            const uint32_t value{words[word]};
            if (value != expected) {
                wrong++;
                mine.observed = value;
            }
        }
        noteFirstLook(mine, tail, wrong);
    }
    if (item == 0) {
        found = nothingFound();
    }
    // Work-item 0 has reset what the workgroup found before any work-item adds to it
    __syncthreads();
    addFound(found, mine);
    // Every work-item has added what it found before work-item 0 reads it
    __syncthreads();
    if (item == 0) {
        slot->wrong    = found.wrong;
        slot->observed = found.observed;
        if (found.wrong != 0) {
            slot->wrong_tails        = found.wrong_tails;
            slot->lowest_wrong_tail  = found.lowest_wrong_tail;
            slot->highest_wrong_tail = found.highest_wrong_tail;
        }
        storeSystem(&slot->seen, seq);
    }
}

/// @brief Background load on the GPU itself: every work-item copies host
/// memory into VRAM (read requests to the host, and their completions coming
/// back down the GPU's link), then VRAM to VRAM, a number of times or until
/// the host says stop
///
/// The host launches it again and again. A kernel that never ended would
/// starve every stream HIP has put on the same hardware queue, and with it the
/// "launch" observer's kernels.
static __global__ void
gpuLoad(uint32_t *vram, const uint32_t *host, size_t vram_words, size_t host_words, uint32_t passes,
        const uint32_t *stop)
{
    const size_t item{blockIdx.x * blockDim.x + threadIdx.x};
    const size_t items{static_cast<size_t>(gridDim.x) * blockDim.x};
    for (uint32_t pass{0}; pass < passes && loadSystem(stop) == 0; pass++) {
        for (size_t i{item}; i < host_words; i += items) {
            vram[i] = host[i] + pass;
        }
        for (size_t i{item}; i < vram_words / 2; i += items) {
            vram[vram_words / 2 + i] = vram[i] + pass;
        }
    }
}

namespace {

using Clock = std::chrono::steady_clock;

int64_t
nowNanoseconds()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}

std::atomic<bool> g_stop{false};
/// @brief Set once the readers have finished, as they wait for the monitors
std::atomic<bool> g_stop_monitors{false};

/// @brief Spins until a word of host memory holds a value; gives up after 10 s
void
waitFor(const uint32_t *where, uint32_t value, const char *what)
{
    const int64_t give_up{nowNanoseconds() + 10'000'000'000LL};
    // The GPU stores this word, so it is read through a non-const atomic_ref
    auto *word{const_cast<uint32_t *>(where)};
    while (std::atomic_ref<uint32_t>{*word}.load(std::memory_order_acquire) != value) {
        if (nowNanoseconds() > give_up) {
            // _Exit, as HIP's cleanup at exit could wait for the kernel
            fprintf(stderr, "error: no answer from the GPU for 10 s (%s, waiting for %u)\n", what, value);
            _Exit(3);
        }
    }
}

void
tell(uint32_t *where, uint32_t value)
{
    std::atomic_ref<uint32_t>{*where}.store(value, std::memory_order_release);
}

/// @brief Timestamps the GPU's stores to Slot::seen
struct Monitor {
    std::atomic<uint32_t> seq{0};
    std::atomic<int64_t>  time{0};
};

/// @brief When a wrong iteration happened
struct WrongAt {
    /// @brief Milliseconds into the run at which its hipFileRead returned
    int64_t run_ms;
    /// @brief How long its hipFileRead took, in microseconds
    int32_t io_us;
    /// @brief Its lowest wrong tail
    uint32_t tail;
};

struct ReaderStats {
    uint64_t             iterations{0};
    uint64_t             wrong{0};
    uint64_t             late{0};
    uint64_t             never{0};
    uint64_t             early{0};
    uint32_t             max_polls{0};
    uint32_t             first_observed{0};
    uint32_t             first_expected{0};
    uint64_t             first_iteration{0};
    std::vector<int32_t> delta_ns;
    std::vector<int32_t> io_ns;
    std::vector<int32_t> polls;
    /// @brief The lowest wrong tail of the first wrong iteration
    uint32_t first_tail{0};
    /// @brief The first iteration that was never right, and a tail of it that
    /// never became right
    uint64_t never_iteration{0};
    uint32_t never_tail{0};
    /// @brief Wrong iterations whose only wrong tail was the last
    uint64_t only_last_tail{0};
    /// @brief Wrong iterations with a wrong tail before the last
    uint64_t other_tail{0};
    /// @brief Wrong tails of all the wrong iterations, and the most in one
    uint64_t wrong_tails{0};
    uint32_t most_wrong_tails{0};
    /// @brief Wrong iterations by their lowest and by their highest wrong tail
    uint64_t lowest_wrong_tail[TAIL_BUCKETS]{};
    uint64_t highest_wrong_tail[TAIL_BUCKETS]{};
    /// @brief When the first WRONG_LOGGED wrong iterations happened, and the last
    WrongAt first_wrong_at[WRONG_LOGGED]{};
    WrongAt last_wrong_at{};
};

Options
parse(int argc, char **argv)
{
    Options options;
    bool    stride_given{false};
    for (int i{1}; i < argc; i++) {
        const std::string arg{argv[i]};
        const auto        value{[&]() -> std::string {
            if (i + 1 >= argc) {
                repro::die(arg + " needs a value");
            }
            return argv[++i];
        }};
        if (arg == "--observer") {
            options.observer_name = value();
            if (options.observer_name == "watcher") {
                options.observer = Observer::WATCHER;
            }
            else if (options.observer_name == "timeline") {
                options.observer = Observer::TIMELINE;
            }
            else if (options.observer_name == "launch") {
                options.observer = Observer::LAUNCH;
            }
            else if (options.observer_name == "memcpy") {
                options.observer = Observer::MEMCPY;
            }
            else if (options.observer_name == "bar-read") {
                options.observer = Observer::BAR_READ;
            }
            else if (options.observer_name == "async") {
                options.observer = Observer::ASYNC;
            }
            else {
                repro::die("unknown observer " + options.observer_name);
            }
        }
        else if (arg == "--readers") {
            options.readers = static_cast<unsigned int>(std::stoul(value()));
        }
        else if (arg == "--io-size") {
            options.io_size = std::stoul(value());
        }
        else if (arg == "--check-stride") {
            options.check_stride = std::stoul(value());
            stride_given         = true;
        }
        else if (arg == "--seconds") {
            options.seconds = static_cast<unsigned int>(std::stoul(value()));
        }
        else if (arg == "--bar-writers") {
            options.bar_writers = static_cast<unsigned int>(std::stoul(value()));
        }
        else if (arg == "--bar-chunk") {
            options.bar_chunk = std::stoul(value());
        }
        else if (arg == "--p2p-readers") {
            options.p2p_readers = static_cast<unsigned int>(std::stoul(value()));
        }
        else if (arg == "--p2p-size") {
            options.p2p_size = std::stoul(value());
        }
        else if (arg == "--p2p-dir") {
            options.p2p_directories.push_back(value());
        }
        else if (arg == "--memory") {
            options.memory = value();
        }
        else if (arg == "--wait-ns") {
            options.wait_ns = std::stol(value());
        }
        else if (arg == "--fix-bar-read") {
            options.fix_bar_read = true;
        }
        else if (arg == "--flag-first") {
            options.flag_first = true;
        }
        else if (arg == "--gpu-load") {
            options.gpu_load = static_cast<unsigned int>(std::stoul(value()));
        }
        else if (arg.rfind("--", 0) == 0) {
            repro::die("unknown option " + arg);
        }
        else {
            options.directories.push_back(arg);
        }
    }
    if (options.directories.empty() || options.readers == 0 || options.readers > 64 ||
        options.io_size % 4096 != 0 || options.io_size == 0 || options.p2p_size % 4096 != 0 ||
        options.bar_chunk == 0 || options.bar_chunk > 8 * repro::MiB) {
        repro::die("usage: 12-read-returns-before-data-stress [OPTION...] DIRECTORY [DIRECTORY...]; see the "
                   "top of the source");
    }
    if (!stride_given) {
        options.check_stride = options.io_size;
    }
    if (options.check_stride < 4096 || options.check_stride % 4096 != 0 ||
        options.io_size % options.check_stride != 0) {
        repro::die("--check-stride " + std::to_string(options.check_stride) +
                   " must be a multiple of 4096, at least 4096, that divides --io-size " +
                   std::to_string(options.io_size));
    }
    if (options.check_stride != options.io_size &&
        (options.observer == Observer::TIMELINE || options.observer == Observer::MEMCPY ||
         options.observer == Observer::ASYNC)) {
        repro::die("observer " + options.observer_name +
                   " does not support --check-stride: it checks the last 64 bytes of the piece only");
    }
    return options;
}

int32_t
percentile(const std::vector<int32_t> &sorted, double fraction)
{
    if (sorted.empty()) {
        return 0;
    }
    return sorted[std::min(sorted.size() - 1,
                           static_cast<size_t>(fraction * static_cast<double>(sorted.size())))];
}

void
printDistribution(const char *name, std::vector<int32_t> &values)
{
    std::sort(values.begin(), values.end());
    printf("  %s (ns): n=%zu min=%d p01=%d p10=%d p50=%d p90=%d p99=%d p999=%d max=%d\n", name, values.size(),
           percentile(values, 0.0), percentile(values, 0.01), percentile(values, 0.10),
           percentile(values, 0.50), percentile(values, 0.90), percentile(values, 0.99),
           percentile(values, 0.999), values.empty() ? 0 : values.back());
}

/// @brief Prints a histogram of tail indices: how many wrong iterations had
/// the tail in question in each bucket of bucket_tails tails
void
printTails(const char *name, const uint64_t *buckets, uint32_t tails, uint32_t bucket_tails)
{
    if (bucket_tails == 1) {
        printf("  wrong iterations by %s, from tail 0:", name);
    }
    else {
        printf("  wrong iterations by %s, in buckets of %u tails from tail 0:", name, bucket_tails);
    }
    for (uint32_t bucket{0}; bucket * bucket_tails < tails; bucket++) {
        printf(" %" PRIu64, buckets[bucket]);
    }
    printf("\n");
}

}

int
main(int argc, char **argv)
{
    const Options options{parse(argc, argv)};
    if (options.memory == "fine") {
        // Without this, ROCr gives PCIe GPUs coarse-grained memory for
        // hipDeviceMallocFinegrained. Set before the first HIP call.
        setenv("HSA_FORCE_FINE_GRAIN_PCIE", "1", 1);
    }
    repro::fastpathOnly();

    // The tails of a piece, the work-items of the workgroup that checks them,
    // and the tails in each bucket of a histogram of them
    const auto     tails{static_cast<uint32_t>(options.io_size / options.check_stride)};
    const uint32_t work_items{std::min(MAX_WORK_ITEMS, tails)};
    const uint32_t bucket_tails{(tails + TAIL_BUCKETS - 1) / TAIL_BUCKETS};

    const size_t io_words{options.io_size / sizeof(uint32_t)};
    const size_t stride_words{options.check_stride / sizeof(uint32_t)};
    const size_t buffer_size{options.readers * options.io_size};
    void        *buffer{nullptr};
    void        *host_memory{nullptr};
    hipStream_t  watch_stream{nullptr};
    if (options.memory == "coarse") {
        HIP_OK(hipMalloc(&buffer, buffer_size));
    }
    else {
        HIP_OK(hipExtMallocWithFlags(&buffer, buffer_size,
                                     options.memory == "fine" ? hipDeviceMallocFinegrained
                                                              : hipDeviceMallocUncached));
    }
    HIP_OK(hipHostMalloc(&host_memory, 64 * sizeof(Slot), hipHostMallocCoherent));
    HIP_OK(hipStreamCreateWithFlags(&watch_stream, hipStreamNonBlocking));
    auto *slots{new (host_memory) Slot[64]{}};
    auto *words{static_cast<uint32_t *>(buffer)};
    std::memset(buffer, 0, buffer_size);
    if (options.observer == Observer::ASYNC &&
        hipFileBufRegister(buffer, buffer_size, 0).err != hipFileSuccess) {
        repro::die("hipFileBufRegister failed");
    }

    // Each reader's file: GENERATIONS blocks, every word of block b holding
    // patternOf(reader, b + 1)
    std::vector<repro::File> files;
    {
        const size_t file_size{GENERATIONS * options.io_size};
        uint32_t    *host{repro::hostWords(file_size)};
        for (unsigned int reader{0}; reader < options.readers; reader++) {
            for (uint32_t block{0}; block < GENERATIONS; block++) {
                repro::fill(host + block * io_words, options.io_size, patternOf(reader, block + 1));
            }
            files.push_back(
                repro::createFile(options.directories[reader % options.directories.size()], file_size));
            repro::writeToStorage(files.back(), host, file_size);
        }
        free(host);
    }

    // Background load, allocated before any thread starts
    std::vector<void *>      bar_targets(options.bar_writers);
    std::vector<void *>      p2p_targets(options.p2p_readers);
    std::vector<repro::File> p2p_files;
    constexpr size_t         BAR_TARGET_SIZE{8 * repro::MiB};
    for (void *&target : bar_targets) {
        HIP_OK(hipMalloc(&target, BAR_TARGET_SIZE));
    }
    // The background reads' files go in the --p2p-dir directories if any were
    // given, and in the readers' directories if not
    const std::vector<std::string> &p2p_directories{
        options.p2p_directories.empty() ? options.directories : options.p2p_directories};
    for (unsigned int i{0}; i < options.p2p_readers; i++) {
        HIP_OK(hipMalloc(&p2p_targets[i], options.p2p_size));
        p2p_files.push_back(repro::createFile(p2p_directories[i % p2p_directories.size()], options.p2p_size));
    }
    HIP_OK(hipDeviceSynchronize());

    // Background load on the GPU: a kernel a thread launches again and again
    constexpr size_t   GPU_LOAD_VRAM{1024 * repro::MiB};
    constexpr size_t   GPU_LOAD_HOST{64 * repro::MiB};
    constexpr uint32_t GPU_LOAD_PASSES{16};
    void              *gpu_load_vram{nullptr};
    void              *gpu_load_host{nullptr};
    void              *gpu_stop_memory{nullptr};
    hipStream_t        gpu_load_stream{nullptr};
    HIP_OK(hipHostMalloc(&gpu_stop_memory, 4 * repro::KiB, hipHostMallocCoherent));
    auto *gpu_stop{new (gpu_stop_memory) uint32_t{0}};
    if (options.gpu_load != 0) {
        HIP_OK(hipMalloc(&gpu_load_vram, GPU_LOAD_VRAM));
        HIP_OK(hipHostMalloc(&gpu_load_host, GPU_LOAD_HOST, hipHostMallocCoherent));
        std::memset(gpu_load_host, 1, GPU_LOAD_HOST);
        HIP_OK(hipStreamCreateWithFlags(&gpu_load_stream, hipStreamNonBlocking));
    }

    if (options.observer == Observer::WATCHER) {
        if (tails == 1) {
            watchAfterFlag<<<options.readers, 1, 0, watch_stream>>>(words, io_words, slots);
        }
        else {
            watchTailsAfterFlag<<<options.readers, work_items, 0, watch_stream>>>(words, io_words,
                                                                                  stride_words, tails, slots);
        }
    }
    else if (options.observer == Observer::TIMELINE) {
        watchData<<<options.readers, 1, 0, watch_stream>>>(words, io_words, slots);
    }

    std::vector<std::atomic<uint64_t>> bar_bytes(options.bar_writers);
    std::vector<std::atomic<uint64_t>> p2p_bytes(options.p2p_readers);
    std::vector<std::thread>           background;
    for (unsigned int i{0}; i < options.bar_writers; i++) {
        background.emplace_back([&, i] {
            std::vector<char> source(options.bar_chunk, static_cast<char>(i + 1));
            auto             *target{static_cast<char *>(bar_targets[i])};
            size_t            offset{0};
            while (!g_stop.load(std::memory_order_relaxed)) {
                std::memcpy(target + offset, source.data(), options.bar_chunk);
                _mm_sfence();
                offset = offset + 2 * options.bar_chunk <= BAR_TARGET_SIZE ? offset + options.bar_chunk : 0;
                bar_bytes[i].fetch_add(options.bar_chunk, std::memory_order_relaxed);
            }
        });
    }
    for (unsigned int i{0}; i < options.p2p_readers; i++) {
        background.emplace_back([&, i] {
            while (!g_stop.load(std::memory_order_relaxed)) {
                repro::transferred(hipFileRead(p2p_files[i].handle, p2p_targets[i], options.p2p_size, 0, 0),
                                   options.p2p_size, "background hipFileRead");
                p2p_bytes[i].fetch_add(options.p2p_size, std::memory_order_relaxed);
            }
        });
    }
    std::atomic<uint64_t> gpu_load_launches{0};
    if (options.gpu_load != 0) {
        background.emplace_back([&] {
            while (!g_stop.load(std::memory_order_relaxed)) {
                gpuLoad<<<options.gpu_load, 256, 0, gpu_load_stream>>>(
                    static_cast<uint32_t *>(gpu_load_vram), static_cast<const uint32_t *>(gpu_load_host),
                    GPU_LOAD_VRAM / sizeof(uint32_t), GPU_LOAD_HOST / sizeof(uint32_t), GPU_LOAD_PASSES,
                    gpu_stop);
                HIP_OK(hipStreamSynchronize(gpu_load_stream));
                gpu_load_launches.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    const bool monitored{options.observer == Observer::TIMELINE || options.observer == Observer::LAUNCH};
    std::vector<Monitor>     monitors(options.readers);
    std::vector<std::thread> monitor_threads;
    if (monitored) {
        for (unsigned int reader{0}; reader < options.readers; reader++) {
            monitor_threads.emplace_back([&, reader] {
                uint32_t last{0};
                while (!g_stop_monitors.load(std::memory_order_relaxed)) {
                    const uint32_t seen{
                        std::atomic_ref<uint32_t>{slots[reader].seen}.load(std::memory_order_acquire)};
                    if (seen != last) {
                        const int64_t time{nowNanoseconds()};
                        last = seen;
                        monitors[reader].time.store(time, std::memory_order_relaxed);
                        monitors[reader].seq.store(seen, std::memory_order_release);
                    }
                }
            });
        }
    }

    std::vector<ReaderStats> stats(options.readers);
    std::vector<std::thread> readers;
    const auto               start{Clock::now()};
    for (unsigned int reader{0}; reader < options.readers; reader++) {
        readers.emplace_back([&, reader] {
            ReaderStats &mine{stats[reader]};
            Slot        &slot{slots[reader]};
            uint32_t    *piece{words + reader * io_words};
            uint32_t    *tail{words + (reader + 1) * io_words - TAIL_WORDS};
            hipStream_t  stream{nullptr};
            HIP_OK(hipStreamCreate(&stream));
            if (options.observer == Observer::ASYNC &&
                hipFileStreamRegister(stream, 0).err != hipFileSuccess) {
                repro::die("hipFileStreamRegister failed");
            }
            mine.delta_ns.reserve(1 << 20);
            mine.io_ns.reserve(1 << 20);

            for (uint32_t seq{1}; !g_stop.load(std::memory_order_relaxed) && seq < STOP - 1; seq++) {
                const uint32_t expected{patternOf(reader, seq)};
                const size_t   file_offset{((seq - 1) % GENERATIONS) * options.io_size};
                if (options.observer == Observer::TIMELINE) {
                    tell(&slot.go, seq);
                    waitFor(&slot.armed, seq, "armed");
                    mine.early += slot.early;
                }

                if (options.flag_first) {
                    // Positive control: the flag before the data
                    tell(&slot.go, seq);
                }
                const int64_t submitted{nowNanoseconds()};
                if (options.observer == Observer::ASYNC) {
                    // The read and the kernel that checks it are both on the
                    // stream before either runs; hipFile does the read in a
                    // host function HIP calls in stream order
                    size_t  size{options.io_size};
                    hoff_t  read_offset{static_cast<hoff_t>(file_offset)};
                    hoff_t  buffer_offset{static_cast<hoff_t>(reader * options.io_size)};
                    ssize_t bytes_read{0};
                    if (hipFileReadAsync(files[reader].handle, buffer, &size, &read_offset, &buffer_offset,
                                         &bytes_read, stream)
                            .err != hipFileSuccess) {
                        repro::die("hipFileReadAsync failed");
                    }
                    checkOnce<<<1, 1, 0, stream>>>(tail, expected, &slot, seq);
                    HIP_OK(hipStreamSynchronize(stream));
                    repro::transferred(bytes_read, options.io_size, "hipFileReadAsync");
                }
                else {
                    repro::transferred(hipFileRead(files[reader].handle, buffer, options.io_size,
                                                   static_cast<hoff_t>(file_offset),
                                                   static_cast<hoff_t>(reader * options.io_size)),
                                       options.io_size, "hipFileRead");
                }
                const int64_t returned{nowNanoseconds()};

                if (options.wait_ns > 0) {
                    while (nowNanoseconds() < returned + options.wait_ns) {
                    }
                }
                if (options.fix_bar_read) {
                    (void)static_cast<volatile uint32_t *>(tail)[0];
                }

                uint32_t wrong{0};
                uint32_t observed{0};
                uint32_t polls{0};
                // Which tails were wrong, if any were. An observer that checks
                // the last tail alone leaves these as they are.
                uint32_t wrong_tails{1};
                uint32_t lowest_wrong_tail{tails - 1};
                uint32_t highest_wrong_tail{tails - 1};
                uint32_t never_tail{tails - 1};
                switch (options.observer) {
                    case Observer::ASYNC:
                        // The kernel has run already
                        wrong    = slot.wrong;
                        observed = slot.observed;
                        break;
                    case Observer::WATCHER: {
                        const int64_t told{nowNanoseconds()};
                        tell(&slot.go, seq);
                        waitFor(&slot.done, seq, "done");
                        wrong    = slot.wrong;
                        observed = slot.observed;
                        polls    = slot.polls;
                        if (wrong != 0 && tails != 1) {
                            wrong_tails        = slot.wrong_tails;
                            lowest_wrong_tail  = slot.lowest_wrong_tail;
                            highest_wrong_tail = slot.highest_wrong_tail;
                            never_tail         = slot.never_tail;
                        }
                        if (wrong == 0) {
                            // Flag to the kernel, 16 loads of every tail, answer back
                            mine.delta_ns.push_back(static_cast<int32_t>(
                                std::clamp<int64_t>(nowNanoseconds() - told, INT32_MIN, INT32_MAX)));
                        }
                        else {
                            mine.polls.push_back(static_cast<int32_t>(polls));
                        }
                        break;
                    }
                    case Observer::TIMELINE: {
                        const int64_t give_up{nowNanoseconds() + 10'000'000'000LL};
                        while (monitors[reader].seq.load(std::memory_order_acquire) != seq) {
                            if (nowNanoseconds() > give_up) {
                                fprintf(stderr,
                                        "error: reader %u iteration %u: the kernel never saw the new data\n",
                                        reader, seq);
                                _Exit(4);
                            }
                        }
                        mine.delta_ns.push_back(static_cast<int32_t>(std::clamp<int64_t>(
                            monitors[reader].time.load(std::memory_order_relaxed) - returned, INT32_MIN,
                            INT32_MAX)));
                        waitFor(&slot.done, seq, "done");
                        wrong    = slot.wrong;
                        observed = slot.observed;
                        break;
                    }
                    case Observer::LAUNCH:
                        if (tails == 1) {
                            checkOnce<<<1, 1, 0, stream>>>(tail, expected, &slot, seq);
                        }
                        else {
                            checkTails<<<1, work_items, 0, stream>>>(piece, stride_words, tails, expected,
                                                                     &slot, seq);
                        }
                        HIP_OK(hipStreamSynchronize(stream));
                        while (monitors[reader].seq.load(std::memory_order_acquire) != seq) {
                        }
                        mine.delta_ns.push_back(static_cast<int32_t>(std::clamp<int64_t>(
                            monitors[reader].time.load(std::memory_order_relaxed) - returned, INT32_MIN,
                            INT32_MAX)));
                        wrong    = slot.wrong;
                        observed = slot.observed;
                        if (wrong != 0 && tails != 1) {
                            wrong_tails        = slot.wrong_tails;
                            lowest_wrong_tail  = slot.lowest_wrong_tail;
                            highest_wrong_tail = slot.highest_wrong_tail;
                        }
                        break;
                    case Observer::MEMCPY: {
                        uint32_t copy[TAIL_WORDS];
                        HIP_OK(hipMemcpy(copy, tail, sizeof(copy), hipMemcpyDeviceToHost));
                        for (const uint32_t value : copy) {
                            if (value != expected) {
                                wrong++;
                                observed = value;
                            }
                        }
                        if (wrong != 0) {
                            // Late or lost?
                            std::this_thread::sleep_for(std::chrono::milliseconds{1});
                            HIP_OK(hipMemcpy(copy, tail, sizeof(copy), hipMemcpyDeviceToHost));
                            polls = 1;
                            for (const uint32_t value : copy) {
                                polls = value != expected ? REPOLLS : polls;
                            }
                        }
                        break;
                    }
                    case Observer::BAR_READ: {
                        const auto look{[&](uint32_t which, uint32_t *seen) {
                            const auto *loads{
                                static_cast<const volatile uint32_t *>(tailOf(piece, stride_words, which))};
                            uint32_t count{0};
                            for (uint32_t i{0}; i < TAIL_WORDS; i++) {
                                const uint32_t value{loads[i]};
                                if (value != expected) {
                                    count++;
                                    *seen = value;
                                }
                            }
                            return count;
                        }};
                        // The last data to arrive first
                        wrong_tails = 0;
                        for (uint32_t which{tails}; which-- > 0;) {
                            const uint32_t count{look(which, &observed)};
                            if (count != 0) {
                                wrong += count;
                                if (wrong_tails++ == 0) {
                                    highest_wrong_tail = which;
                                }
                                lowest_wrong_tail = which;
                            }
                        }
                        if (wrong != 0) {
                            // Look again at each wrong tail until it is right;
                            // all the looks count towards REPOLLS
                            uint32_t ignored{0};
                            polls = 1;
                            for (uint32_t which{highest_wrong_tail + 1}; which-- > lowest_wrong_tail;) {
                                for (; polls < REPOLLS && look(which, &ignored) != 0; polls++) {
                                }
                                if (polls >= REPOLLS) {
                                    never_tail = which;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }

                mine.iterations++;
                mine.io_ns.push_back(
                    static_cast<int32_t>(std::clamp<int64_t>(returned - submitted, INT32_MIN, INT32_MAX)));
                if (wrong != 0) {
                    if (mine.wrong++ == 0) {
                        mine.first_observed  = observed;
                        mine.first_expected  = expected;
                        mine.first_iteration = seq;
                        mine.first_tail      = lowest_wrong_tail;
                    }
                    if (polls >= REPOLLS) {
                        if (mine.never++ == 0) {
                            mine.never_iteration = seq;
                            mine.never_tail      = never_tail;
                        }
                    }
                    else {
                        mine.late++;
                    }
                    mine.max_polls = std::max(mine.max_polls, polls);
                    // A wrong tail before the last is wrong data in the middle
                    // of the read, not at its end
                    if (lowest_wrong_tail == tails - 1) {
                        mine.only_last_tail++;
                    }
                    else {
                        mine.other_tail++;
                    }
                    mine.wrong_tails += wrong_tails;
                    mine.most_wrong_tails = std::max(mine.most_wrong_tails, wrong_tails);
                    // The indices are the GPU's, so they are not trusted as array indices
                    mine.lowest_wrong_tail[std::min(lowest_wrong_tail / bucket_tails, TAIL_BUCKETS - 1)]++;
                    mine.highest_wrong_tail[std::min(highest_wrong_tail / bucket_tails, TAIL_BUCKETS - 1)]++;
                    // returned is on Clock, as start is
                    mine.last_wrong_at = {std::chrono::duration_cast<std::chrono::milliseconds>(
                                              Clock::time_point{std::chrono::nanoseconds{returned}} - start)
                                              .count(),
                                          mine.io_ns.back() / 1000, lowest_wrong_tail};
                    if (mine.wrong <= WRONG_LOGGED) {
                        mine.first_wrong_at[mine.wrong - 1] = mine.last_wrong_at;
                    }
                }
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::seconds{options.seconds});
    g_stop.store(true);
    for (std::thread &thread : readers) {
        thread.join();
    }
    const double elapsed{std::chrono::duration<double>(Clock::now() - start).count()};
    g_stop_monitors.store(true);
    for (unsigned int reader{0}; reader < options.readers; reader++) {
        tell(&slots[reader].go, STOP);
    }
    // Ends the load kernel that is running; its thread launches no other
    tell(gpu_stop, 1);
    for (std::thread &thread : background) {
        thread.join();
    }
    for (std::thread &thread : monitor_threads) {
        thread.join();
    }
    HIP_OK(hipStreamSynchronize(watch_stream));

    ReaderStats          total;
    std::vector<int32_t> delta_ns;
    std::vector<int32_t> io_ns;
    std::vector<int32_t> polls;
    std::vector<int32_t> wrong_io_us;
    for (unsigned int reader{0}; reader < options.readers; reader++) {
        const ReaderStats &mine{stats[reader]};
        total.iterations += mine.iterations;
        total.wrong += mine.wrong;
        total.late += mine.late;
        total.never += mine.never;
        total.early += mine.early;
        total.max_polls = std::max(total.max_polls, mine.max_polls);
        total.only_last_tail += mine.only_last_tail;
        total.other_tail += mine.other_tail;
        total.wrong_tails += mine.wrong_tails;
        total.most_wrong_tails = std::max(total.most_wrong_tails, mine.most_wrong_tails);
        for (uint32_t bucket{0}; bucket < TAIL_BUCKETS; bucket++) {
            total.lowest_wrong_tail[bucket] += mine.lowest_wrong_tail[bucket];
            total.highest_wrong_tail[bucket] += mine.highest_wrong_tail[bucket];
        }
        delta_ns.insert(delta_ns.end(), mine.delta_ns.begin(), mine.delta_ns.end());
        io_ns.insert(io_ns.end(), mine.io_ns.begin(), mine.io_ns.end());
        polls.insert(polls.end(), mine.polls.begin(), mine.polls.end());
        if (mine.wrong != 0) {
            printf("  reader %u: %" PRIu64 " of %" PRIu64 " wrong; first at iteration %" PRIu64
                   ", lowest wrong tail %u: read %#x, not %#x\n",
                   reader, mine.wrong, mine.iterations, mine.first_iteration, mine.first_tail,
                   mine.first_observed, mine.first_expected);
            printf("  reader %u: wrong at (ms into the run/hipFileRead us/lowest wrong tail):", reader);
            for (uint64_t i{0}; i < std::min<uint64_t>(mine.wrong, WRONG_LOGGED); i++) {
                const WrongAt &at{mine.first_wrong_at[i]};
                printf(" %" PRId64 "/%d/%u", at.run_ms, at.io_us, at.tail);
                wrong_io_us.push_back(at.io_us);
            }
            if (mine.wrong > WRONG_LOGGED) {
                wrong_io_us.push_back(mine.last_wrong_at.io_us);
            }
            printf("%s; the last at %" PRId64 "/%d/%u\n", mine.wrong > WRONG_LOGGED ? " ..." : "",
                   mine.last_wrong_at.run_ms, mine.last_wrong_at.io_us, mine.last_wrong_at.tail);
        }
        if (mine.never != 0) {
            printf("  reader %u: %" PRIu64 " never right; first at iteration %" PRIu64
                   ", where tail %u never became right\n",
                   reader, mine.never, mine.never_iteration, mine.never_tail);
        }
    }
    if (options.check_stride != options.io_size || total.wrong != 0) {
        printf("  checked the last 64 bytes of every %zu bytes: tails 0 to %u of each read\n",
               options.check_stride, tails - 1);
        printf("  iterations where only the last tail was wrong: %" PRIu64
               "; where a tail before the last was wrong: %" PRIu64 "\n",
               total.only_last_tail, total.other_tail);
        printf("  wrong iterations: wrong tails in one iteration: most %u, mean %.2f\n",
               total.most_wrong_tails,
               total.wrong != 0 ? static_cast<double>(total.wrong_tails) / static_cast<double>(total.wrong)
                                : 0.0);
        printTails("lowest wrong tail", total.lowest_wrong_tail, tails, bucket_tails);
        printTails("highest wrong tail", total.highest_wrong_tail, tails, bucket_tails);
    }
    uint64_t bar_total{0};
    uint64_t p2p_total{0};
    for (const auto &bytes : bar_bytes) {
        bar_total += bytes.load();
    }
    for (const auto &bytes : p2p_bytes) {
        p2p_total += bytes.load();
    }
    if (options.gpu_load != 0) {
        printf("  background GPU kernel: launched %" PRIu64 " times\n", gpu_load_launches.load());
    }
    printf("  ran %.1f s; background: %.0f MiB/s of BAR stores, %.0f MiB/s of peer-to-peer reads\n", elapsed,
           static_cast<double>(bar_total) / elapsed / static_cast<double>(repro::MiB),
           static_cast<double>(p2p_total) / elapsed / static_cast<double>(repro::MiB));
    if (options.p2p_readers != 0) {
        printf("  background peer-to-peer reads from %s:",
               options.p2p_directories.empty() ? "the readers' directories" : "the --p2p-dir directories");
        for (size_t i{0}; i < std::min<size_t>(options.p2p_readers, p2p_directories.size()); i++) {
            printf(" %s", p2p_directories[i].c_str());
        }
        printf("\n");
    }
    printDistribution("hipFileRead duration", io_ns);
    if (total.wrong != 0) {
        // Are the wrong iterations the fast reads or the slow ones? io_ns is sorted by now.
        std::sort(wrong_io_us.begin(), wrong_io_us.end());
        printf("  median hipFileRead duration (us): %d in the %zu wrong iterations logged, %d in all "
               "iterations\n",
               percentile(wrong_io_us, 0.50), wrong_io_us.size(), percentile(io_ns, 0.50) / 1000);
    }
    if (monitored) {
        const auto after{std::count_if(delta_ns.begin(), delta_ns.end(), [](int32_t d) { return d > 0; })};
        printDistribution(options.observer == Observer::TIMELINE
                              ? "host saw the kernel's report of the new data, minus hipFileRead's return"
                              : "launched kernel's check done, minus hipFileRead's return",
                          delta_ns);
        printf("  reports after hipFileRead returned: %td of %zu\n", after, delta_ns.size());
        if (options.observer == Observer::TIMELINE) {
            // 500 ns bins from -3 us to +10 us; the first and last bins take the rest
            constexpr int BINS{26};
            size_t        bins[BINS]{};
            for (const int32_t delta : delta_ns) {
                bins[std::clamp((delta + 3000) / 500, 0, BINS - 1)]++;
            }
            printf("  histogram, 500 ns bins from -3000 ns:");
            for (const size_t bin : bins) {
                printf(" %zu", bin);
            }
            printf("\n");
        }
    }
    if (options.observer == Observer::WATCHER) {
        printDistribution("right iterations: flag stored until the kernel's answer seen", delta_ns);
        std::sort(polls.begin(), polls.end());
        printf("  wrong iterations: looks until right%s: n=%zu p50=%d p90=%d p99=%d max=%d\n",
               tails == 1 ? "" : ", the most taken by one work-item", polls.size(), percentile(polls, 0.50),
               percentile(polls, 0.90), percentile(polls, 0.99), polls.empty() ? 0 : polls.back());
    }
    printf("%s observer=%s readers=%u io=%zu stride=%zu memory=%s bar-writers=%u p2p-readers=%u gpu-load=%u "
           "wait-ns=%ld fix-bar-read=%d: %" PRIu64 " of %" PRIu64 " iterations wrong (%" PRIu64
           " late, %" PRIu64 " never right, most looks %u, already there before the read %" PRIu64 ")\n",
           total.wrong != 0 ? "FAIL" : "PASS", options.observer_name.c_str(), options.readers,
           options.io_size, options.check_stride, options.memory.c_str(), options.bar_writers,
           options.p2p_readers, options.gpu_load, options.wait_ns, options.fix_bar_read ? 1 : 0, total.wrong,
           total.iterations, total.late, total.never, total.max_polls, total.early);
    return total.wrong != 0 ? 1 : 0;
}
