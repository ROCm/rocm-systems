/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// vram-scope: a logic analyser for a VRAM buffer that an NVMe drive reads into.
//
// One kernel is launched once and scrubs the buffer for the whole run. Each of
// its work-items owns one 64-byte line of the buffer (a PROBE). It loads the
// line over and over, straight from VRAM, checks it against the LFSR sequence
// the line's first two words call for, and appends an event, with the time on
// the GPU's wall clock, whenever what it sees changes: which data the line
// holds, and whether the line is consistent or torn.
//
// Meanwhile reader threads on the host do fastpath hipFileRead calls into the
// buffer and note the CPU time before each call and after it returns. Before
// and after the run a second kernel and the host exchange a few thousand
// messages to relate the GPU's clock to the CPU's, with a bound on the error.
//
// From the two logs the program reports, for every read and every probe, when
// the drive's data became readable in VRAM relative to the moment hipFileRead
// returned. A read whose data provably landed after the return is LATE.
//
//   usage: vram-scope [OPTION...] DIRECTORY
//
//   --io-size BYTES     size of each hipFileRead; a multiple of 4096 (default 4096)
//   --readers N         reader threads, each with its own file and its own
//                       piece of the buffer (default 1)
//   --iterations N      reads per reader (default 20000)
//   --lines-per-page K  probes in every 4 KiB page: 1 is the page's last line,
//                       2 its first and last, 64 every line (default: 64 for
//                       an --io-size of 4096, otherwise 2)
//   --watchers N        work-items that watch each probed line, in different
//                       workgroups so that they sample at different instants;
//                       the line's change is then known to within the overlap
//                       of what each saw. More watchers sample more slowly (default 1)
//   --generations N     blocks in each reader's file; consecutive reads bring
//                       different blocks (default 61)
//   --host-pollers N    N more work-items, each a wavefront of its own, that
//                       load a word of host memory in a loop for the whole
//                       run: the PCIe traffic of a kernel that waits for a
//                       flag from the host (default 0)
//   --sample-sleeps N   a watcher sleeps N times (s_sleep 1) between samples.
//                       Scrubbing changes how often data is late; this
//                       trades time resolution for a lighter touch (default 0)
//   --flag-watcher      one more work-item that leaves the buffer alone until
//                       the host stores a flag in host memory, which it does
//                       when hipFileRead returns, and then looks at the
//                       read's last line: what 12-read-returns-before-data
//                       does. The reader waits for that look before its next
//                       read. One reader only.
//   --no-scrub          do not run the scrubbing kernel: the flag watcher alone
//   --gap-us N          the reader spins this long between reads (default 0)
//   --after-read WHAT   what the reader does after hipFileRead returns, before
//                       it notes the time the data is "ready":
//                         none      nothing (default)
//                         bar-read  loads one word of its piece through the BAR
//                         wait:N    spins N nanoseconds
//   --memory KIND       uncached (default) or fine
//   --events FILE       write every event, with CPU times, as CSV
//   --ios FILE          write every read, with its landing times, as CSV
//
// The data. Every 64-byte line of block g of reader r's file holds
//
//   word 0      TAG_MAGIC | r << 16 | g
//   word 1      the line's index within the block
//   words 2-15  14 steps of a 32-bit Galois LFSR seeded from words 0 and 1
//
// so a line can be checked on its own, and names the read it came from.
//
// Times. The GPU's clock is __builtin_readsteadycounter(): 100 MHz on gfx11
// and later. A probe's event carries the time T after the sample that saw the
// change and the time T - D before the last sample that did not, so the change
// became visible to the GPU within [T - D, T]. Mapped to CPU time that
// interval widens by the clock error, which the program prints.

#include "repro-common.h"
#include "unvme.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <ctime>
#include <memory>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <immintrin.h>
#include <sys/uio.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr uint32_t TAG_MAGIC{0xA5000000U};
constexpr uint32_t INITIAL_GENERATION{0xFFFFU};
constexpr uint32_t LINE_WORDS{16};
constexpr uint32_t LINE_BYTES{64};
constexpr uint32_t PAGE_LINES{64};
constexpr uint32_t WORKGROUP_SIZE{64};
constexpr uint32_t SYNC_STOP{UINT32_MAX};

/// @brief Event flag: the line is consistent, and is the line that belongs here
constexpr uint32_t FLAG_OK{1U};
/// @brief Event flags: index of the first word that is wrong, in bits 1 to 4
constexpr uint32_t FLAG_BAD_SHIFT{1U};

/// @brief What a probe saw change
struct Event {
    /// @brief GPU time after the sample that saw the change
    uint64_t time;
    /// @brief Word 0 of the line
    uint32_t tag;
    /// @brief Bits 0 to 7: flags. Bits 8 to 31: GPU ticks since the time
    /// before the last sample that saw the state before, saturating.
    uint32_t delta_flags;
};

/// @brief What a probe did in the whole run
struct ProbeHeader {
    uint32_t events;
    uint32_t dropped;
    uint64_t samples;
    uint64_t first_time;
    uint64_t last_time;
    /// @brief Longest time between two samples, in GPU ticks
    uint64_t longest_gap;
};

/// @brief What the scrubbing kernel needs to know
struct Geometry {
    /// @brief Lines watched in all
    uint32_t probes;
    /// @brief Work-items that watch each line, each in a different workgroup
    uint32_t watchers;
    /// @brief Workgroups that hold one watcher of every line
    uint32_t workgroups_per_watcher;
    /// @brief Probes in one reader's piece
    uint32_t probes_per_piece;
    /// @brief Probes in each 4 KiB page
    uint32_t lines_per_page;
    /// @brief Lines in one reader's piece
    uint32_t lines_per_piece;
    /// @brief Events a probe can log
    uint32_t event_capacity;
    /// @brief The kernel returns after this many GPU ticks at the latest
    uint64_t max_ticks;
    /// @brief Times a watcher sleeps (s_sleep 1, about 64 clocks) between samples
    uint32_t sample_sleeps;
    /// @brief Nonzero: a sample is one load of the line's first word and nothing else
    uint32_t fast;
    /// @brief A watcher adds 0 to this many extra sleeps to each sample, at random
    uint32_t dither;
};

/// @brief What the host tells the scrubbing kernel, in host memory
struct Control {
    alignas(64) uint32_t stop;
};

/// @brief What the host and the clock kernel tell each other, in host memory
struct Sync {
    /// @brief The round the host has started, or SYNC_STOP
    alignas(64) uint32_t ping;
    /// @brief The round the kernel has answered
    alignas(64) uint32_t pong;
    /// @brief GPU time before the last load of ping that returned the round before
    uint64_t before;
    /// @brief GPU time after the load of ping that returned this round
    uint64_t after;
    /// @brief Loads of ping the kernel did in this round
    uint32_t loads;
};

__host__ __device__ inline uint32_t
tagOf(uint32_t reader, uint32_t generation)
{
    return TAG_MAGIC | reader << 16 | generation;
}

__host__ __device__ inline uint32_t
lfsrSeed(uint32_t tag, uint32_t line)
{
    return ((tag * 0x9E3779B1U) ^ (line * 0x85EBCA6BU + 0x27D4EB2FU)) | 1U;
}

__host__ __device__ inline uint32_t
lfsrStep(uint32_t state)
{
    return (state >> 1) ^ ((0U - (state & 1U)) & 0xD0000001U);
}

/// @brief Line of a page that the page's probe k watches
__host__ __device__ inline uint32_t
lineOfProbe(uint32_t k, uint32_t lines_per_page)
{
    return lines_per_page == 1 ? PAGE_LINES - 1 : k * (PAGE_LINES - 1) / (lines_per_page - 1);
}

/// @brief Checks a line that was loaded from VRAM
///
/// @param line_in_piece The index the line has within its reader's piece
/// @return FLAG_OK, or the index of the first wrong word shifted by FLAG_BAD_SHIFT
static __device__ uint32_t
checkLine(const uint32_t *words, uint32_t line_in_piece)
{
    if ((words[0] & 0xFF000000U) != TAG_MAGIC) {
        return 0;
    }
    if (words[1] != line_in_piece) {
        return 1U << FLAG_BAD_SHIFT;
    }
    uint32_t state{lfsrSeed(words[0], words[1])};
    for (uint32_t i{2}; i < LINE_WORDS; i++) {
        state = lfsrStep(state);
        if (words[i] != state) {
            return i << FLAG_BAD_SHIFT;
        }
    }
    return FLAG_OK;
}

/// @brief The scrubbing kernel
static __global__ void
scrub(const uint32_t *buffer, ProbeHeader *headers, Event *events, Geometry geometry, Control *control)
{
    __shared__ uint32_t stop;

    // The work-items of a wavefront load at the same instants, so the
    // watchers of one line are in different workgroups
    const uint32_t watcher{blockIdx.x / geometry.workgroups_per_watcher};
    const uint32_t probe{(blockIdx.x % geometry.workgroups_per_watcher) * blockDim.x + threadIdx.x};
    if (threadIdx.x == 0) {
        __hip_atomic_store(&stop, 0U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    __syncthreads();
    if (probe >= geometry.probes) {
        return;
    }

    const uint32_t  piece{probe / geometry.probes_per_piece};
    const uint32_t  in_piece{probe % geometry.probes_per_piece};
    const uint32_t  page{in_piece / geometry.lines_per_page};
    const uint32_t  line_in_piece{page * PAGE_LINES +
                                 lineOfProbe(in_piece % geometry.lines_per_page, geometry.lines_per_page)};
    const uint32_t *line{buffer + (static_cast<size_t>(piece) * geometry.lines_per_piece + line_in_piece) *
                                      LINE_WORDS};
    const size_t    slot{static_cast<size_t>(watcher) * geometry.probes + probe};
    Event          *log{events + slot * geometry.event_capacity};

    uint32_t       count{0};
    uint32_t       dropped{0};
    uint64_t       samples{0};
    uint32_t       last_tag{0};
    uint32_t       last_flags{UINT32_MAX};
    const uint64_t first_time{__builtin_readsteadycounter()};
    // Times after the last sample and after the one before it
    uint64_t one_back{first_time};
    uint64_t two_back{first_time};
    uint64_t now{first_time};
    uint64_t longest_gap{0};
    uint32_t rng{(blockIdx.x * 64 + threadIdx.x / 32 + 1) * 2654435761U | 1U};

    // The first and last word of the line as of the last sample, and whether
    // the line was consistent then
    uint32_t last_first{0};
    uint32_t last_last{0};
    bool     settled{false};

    for (;;) {
        // System-scope atomic loads bypass the GPU's caches. While the line is
        // consistent a sample is two loads, of its first and last word, which
        // is the fastest look that sees any new data arrive; the sample that
        // sees a change, every sample until the line is consistent again, and
        // every 256th sample load and check the whole line.
        uint32_t words[LINE_WORDS];
        words[0]              = __hip_atomic_load(line, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        words[LINE_WORDS - 1] = last_last;
        if (geometry.fast == 0) {
            words[LINE_WORDS - 1] =
                __hip_atomic_load(line + LINE_WORDS - 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        uint32_t flags{geometry.fast != 0 ? FLAG_OK : last_flags};
        if (geometry.fast != 0) {
            // Arrival timing only: nothing may make one sample longer than another
        }
        else if (!settled || words[0] != last_first || words[LINE_WORDS - 1] != last_last ||
                 (samples & 255U) == 255U) {
            for (uint32_t i{0}; i < LINE_WORDS; i++) {
                words[i] = __hip_atomic_load(line + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            flags      = checkLine(words, line_in_piece);
            settled    = (flags & FLAG_OK) != 0;
            last_first = words[0];
            last_last  = words[LINE_WORDS - 1];
        }
        now = __builtin_readsteadycounter();
        samples++;
        longest_gap = now - one_back > longest_gap ? now - one_back : longest_gap;

        if (words[0] != last_tag || flags != last_flags) {
            if (count < geometry.event_capacity) {
                const uint64_t delta{now - two_back};
                log[count].time = now;
                log[count].tag  = words[0];
                log[count].delta_flags =
                    static_cast<uint32_t>(delta > 0xFFFFFFU ? 0xFFFFFFU : delta) << 8 | flags;
                count++;
            }
            else {
                dropped++;
            }
            last_tag   = words[0];
            last_flags = flags;
        }
        two_back = one_back;
        one_back = now;
        // The same random number in every work-item of a wavefront, so they stay in step
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        const uint32_t sleeps{geometry.sample_sleeps +
                              (geometry.dither != 0 ? rng % (geometry.dither + 1) : 0)};
        for (uint32_t i{0}; i < sleeps; i++) {
            __builtin_amdgcn_s_sleep(1);
        }

        if ((samples & 1023U) == 0) {
            // Only one work-item of a workgroup loads from host memory, and
            // rarely, so that the kernel adds next to no PCIe traffic
            if (threadIdx.x == 0 &&
                __hip_atomic_load(&control->stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != 0) {
                __hip_atomic_store(&stop, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
            }
            if (__hip_atomic_load(&stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) != 0 ||
                now - first_time > geometry.max_ticks) {
                break;
            }
        }
    }

    headers[slot].events      = count;
    headers[slot].dropped     = dropped;
    headers[slot].samples     = samples;
    headers[slot].first_time  = first_time;
    headers[slot].last_time   = now;
    headers[slot].longest_gap = longest_gap;
}

/// @brief What the flag watcher saw after one read
struct FlagLook {
    /// @brief GPU time after the load of the flag that returned this read
    uint64_t flag_seen;
    /// @brief GPU time after its first look at the line
    uint64_t first_look;
    /// @brief GPU time after the look that found the read's data
    uint64_t found;
    /// @brief Word 0 of the line at the first look
    uint32_t first_tag;
    /// @brief Looks after the first until the line held the read's data
    uint32_t more_looks;
};

/// @brief What the host and the flag watcher tell each other, in host memory
struct Flag {
    /// @brief The read that has returned, counted from 1, or SYNC_STOP
    alignas(64) uint32_t returned;
    /// @brief The read the watcher has looked at
    alignas(64) uint32_t looked;
};

/// @brief The flag watcher: one work-item that does not touch the buffer
/// until the host tells it, through a flag in host memory, that a read has
/// returned, and then looks at the read's last line. This is what an
/// application's kernel does when it waits for data, and what
/// 12-read-returns-before-data does.
static __global__ void
watchFlag(const uint32_t *line, uint32_t line_in_piece, uint32_t generations, Flag *flag, FlagLook *looks,
          uint32_t plain_loads, const uint32_t *returned_word)
{
    for (uint32_t read{1};; read++) {
        for (;;) {
            const uint32_t returned{
                __hip_atomic_load(returned_word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
            if (returned == SYNC_STOP) {
                return;
            }
            if (returned == read) {
                break;
            }
        }
        FlagLook look{};
        look.flag_seen = __builtin_readsteadycounter();
        const uint32_t expected{tagOf(0, read % generations)};
        uint32_t       words[LINE_WORDS];
        for (uint32_t tries{0};; tries++) {
            for (uint32_t i{0}; i < LINE_WORDS; i++) {
                // A plain load may be answered by the GPU's caches
                words[i] = plain_loads != 0
                               ? static_cast<const volatile uint32_t *>(line)[i]
                               : __hip_atomic_load(line + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            const bool     found{words[0] == expected && checkLine(words, line_in_piece) == FLAG_OK};
            const uint64_t now{__builtin_readsteadycounter()};
            if (tries == 0) {
                look.first_look = now;
                look.first_tag  = words[0];
            }
            if (found || tries == 1000000) {
                look.found      = now;
                look.more_looks = tries;
                break;
            }
        }
        looks[read - 1] = look;
        __hip_atomic_store(&flag->looked, read, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/// @brief When the mark watcher saw one value of the mark, in GPU time
struct MarkEvent {
    /// @brief Before the last load that returned an older value
    uint64_t before;
    /// @brief After the load that returned this value
    uint64_t after;
};

/// @brief The mark watcher: one work-item that loads one word over and over
/// and logs when it changes. The host stores a read's number (from 1) in the
/// word when hipFileRead has returned. The word is in host memory or in VRAM.
static __global__ void
watchMark(const uint32_t *mark, MarkEvent *marks, uint32_t count, MarkEvent *stalls, uint32_t stall_capacity,
          uint32_t stall_ticks)
{
    // stalls[0].before counts the loads that took over stall_ticks; they are logged from stalls[1]
    uint32_t stalled{0};
    uint32_t last{0};
    uint64_t before_last_old{__builtin_readsteadycounter()};
    uint64_t before{before_last_old};
    for (;;) {
        const uint32_t value{__hip_atomic_load(mark, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
        if (value == SYNC_STOP) {
            return;
        }
        const uint64_t after{__builtin_readsteadycounter()};
        if (after - before > stall_ticks && stalled + 1 < stall_capacity) {
            stalled++;
            stalls[stalled].before = before;
            stalls[stalled].after  = after;
            stalls[0].before       = stalled;
        }
        if (value != last && value <= count) {
            marks[value - 1].before = before_last_old;
            marks[value - 1].after  = after;
            last                    = value;
        }
        before_last_old = before;
        before          = after;
    }
}

/// @brief What a check kernel found
struct CheckResult {
    /// @brief GPU time when the work-item of the read's last line started
    uint64_t entered;
    /// @brief GPU time when that work-item first saw the read's data in its line, if it was not there at once
    uint64_t found;
    /// @brief Lines that did not hold the read's data when their work-item first looked
    uint32_t stale_lines;
    uint32_t tries;
};

/// @brief When a launched kernel's work-item looked at its line, in GPU time
struct LaunchLine {
    /// @brief After its first look
    uint64_t first_look;
    /// @brief After the look that found the read's data; 0 if it gave up
    uint64_t found;
};

enum : uint32_t { FENCE_NONE, FENCE_BLOCK, FENCE_AGENT, FENCE_SYSTEM };

/// @brief The check kernel, launched after a read has returned: one work-item
/// per line of the read loads its line and checks it. Without a log only the
/// last line's work-item looks again when the data is not there; with one,
/// every work-item does, and logs when it looked.
///
/// @param fence The fence a work-item does before each look
static __global__ void
checkRead(const uint32_t *piece, uint32_t lines, uint32_t tag, CheckResult *result, uint32_t plain,
          uint32_t fence, LaunchLine *log)
{
    const uint64_t entered{__builtin_readsteadycounter()};
    const uint32_t line{blockIdx.x * blockDim.x + threadIdx.x};
    if (line >= lines) {
        return;
    }
    const uint32_t *source{piece + static_cast<size_t>(line) * LINE_WORDS};
    uint32_t        words[LINE_WORDS];
    uint64_t        first_look{0};
    for (uint32_t tries{0};; tries++) {
        if (fence == FENCE_BLOCK) {
            __threadfence_block();
        }
        else if (fence == FENCE_AGENT) {
            __threadfence();
        }
        else if (fence == FENCE_SYSTEM) {
            __threadfence_system();
        }
        for (uint32_t i{0}; i < LINE_WORDS; i++) {
            words[i] = plain ? source[i]
                             : __hip_atomic_load(source + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        const uint64_t now{__builtin_readsteadycounter()};
        const bool     fresh{words[0] == tag && checkLine(words, line) == FLAG_OK};
        if (tries == 0) {
            first_look = now;
            if (!fresh) {
                atomicAdd(&result->stale_lines, 1U);
            }
        }
        if (log == nullptr && line != lines - 1) {
            return;
        }
        if (fresh || tries == 1000000) {
            if (log != nullptr) {
                log[line].first_look = first_look;
                log[line].found      = fresh ? now : 0;
            }
            if (line == lines - 1) {
                result->entered = entered;
                result->found   = tries == 0 ? 0 : now;
                result->tries   = tries;
            }
            return;
        }
    }
}

/// @brief The queue watcher: one work-item that loads the status word of the
/// NVMe completion queue's next entry over and over and logs when the drive's
/// completion shows up there. The queue is in host memory or in VRAM. It
/// returns after `count` completions.
///
/// It is also a consumer that trusts the queue: as soon as it sees completion
/// i it loads the first word of the last line of read i, once, and notes in
/// fresh[i] what it found there.
struct QueueReads {
    /// @brief Read i transfers sizes[i % size_count] bytes and brings generation (i + 1) % generations
    uint32_t sizes[8];
    uint32_t size_count;
    uint32_t generations;
};

static __global__ void
watchQueue(const uint32_t *queue, uint32_t entries, uint32_t head, uint32_t phase, MarkEvent *seen,
           uint32_t count, const uint32_t *buffer, QueueReads reads, uint32_t *fresh)
{
    uint64_t before_last_old{__builtin_readsteadycounter()};
    uint64_t before{before_last_old};
    for (uint32_t done{0}; done < count;) {
        const uint32_t word{__hip_atomic_load(queue + head * unvme::CQE_WORDS + 3, __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_SYSTEM)};
        const uint64_t after{__builtin_readsteadycounter()};
        if ((word & unvme::CQE_PHASE) == phase) {
            const uint32_t last_line{reads.sizes[done % reads.size_count] / LINE_BYTES - 1};
            const uint32_t tag{__hip_atomic_load(buffer + static_cast<size_t>(last_line) * LINE_WORDS,
                                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
            fresh[done]       = tag;
            seen[done].before = before_last_old;
            seen[done].after  = after;
            done++;
            head = (head + 1) % entries;
            if (head == 0) {
                phase ^= unvme::CQE_PHASE;
            }
        }
        before_last_old = before;
        before          = after;
    }
}

/// @brief Background PCIe traffic from the GPU: each work-item loads a word of
/// host memory over and over, as a kernel that waits for a flag from the host does
static __global__ void
pollHost(Control *control)
{
    while (__hip_atomic_load(&control->stop, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0) {
    }
}

/// @brief The clock kernel: one work-item that answers the host's pings with GPU times
static __global__ void
answerPings(Sync *sync)
{
    for (uint32_t round{1};; round++) {
        uint64_t before_last_old{__builtin_readsteadycounter()};
        uint64_t before{before_last_old};
        uint64_t after{};
        uint32_t loads{0};
        for (;;) {
            const uint32_t ping{__hip_atomic_load(&sync->ping, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)};
            // The clock is read after a branch on what was loaded. Read
            // straight after the load, the compiler puts it before the wait
            // for the load, and "after" is then the time the load was issued.
            if (ping == SYNC_STOP) {
                return;
            }
            after = __builtin_readsteadycounter();
            loads++;
            if (ping == round) {
                break;
            }
            before_last_old = before;
            before          = after;
        }
        sync->before = before_last_old;
        sync->after  = after;
        sync->loads  = loads;
        __hip_atomic_store(&sync->pong, round, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

inline int64_t
cpuNow()
{
    timespec time{};
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1000000000LL + time.tv_nsec;
}

inline void
spinFor(int64_t nanoseconds)
{
    const int64_t until{cpuNow() + nanoseconds};
    while (cpuNow() < until) {
    }
}

/// @brief The offset of the CPU's clock from the GPU's at one moment:
/// CPU nanoseconds = GPU ticks * tick_ns + an offset within [low, high]
struct ClockFix {
    /// @brief GPU time the fix was taken at, in ticks
    uint64_t gpu_time;
    int64_t  cpu_time;
    double   low;
    double   high;
};

/// @brief Relates the two clocks with ROUNDS pings
///
/// The host stores a round number in host memory between two readings of its
/// clock. The kernel, which loads that word in a loop, reports the GPU time
/// before the last load that returned the old number and after the load that
/// returned the new one. The store happened between those two GPU times, so
/// every round bounds the offset from both sides, and the bounds of all rounds
/// are intersected.
ClockFix
fixClock(Sync *sync, hipStream_t stream, double tick_ns)
{
    // Few and fast, so that the clocks do not drift during the fix
    constexpr uint32_t ROUNDS{600};
    *sync = Sync{};
    answerPings<<<1, 1, 0, stream>>>(sync);
    ClockFix fix{0, 0, -INFINITY, INFINITY};
    for (uint32_t round{1}; round <= ROUNDS; round++) {
        spinFor(2000);
        const int64_t cpu_before{cpuNow()};
        std::atomic_ref<uint32_t>{sync->ping}.store(round, std::memory_order_seq_cst);
        const int64_t cpu_after{cpuNow()};
        while (std::atomic_ref<uint32_t>{sync->pong}.load(std::memory_order_acquire) != round) {
        }
        fix.gpu_time = sync->after;
        fix.cpu_time = cpu_after;
        // A round bounds the offset only if the kernel loaded the old number
        // in it: in a burst's first round the kernel has yet to start
        if (sync->loads < 2) {
            continue;
        }
        fix.low =
            std::max(fix.low, static_cast<double>(cpu_before) - static_cast<double>(sync->after) * tick_ns);
        fix.high =
            std::min(fix.high, static_cast<double>(cpu_after) - static_cast<double>(sync->before) * tick_ns);
    }
    std::atomic_ref<uint32_t>{sync->ping}.store(SYNC_STOP, std::memory_order_seq_cst);
    HIP_OK(hipStreamSynchronize(stream));
    return fix;
}

/// @brief Measures the length of a GPU tick in CPU nanoseconds over 200 ms
double
measureTick(Sync *sync, hipStream_t stream)
{
    const ClockFix first{fixClock(sync, stream, 0.0)};
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    const ClockFix second{fixClock(sync, stream, 0.0)};
    // With tick_ns 0 the bounds are plain CPU times: use the fixes' own times
    return static_cast<double>(second.cpu_time - first.cpu_time) /
           static_cast<double>(second.gpu_time - first.gpu_time);
}

/// @brief One hipFileRead
struct Io {
    uint32_t generation;
    /// @brief CPU time before the call
    int64_t submit;
    /// @brief CPU time after it returned
    int64_t returned;
    /// @brief CPU time after what --after-read asks for
    int64_t ready;
    /// @brief CPU time after the store of the mark
    int64_t marked;
    /// @brief Bytes read
    size_t size;
};

struct Options {
    std::string directory;
    size_t      io_size{4096};
    uint32_t    readers{1};
    uint32_t    iterations{20000};
    uint32_t    lines_per_page{0};
    uint32_t    watchers{1};
    uint32_t    generations{61};
    uint32_t    host_pollers{0};
    uint32_t    sample_sleeps{0};
    bool        fast{false};
    uint32_t    dither{0};
    bool        flag_watcher{false};
    bool        scrub{true};
    int64_t     gap_ns{0};
    /// @brief What a background host thread does to VRAM through the BAR: none, read or write
    std::string bar_toucher{"none"};
    /// @brief How the flag watcher loads the line: system (system-scope atomic) or plain
    /// @brief Sleep this long before every read, so that each read is a lone one
    int64_t idle_ms{0};
    /// @brief Where the word the host marks a returned read in lives: none, dram or vram
    std::string mark{"none"};
    /// @brief Where the word the flag watcher waits on lives: dram or vram
    std::string flag_memory{"dram"};
    /// @brief Where the buffer the drive writes to lives: vram (hipFileRead) or dram (pread, O_DIRECT)
    std::string buffer{"vram"};
    /// @brief preadv2 with RWF_HIPRI for --buffer dram
    bool hipri{false};
    /// @brief Idle by spinning, which keeps the CPU awake, and not by sleeping
    bool idle_spin{false};
    /// @brief Reads done back to back after each idle
    uint32_t burst{1};
    /// @brief If not empty, read i transfers sizes[i % n] bytes: the tool's own verdicts then mean
    /// nothing, the --ios and --events files are what to use
    std::vector<size_t> sizes;
    std::string         loads{"system"};
    /// @brief No kernel runs during a read; one is launched after each read returns, and checks the data
    bool launch_check{false};
    /// @brief launch_check with the scrubber running as well, and every line of the launched kernel timed
    bool launch_scrub{false};
    /// @brief The fence a launched kernel does before each look: none, block, agent or system
    std::string fence{"none"};
    std::string launches_path;
    /// @brief PCI address of a drive bound to vfio-pci: read it with the user-space driver, not through files
    std::string drive;
    /// @brief PCI address of the GPU, whose framebuffer BAR the drive is to write to
    std::string gpu{"0000:10:00.0"};
    /// @brief Where the drive's completion queue lives: dram or vram
    std::string cq{"dram"};
    /// @brief The host does not look at the completion queue until this long after the doorbell
    int64_t     cq_look_after_ns{0};
    std::string after_read{"none"};
    int64_t     wait_ns{0};
    std::string memory{"uncached"};
    std::string events_path;
    std::string stalls_path;
    /// @brief A load of the mark that takes more GPU ticks than this is logged
    uint32_t    stall_ticks{100};
    std::string ios_path;
};

[[noreturn]] void
usage(const char *program)
{
    fprintf(stderr,
            "usage: %s [--io-size BYTES] [--readers N] [--iterations N] [--lines-per-page K] [--watchers N]\n"
            "       [--generations N] [--host-pollers N] [--sample-sleeps N] [--fast-sample] [--dither N] "
            "[--flag-watcher] [--no-scrub] [--gap-us N] [--idle-ms N] [--idle-spin] [--mark none|dram|vram] "
            "[--flag-memory dram|vram] [--buffer vram|dram] [--hipri] [--burst N] [--sizes BYTES,BYTES,...] "
            "[--bar-toucher none|read|write|mmio|doorbell|hdp-flush] [--loads system|plain] [--after-read "
            "none|bar-read|wait:NS]\n"
            "       [--launch-check | --launch-scrub] [--fence none|block|agent|system] [--launches FILE]\n"
            "       [--drive PCI_ADDRESS [--gpu PCI_ADDRESS] [--cq dram|vram] [--cq-look-after-us N]]\n"
            "       [--memory uncached|fine|default] [--events FILE] [--stalls FILE] [--stall-ticks N] "
            "[--ios FILE] DIRECTORY\n",
            program);
    exit(2);
}

Options
parse(int argc, char **argv)
{
    Options options;
    for (int i{1}; i < argc; i++) {
        const std::string arg{argv[i]};
        const auto        value{[&]() -> std::string {
            if (i + 1 >= argc) {
                usage(argv[0]);
            }
            return argv[++i];
        }};
        if (arg == "--io-size") {
            options.io_size = std::stoull(value());
        }
        else if (arg == "--readers") {
            options.readers = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--iterations") {
            options.iterations = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--lines-per-page") {
            options.lines_per_page = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--watchers") {
            options.watchers = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--host-pollers") {
            options.host_pollers = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--fast-sample") {
            options.fast = true;
        }
        else if (arg == "--dither") {
            options.dither = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--sample-sleeps") {
            options.sample_sleeps = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--flag-watcher") {
            options.flag_watcher = true;
        }
        else if (arg == "--no-scrub") {
            options.scrub = false;
        }
        else if (arg == "--generations") {
            options.generations = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--gap-us") {
            options.gap_ns = std::stoll(value()) * 1000;
        }
        else if (arg == "--idle-ms") {
            options.idle_ms = std::stoll(value());
        }
        else if (arg == "--mark") {
            options.mark = value();
        }
        else if (arg == "--flag-memory") {
            options.flag_memory = value();
        }
        else if (arg == "--buffer") {
            options.buffer = value();
        }
        else if (arg == "--hipri") {
            options.hipri = true;
        }
        else if (arg == "--idle-spin") {
            options.idle_spin = true;
        }
        else if (arg == "--burst") {
            options.burst = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--sizes") {
            std::stringstream list{value()};
            for (std::string item; std::getline(list, item, ',');) {
                options.sizes.push_back(std::stoull(item));
                if (options.sizes.back() == 0 || options.sizes.back() % 4096 != 0) {
                    usage(argv[0]);
                }
                options.io_size = std::max(options.io_size, options.sizes.back());
            }
        }
        else if (arg == "--launch-check") {
            options.launch_check = true;
            options.scrub        = false;
        }
        else if (arg == "--launch-scrub") {
            options.launch_check = true;
            options.launch_scrub = true;
        }
        else if (arg == "--fence") {
            options.fence = value();
        }
        else if (arg == "--launches") {
            options.launches_path = value();
        }
        else if (arg == "--drive") {
            options.drive = value();
        }
        else if (arg == "--gpu") {
            options.gpu = value();
        }
        else if (arg == "--cq") {
            options.cq = value();
        }
        else if (arg == "--cq-look-after-us") {
            options.cq_look_after_ns = std::stoll(value()) * 1000;
        }
        else if (arg == "--loads") {
            options.loads = value();
        }
        else if (arg == "--bar-toucher") {
            options.bar_toucher = value();
        }
        else if (arg == "--after-read") {
            options.after_read = value();
            if (options.after_read.rfind("wait:", 0) == 0) {
                options.wait_ns    = std::stoll(options.after_read.substr(5));
                options.after_read = "wait";
            }
        }
        else if (arg == "--memory") {
            options.memory = value();
        }
        else if (arg == "--events") {
            options.events_path = value();
        }
        else if (arg == "--stall-ticks") {
            options.stall_ticks = static_cast<uint32_t>(std::stoul(value()));
        }
        else if (arg == "--stalls") {
            options.stalls_path = value();
        }
        else if (arg == "--ios") {
            options.ios_path = value();
        }
        else if (arg.rfind("--", 0) == 0 || !options.directory.empty()) {
            usage(argv[0]);
        }
        else {
            options.directory = arg;
        }
    }
    if (options.lines_per_page == 0) {
        options.lines_per_page = options.io_size == 4096 ? 64 : 2;
    }
    const bool after_known{options.after_read == "none" || options.after_read == "bar-read" ||
                           options.after_read == "wait"};
    if (options.directory.empty() == options.drive.empty() ||
        (options.cq != "dram" && options.cq != "vram") ||
        (!options.drive.empty() && (options.readers != 1 || options.mark != "none")) ||
        options.io_size == 0 || options.io_size % 4096 != 0 ||
        (options.mark != "none" && options.mark != "dram" && options.mark != "vram") ||
        (options.buffer != "vram" && options.buffer != "dram") ||
        (options.mark != "none" && options.readers != 1) || options.burst == 0 || options.readers == 0 ||
        options.readers > 255 || options.iterations == 0 || options.lines_per_page > PAGE_LINES ||
        options.watchers == 0 || options.generations < 2 || options.generations >= INITIAL_GENERATION ||
        !after_known ||
        (options.memory != "uncached" && options.memory != "fine" && options.memory != "default") ||
        (options.loads != "system" && options.loads != "plain") ||
        (options.fence != "none" && options.fence != "block" && options.fence != "agent" &&
         options.fence != "system") ||
        (options.launch_scrub && !options.scrub) || (options.flag_watcher && options.readers != 1) ||
        (options.launch_check && options.readers != 1) ||
        (!options.scrub && !options.flag_watcher && !options.launch_check)) {
        usage(argv[0]);
    }
    return options;
}

/// @brief Fills host memory with one block of one reader's file
void
fillBlock(uint32_t *words, size_t size, uint32_t reader, uint32_t generation)
{
    const uint32_t tag{tagOf(reader, generation)};
    for (uint32_t line{0}; line < size / LINE_BYTES; line++) {
        uint32_t *out{words + static_cast<size_t>(line) * LINE_WORDS};
        out[0] = tag;
        out[1] = line;
        uint32_t state{lfsrSeed(tag, line)};
        for (uint32_t i{2}; i < LINE_WORDS; i++) {
            state  = lfsrStep(state);
            out[i] = state;
        }
    }
}

/// @brief A histogram of times in microseconds
struct Histogram {
    static constexpr double EDGES[]{-50, -20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20, 50};
    static constexpr size_t BUCKETS{std::size(EDGES) + 1};
    uint64_t                counts[BUCKETS]{};

    void add(double microseconds)
    {
        size_t bucket{0};
        while (bucket < std::size(EDGES) && microseconds >= EDGES[bucket]) {
            bucket++;
        }
        counts[bucket]++;
    }

    void print(const char *title) const
    {
        uint64_t total{0};
        for (const uint64_t count : counts) {
            total += count;
        }
        printf("%s\n", title);
        for (size_t bucket{0}; bucket < BUCKETS; bucket++) {
            if (counts[bucket] == 0) {
                continue;
            }
            char range[48];
            if (bucket == 0) {
                snprintf(range, sizeof(range), "       < %4.0f us", EDGES[0]);
            }
            else if (bucket == BUCKETS - 1) {
                snprintf(range, sizeof(range), "      >= %4.0f us", EDGES[BUCKETS - 2]);
            }
            else {
                snprintf(range, sizeof(range), "%4.0f to %4.0f us", EDGES[bucket - 1], EDGES[bucket]);
            }
            printf("    %s  %10" PRIu64 "  %7.3f%%\n", range, counts[bucket],
                   100.0 * static_cast<double>(counts[bucket]) / static_cast<double>(total));
        }
    }
};

double
percentile(std::vector<double> &values, double fraction)
{
    if (values.empty()) {
        return NAN;
    }
    const size_t index{
        std::min(values.size() - 1, static_cast<size_t>(fraction * static_cast<double>(values.size())))};
    std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(index), values.end());
    return values[index];
}

}

int
main(int argc, char **argv)
{
    const Options options{parse(argc, argv)};
    if (options.drive.empty()) {
        repro::fastpathOnly();
    }

    const uint32_t lines_per_piece{static_cast<uint32_t>(options.io_size / LINE_BYTES)};
    const uint32_t pages_per_piece{static_cast<uint32_t>(options.io_size / 4096)};
    Geometry       geometry{};
    geometry.lines_per_page         = options.lines_per_page;
    geometry.lines_per_piece        = lines_per_piece;
    geometry.probes_per_piece       = pages_per_piece * options.lines_per_page;
    geometry.probes                 = geometry.probes_per_piece * options.readers;
    geometry.watchers               = options.watchers;
    geometry.workgroups_per_watcher = (geometry.probes + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
    geometry.event_capacity         = options.iterations * 3 + 64;
    geometry.sample_sleeps          = options.sample_sleeps;
    geometry.fast                   = options.fast ? 1 : 0;
    geometry.dither                 = options.dither;
    // A slot is one watcher of one probe
    const size_t slots{static_cast<size_t>(geometry.probes) * options.watchers};
    const size_t log_size{slots * geometry.event_capacity * sizeof(Event)};
    if (log_size > 3 * repro::KiB * repro::MiB) {
        repro::die("the event log would take " + std::to_string(log_size / repro::MiB) +
                   " MiB; use fewer iterations, probes or watchers");
    }
    const auto lineOf{[&](uint32_t k) {
        return k / options.lines_per_page * PAGE_LINES +
               lineOfProbe(k % options.lines_per_page, options.lines_per_page);
    }};

    // Memory
    const size_t buffer_size{options.io_size * options.readers};
    void        *buffer{nullptr};
    void        *header_memory{nullptr};
    void        *event_memory{nullptr};
    void        *control_memory{nullptr};
    void        *sync_memory{nullptr};
    hipStream_t  scrub_stream{nullptr};
    hipStream_t  sync_stream{nullptr};
    hipStream_t  poll_stream{nullptr};
    hipStream_t  flag_stream{nullptr};
    void        *flag_memory{nullptr};
    void        *look_memory{nullptr};
    HIP_OK(hipStreamCreateWithFlags(&poll_stream, hipStreamNonBlocking));
    HIP_OK(hipStreamCreateWithFlags(&flag_stream, hipStreamNonBlocking));
    HIP_OK(hipHostMalloc(&flag_memory, sizeof(Flag), hipHostMallocCoherent));
    HIP_OK(hipMalloc(&look_memory, options.iterations * sizeof(FlagLook)));
    auto *flag{new (flag_memory) Flag{}};
    // Allocated and cleared here, before any kernel that runs for the whole run is launched
    void *check_memory{nullptr};
    HIP_OK(hipMalloc(&check_memory, options.iterations * sizeof(CheckResult)));
    HIP_OK(hipMemset(check_memory, 0, options.iterations * sizeof(CheckResult)));
    void        *launch_memory{nullptr};
    const size_t launch_lines{options.launch_scrub ? static_cast<size_t>(options.iterations) * lines_per_piece
                                                   : 0};
    if (launch_lines * sizeof(LaunchLine) > 2 * repro::KiB * repro::MiB) {
        repro::die("the launched kernels' log would take over 2 GiB; use fewer iterations");
    }
    if (options.launch_scrub) {
        HIP_OK(hipMalloc(&launch_memory, launch_lines * sizeof(LaunchLine)));
        HIP_OK(hipMemset(launch_memory, 0, launch_lines * sizeof(LaunchLine)));
    }
    const uint32_t fence{options.fence == "block"    ? FENCE_BLOCK
                         : options.fence == "agent"  ? FENCE_AGENT
                         : options.fence == "system" ? FENCE_SYSTEM
                                                     : FENCE_NONE};
    // The mark
    void       *mark_memory{nullptr};
    void       *mark_log{nullptr};
    hipStream_t mark_stream{nullptr};
    HIP_OK(hipStreamCreateWithFlags(&mark_stream, hipStreamNonBlocking));
    HIP_OK(hipMalloc(&mark_log, options.iterations * sizeof(MarkEvent)));
    HIP_OK(hipMemset(mark_log, 0, options.iterations * sizeof(MarkEvent)));
    const uint32_t stall_capacity{options.iterations * 8 + 4000000};
    void          *stall_log{nullptr};
    HIP_OK(hipMalloc(&stall_log, stall_capacity * sizeof(MarkEvent)));
    HIP_OK(hipMemset(stall_log, 0, sizeof(MarkEvent)));
    if (options.mark == "vram") {
        HIP_OK(hipExtMallocWithFlags(&mark_memory, 4096, hipDeviceMallocUncached));
        HIP_OK(hipMemset(mark_memory, 0, 4096));
    }
    else {
        HIP_OK(hipHostMalloc(&mark_memory, 4096, hipHostMallocCoherent));
        memset(mark_memory, 0, 4096);
    }
    volatile uint32_t *mark{static_cast<volatile uint32_t *>(mark_memory)};
    // The word the flag watcher waits on: in host memory, or in VRAM, where the host's store
    // goes through the framebuffer BAR as the drive's data does
    void *flag_vram{nullptr};
    HIP_OK(hipExtMallocWithFlags(&flag_vram, 4096, hipDeviceMallocUncached));
    HIP_OK(hipMemset(flag_vram, 0, 4096));
    volatile uint32_t *returned_word{
        options.flag_memory == "vram" ? static_cast<volatile uint32_t *>(flag_vram) : &flag->returned};
    const auto tellWatcher{[&](uint32_t value) {
        if (options.flag_memory == "vram") {
            returned_word[0] = value;
            _mm_sfence();
        }
        else {
            std::atomic_ref<uint32_t>{flag->returned}.store(value, std::memory_order_release);
        }
    }};
    if (options.buffer == "dram") {
        HIP_OK(hipHostMalloc(&buffer, buffer_size, hipHostMallocCoherent));
        if (reinterpret_cast<uintptr_t>(buffer) % 4096 != 0) {
            repro::die("hipHostMalloc memory is not page aligned");
        }
    }
    else if (options.memory == "default") {
        HIP_OK(hipMalloc(&buffer, buffer_size));
    }
    else {
        HIP_OK(hipExtMallocWithFlags(&buffer, buffer_size,
                                     options.memory == "uncached" ? hipDeviceMallocUncached
                                                                  : hipDeviceMallocFinegrained));
    }
    HIP_OK(hipMalloc(&header_memory, slots * sizeof(ProbeHeader)));
    HIP_OK(hipMalloc(&event_memory, log_size));
    HIP_OK(hipHostMalloc(&control_memory, sizeof(Control), hipHostMallocCoherent));
    HIP_OK(hipHostMalloc(&sync_memory, sizeof(Sync), hipHostMallocCoherent));
    HIP_OK(hipStreamCreateWithFlags(&scrub_stream, hipStreamNonBlocking));
    HIP_OK(hipStreamCreateWithFlags(&sync_stream, hipStreamNonBlocking));
    auto *control{new (control_memory) Control{}};
    auto *sync{new (sync_memory) Sync{}};
    HIP_OK(hipMemset(header_memory, 0, slots * sizeof(ProbeHeader)));

    // The drive, under the user-space driver: where the buffer and the completion queue are, for its DMA
    std::unique_ptr<unvme::Drive> drive;
    std::unique_ptr<unvme::Bar>   vram;
    std::vector<uint64_t>         page_iovas(pages_per_piece);
    std::vector<uint64_t>         bounce_iovas(pages_per_piece);
    void                         *bounce{nullptr};
    void                         *queue_memory{nullptr};
    if (!options.drive.empty()) {
        drive = std::make_unique<unvme::Drive>(options.drive);
        if (options.io_size > drive->maxTransfer() ||
            options.io_size * options.generations > drive->bytes()) {
            repro::die("the drive cannot do transfers of this size, or is too small");
        }
        // Where the GPU put some of its memory, as IOVAs for the drive: the GPU writes a page number
        // after two random words in every page, and the host looks for those through the BAR
        const auto locate{[&](void *gpu_memory, uint32_t page_count) {
            if (!vram) {
                vram = std::make_unique<unvme::Bar>(options.gpu, 0);
            }
            std::random_device    random;
            const uint32_t        first{random()};
            const uint32_t        second{random()};
            std::vector<uint32_t> words(static_cast<size_t>(page_count) * 1024, 0);
            for (uint32_t page{0}; page < page_count; page++) {
                words[page * 1024]     = first;
                words[page * 1024 + 1] = second;
                words[page * 1024 + 2] = page;
            }
            HIP_OK(
                hipMemcpy(gpu_memory, words.data(), words.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            HIP_OK(hipDeviceSynchronize());
            std::vector<uint64_t> where{vram->find(first, second, page_count)};
            for (uint64_t &offset : where) {
                if (offset == UINT64_MAX) {
                    repro::die("a page of GPU memory is not to be found through the GPU's BAR");
                }
                drive->map(const_cast<uint32_t *>(vram->at(offset)), vram->physical() + offset, 4096);
                offset += vram->physical();
            }
            return where;
        }};
        if (options.buffer == "vram") {
            page_iovas = locate(buffer, pages_per_piece);
        }
        else {
            drive->map(buffer, reinterpret_cast<uintptr_t>(buffer), buffer_size);
            for (uint32_t page{0}; page < pages_per_piece; page++) {
                page_iovas[page] = reinterpret_cast<uintptr_t>(buffer) + page * 4096ULL;
            }
        }
        volatile uint32_t *queue_host{nullptr};
        uint64_t           queue_iova{0};
        if (options.cq == "vram") {
            HIP_OK(hipExtMallocWithFlags(&queue_memory, 4096, hipDeviceMallocUncached));
            queue_iova = locate(queue_memory, 1)[0];
            HIP_OK(hipMemset(queue_memory, 0, 4096));
            HIP_OK(hipDeviceSynchronize());
            queue_host = vram->at(queue_iova - vram->physical());
        }
        else {
            HIP_OK(hipHostMalloc(&queue_memory, 4096, hipHostMallocCoherent));
            memset(queue_memory, 0, 4096);
            queue_iova = reinterpret_cast<uintptr_t>(queue_memory);
            drive->map(queue_memory, queue_iova, 4096);
            queue_host = static_cast<volatile uint32_t *>(queue_memory);
        }
        drive->createQueues(queue_host, queue_iova);
        bounce = mmap(nullptr, options.io_size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0);
        if (bounce == MAP_FAILED) {
            repro::die("out of host memory");
        }
        drive->map(bounce, reinterpret_cast<uintptr_t>(bounce), options.io_size);
        for (uint32_t page{0}; page < pages_per_piece; page++) {
            bounce_iovas[page] = reinterpret_cast<uintptr_t>(bounce) + page * 4096ULL;
        }
        printf("drive %s (%s), %u-byte blocks, under the user-space driver; buffer in %s at IOVA 0x%" PRIx64
               ", completion queue in %s at IOVA 0x%" PRIx64 "\n",
               options.drive.c_str(), drive->model().c_str(), drive->blockSize(), options.buffer.c_str(),
               page_iovas[0], options.cq.c_str(), queue_iova);
    }

    // Files, and the data the buffer starts with
    const size_t             file_size{options.io_size * options.generations};
    std::vector<repro::File> files;
    uint32_t                *host{repro::hostWords(file_size)};
    for (uint32_t reader{0}; reader < options.readers; reader++) {
        for (uint32_t generation{0}; generation < options.generations; generation++) {
            fillBlock(host + generation * (options.io_size / sizeof(uint32_t)), options.io_size, reader,
                      generation);
        }
        if (drive) {
            for (uint32_t generation{0}; generation < options.generations; generation++) {
                memcpy(bounce, host + generation * (options.io_size / sizeof(uint32_t)), options.io_size);
                if (!drive->transfer(true, static_cast<uint64_t>(generation) * options.io_size,
                                     bounce_iovas.data(), pages_per_piece)) {
                    repro::die("cannot write to the drive");
                }
            }
        }
        else {
            files.push_back(repro::createFile(options.directory, file_size));
            repro::writeToStorage(files.back(), host, file_size);
        }
        fillBlock(host, options.io_size, reader, INITIAL_GENERATION);
        if (options.buffer == "dram") {
            memcpy(static_cast<char *>(buffer) + reader * options.io_size, host, options.io_size);
        }
        else {
            HIP_OK(hipMemcpy(static_cast<char *>(buffer) + reader * options.io_size, host, options.io_size,
                             hipMemcpyHostToDevice));
        }
    }
    HIP_OK(hipDeviceSynchronize());

    // One read of each file before the kernel starts, so that a setup that
    // cannot do fastpath reads fails here
    // One read, into VRAM by hipFileRead or into host memory by a direct read
    const auto readPiece{[&](uint32_t reader, size_t size, off_t file_offset, off_t piece_offset) -> ssize_t {
        if (drive) {
            drive->prepare(false, static_cast<uint64_t>(file_offset), page_iovas.data(),
                           static_cast<uint32_t>(size / 4096));
            drive->submit();
            if (options.cq_look_after_ns != 0) {
                spinFor(options.cq_look_after_ns);
            }
            for (uint32_t polls{0}; !drive->completed(); polls++) {
                if (polls == 200'000'000) {
                    repro::die("a read did not complete");
                }
            }
            return drive->finish() ? static_cast<ssize_t>(size) : -1;
        }
        if (options.buffer == "dram") {
            const iovec vector{static_cast<char *>(buffer) + piece_offset, size};
            return preadv2(files[reader].direct_fd, &vector, 1, file_offset, options.hipri ? RWF_HIPRI : 0);
        }
        return hipFileRead(files[reader].handle, buffer, size, file_offset, piece_offset);
    }};
    for (uint32_t reader{0}; !drive && options.buffer == "vram" && reader < options.readers; reader++) {
        repro::transferred(hipFileRead(files[reader].handle, buffer, options.io_size, 0,
                                       static_cast<off_t>(reader * options.io_size)),
                           options.io_size, "hipFileRead");
    }

    // Clocks
    const double tick_ns{measureTick(sync, sync_stream)};
    geometry.max_ticks = static_cast<uint64_t>(3600e9 / tick_ns);
    const ClockFix fix_before{fixClock(sync, sync_stream, tick_ns)};

    // The scrubber
    if (options.scrub) {
        scrub<<<geometry.workgroups_per_watcher * options.watchers, WORKGROUP_SIZE, 0, scrub_stream>>>(
            static_cast<const uint32_t *>(buffer), static_cast<ProbeHeader *>(header_memory),
            static_cast<Event *>(event_memory), geometry, control);
    }
    if (options.flag_watcher) {
        watchFlag<<<1, 1, 0, flag_stream>>>(
            static_cast<const uint32_t *>(buffer) + static_cast<size_t>(lines_per_piece - 1) * LINE_WORDS,
            lines_per_piece - 1, options.generations, flag, static_cast<FlagLook *>(look_memory),
            options.loads == "plain" ? 1U : 0U, const_cast<const uint32_t *>(returned_word));
    }
    if (options.mark != "none") {
        watchMark<<<1, 1, 0, mark_stream>>>(
            const_cast<const uint32_t *>(mark), static_cast<MarkEvent *>(mark_log), options.iterations,
            static_cast<MarkEvent *>(stall_log), stall_capacity, options.stall_ticks);
    }
    void *fresh_memory{nullptr};
    HIP_OK(hipMalloc(&fresh_memory, options.iterations * sizeof(uint32_t)));
    if (drive) {
        QueueReads reads{};
        reads.generations = options.generations;
        reads.size_count  = static_cast<uint32_t>(std::max<size_t>(1, options.sizes.size()));
        if (reads.size_count > 8) {
            repro::die("--drive takes at most 8 --sizes");
        }
        reads.sizes[0] = static_cast<uint32_t>(options.io_size);
        for (size_t i{0}; i < options.sizes.size(); i++) {
            reads.sizes[i] = static_cast<uint32_t>(options.sizes[i]);
        }
        watchQueue<<<1, 1, 0, mark_stream>>>(
            static_cast<const uint32_t *>(queue_memory), unvme::Drive::IO_CQ_ENTRIES, drive->cqHead(),
            drive->cqPhase(), static_cast<MarkEvent *>(mark_log), options.iterations,
            static_cast<const uint32_t *>(buffer), reads, static_cast<uint32_t *>(fresh_memory));
    }
    if (options.host_pollers != 0) {
        pollHost<<<options.host_pollers, 1, 0, poll_stream>>>(control);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{50});

    // A host thread that keeps the BAR path into VRAM busy
    void *scratch{nullptr};
    HIP_OK(hipExtMallocWithFlags(&scratch, 4096, hipDeviceMallocUncached));
    std::atomic<bool> toucher_stop{false};
    std::thread       toucher;
    if (options.bar_toucher != "none") {
        toucher = std::thread([&] {
            volatile uint32_t *word{static_cast<volatile uint32_t *>(scratch)};
            bool               write{options.bar_toucher == "write"};
            if (options.bar_toucher == "mmio" || options.bar_toucher == "doorbell") {
                // The GPU's register or doorbell BAR, read through sysfs (needs root). PCI_DEVICE names the
                // GPU.
                const char       *device{getenv("PCI_DEVICE") ? getenv("PCI_DEVICE") : "0000:10:00.0"};
                const std::string path{std::string{"/sys/bus/pci/devices/"} + device +
                                       (options.bar_toucher == "mmio" ? "/resource5" : "/resource2")};
                const int         fd{open(path.c_str(), O_RDONLY)};
                void *map{fd < 0 ? MAP_FAILED : mmap(nullptr, 4096, PROT_READ, MAP_SHARED, fd, 0)};
                if (map == MAP_FAILED) {
                    repro::die("cannot map " + path);
                }
                word = static_cast<volatile uint32_t *>(map);
            }
            else if (options.bar_toucher == "hdp-flush") {
                int             device{};
                hipDeviceProp_t properties{};
                HIP_OK(hipGetDevice(&device));
                HIP_OK(hipGetDeviceProperties(&properties, device));
                if (!properties.hdpMemFlushCntl) {
                    repro::die("HIP does not report the HDP flush register");
                }
                word  = properties.hdpMemFlushCntl;
                write = true;
            }
            uint32_t value{0};
            while (!toucher_stop.load(std::memory_order_relaxed)) {
                if (write) {
                    word[0] = options.bar_toucher == "hdp-flush" ? 1U : value++;
                }
                else {
                    value += word[0];
                }
            }
        });
    }

    // The readers
    // With --idle-ms, a clock fix after every burst: over a long run the clocks drift along a curve,
    // which the two fixes at the ends cannot follow
    std::vector<ClockFix>        shot_fixes;
    std::vector<std::vector<Io>> ios(options.readers);
    std::vector<std::thread>     threads;
    const int64_t                run_start{cpuNow()};
    for (uint32_t reader{0}; reader < options.readers; reader++) {
        ios[reader].resize(options.iterations);
        threads.emplace_back([&, reader] {
            const off_t              piece_offset{static_cast<off_t>(reader * options.io_size)};
            const volatile uint32_t *piece{
                reinterpret_cast<const volatile uint32_t *>(static_cast<char *>(buffer) + piece_offset)};
            for (uint32_t iteration{0}; iteration < options.iterations; iteration++) {
                Io &io{ios[reader][iteration]};
                // Generation 0 is in the buffer already
                io.generation = (iteration + 1) % options.generations;
                io.size =
                    options.sizes.empty() ? options.io_size : options.sizes[iteration % options.sizes.size()];
                if (options.idle_ms != 0 && iteration % options.burst == 0) {
                    if (options.idle_spin) {
                        spinFor(options.idle_ms * 1000000);
                    }
                    else {
                        std::this_thread::sleep_for(std::chrono::milliseconds{options.idle_ms});
                    }
                }
                io.submit = cpuNow();
                const ssize_t result{readPiece(
                    reader, io.size, static_cast<off_t>(io.generation * options.io_size), piece_offset)};
                io.returned = cpuNow();
                if (options.mark != "none") {
                    // The VRAM mapping may be write-combining: push the store out
                    mark[0] = iteration + 1;
                    _mm_sfence();
                }
                if (options.launch_check) {
                    const uint32_t lines{static_cast<uint32_t>(io.size / LINE_BYTES)};
                    checkRead<<<(lines + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE, WORKGROUP_SIZE, 0,
                                flag_stream>>>(
                        static_cast<const uint32_t *>(buffer), lines, tagOf(0, io.generation),
                        static_cast<CheckResult *>(check_memory) + iteration,
                        options.loads == "plain" ? 1U : 0U, fence,
                        options.launch_scrub ? static_cast<LaunchLine *>(launch_memory) +
                                                   static_cast<size_t>(iteration) * lines_per_piece
                                             : nullptr);
                }
                io.marked = cpuNow();
                if (options.launch_check) {
                    HIP_OK(hipStreamSynchronize(flag_stream));
                    if ((iteration + 1) % 500 == 0) {
                        shot_fixes.push_back(fixClock(sync, sync_stream, tick_ns));
                    }
                }
                if (options.after_read == "bar-read") {
                    (void)piece[0];
                }
                else if (options.after_read == "wait") {
                    spinFor(options.wait_ns);
                }
                if (options.flag_watcher) {
                    tellWatcher(iteration + 1);
                    while (std::atomic_ref<uint32_t>{flag->looked}.load(std::memory_order_acquire) !=
                           iteration + 1) {
                    }
                }
                io.ready = cpuNow();
                repro::transferred(result, io.size, "hipFileRead");
                if (options.idle_ms != 0 && options.readers == 1 && (iteration + 1) % options.burst == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds{1});
                    shot_fixes.push_back(fixClock(sync, sync_stream, tick_ns));
                }
                if (options.gap_ns != 0) {
                    spinFor(options.gap_ns);
                }
            }
        });
    }
    for (std::thread &thread : threads) {
        thread.join();
    }
    const int64_t run_end{cpuNow()};
    toucher_stop.store(true);
    if (toucher.joinable()) {
        toucher.join();
    }

    // Let the last data land, then stop the scrubber
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    std::atomic_ref<uint32_t>{control->stop}.store(1, std::memory_order_release);
    tellWatcher(SYNC_STOP);
    mark[0] = SYNC_STOP;
    _mm_sfence();
    HIP_OK(hipStreamSynchronize(mark_stream));
    std::vector<MarkEvent> mark_events(options.iterations);
    HIP_OK(hipMemcpy(mark_events.data(), mark_log, mark_events.size() * sizeof(MarkEvent),
                     hipMemcpyDeviceToHost));
    if (drive) {
        std::vector<uint32_t> fresh(options.iterations);
        HIP_OK(hipMemcpy(fresh.data(), fresh_memory, fresh.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
        const size_t          size_count{std::max<size_t>(1, options.sizes.size())};
        std::vector<uint64_t> stale(size_count);
        std::vector<uint64_t> newer(size_count);
        std::vector<uint64_t> total(size_count);
        for (uint32_t i{0}; i < options.iterations; i++) {
            total[i % size_count]++;
            if (fresh[i] == tagOf(0, (i + 2) % options.generations)) {
                // The watcher was held up, and looked when the next read's data was there already
                newer[i % size_count]++;
            }
            else if (fresh[i] != tagOf(0, (i + 1) % options.generations)) {
                stale[i % size_count]++;
            }
        }
        printf("queue watcher (a GPU work-item that, on seeing a completion in the queue, looks once at the "
               "read's last line)\n");
        for (size_t k{0}; k < size_count; k++) {
            printf("    queue watcher, %zu-byte reads: the data was not there yet in %" PRIu64 " of %" PRIu64
                   " (and the watcher looked too late to tell in %" PRIu64 ")\n",
                   options.sizes.empty() ? options.io_size : options.sizes[k], stale[k], total[k], newer[k]);
        }
    }
    std::vector<MarkEvent> stall_events(stall_capacity);
    HIP_OK(
        hipMemcpy(stall_events.data(), stall_log, stall_capacity * sizeof(MarkEvent), hipMemcpyDeviceToHost));
    HIP_OK(hipStreamSynchronize(scrub_stream));
    HIP_OK(hipStreamSynchronize(poll_stream));
    HIP_OK(hipStreamSynchronize(flag_stream));
    std::vector<FlagLook> looks(options.iterations);
    HIP_OK(hipMemcpy(looks.data(), look_memory, looks.size() * sizeof(FlagLook), hipMemcpyDeviceToHost));
    const ClockFix fix_after{fixClock(sync, sync_stream, tick_ns)};

    std::vector<ProbeHeader> headers(slots);
    std::vector<Event>       events(slots * geometry.event_capacity);
    HIP_OK(hipMemcpy(headers.data(), header_memory, slots * sizeof(ProbeHeader), hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(events.data(), event_memory, log_size, hipMemcpyDeviceToHost));

    // GPU time to CPU time, with the offset's bounds interpolated between the two fixes
    std::vector<ClockFix> fixes{fix_before};
    for (const ClockFix &fix : shot_fixes) {
        // A fix that the scheduler got in the way of is of no use
        if (fix.high >= fix.low && fix.high - fix.low < 4000) {
            fixes.push_back(fix);
        }
    }
    fixes.push_back(fix_after);
    const auto offsetAt{[&](uint64_t gpu_time, double ClockFix::*bound) {
        size_t next{1};
        while (next + 1 < fixes.size() && fixes[next].gpu_time < gpu_time) {
            next++;
        }
        const ClockFix &from{fixes[next - 1]};
        const ClockFix &to{fixes[next]};
        const double    where{(static_cast<double>(gpu_time) - static_cast<double>(from.gpu_time)) /
                           static_cast<double>(to.gpu_time - from.gpu_time)};
        return from.*bound + (to.*bound - from.*bound) * where;
    }};
    // Earliest and latest CPU time, relative to run_start, that a GPU time can be
    const auto cpuLow{[&](uint64_t gpu_time) {
        return static_cast<double>(gpu_time) * tick_ns + offsetAt(gpu_time, &ClockFix::low) -
               static_cast<double>(run_start);
    }};
    const auto cpuHigh{[&](uint64_t gpu_time) {
        return static_cast<double>(gpu_time) * tick_ns + offsetAt(gpu_time, &ClockFix::high) -
               static_cast<double>(run_start);
    }};

    if (options.launch_check) {
        std::vector<CheckResult> results(options.iterations);
        HIP_OK(hipMemcpy(results.data(), check_memory, results.size() * sizeof(CheckResult),
                         hipMemcpyDeviceToHost));
        const size_t size_count{std::max<size_t>(1, options.sizes.size())};
        printf("launch check: after each %s returns a kernel is launched that checks every line of the read "
               "(%s loads, fence %s, %s memory); %s\n",
               drive ? "user-space read" : "hipFileRead", options.loads.c_str(), options.fence.c_str(),
               options.memory.c_str(),
               options.scrub ? "the scrubber runs throughout, on another stream"
                             : "nothing else runs on the GPU");
        for (size_t k{0}; k < size_count; k++) {
            std::vector<double> entry, call, late, read_time;
            uint64_t            stale{0}, stale_lines{0}, total{0};
            for (uint32_t i{static_cast<uint32_t>(k)}; i < options.iterations;
                 i += static_cast<uint32_t>(size_count)) {
                const Io &io{ios[0][i]};
                total++;
                read_time.push_back(static_cast<double>(io.returned - io.submit));
                call.push_back(static_cast<double>(io.marked - io.returned));
                // The earliest the kernel can have started, after the return
                entry.push_back(cpuLow(results[i].entered) - static_cast<double>(io.returned - run_start));
                if (results[i].stale_lines != 0) {
                    stale++;
                    stale_lines += results[i].stale_lines;
                    late.push_back(static_cast<double>(results[i].found - results[i].entered) * tick_ns);
                }
            }
            printf("  %zu-byte reads: %" PRIu64 " of %" PRIu64
                   " kernels found data that was not there yet (%" PRIu64 " lines)\n",
                   options.sizes.empty() ? options.io_size : options.sizes[k], stale, total, stale_lines);
            printf("    the read took %.1f us (median); the launch call %.1f us (median), %.1f (1%%), %.1f "
                   "(min)\n",
                   percentile(read_time, 0.5) / 1000, percentile(call, 0.5) / 1000,
                   percentile(call, 0.01) / 1000, percentile(call, 0.0) / 1000);
            printf("    return -> kernel's first instruction, at least: %.1f us (median), %.1f (5%%), %.1f "
                   "(1%%), %.1f (0.1%%), "
                   "%.1f (min), %.1f (95%%)\n",
                   percentile(entry, 0.5) / 1000, percentile(entry, 0.05) / 1000,
                   percentile(entry, 0.01) / 1000, percentile(entry, 0.001) / 1000,
                   percentile(entry, 0.0) / 1000, percentile(entry, 0.95) / 1000);
            if (!late.empty()) {
                printf("    stale kernels saw the data %.1f us (median), %.1f us (max) after they started\n",
                       percentile(late, 0.5) / 1000, percentile(late, 1.0) / 1000);
            }
        }
        if (options.launch_scrub && !options.launches_path.empty()) {
            std::vector<LaunchLine> launch_log(launch_lines);
            HIP_OK(hipMemcpy(launch_log.data(), launch_memory, launch_lines * sizeof(LaunchLine),
                             hipMemcpyDeviceToHost));
            FILE *file{fopen(options.launches_path.c_str(), "w")};
            if (!file) {
                repro::die("cannot write " + options.launches_path);
            }
            // One row per line of a read that the scrubber watches too
            fprintf(file, "iteration,generation,size,submit_ns,returned_ns,launched_ns,entered_ticks,"
                          "stale_lines,line,first_look_ticks,found_ticks\n");
            for (uint32_t i{0}; i < options.iterations; i++) {
                const Io &io{ios[0][i]};
                for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
                    const uint32_t line{lineOf(k)};
                    if (static_cast<size_t>(line) * LINE_BYTES >= io.size) {
                        continue;
                    }
                    const LaunchLine &look{launch_log[static_cast<size_t>(i) * lines_per_piece + line]};
                    fprintf(file,
                            "%u,%u,%zu,%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRIu64 ",%u,%u,%" PRIu64
                            ",%" PRIu64 "\n",
                            i, io.generation, io.size, io.submit, io.returned, io.marked, results[i].entered,
                            results[i].stale_lines, line, look.first_look, look.found);
                }
            }
            fclose(file);
        }
        if (!options.scrub) {
            return 0;
        }
    }

    printf("vram-scope: %u reader%s, %zu-byte reads, %u iterations each, %u probes (%u per 4 KiB page), "
           "%u watchers per probe, %s memory, after-read %s",
           options.readers, options.readers == 1 ? "" : "s", options.io_size, options.iterations,
           geometry.probes, options.lines_per_page, options.watchers, options.memory.c_str(),
           options.after_read.c_str());
    if (options.after_read == "wait") {
        printf(":%" PRId64, options.wait_ns);
    }
    if (options.host_pollers != 0) {
        printf(", %u host pollers", options.host_pollers);
    }
    if (options.flag_watcher) {
        printf(", flag watcher%s", options.scrub ? "" : ", no scrubber");
    }
    printf("\n\nclocks\n");
    printf("    GPU tick                 %.6f ns (%.4f MHz)\n", tick_ns, 1000.0 / tick_ns);
    printf("    offset known to within   %.0f ns before the run, %.0f ns after it\n",
           fix_before.high - fix_before.low, fix_after.high - fix_after.low);
    printf("    offset moved             %.0f ns over %.2f s\n",
           (fix_after.low + fix_after.high - fix_before.low - fix_before.high) / 2,
           static_cast<double>(fix_after.gpu_time - fix_before.gpu_time) * tick_ns / 1e9);
    if (fix_before.high < fix_before.low || fix_after.high < fix_after.low) {
        printf("    WARNING: the bounds on the clock offset contradict each other; no time below can be "
               "trusted\n");
    }

    // What the flag watcher saw, on the GPU's clock alone
    uint64_t flag_stale{0};
    uint64_t stale_previous{0};
    uint64_t stale_other{0};
    if (options.flag_watcher) {
        std::vector<double> flag_delay;
        std::vector<double> stale_for;
        std::vector<double> long_looks;
        std::vector<double> short_looks;
        uint64_t            never{0};
        for (uint32_t iteration{0}; iteration < options.iterations; iteration++) {
            const FlagLook &look{looks[iteration]};
            flag_delay.push_back(cpuLow(look.flag_seen) -
                                 static_cast<double>(ios[0][iteration].returned - run_start));
            if (look.more_looks != 0) {
                flag_stale++;
                // What was there instead: the read before it brought generation `iteration % generations`
                const uint32_t previous{iteration == 0 ? tagOf(0, INITIAL_GENERATION)
                                                       : tagOf(0, iteration % options.generations)};
                (look.first_tag == previous ? stale_previous : stale_other)++;
                stale_for.push_back(static_cast<double>(look.found - look.first_look) * tick_ns);
                (static_cast<double>(look.found - look.first_look) * tick_ns > 10000 ? long_looks
                                                                                     : short_looks)
                    .push_back(static_cast<double>(look.more_looks));
                never += look.more_looks == 1000000 ? 1 : 0;
            }
        }
        printf("\nflag watcher (looks at the read's last line once the host's flag says the read has "
               "returned)\n");
        printf("    it saw the flag at least %.0f ns after the return (median)\n",
               percentile(flag_delay, 0.5));
        printf("    STALE: %" PRIu64 " of %u first looks did not find the read's data (%.4f%%)\n", flag_stale,
               options.iterations, 100.0 * static_cast<double>(flag_stale) / options.iterations);
        if (flag_stale != 0) {
            printf("    what those looks found: the previous read's data %" PRIu64
                   " times, anything else %" PRIu64 " times\n",
                   stale_previous, stale_other);
            printf("    the data was there %.0f ns after the first look (median), %.0f ns (latest); never: "
                   "%" PRIu64 "\n",
                   percentile(stale_for, 0.5), percentile(stale_for, 1.0), never);
            printf("    looks it took: waits under 10 us %.0f (median); waits over 10 us %.0f (median), %.0f "
                   "(fewest), %.0f (most)\n",
                   percentile(short_looks, 0.5), percentile(long_looks, 0.5), percentile(long_looks, 0.0),
                   percentile(long_looks, 1.0));
            uint64_t over5{0}, over10{0}, over14{0};
            for (const double t : stale_for) {
                over5 += t > 5000 ? 1 : 0;
                over10 += t > 10000 ? 1 : 0;
                over14 += t > 14000 ? 1 : 0;
            }
            printf(
                "    after the first look: 99%% %.0f ns, 99.9%% %.0f ns, 99.99%% %.0f ns; over 5 us: %" PRIu64
                ", over 10 us: %" PRIu64 ", over 14 us: %" PRIu64 "\n",
                percentile(stale_for, 0.99), percentile(stale_for, 0.999), percentile(stale_for, 0.9999),
                over5, over10, over14);
        }
    }
    if (!options.scrub) {
        printf("\n%s\n", flag_stale ? "FAIL" : "PASS");
        return flag_stale ? 1 : 0;
    }

    // The scrubber's sampling
    {
        std::vector<double> periods;
        uint64_t            dropped{0};
        uint64_t            longest_gap{0};
        for (const ProbeHeader &header : headers) {
            periods.push_back(static_cast<double>(header.last_time - header.first_time) * tick_ns /
                              static_cast<double>(header.samples));
            dropped += header.dropped;
            longest_gap = std::max(longest_gap, header.longest_gap);
        }
        printf("\nscrubber\n");
        printf("    a watcher samples its line every %.0f ns (median), %.0f ns (slowest)\n",
               percentile(periods, 0.5), percentile(periods, 1.0));
        printf("    the longest a watcher went without sampling: %.1f us\n",
               static_cast<double>(longest_gap) * tick_ns / 1000.0);
        if (dropped != 0) {
            printf("    WARNING: %" PRIu64 " events did not fit in the log\n", dropped);
        }
    }

    // Match each slot's events to its reader's reads. landing[slot][iteration]
    // is the index of the event in which the watcher first saw that read's data.
    constexpr uint32_t                 NONE{UINT32_MAX};
    std::vector<std::vector<uint32_t>> landing(slots, std::vector<uint32_t>(options.iterations, NONE));
    uint64_t                           torn_events{0};
    uint64_t                           foreign_events{0};
    uint64_t                           wrong_final{0};
    uint64_t                           bad_word[LINE_WORDS]{};
    Histogram                          torn_duration;
    for (size_t slot{0}; slot < slots; slot++) {
        const uint32_t reader{static_cast<uint32_t>(slot % geometry.probes) / geometry.probes_per_piece};
        const Event   *log{events.data() + slot * geometry.event_capacity};
        for (uint32_t e{0}; e < headers[slot].events; e++) {
            const uint32_t flags{log[e].delta_flags & 0xFFU};
            if ((flags & FLAG_OK) == 0) {
                torn_events++;
                bad_word[(flags >> FLAG_BAD_SHIFT) & 0xFU]++;
                if (e + 1 < headers[slot].events) {
                    torn_duration.add(static_cast<double>(log[e + 1].time - log[e].time) * tick_ns / 1000.0);
                }
                continue;
            }
            // Whose data is it? The tag gives the generation, and the reads
            // that bring one generation are a whole file apart, so it is the
            // last of them that was submitted before the event.
            const uint32_t generation{log[e].tag & 0xFFFFU};
            if (((log[e].tag >> 16) & 0xFFU) != reader ||
                (generation >= options.generations && generation != INITIAL_GENERATION)) {
                foreign_events++;
                continue;
            }
            if (generation == INITIAL_GENERATION) {
                continue;
            }
            const double when{cpuHigh(log[e].time)};
            // Last read submitted before the event
            int64_t low_index{-1};
            int64_t high_index{static_cast<int64_t>(options.iterations)};
            while (high_index - low_index > 1) {
                const int64_t middle{(low_index + high_index) / 2};
                if (static_cast<double>(ios[reader][static_cast<size_t>(middle)].submit - run_start) <=
                    when) {
                    low_index = middle;
                }
                else {
                    high_index = middle;
                }
            }
            if (low_index < 0) {
                continue;
            }
            // Read i brings generation (i + 1) % generations
            const int64_t back{(low_index + 1 - static_cast<int64_t>(generation)) %
                               static_cast<int64_t>(options.generations)};
            const int64_t index{low_index - (back < 0 ? back + options.generations : back)};
            if (index >= 0 && landing[slot][static_cast<size_t>(index)] == NONE) {
                landing[slot][static_cast<size_t>(index)] = e;
            }
        }
        if (headers[slot].events != 0) {
            const Event &last{log[headers[slot].events - 1]};
            if ((last.delta_flags & FLAG_OK) == 0 ||
                last.tag != tagOf(reader, ios[reader][options.iterations - 1].generation)) {
                wrong_final++;
            }
        }
    }

    // Flag watcher against the scrubber's watchers of the same line, on the
    // GPU's clock: no clock error between them
    if (options.flag_watcher && flag_stale != 0) {
        const uint32_t      last_probe{geometry.probes_per_piece - 1};
        uint64_t            scrubber_first{0};
        uint64_t            scrubber_after{0};
        uint64_t            overlap{0};
        std::vector<double> lead;
        for (uint32_t iteration{0}; iteration < options.iterations; iteration++) {
            const FlagLook &look{looks[iteration]};
            if (look.more_looks == 0) {
                continue;
            }
            // Earliest time any watcher of the line had seen the read's data
            uint64_t seen{UINT64_MAX};
            uint64_t not_before{0};
            for (uint32_t watcher{0}; watcher < options.watchers; watcher++) {
                const size_t   slot{static_cast<size_t>(watcher) * geometry.probes + last_probe};
                const uint32_t e{landing[slot][iteration]};
                if (e != NONE) {
                    const Event &event{events[slot * geometry.event_capacity + e]};
                    seen       = std::min(seen, event.time);
                    not_before = std::max(not_before, event.time - (event.delta_flags >> 8));
                }
            }
            if (seen == UINT64_MAX) {
                continue;
            }
            if (seen < look.flag_seen) {
                scrubber_first++;
                lead.push_back(static_cast<double>(look.first_look - seen) * tick_ns);
            }
            else if (not_before > look.first_look) {
                scrubber_after++;
            }
            else {
                overlap++;
            }
        }
        printf("\nthe flag watcher's stale looks against the scrubber's watcher of the same line (GPU clock "
               "only)\n");
        printf("    the scrubber had seen the read's data before the flag watcher began to look: %" PRIu64
               "\n",
               scrubber_first);
        if (scrubber_first != 0) {
            printf("        by %.0f ns (median), %.0f ns (most), before the stale look ended\n",
                   percentile(lead, 0.5), percentile(lead, 1.0));
        }
        printf("    the scrubber saw old data too, after the stale look ended: %" PRIu64 "\n",
               scrubber_after);
        printf("    the two overlap in time, so not decided: %" PRIu64 "\n", overlap);
    }

    // Per read: when each probe's line held its data, against the return
    Histogram             late_low;
    Histogram             late_high;
    Histogram             ready_low;
    std::vector<double>   durations;
    std::vector<double>   window_widths;
    uint64_t              reads{0};
    uint64_t              unseen{0};
    uint64_t              late{0};
    uint64_t              maybe_late{0};
    uint64_t              late_after_fix{0};
    uint64_t              disagreements{0};
    double                worst_late{-INFINITY};
    double                earliest_landing_after_submit{INFINITY};
    std::vector<uint64_t> probe_late(geometry.probes_per_piece, 0);
    std::vector<uint64_t> probe_last(geometry.probes_per_piece, 0);
    uint64_t              shape_whole{0};
    uint64_t              shape_tail{0};
    uint64_t              shape_head{0};
    uint64_t              shape_other{0};
    std::vector<uint64_t> tail_start(geometry.probes_per_piece);
    // For each probe, when its line landed after the read's first line did
    std::vector<std::vector<float>> sweep(geometry.probes_per_piece);
    std::vector<double>             sweep_total;
    std::vector<double>             centred_sum(geometry.probes_per_piece);
    std::vector<double>             spreads;
    uint64_t                        centred_reads{0};
    std::vector<double>             first_after_submit;
    std::vector<double>             mids(geometry.probes_per_piece);
    FILE *ios_file{options.ios_path.empty() ? nullptr : fopen(options.ios_path.c_str(), "w")};
    if (ios_file) {
        fprintf(ios_file,
                "reader,iteration,generation,submit_ns,returned_ns,ready_ns,first_land_ns,land_low_ns,"
                "land_high_ns,last_line,late_probes,first_late_line,late_mask,size,marked_ns,mark_low_ns,"
                "mark_high_ns,mark_before_ticks,mark_after_ticks\n");
    }
    for (uint32_t reader{0}; reader < options.readers; reader++) {
        for (uint32_t iteration{0}; iteration < options.iterations; iteration++) {
            const Io    &io{ios[reader][iteration]};
            const double submit{static_cast<double>(io.submit - run_start)};
            const double returned{static_cast<double>(io.returned - run_start)};
            const double ready{static_cast<double>(io.ready - run_start)};
            double       land_low{-INFINITY};
            double       land_high{-INFINITY};
            double       first_mid{INFINITY};
            uint32_t     last_probe{0};
            uint32_t     late_probes{0};
            uint32_t     first_late{UINT32_MAX};
            uint32_t     last_late{0};
            uint64_t     late_mask{0};
            bool         seen{true};
            for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
                const uint32_t probe{reader * geometry.probes_per_piece + k};
                // What the line's watchers agree on
                double low{-INFINITY};
                double high{INFINITY};
                for (uint32_t watcher{0}; watcher < options.watchers; watcher++) {
                    const size_t   slot{static_cast<size_t>(watcher) * geometry.probes + probe};
                    const uint32_t e{landing[slot][iteration]};
                    if (e == NONE) {
                        continue;
                    }
                    const Event &event{events[slot * geometry.event_capacity + e]};
                    low  = std::max(low, cpuLow(event.time - (event.delta_flags >> 8)));
                    high = std::min(high, cpuHigh(event.time));
                }
                mids[k] = NAN;
                if (high == INFINITY) {
                    seen = false;
                    continue;
                }
                if (low > high) {
                    disagreements++;
                    std::swap(low, high);
                }
                mids[k]   = (low + high) / 2;
                first_mid = std::min(first_mid, mids[k]);
                window_widths.push_back(high - low);
                earliest_landing_after_submit = std::min(earliest_landing_after_submit, high - submit);
                if (low > returned) {
                    late_probes++;
                    probe_late[k]++;
                    first_late = std::min(first_late, k);
                    last_late  = k;
                    late_mask |= k < 64 ? uint64_t{1} << k : 0;
                }
                if (low > land_low) {
                    land_low   = low;
                    last_probe = k;
                }
                land_high = std::max(land_high, high);
            }
            reads++;
            durations.push_back((returned - submit) / 1000.0);
            if (!seen) {
                unseen++;
            }
            if (land_low == -INFINITY) {
                continue;
            }
            double   mid_sum{0};
            double   mid_max{-INFINITY};
            uint32_t mid_count{0};
            for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
                if (!std::isnan(mids[k])) {
                    sweep[k].push_back(static_cast<float>(mids[k] - first_mid));
                    mid_sum += mids[k];
                    mid_max = std::max(mid_max, mids[k]);
                    mid_count++;
                }
            }
            // Against the read's own mean, which takes out the sampling phase
            // when the watchers dither; reads with a stretched arrival are left out
            if (mid_count == geometry.probes_per_piece && mid_max - first_mid < 5000) {
                for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
                    centred_sum[k] += mids[k] - mid_sum / mid_count;
                }
                centred_reads++;
                spreads.push_back(mid_max - first_mid);
            }
            sweep_total.push_back((land_low + land_high) / 2 - first_mid);
            first_after_submit.push_back(first_mid - submit);
            probe_last[last_probe]++;
            late_low.add((land_low - returned) / 1000.0);
            late_high.add((land_high - returned) / 1000.0);
            ready_low.add((land_low - ready) / 1000.0);
            if (late_probes != 0) {
                // Which part of the read was still old when it returned
                if (late_probes == geometry.probes_per_piece) {
                    shape_whole++;
                }
                else if (last_late - first_late + 1 == late_probes &&
                         last_late == geometry.probes_per_piece - 1) {
                    shape_tail++;
                    tail_start[first_late]++;
                }
                else if (last_late - first_late + 1 == late_probes && first_late == 0) {
                    shape_head++;
                }
                else {
                    shape_other++;
                }
            }
            if (land_low > returned) {
                late++;
                worst_late = std::max(worst_late, land_low - returned);
            }
            else if (land_high > returned) {
                maybe_late++;
            }
            if (land_low > ready) {
                late_after_fix++;
            }
            if (ios_file) {
                fprintf(ios_file,
                        "%u,%u,%u,%" PRId64 ",%" PRId64 ",%" PRId64 ",%.0f,%.0f,%.0f,%u,%u,%d,0x%016" PRIx64
                        ",%zu,%" PRId64 ",%.0f,%.0f,%" PRIu64 ",%" PRIu64 "\n",
                        reader, iteration, io.generation, io.submit, io.returned, io.ready,
                        first_mid + static_cast<double>(run_start), land_low + static_cast<double>(run_start),
                        land_high + static_cast<double>(run_start), lineOf(last_probe), late_probes,
                        first_late == UINT32_MAX ? -1 : static_cast<int>(lineOf(first_late)), late_mask,
                        io.size, io.marked,
                        mark_events[iteration].after == 0
                            ? 0.0
                            : cpuLow(mark_events[iteration].before) + static_cast<double>(run_start),
                        mark_events[iteration].after == 0
                            ? 0.0
                            : cpuHigh(mark_events[iteration].after) + static_cast<double>(run_start),
                        mark_events[iteration].before, mark_events[iteration].after);
            }
        }
    }
    if (ios_file) {
        fclose(ios_file);
    }

    printf("\nreads\n");
    printf("    %" PRIu64 " reads in %.2f s; hipFileRead took %.1f us (median), %.1f us (99th percentile)\n",
           reads, static_cast<double>(run_end - run_start) / 1e9, percentile(durations, 0.5),
           percentile(durations, 0.99));
    printf("    a line's landing is known to within %.0f ns (median), %.0f ns (99th percentile)\n",
           percentile(window_widths, 0.5), percentile(window_widths, 0.99));
    printf("    check: the earliest landing is %.1f us after its read was submitted (must be positive)\n",
           earliest_landing_after_submit / 1000.0);
    if (disagreements != 0) {
        printf("    WARNING: %" PRIu64
               " times the watchers of a line saw its data at times that cannot all be right\n",
               disagreements);
    }

    printf("\nhow a read's data arrives in VRAM (medians)\n");
    printf("    first line readable %.2f us after the submit; last line %.2f us after the first\n",
           percentile(first_after_submit, 0.5) / 1000.0, percentile(sweep_total, 0.5) / 1000.0);
    {
        // Up to 64 columns: one per probe, or one per group of probes
        const uint32_t                  columns{std::min<uint32_t>(geometry.probes_per_piece, 64)};
        std::vector<std::vector<float>> grouped(columns);
        for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
            std::vector<float> &group{grouped[static_cast<size_t>(k) * columns / geometry.probes_per_piece]};
            group.insert(group.end(), sweep[k].begin(), sweep[k].end());
        }
        printf("    ns after the read's first line, by position in the read (%u probe%s per column):",
               geometry.probes_per_piece / columns, geometry.probes_per_piece / columns == 1 ? "" : "s");
        for (uint32_t column{0}; column < columns; column++) {
            if (column % 8 == 0) {
                printf("\n      byte %8zu:",
                       static_cast<size_t>(lineOf(column * (geometry.probes_per_piece / columns))) *
                           LINE_BYTES);
            }
            std::vector<double> values(grouped[column].begin(), grouped[column].end());
            printf(" %6.0f", percentile(values, 0.5));
        }
        printf("\n");
    }

    if (centred_reads != 0 && geometry.probes_per_piece <= 1024) {
        double lowest{INFINITY};
        for (double sum : centred_sum) {
            lowest = std::min(lowest, sum / static_cast<double>(centred_reads));
        }
        printf("    mean ns after the earliest line, each read measured against its own mean (%" PRIu64
               " reads):",
               centred_reads);
        for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
            if (k % 16 == 0) {
                printf("\n      byte %8zu:", static_cast<size_t>(lineOf(k)) * LINE_BYTES);
            }
            printf(" %4.0f", centred_sum[k] / static_cast<double>(centred_reads) - lowest);
        }
        printf("\n    first to last line of one read: %.0f ns (median), %.0f ns (90th percentile), %.0f ns "
               "(99th)\n",
               percentile(spreads, 0.5), percentile(spreads, 0.9), percentile(spreads, 0.99));
    }

    printf("\nwhen the last of a read's data became readable in VRAM, relative to hipFileRead's return\n");
    late_low.print("  earliest it can have been (a positive time proves the data was late):");
    late_high.print("  latest it can have been:");
    if (options.after_read != "none") {
        ready_low.print("  earliest it can have been, relative to the end of --after-read:");
    }

    printf("\nresult\n");
    printf("    LATE: %" PRIu64 " of %" PRIu64 " reads returned before their data was in VRAM (%.4f%%)\n",
           late, reads, 100.0 * static_cast<double>(late) / static_cast<double>(reads));
    if (late != 0) {
        printf("    the worst was late by at least %.2f us\n", worst_late / 1000.0);
    }
    printf("    within the clock error, so not decided: %" PRIu64 "\n", maybe_late);
    if (options.after_read != "none") {
        printf("    still late after --after-read: %" PRIu64 "\n", late_after_fix);
    }
    printf("    reads with a probe that no watcher saw the data of: %" PRIu64 "\n", unseen);
    printf("    torn or inconsistent line states seen: %" PRIu64 "\n", torn_events);
    printf("    consistent lines holding data no read should have brought: %" PRIu64 "\n", foreign_events);
    printf("    watchers whose line does not hold the last read's data at the end: %" PRIu64 "\n",
           wrong_final);
    if (torn_events != 0) {
        torn_duration.print("  how long a line stayed torn:");
        printf("  first wrong word of a torn line (word: times):");
        for (uint32_t word{0}; word < LINE_WORDS; word++) {
            if (bad_word[word] != 0) {
                printf(" %u: %" PRIu64, word, bad_word[word]);
            }
        }
        printf("\n");
    }

    if (late != 0) {
        printf("\nwhich bytes were still old when the read returned (proven only)\n");
        printf("    the whole read: %" PRIu64 "; only its end: %" PRIu64 "; only its start: %" PRIu64
               "; some other set of lines: %" PRIu64 "\n",
               shape_whole, shape_tail, shape_head, shape_other);
        if (shape_tail != 0) {
            printf("    when only the end was old, the first old byte was (byte: reads):");
            for (uint32_t k{0}; k < geometry.probes_per_piece; k++) {
                if (tail_start[k] != 0) {
                    printf(" %u: %" PRIu64, lineOf(k) * LINE_BYTES, tail_start[k]);
                }
            }
            printf("\n");
        }
        printf("    times each watched line was old at the return, in file order (%u bytes per line):",
               LINE_BYTES);
        for (uint32_t k{0}; k < geometry.probes_per_piece && k < 256; k++) {
            if (k % 16 == 0) {
                printf("\n      byte %6u:", lineOf(k) * LINE_BYTES);
            }
            printf(" %5" PRIu64, probe_late[k]);
        }
        printf("\n    times each watched line was the last to land:");
        for (uint32_t k{0}; k < geometry.probes_per_piece && k < 256; k++) {
            if (k % 16 == 0) {
                printf("\n      byte %6u:", lineOf(k) * LINE_BYTES);
            }
            printf(" %5" PRIu64, probe_last[k]);
        }
        printf("\n");
    }

    if (!options.stalls_path.empty()) {
        // Loads of the mark that took over a microsecond
        FILE *file{fopen(options.stalls_path.c_str(), "w")};
        if (!file) {
            repro::die("cannot write " + options.stalls_path);
        }
        fprintf(file, "start_ticks,end_ticks,cpu_start_low_ns,cpu_end_high_ns\n");
        for (uint64_t i{1}; i <= stall_events[0].before; i++) {
            fprintf(file, "%" PRIu64 ",%" PRIu64 ",%.0f,%.0f\n", stall_events[i].before,
                    stall_events[i].after, cpuLow(stall_events[i].before) + static_cast<double>(run_start),
                    cpuHigh(stall_events[i].after) + static_cast<double>(run_start));
        }
        fclose(file);
    }

    if (!options.events_path.empty()) {
        FILE *file{fopen(options.events_path.c_str(), "w")};
        if (!file) {
            repro::die("cannot write " + options.events_path);
        }
        fprintf(file, "watcher,reader,line,gpu_ticks,cpu_low_ns,cpu_high_ns,window_ticks,tag,ok,bad_word\n");
        for (size_t slot{0}; slot < slots; slot++) {
            const uint32_t probe{static_cast<uint32_t>(slot % geometry.probes)};
            for (uint32_t e{0}; e < headers[slot].events; e++) {
                const Event &event{events[slot * geometry.event_capacity + e]};
                fprintf(
                    file, "%zu,%u,%u,%" PRIu64 ",%.0f,%.0f,%u,%#x,%u,%u\n", slot / geometry.probes,
                    probe / geometry.probes_per_piece, lineOf(probe % geometry.probes_per_piece), event.time,
                    cpuLow(event.time - (event.delta_flags >> 8)) + static_cast<double>(run_start),
                    cpuHigh(event.time) + static_cast<double>(run_start), event.delta_flags >> 8, event.tag,
                    event.delta_flags & FLAG_OK, (event.delta_flags & 0xFFU) >> FLAG_BAD_SHIFT);
            }
        }
        fclose(file);
    }

    const bool failed{(options.after_read == "none" ? late : late_after_fix) != 0 || foreign_events != 0 ||
                      wrong_final != 0 || flag_stale != 0};
    printf("\n%s\n", failed ? "FAIL" : "PASS");
    return failed ? 1 : 0;
}
