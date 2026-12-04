/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// unvme-dram: when does the drive's data, and its completion queue entry, land in host memory?
//
// The drive (on vfio-pci, under the user-space driver of unvme.h) reads into a buffer in DRAM and
// posts completions to a queue in DRAM. One CPU thread rings the doorbell and then loads, in a tight
// loop, a few words of every page of the buffer and the status word of the completion queue entry,
// and notes the TSC when each first holds the new value. No GPU, no kernel, no interrupts.
//
//   usage: unvme-dram PCI_ADDRESS [--sizes BYTES,...] [--iterations N] [--gap-us N] [--idle-ms N]
//                     [--words-per-page K] [--csv FILE]

#include "unvme.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <string>
#include <vector>

#include <x86intrin.h>

namespace {

constexpr uint32_t GENERATIONS{61};

uint32_t
pattern(uint32_t generation, uint32_t word)
{
    return (generation + 1) * 2654435761U + word;
}

int64_t
now()
{
    timespec time{};
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec * 1'000'000'000LL + time.tv_nsec;
}

double
pct(std::vector<double> values, double fraction)
{
    std::sort(values.begin(), values.end());
    return values[std::min(values.size() - 1,
                           static_cast<size_t>(fraction * static_cast<double>(values.size())))];
}

}

int
main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s PCI_ADDRESS [--sizes BYTES,...] [--iterations N] [--gap-us N] [--idle-ms N] "
                "[--words-per-page K] [--csv FILE]\n",
                argv[0]);
        return 2;
    }
    std::vector<size_t> sizes{4096};
    uint32_t            iterations{20000};
    int64_t             gap_ns{0};
    uint32_t            words_per_page{2};
    std::string         csv_path;
    for (int i{2}; i + 1 < argc; i += 2) {
        const std::string arg{argv[i]};
        const std::string value{argv[i + 1]};
        if (arg == "--sizes") {
            sizes.clear();
            for (size_t at{0}; at < value.size();) {
                const size_t comma{std::min(value.find(',', at), value.size())};
                sizes.push_back(std::stoul(value.substr(at, comma - at)));
                at = comma + 1;
            }
        }
        else if (arg == "--iterations") {
            iterations = static_cast<uint32_t>(std::stoul(value));
        }
        else if (arg == "--gap-us") {
            gap_ns = std::stoll(value) * 1000;
        }
        else if (arg == "--idle-ms") {
            gap_ns = std::stoll(value) * 1000000;
        }
        else if (arg == "--words-per-page") {
            words_per_page = static_cast<uint32_t>(std::stoul(value));
        }
        else if (arg == "--csv") {
            csv_path = value;
        }
    }
    const size_t   max_size{*std::max_element(sizes.begin(), sizes.end())};
    const uint32_t max_pages{static_cast<uint32_t>(max_size / 4096)};

    unvme::Drive drive{argv[1]};
    auto        *buffer{static_cast<volatile uint32_t *>(
        mmap(nullptr, max_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0))};
    auto        *queue{static_cast<volatile uint32_t *>(drive.hostPage())};
    if (buffer == MAP_FAILED) {
        unvme::fail("out of host memory");
    }
    drive.map(const_cast<uint32_t *>(buffer), reinterpret_cast<uintptr_t>(buffer), max_size);
    drive.createQueues(queue, reinterpret_cast<uintptr_t>(queue));
    std::vector<uint64_t> pages(max_pages);
    for (uint32_t page{0}; page < max_pages; page++) {
        pages[page] = reinterpret_cast<uintptr_t>(buffer) + page * 4096ULL;
    }
    for (uint32_t generation{0}; generation < GENERATIONS; generation++) {
        for (uint32_t word{0}; word < max_size / 4; word++) {
            buffer[word] = pattern(generation, word);
        }
        if (!drive.transfer(true, generation * max_size, pages.data(), max_pages)) {
            unvme::fail("cannot write to the drive");
        }
    }

    // TSC ticks per ns
    const int64_t  c0{now()};
    const uint64_t t0{__rdtsc()};
    while (now() - c0 < 200'000'000) {
    }
    const double ns_per_tick{static_cast<double>(now() - c0) / static_cast<double>(__rdtsc() - t0)};

    // Words watched in a page: spread evenly, the first and the last always among them
    std::vector<uint32_t> offsets;
    for (uint32_t k{0}; k < words_per_page; k++) {
        offsets.push_back(words_per_page == 1 ? 1023 : k * 1023 / (words_per_page - 1));
    }
    const uint32_t watched{max_pages * words_per_page};
    struct Read {
        size_t              size;
        double              gap;
        double              cqe;
        uint32_t            polls;
        std::vector<double> words;
    };
    std::vector<Read>     reads(iterations);
    std::vector<uint64_t> seen(watched);
    uint64_t              last_end{__rdtsc()};
    for (uint32_t iteration{0}; iteration < iterations; iteration++) {
        const size_t   size{sizes[iteration % sizes.size()]};
        const uint32_t generation{(iteration + 1) % GENERATIONS};
        const uint32_t count{static_cast<uint32_t>(size / 4096) * words_per_page};
        if (gap_ns != 0) {
            const uint64_t until{last_end + static_cast<uint64_t>(static_cast<double>(gap_ns) / ns_per_tick)};
            while (__rdtsc() < until) {
                _mm_pause();
            }
        }
        drive.prepare(false, generation * max_size, pages.data(), static_cast<uint32_t>(size / 4096));
        std::fill(seen.begin(), seen.begin() + count, 0);
        uint32_t       left{count};
        uint64_t       cqe{0};
        uint32_t       polls{0};
        const uint64_t start{__rdtsc()};
        drive.submit();
        const uint64_t deadline{start + static_cast<uint64_t>(2e6 / ns_per_tick)};
        while (cqe == 0 || left != 0) {
            for (uint32_t k{0}; k < count; k++) {
                if (seen[k] == 0) {
                    const uint32_t word{k / words_per_page * 1024 + offsets[k % words_per_page]};
                    if (buffer[word] == pattern(generation, word)) {
                        seen[k] = __rdtsc();
                        left--;
                    }
                }
            }
            if (cqe == 0 && drive.completed()) {
                cqe = __rdtsc();
            }
            polls++;
            if (__rdtsc() > deadline) {
                break;
            }
        }
        if (cqe == 0 || !drive.finish()) {
            errno = 0;
            unvme::fail("a read did not complete");
        }
        Read &read{reads[iteration]};
        read.size  = size;
        read.gap   = static_cast<double>(start - last_end) * ns_per_tick;
        read.cqe   = static_cast<double>(cqe - start) * ns_per_tick;
        read.polls = polls;
        for (uint32_t k{0}; k < count; k++) {
            read.words.push_back(seen[k] == 0 ? NAN : static_cast<double>(seen[k] - start) * ns_per_tick);
        }
        last_end = __rdtsc();
    }

    printf("drive %s (%s): buffer and completion queue in DRAM, polled by one CPU thread; %u reads, gap %.0f "
           "us\n",
           argv[1], drive.model().c_str(), iterations, static_cast<double>(gap_ns) / 1000);
    FILE *csv{csv_path.empty() ? nullptr : fopen(csv_path.c_str(), "w")};
    if (csv) {
        fprintf(csv, "iteration,size,gap_ns,cqe_ns,polls,word_ns...\n");
        for (uint32_t i{0}; i < iterations; i++) {
            fprintf(csv, "%u,%zu,%.0f,%.0f,%u", i, reads[i].size, reads[i].gap, reads[i].cqe, reads[i].polls);
            for (const double t : reads[i].words) {
                fprintf(csv, ",%.0f", t);
            }
            fprintf(csv, "\n");
        }
        fclose(csv);
    }
    for (const size_t size : sizes) {
        const uint32_t                   page_count{static_cast<uint32_t>(size / 4096)};
        std::vector<double>              cqes, lasts, deltas, period;
        std::vector<std::vector<double>> page_last(page_count), page_first(page_count);
        uint64_t                         missing{0}, cqe_first{0}, disorder{0}, in_page_disorder{0}, total{0};
        // The first read of each size is left out
        for (uint32_t i{static_cast<uint32_t>(sizes.size())}; i < iterations; i++) {
            const Read &read{reads[i]};
            if (read.size != size) {
                continue;
            }
            total++;
            if (std::any_of(read.words.begin(), read.words.end(), [](double t) { return std::isnan(t); })) {
                missing++;
                continue;
            }
            const double last{*std::max_element(read.words.begin(), read.words.end())};
            cqes.push_back(read.cqe);
            lasts.push_back(last);
            deltas.push_back(read.cqe - last);
            period.push_back(static_cast<double>(read.polls));
            cqe_first += read.cqe < last ? 1 : 0;
            bool pages_ordered{true}, words_ordered{true};
            for (uint32_t page{0}; page < page_count; page++) {
                const double *words{read.words.data() + page * words_per_page};
                page_first[page].push_back(words[0]);
                page_last[page].push_back(words[words_per_page - 1]);
                for (uint32_t k{1}; k < words_per_page; k++) {
                    words_ordered = words_ordered && words[k] >= words[k - 1];
                }
                if (page != 0) {
                    pages_ordered = pages_ordered && words[0] >= words[-1];
                }
            }
            disorder += pages_ordered ? 0 : 1;
            in_page_disorder += words_ordered ? 0 : 1;
        }
        if (deltas.empty()) {
            continue;
        }
        double mean{0}, variance{0};
        for (const double d : deltas) {
            mean += d / static_cast<double>(deltas.size());
        }
        for (const double d : deltas) {
            variance += (d - mean) * (d - mean) / static_cast<double>(deltas.size());
        }
        printf("== %zu bytes: %zu reads (%" PRIu64
               " with a word that never turned); the poll loop takes %.0f ns\n",
               size, deltas.size(), missing, pct(cqes, 0.5) / pct(period, 0.5));
        printf("   us after the doorbell, median: last data %.2f, completion entry %.2f\n",
               pct(lasts, 0.5) / 1000, pct(cqes, 0.5) / 1000);
        printf("   last data -> completion entry, ns: median %.0f, mean %.0f, sd %.0f, 1%% %.0f, 5%% %.0f, "
               "95%% %.0f, 99%% %.0f, "
               "min %.0f, max %.0f\n",
               pct(deltas, 0.5), mean, std::sqrt(variance), pct(deltas, 0.01), pct(deltas, 0.05),
               pct(deltas, 0.95), pct(deltas, 0.99), pct(deltas, 0), pct(deltas, 1));
        printf("   completion entry seen before the last data: %" PRIu64
               "; a page's first word before the page before's last: %" PRIu64
               "; words of a page out of address order: %" PRIu64 "\n",
               cqe_first, disorder, in_page_disorder);
        printf("   pages, us, median first word / last word:");
        for (uint32_t page{0}; page < page_count; page++) {
            printf(" %.2f/%.2f", pct(page_first[page], 0.5) / 1000, pct(page_last[page], 0.5) / 1000);
        }
        printf("\n");
    }
    return 0;
}
