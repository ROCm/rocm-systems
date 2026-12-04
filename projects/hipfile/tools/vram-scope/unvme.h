/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// unvme: a minimal NVMe driver in user space, over vfio-pci, for vram-scope.
//
// One admin queue and one I/O queue pair, queue depth 1, polled, no
// interrupts. The caller chooses the memory of the I/O completion queue and of
// every data page, and gives each an IOVA: so either can be host memory or a
// piece of another device's BAR (a GPU's VRAM) that the caller has mapped.

#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <linux/vfio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace unvme {

[[noreturn]] inline void
fail(const std::string &what)
{
    fprintf(stderr, "unvme: %s%s%s\n", what.c_str(), errno ? ": " : "", errno ? strerror(errno) : "");
    exit(1);
}

struct Command {
    uint32_t cdw0;
    uint32_t nsid;
    uint64_t reserved;
    uint64_t metadata;
    uint64_t prp1;
    uint64_t prp2;
    uint32_t cdw10;
    uint32_t cdw11;
    uint32_t cdw12;
    uint32_t cdw13;
    uint32_t cdw14;
    uint32_t cdw15;
};
static_assert(sizeof(Command) == 64);

/// @brief A completion queue entry is four words; the last holds the command
/// id and, from bit 16, the status, whose lowest bit is the phase
constexpr uint32_t CQE_WORDS{4};
constexpr uint32_t CQE_PHASE{1U << 16};

class Drive {
public:
    static constexpr uint32_t IO_SQ_ENTRIES{64};
    static constexpr uint32_t IO_CQ_ENTRIES{256};

    /// @brief Takes the drive at PCI address bdf, which must be bound to vfio-pci
    explicit Drive(const std::string &bdf)
    {
        const std::string group_link{"/sys/bus/pci/devices/" + bdf + "/iommu_group"};
        char              target[256]{};
        if (readlink(group_link.c_str(), target, sizeof(target) - 1) < 0) {
            fail("no IOMMU group for " + bdf);
        }
        const std::string group_path{std::string{"/dev/vfio/"} + (strrchr(target, '/') + 1)};
        container_ = open("/dev/vfio/vfio", O_RDWR);
        const int group{open(group_path.c_str(), O_RDWR)};
        if (container_ < 0 || group < 0) {
            fail("cannot open " + group_path + " (is the drive bound to vfio-pci, and are we root?)");
        }
        if (ioctl(group, VFIO_GROUP_SET_CONTAINER, &container_) != 0 ||
            ioctl(container_, VFIO_SET_IOMMU, VFIO_TYPE1v2_IOMMU) != 0) {
            fail("cannot set up the VFIO container");
        }
        device_ = ioctl(group, VFIO_GROUP_GET_DEVICE_FD, bdf.c_str());
        if (device_ < 0) {
            fail("cannot get the VFIO device");
        }
        vfio_region_info bar{};
        bar.argsz = sizeof(bar);
        bar.index = VFIO_PCI_BAR0_REGION_INDEX;
        vfio_region_info config{};
        config.argsz = sizeof(config);
        config.index = VFIO_PCI_CONFIG_REGION_INDEX;
        if (ioctl(device_, VFIO_DEVICE_GET_REGION_INFO, &bar) != 0 ||
            ioctl(device_, VFIO_DEVICE_GET_REGION_INFO, &config) != 0) {
            fail("cannot get the drive's regions");
        }
        void *map{mmap(nullptr, bar.size, PROT_READ | PROT_WRITE, MAP_SHARED, device_,
                       static_cast<off_t>(bar.offset))};
        if (map == MAP_FAILED) {
            fail("cannot map the drive's registers");
        }
        registers_ = static_cast<volatile uint32_t *>(map);
        // Memory space and bus master on
        uint16_t command{};
        if (pread(device_, &command, 2, static_cast<off_t>(config.offset + 4)) != 2) {
            fail("cannot read the PCI command register");
        }
        command |= 0x6;
        if (pwrite(device_, &command, 2, static_cast<off_t>(config.offset + 4)) != 2) {
            fail("cannot write the PCI command register");
        }
        errno = 0;

        const uint64_t cap{reg64(0x0)};
        doorbell_stride_ = 4U << ((cap >> 32) & 0xF);
        const int64_t timeout_ms{static_cast<int64_t>((cap >> 24) & 0xFF) * 500 + 500};
        registers_[0x14 / 4] = 0;
        waitReady(0, timeout_ms);
        admin_sq_            = static_cast<Command *>(hostPage());
        admin_cq_            = static_cast<volatile uint32_t *>(hostPage());
        io_sq_               = static_cast<Command *>(hostPage());
        list_                = static_cast<uint64_t *>(hostPage());
        scratch_             = hostPage();
        registers_[0x24 / 4] = (ADMIN_ENTRIES - 1) << 16 | (ADMIN_ENTRIES - 1);
        setReg64(0x28, reinterpret_cast<uintptr_t>(admin_sq_));
        setReg64(0x30, reinterpret_cast<uintptr_t>(admin_cq_));
        // Enable, 64-byte submission entries, 16-byte completion entries, 4 KiB pages
        registers_[0x14 / 4] = 1U | 6U << 16 | 4U << 20;
        waitReady(1, timeout_ms);

        Command identify{};
        identify.cdw0  = 0x06;
        identify.prp1  = reinterpret_cast<uintptr_t>(scratch_);
        identify.cdw10 = 1;
        admin(identify, "identify controller");
        const auto *bytes{static_cast<const uint8_t *>(scratch_)};
        model_.assign(reinterpret_cast<const char *>(bytes + 24), 40);
        model_.erase(model_.find_last_not_of(' ') + 1);
        const uint8_t mdts{bytes[77]};
        max_transfer_  = mdts == 0 ? SIZE_MAX : static_cast<size_t>(4096) << mdts;
        identify.nsid  = 1;
        identify.cdw10 = 0;
        admin(identify, "identify namespace");
        const uint8_t format{static_cast<uint8_t>(bytes[26] & 0xF)};
        block_shift_ = bytes[128 + format * 4 + 2];
        memcpy(&blocks_, bytes, sizeof(blocks_));

        Command queues{};
        queues.cdw0  = 0x09;
        queues.cdw10 = 0x07;
        queues.cdw11 = 0;
        admin(queues, "set the number of queues");
    }

    /// @brief Creates the I/O queue pair. The completion queue is 4 KiB of
    /// zeroed memory that the drive reaches at cq_iova and the host at cq.
    void createQueues(volatile uint32_t *cq, uint64_t cq_iova)
    {
        io_cq_ = cq;
        Command create{};
        create.cdw0  = 0x05;
        create.prp1  = cq_iova;
        create.cdw10 = (IO_CQ_ENTRIES - 1) << 16 | 1;
        create.cdw11 = 1;
        admin(create, "create the I/O completion queue");
        create.cdw0  = 0x01;
        create.prp1  = reinterpret_cast<uintptr_t>(io_sq_);
        create.cdw10 = (IO_SQ_ENTRIES - 1) << 16 | 1;
        create.cdw11 = 1U << 16 | 1;
        admin(create, "create the I/O submission queue");
    }

    /// @brief Maps memory of this process for the drive's DMA. Host memory
    /// gets its own address as its IOVA.
    void map(void *memory, uint64_t iova, size_t size)
    {
        vfio_iommu_type1_dma_map request{};
        request.argsz = sizeof(request);
        request.flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE;
        request.vaddr = reinterpret_cast<uintptr_t>(memory);
        request.iova  = iova;
        request.size  = size;
        if (ioctl(container_, VFIO_IOMMU_MAP_DMA, &request) != 0) {
            fail("cannot map memory for the drive's DMA");
        }
    }

    /// @brief Puts a read (or a write) of whole 4 KiB pages in the submission
    /// queue; pages holds the IOVA of each page. submit() starts it.
    void prepare(bool write, uint64_t byte_offset, const uint64_t *pages, uint32_t page_count)
    {
        Command &command{io_sq_[sq_tail_]};
        command      = Command{};
        command.cdw0 = (write ? 0x01U : 0x02U) | sq_tail_ << 16;
        command.nsid = 1;
        command.prp1 = pages[0];
        if (page_count == 2) {
            command.prp2 = pages[1];
        }
        else if (page_count > 2) {
            if (page_count > 512) {
                fail("a transfer of over 2 MiB");
            }
            memcpy(list_, pages + 1, (page_count - 1) * sizeof(uint64_t));
            command.prp2 = reinterpret_cast<uintptr_t>(list_);
        }
        const uint64_t lba{byte_offset >> block_shift_};
        command.cdw10 = static_cast<uint32_t>(lba);
        command.cdw11 = static_cast<uint32_t>(lba >> 32);
        command.cdw12 = ((static_cast<uint32_t>(page_count) * 4096U) >> block_shift_) - 1;
        sq_tail_      = (sq_tail_ + 1) % IO_SQ_ENTRIES;
    }

    /// @brief Rings the submission doorbell: the drive starts the command
    void submit()
    {
        registers_[(0x1000 + 2 * doorbell_stride_) / 4] = sq_tail_;
    }

    /// @brief Whether the completion of the command in flight is in the queue
    bool completed()
    {
        last_ = io_cq_[cq_head_ * CQE_WORDS + 3];
        return (last_ & CQE_PHASE) == phase_;
    }

    /// @brief Consumes the completion; false if the command failed
    bool finish()
    {
        const uint32_t status{last_ >> 17};
        cq_head_ = (cq_head_ + 1) % IO_CQ_ENTRIES;
        if (cq_head_ == 0) {
            phase_ ^= CQE_PHASE;
        }
        registers_[(0x1000 + 3 * doorbell_stride_) / 4] = cq_head_;
        if (status != 0) {
            fprintf(stderr, "unvme: I/O command failed with status 0x%x\n", status);
        }
        return status == 0;
    }

    /// @brief A whole command, start to finish
    bool transfer(bool write, uint64_t byte_offset, const uint64_t *pages, uint32_t page_count)
    {
        prepare(write, byte_offset, pages, page_count);
        submit();
        const int64_t deadline{now() + 5'000'000'000};
        while (!completed()) {
            if (now() > deadline) {
                errno = 0;
                fail("an I/O command did not complete in 5 s");
            }
        }
        return finish();
    }

    /// @brief A zeroed, locked 4 KiB page of host memory that the drive can reach at its own address
    void *hostPage()
    {
        void *page{
            mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_LOCKED, -1, 0)};
        if (page == MAP_FAILED) {
            fail("out of host memory");
        }
        memset(page, 0, 4096);
        map(page, reinterpret_cast<uintptr_t>(page), 4096);
        return page;
    }

    const std::string &model() const
    {
        return model_;
    }
    uint32_t blockSize() const
    {
        return 1U << block_shift_;
    }
    uint64_t bytes() const
    {
        return blocks_ << block_shift_;
    }
    size_t maxTransfer() const
    {
        return max_transfer_;
    }
    /// @brief The slot the next completion goes in, and the phase it will carry
    uint32_t cqHead() const
    {
        return cq_head_;
    }
    uint32_t cqPhase() const
    {
        return phase_;
    }

private:
    static constexpr uint32_t ADMIN_ENTRIES{32};

    static int64_t now()
    {
        timespec time{};
        clock_gettime(CLOCK_MONOTONIC, &time);
        return time.tv_sec * 1'000'000'000LL + time.tv_nsec;
    }

    uint64_t reg64(uint32_t offset) const
    {
        return registers_[offset / 4] | static_cast<uint64_t>(registers_[offset / 4 + 1]) << 32;
    }

    void setReg64(uint32_t offset, uint64_t value)
    {
        registers_[offset / 4]     = static_cast<uint32_t>(value);
        registers_[offset / 4 + 1] = static_cast<uint32_t>(value >> 32);
    }

    void waitReady(uint32_t ready, int64_t timeout_ms)
    {
        const int64_t deadline{now() + timeout_ms * 1'000'000};
        while ((registers_[0x1c / 4] & 1) != ready) {
            if (now() > deadline) {
                errno = 0;
                fail("the controller did not become " + std::string{ready ? "ready" : "idle"});
            }
            usleep(1000);
        }
    }

    void admin(Command command, const char *what)
    {
        command.cdw0 |= admin_tail_ << 16;
        admin_sq_[admin_tail_] = command;
        admin_tail_            = (admin_tail_ + 1) % ADMIN_ENTRIES;
        registers_[0x1000 / 4] = admin_tail_;
        const int64_t deadline{now() + 5'000'000'000};
        while ((admin_cq_[admin_head_ * CQE_WORDS + 3] & CQE_PHASE) != admin_phase_) {
            if (now() > deadline) {
                errno = 0;
                fail(std::string{"timed out: "} + what);
            }
        }
        const uint32_t status{admin_cq_[admin_head_ * CQE_WORDS + 3] >> 17};
        admin_head_ = (admin_head_ + 1) % ADMIN_ENTRIES;
        if (admin_head_ == 0) {
            admin_phase_ ^= CQE_PHASE;
        }
        registers_[(0x1000 + doorbell_stride_) / 4] = admin_head_;
        if (status != 0) {
            errno = 0;
            fail(std::string{"failed: "} + what + ", status 0x" + std::to_string(status));
        }
    }

    int                container_{-1};
    int                device_{-1};
    volatile uint32_t *registers_{nullptr};
    uint32_t           doorbell_stride_{4};
    Command           *admin_sq_{nullptr};
    volatile uint32_t *admin_cq_{nullptr};
    uint32_t           admin_tail_{0};
    uint32_t           admin_head_{0};
    uint32_t           admin_phase_{CQE_PHASE};
    Command           *io_sq_{nullptr};
    volatile uint32_t *io_cq_{nullptr};
    uint32_t           sq_tail_{0};
    uint32_t           cq_head_{0};
    uint32_t           phase_{CQE_PHASE};
    uint32_t           last_{0};
    uint64_t          *list_{nullptr};
    void              *scratch_{nullptr};
    std::string        model_;
    uint32_t           block_shift_{9};
    uint64_t           blocks_{0};
    size_t             max_transfer_{SIZE_MAX};
};

/// @brief Another PCI device's memory BAR, mapped in this process
class Bar {
public:
    Bar(const std::string &bdf, uint32_t index)
    {
        const std::string base{"/sys/bus/pci/devices/" + bdf};
        FILE             *resources{fopen((base + "/resource").c_str(), "r")};
        if (!resources) {
            fail("cannot read " + base + "/resource");
        }
        unsigned long long start{}, end{}, flags{};
        for (uint32_t line{0}; line <= index; line++) {
            if (fscanf(resources, "%llx %llx %llx", &start, &end, &flags) != 3) {
                fail("no such BAR");
            }
        }
        fclose(resources);
        physical_ = start;
        size_     = end - start + 1;
        const int fd{open((base + "/resource" + std::to_string(index)).c_str(), O_RDWR)};
        void     *map{fd < 0 ? MAP_FAILED : mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)};
        if (map == MAP_FAILED) {
            fail("cannot map BAR " + std::to_string(index) + " of " + bdf);
        }
        errno = 0;
        base_ = static_cast<volatile uint32_t *>(map);
    }

    /// @brief Offsets in the BAR of the 4 KiB pages that start with the three words
    /// (first, second, page number): a page that is not found gets UINT64_MAX
    std::vector<uint64_t> find(uint32_t first, uint32_t second, uint32_t page_count) const
    {
        std::vector<uint64_t> offsets(page_count, UINT64_MAX);
        uint32_t              found{0};
        for (uint64_t offset{0}; offset < size_ && found < page_count; offset += 4096) {
            const volatile uint32_t *page{base_ + offset / 4};
            if (page[0] == first && page[1] == second && page[2] < page_count &&
                offsets[page[2]] == UINT64_MAX) {
                offsets[page[2]] = offset;
                found++;
            }
        }
        return offsets;
    }

    volatile uint32_t *at(uint64_t offset) const
    {
        return base_ + offset / 4;
    }
    uint64_t physical() const
    {
        return physical_;
    }
    uint64_t size() const
    {
        return size_;
    }

private:
    volatile uint32_t *base_{nullptr};
    uint64_t           physical_{0};
    uint64_t           size_{0};
};

}
