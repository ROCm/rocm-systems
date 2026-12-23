#pragma once

#include "lib/aqlprofile/aqlprofile.hpp"

#include <string>
#include <stdio.h>
#include <stdexcept>
#include <atomic>
#include <memory>

inline bool
operator<(const aqlprofile_handle_t& a, const aqlprofile_handle_t& b)
{
    return a.handle < b.handle;
}

#define SPM_DESC_SIZE 0x1000

static constexpr uint16_t SPM_COUNTER_MAP_GLOBAL_FLAG = 0x8000;
static constexpr uint16_t SPM_COUNTER_MAP_SA_FLAG     = 0x4000;
static constexpr uint16_t SPM_COUNTER_MAP_WGP_FLAG    = 0x2000;
static constexpr uint16_t SPM_COUNTER_MAP_32BIT_FLAG  = 0x1000;
static constexpr uint16_t SPM_COUNTER_MAP_INDEX_MASK  = 0x0FFF;

// Once KFD change is merged, we should use the definition from linux/include/uapi/linux/kfd_ioctl.h
struct kfd_ioctl_spm_buffer_header
{
    uint32_t version; /* 0-23: minor 24-31: major */
    uint32_t bytes_copied;
    uint32_t has_data_loss;
    uint32_t reserved[5];
};

typedef struct SpmBufferDesc_
{
    uint32_t version{1};
    uint32_t global_num_line{0};
    uint32_t se_num_line{0};
    uint32_t num_se{0};
    uint32_t num_sa{0};
    uint32_t num_wgp{0};
    uint32_t num_xcc{0};
    size_t   num_events{0};

    uint16_t* get_counter_map() { return (uint16_t*) (this + 1); }
} SpmBufferDesc;

static constexpr size_t SPM_COUNTER_MAP_CAPACITY =
    (SPM_DESC_SIZE - sizeof(SpmBufferDesc)) / sizeof(uint16_t);

struct SpmControl
{
    uint64_t begin_ts{0};
    uint64_t end_ts{0};
    // Shared control-buffer state for begin/end timestamps and drain release signals.
    uint32_t begin_signal{0};
    uint32_t ready_signal{0};
    // DEBUG_TRACE-only copy-out of RLC_SPM_SAMPLE_CNT. When supported on the ASIC, this gives a
    // direct hardware-side sample count so debug runs can compare it against the number of
    // delivered SPM segments during stop-path investigation.
    uint32_t sample_count{0};
    uint32_t reserved{0};
};
