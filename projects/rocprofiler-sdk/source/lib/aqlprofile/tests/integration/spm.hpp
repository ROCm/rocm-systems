// MIT License
//
// Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include <hsa/hsa.h>

#include "agent.hpp"

class Queue;
class IWorkload;

struct SpmOptions
{
    uint16_t sample_interval = 0x8000;
    uint32_t sample_mode     = AQLPROFILE_SPM_PARAMETER_SAMPLE_MODE_SCLK;
    uint16_t timeout         = 100;
    bool     dump_segments   = false;
};

class SPMPacket
{
public:
    SPMPacket(AgentInfo&                      agent,
              const std::vector<std::string>& counters,
              const SpmOptions&               options);
    ~SPMPacket();

    SPMPacket(const SPMPacket&) = delete;
    SPMPacket& operator=(const SPMPacket&) = delete;

    std::map<std::string, int64_t> collect(Queue& queue, IWorkload& load);

    static hsa_status_t Alloc(void**                         ptr,
                              size_t                         size,
                              aqlprofile_buffer_desc_flags_t flags,
                              void*                          data);
    static void         Free(void* ptr, void* data);
    static hsa_status_t Copy(void* dst, const void* src, size_t size, void* data);

private:
    struct DecodeState
    {
        SPMPacket*                                  packet;
        size_t                                      callback_count;
        hsa_status_t                                status;
        std::vector<aqlprofile_spm_buffer_handle_t> callback_handles;
        std::vector<size_t>                         callback_sizes;
        std::vector<uint8_t>                        raw_data;
    };

    void        dump_first_segment() const;
    static void decode_callback(uint64_t timestamp,
                                uint64_t value,
                                uint64_t index,
                                int      shader_engine,
                                void*    userdata);
    static void data_callback(aqlprofile_spm_buffer_handle_t handle,
                              void*                          spm_data,
                              size_t                         size,
                              int                            flags,
                              void*                          userdata);

    void start();
    void stop();

    std::vector<aqlprofile_pmc_event_t> events_;
    std::vector<std::string>            event_names_;
    std::map<std::string, int64_t>      results_;

    aqlprofile_handle_t          handle_{0};
    aqlprofile_spm_aql_packets_t packets_{};
    aqlprofile_spm_buffer_desc_t desc_{};
    hsa_agent_t                  hsa_agent_{};
    SpmOptions                   options_{};
    DecodeState                  decode_state_{this, 0, HSA_STATUS_SUCCESS, {}, {}, {}};
};
