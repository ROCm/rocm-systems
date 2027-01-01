// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "lib/aqlprofile/aqlprofile.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace aqlprofile
{
namespace packet_dump
{
// Above AddressSanitizer's x86-64 shadow memory, which ends at 0x10007fff8000.
inline constexpr uintptr_t deterministic_address_base   = 0x200000000000;
inline constexpr uintptr_t deterministic_address_stride = 0x100000000;
inline constexpr uintptr_t userspace_address_limit      = 0x800000000000;

size_t
system_page_size();

std::vector<uintptr_t>
relocated_allocation_bases(uint64_t seed, size_t random_count);

uint64_t
relocation_seed();

enum class packet_allocation_role
{
    output,
    command,
    control,
};

struct packet_allocation
{
    packet_allocation_role         role{};
    size_t                         observed_call_index = 0;
    uintptr_t                      base                = 0;
    size_t                         size_bytes          = 0;
    aqlprofile_buffer_desc_flags_t flags{};
};

enum class packet_phase
{
    read,
    start,
    stop,
};

struct packet_memory_copy
{
    packet_phase phase{};
    size_t       observed_call_index = 0;
    size_t       allocation_index    = 0;
    size_t       offset_bytes        = 0;
    size_t       size_bytes          = 0;
};

struct packet_sample_coordinate
{
    std::string name{};
    uint32_t    position   = 0;
    uint32_t    id         = 0;
    uint64_t    extent     = 0;
    uint64_t    coordinate = 0;
};

struct packet_sample
{
    aqlprofile_pmc_event_t                event{};
    uint64_t                              counter_id          = 0;
    size_t                                callback_index      = 0;
    size_t                                output_offset_bytes = 0;
    std::vector<packet_sample_coordinate> coordinates{};
};

struct packet_dimension
{
    std::string name{};
    uint32_t    position = 0;
    uint32_t    id       = 0;
    uint64_t    extent   = 0;
};

struct pmc_packet_streams
{
    std::vector<uint8_t>            start{};
    std::vector<uint8_t>            read{};
    std::vector<uint8_t>            stop{};
    aqlprofile_pmc_aql_packets_t    aql{};
    uintptr_t                       command_base = 0;
    std::vector<packet_allocation>  allocations{};
    std::vector<packet_memory_copy> memory_copies{};
    std::vector<packet_sample>      samples{};
    std::vector<size_t>             unreported_output_offsets{};
};

using spm_decode_query_results = std::array<uint64_t, AQLPROFILE_SPM_DECODE_QUERY_LAST>;

struct spm_packet_streams
{
    std::vector<uint8_t>            start{};
    std::vector<uint8_t>            stop{};
    aqlprofile_spm_aql_packets_t    aql{};
    uintptr_t                       command_base = 0;
    std::vector<packet_allocation>  allocations{};
    std::vector<packet_memory_copy> memory_copies{};
    size_t                          descriptor_allocation_index = 0;
    size_t                          descriptor_offset_bytes     = 0;
    std::vector<uint8_t>            descriptor{};
    spm_decode_query_results        decode_queries{};
};

struct att_buffer_packet
{
    size_t                       allocation_index = 0;
    hsa_ext_amd_aql_pm4_packet_t aql{};
    std::vector<uint8_t>         stream{};
};

struct att_buffer_packet_call
{
    uint32_t shader_engine = 0;
    uint64_t capacity      = 0;
};

// One aqlprofile_att_get_buffer_packets call; allocation indices are into this record's list.
struct att_buffer_packets
{
    uint32_t                       shader_engine              = 0;
    uint64_t                       capacity                   = 0;
    hsa_status_t                   status                     = HSA_STATUS_SUCCESS;
    bool                           num_buffer_packets_written = false;
    bool                           header_written             = false;
    uint64_t                       header                     = 0;
    std::vector<packet_allocation> allocations{};
    att_buffer_packet              status_packet{};
    std::vector<att_buffer_packet> swap_packets{};
};

// One aqlprofile_att_codeobj_marker call.
struct att_codeobj_marker_packet
{
    std::vector<packet_allocation> allocations{};
    att_buffer_packet              packet{};
};

struct att_packet_streams
{
    std::vector<uint8_t>                 start{};
    std::vector<uint8_t>                 stop{};
    aqlprofile_att_control_aql_packets_t aql{};
    uintptr_t                            command_base = 0;
    std::vector<packet_allocation>       allocations{};
    std::vector<packet_memory_copy>      memory_copies{};
    std::vector<att_buffer_packets>      buffer_packets{};
};

enum class packet_callback
{
    allocate,
    copy,
    free,
};

// The call_index-th call of callback (0-based) returns status instead of running.
struct att_injected_failure
{
    packet_callback callback   = packet_callback::allocate;
    size_t          call_index = 0;
    hsa_status_t    status     = HSA_STATUS_ERROR_OUT_OF_RESOURCES;
};

// allocation indexes the successful allocations in call order; a failed allocation has none.
// bytes holds what aqlprofile asked a copy to write, whether or not the copy ran.
struct att_callback_event
{
    packet_callback                call = packet_callback::allocate;
    std::optional<size_t>          allocation{};
    uint64_t                       offset_bytes = 0;
    uint64_t                       size_bytes   = 0;
    aqlprofile_buffer_desc_flags_t flags{};
    hsa_status_t                   status = HSA_STATUS_SUCCESS;
    std::vector<uint8_t>           bytes{};
};

struct att_create_failure
{
    hsa_status_t                    status               = HSA_STATUS_SUCCESS;
    bool                            handle_written       = false;
    bool                            start_packet_written = false;
    bool                            stop_packet_written  = false;
    std::vector<att_callback_event> callbacks{};
};

struct packet_block
{
    hsa_ven_amd_aqlprofile_block_name_t id{};
    uint32_t                            instance_count = 0;
};

struct pm4_packet_range
{
    size_t   byte_offset = 0;
    size_t   byte_size   = 0;
    uint32_t opcode      = 0;
};

pmc_packet_streams
generate_pmc_packet_streams(aqlprofile_agent_handle_t     agent,
                            const aqlprofile_pmc_event_t& event,
                            uintptr_t                     allocation_base,
                            bool                          capture_samples = true);

pmc_packet_streams
generate_pmc_packet_streams(aqlprofile_agent_handle_t                  agent,
                            const std::vector<aqlprofile_pmc_event_t>& events,
                            uintptr_t                                  allocation_base,
                            bool                                       capture_samples = true);

spm_packet_streams
generate_spm_packet_streams(aqlprofile_agent_handle_t                      agent,
                            const std::vector<aqlprofile_pmc_event_t>&     events,
                            const std::vector<aqlprofile_spm_parameter_t>& parameters,
                            uintptr_t                                      allocation_base);

// Makes buffer_packet_calls with aqlprofile_att_get_buffer_packets, in order, before deleting
// the packets.
att_packet_streams
generate_att_packet_streams(aqlprofile_agent_handle_t                      agent,
                            const std::vector<aqlprofile_att_parameter_t>& parameters,
                            uintptr_t                                      allocation_base,
                            const std::vector<att_buffer_packet_call>& buffer_packet_calls = {});

att_codeobj_marker_packet
generate_att_codeobj_marker(const aqlprofile_att_codeobj_data_t& data, uintptr_t allocation_base);

// Throws if aqlprofile_att_create_packets succeeds or leaves an allocation unreleased.
att_create_failure
generate_att_create_failure(aqlprofile_agent_handle_t                      agent,
                            const std::vector<aqlprofile_att_parameter_t>& parameters,
                            uintptr_t                                      allocation_base,
                            const std::optional<att_injected_failure>&     injected_failure);

uint32_t
load_le_dword(const uint8_t* bytes);

uintptr_t
aql_ib_target(const hsa_ext_amd_aql_pm4_packet_t& packet);

void
expect_only_ib_target_moved(const hsa_ext_amd_aql_pm4_packet_t& baseline,
                            uintptr_t                           baseline_command_base,
                            const hsa_ext_amd_aql_pm4_packet_t& moved,
                            uintptr_t                           moved_command_base);

// Registers that together hold one address: lo holds bits 12-43, hi bits 44 and up.
struct base_register_pair
{
    uint32_t lo = 0;
    uint32_t hi = 0;
};

// Every address decoded from the baseline stream must point at the same offset of the same
// allocation in both runs, and every other dword must be unchanged. Returns the number of
// address fields.
size_t
expect_addresses_follow_allocations(const std::vector<uint8_t>&            baseline_stream,
                                    const std::vector<uint8_t>&            moved_stream,
                                    const std::vector<packet_allocation>&  baseline,
                                    const std::vector<packet_allocation>&  moved,
                                    const std::vector<base_register_pair>& base_registers = {});

std::vector<uint32_t>
normalize_pmc_read_addresses(const std::vector<uint8_t>& bytes);

std::vector<uintptr_t>
pmc_read_addresses(const std::vector<uint8_t>& bytes);

bool
operator==(const packet_allocation& lhs, const packet_allocation& rhs);

bool
operator==(const packet_memory_copy& lhs, const packet_memory_copy& rhs);

bool
same_sample_layout(const pmc_packet_streams& lhs, const pmc_packet_streams& rhs);

std::vector<pm4_packet_range>
split_pm4_stream(const std::vector<uint8_t>& bytes);

aqlprofile_agent_info_v2_t
packet_agent_info(const std::string& gfx);

aqlprofile_agent_handle_t
register_packet_agent(const std::string& gfx);

packet_block
query_block(aqlprofile_agent_handle_t agent, const std::string& block);

hsa_ven_amd_aqlprofile_block_name_t
resolve_block(aqlprofile_agent_handle_t agent, const std::string& block);

uint32_t
block_counter_count(aqlprofile_agent_handle_t agent, hsa_ven_amd_aqlprofile_block_name_t block);

std::vector<packet_dimension>
event_dimensions(aqlprofile_agent_handle_t agent, const aqlprofile_pmc_event_t& event);

uint32_t
block_instance_count(const std::vector<packet_dimension>& dimensions);

std::vector<aqlprofile_pmc_event_t>
all_instance_events(hsa_ven_amd_aqlprofile_block_name_t block,
                    uint32_t                            event_id,
                    uint32_t                            instance_count);

}  // namespace packet_dump
}  // namespace aqlprofile
