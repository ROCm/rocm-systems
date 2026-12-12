// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only helpers for SPM tests: PM4 stream parsing, SPM sample layout and
// encoding (the inverse of aqlprofile_spm_decode_stream_v1), and synthetic
// agent registration. None of these need a GPU.

#pragma once

#include "lib/aqlprofile/aqlprofile.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace spm_test
{
// ---------------------------------------------------------------------------------------------
// PM4 parsing
// ---------------------------------------------------------------------------------------------
enum class Pm4Kind
{
    set_uconfig_reg,  // reg = offset relative to the UCONFIG register space
    set_sh_reg,       // reg = offset relative to the persistent (SH) register space
    write_data_reg,   // reg = absolute memory-mapped register address
    copy_data_imm,    // immediate written to reg (absolute address); aux = COPY_DATA dst_sel
    marker,           // packet that writes no register (event, barrier, wait, nop, ...)
};

struct Pm4Entry
{
    Pm4Kind  kind   = Pm4Kind::marker;
    uint32_t opcode = 0;
    uint64_t reg    = 0;
    uint32_t value  = 0;
    uint32_t aux    = 0;
    uint32_t extra  = 0;  // COPY_DATA dword 5 (destination high / remote-mode bits)
    uint32_t packet = 0;  // index of the PM4 packet in the stream
};

// Parses a PM4 type-3 command stream. Throws std::runtime_error on a non type-3 header, an
// opcode the SPM/PMC command builders do not emit, or a packet running past the end.
std::vector<Pm4Entry>
parse_pm4(const uint32_t* dwords, size_t count);

// Raw dwords of the indirect buffer referenced by an AMD vendor AQL PM4-IB packet, as produced
// by aqlprofile_*_create_packets. The indirect buffer must be host memory.
std::vector<uint32_t>
aql_pm4_ib_dwords(const void* aql_packet);

// parse_pm4(aql_pm4_ib_dwords(aql_packet))
std::vector<Pm4Entry>
parse_aql_pm4_ib(const void* aql_packet);

// Data words of every multi-dword WRITE_DATA register packet (muxsel uploads), in stream order.
std::vector<std::vector<uint32_t>>
write_data_payloads(const std::vector<Pm4Entry>& entries);

std::string
to_string(const Pm4Entry& entry);

uint64_t
fnv1a(const uint32_t* dwords, size_t count);

// ---------------------------------------------------------------------------------------------
// SPM sample layout and encoding
// ---------------------------------------------------------------------------------------------
struct SpmLayout
{
    uint32_t              global_lines  = 0;
    uint32_t              se_lines      = 0;
    uint32_t              num_se        = 0;
    uint32_t              num_sa        = 0;
    uint32_t              num_wgp       = 0;
    uint32_t              num_xcc       = 0;
    size_t                num_events    = 0;
    size_t                segment_words = 0;  // 16-bit words per sample
    std::vector<uint16_t> counter_map;        // events, then SA/WGP expansion entries
};

// Reads the descriptor written by aqlprofile_spm_create_packets.
SpmLayout
read_layout(const aqlprofile_spm_buffer_desc_t& desc);

struct SpmSlot
{
    uint64_t event         = 0;   // index into the events given to create_packets
    int      shader_engine = -1;  // -1 for global; otherwise (wgp << 24) | (sa << 16) | se
    size_t   lo_word       = 0;   // 16-bit word index within one sample
    bool     is_32bit      = false;
};

// Every value position of one sample, in the order the decoder reports them.
std::vector<SpmSlot>
enumerate_slots(const SpmLayout& layout);

// Layout problems: positions outside the sample, overlapping the timestamp, or shared by two
// slots (including the high half of 32-bit values). Empty when the layout is consistent.
std::vector<std::string>
check_slot_layout(const SpmLayout& layout, const std::vector<SpmSlot>& slots);

// Builds samples in decoder format. values[s][k] is the value of slots[k] in sample s.
std::vector<uint16_t>
encode_samples(const SpmLayout&                          layout,
               const std::vector<SpmSlot>&               slots,
               const std::vector<uint64_t>&              timestamps,
               const std::vector<std::vector<uint64_t>>& values);

struct DecodedValue
{
    uint64_t timestamp     = 0;
    uint64_t value         = 0;
    uint64_t event         = 0;
    int      shader_engine = 0;

    bool operator==(const DecodedValue& rhs) const
    {
        return timestamp == rhs.timestamp && value == rhs.value && event == rhs.event &&
               shader_engine == rhs.shader_engine;
    }
};

// Decodes with the public aqlprofile_spm_decode_stream_v1 API.
hsa_status_t
decode_samples(const aqlprofile_spm_buffer_desc_t& desc,
               const std::vector<uint16_t>&        data,
               std::vector<DecodedValue>&          out);

// ---------------------------------------------------------------------------------------------
// Synthetic agents and SPM packet creation
// ---------------------------------------------------------------------------------------------
struct Topology
{
    const char* gfxip                = nullptr;
    uint32_t    xcc_num              = 1;
    uint32_t    se_num               = 4;  // total over all XCCs
    uint32_t    shader_arrays_per_se = 2;
    uint32_t    cu_num               = 64;
};

// Registers a synthetic agent. Uses a PCI domain/BDF that cannot exist so register offsets come
// from aqlprofile's built-in fallback tables and are identical on every machine.
aqlprofile_agent_handle_t
register_agent(const Topology& topology);

// Host-memory callbacks for aqlprofile_*_profile_t.
hsa_status_t
host_alloc(void** ptr, uint64_t size, aqlprofile_buffer_desc_flags_t flags, void* userdata);
void
host_free(void* ptr, void* userdata);
hsa_status_t
host_copy(void* dst, const void* src, size_t size, void* userdata);

// Owns the result of aqlprofile_spm_create_packets.
struct SpmPacketSet
{
    SpmPacketSet() = default;
    ~SpmPacketSet();
    SpmPacketSet(const SpmPacketSet&) = delete;
    SpmPacketSet& operator=(const SpmPacketSet&) = delete;

    hsa_status_t                 status = HSA_STATUS_ERROR;
    aqlprofile_handle_t          handle{};
    aqlprofile_spm_buffer_desc_t desc{};
    aqlprofile_spm_aql_packets_t packets{};
};

std::unique_ptr<SpmPacketSet>
create_spm_packets(aqlprofile_agent_handle_t                  agent,
                   const std::vector<aqlprofile_pmc_event_t>& events,
                   uint64_t                                   sample_interval,
                   uint64_t                                   buffer_bytes = 1u << 20);

// Sets an environment variable for the lifetime of the object and restores the old value.
class ScopedEnv
{
public:
    ScopedEnv(const char* name, const char* value);
    ~ScopedEnv();
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string                name_;
    std::optional<std::string> old_;
};
}  // namespace spm_test
