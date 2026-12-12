// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "spm_test_utils.hpp"

#include "lib/aqlprofile/core/amd_aql_pm4_ib_packet.h"
#include "lib/aqlprofile/core/pm4_factory.h"
#include "lib/aqlprofile/core/spm_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

namespace spm_test
{
namespace
{
// PM4 type-3 opcodes emitted by the gfx9/gfx12 command builders. The values are the same in
// linux/packets/soc15d.h, nvd.h and gfx_v12_1_pkt.h.
constexpr uint32_t op_nop             = 0x10;
constexpr uint32_t op_atomic_mem      = 0x1E;
constexpr uint32_t op_pred_exec       = 0x23;
constexpr uint32_t op_write_data      = 0x37;
constexpr uint32_t op_wait_reg_mem    = 0x3C;
constexpr uint32_t op_indirect_buffer = 0x3F;
constexpr uint32_t op_copy_data       = 0x40;
constexpr uint32_t op_event_write     = 0x46;
constexpr uint32_t op_acquire_mem     = 0x58;
constexpr uint32_t op_set_sh_reg      = 0x76;
constexpr uint32_t op_set_uconfig_reg = 0x79;

constexpr uint32_t copy_src_immediate    = 5;
constexpr uint32_t copy_dst_mmreg        = 0;
constexpr uint32_t copy_dst_perfcounters = 4;
constexpr uint32_t write_dst_mmreg       = 0;

constexpr size_t timestamp_words = 4;   // 64-bit timestamp at the start of every sample
constexpr size_t hi_half_offset  = 16;  // high 16 bits of a 32-bit value: next line, same lane

std::string
hex(uint64_t v)
{
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    return buf;
}

[[noreturn]] void
fail(const std::string& msg)
{
    throw std::runtime_error("spm_test: " + msg);
}
}  // namespace

std::vector<Pm4Entry>
parse_pm4(const uint32_t* dw, size_t count)
{
    std::vector<Pm4Entry> out;
    size_t                pos    = 0;
    uint32_t              packet = 0;
    while(pos < count)
    {
        // Type-3 header: bits 31:30 = 3, bits 29:16 = payload dwords - 1, bits 15:8 = opcode.
        // Each packet becomes one or more entries: one per register written, or a marker for
        // packets that only order or synchronize work.
        const uint32_t header = dw[pos];
        if((header >> 30) != 3) fail("non type-3 PM4 header at dword " + std::to_string(pos));

        const uint32_t opcode  = (header >> 8) & 0xFF;
        const uint32_t payload = (header >> 16) & 0x3FFF;  // payload dwords - 1
        // A NOP with count 0x3FFF (-1) is a header-only, single-dword filler
        const size_t len = (opcode == op_nop && payload == 0x3FFF) ? 1 : payload + 2;
        if(pos + len > count)
            fail("PM4 packet " + hex(opcode) + " at dword " + std::to_string(pos) +
                 " runs past the end of the stream");

        const uint32_t* p = dw + pos;
        auto emit = [&](Pm4Kind kind, uint64_t reg, uint32_t value, uint32_t aux, uint32_t extra) {
            out.push_back(Pm4Entry{kind, opcode, reg, value, aux, extra, packet});
        };

        switch(opcode)
        {
            case op_set_uconfig_reg:
            case op_set_sh_reg:
            {
                if(len < 3) fail("short SET_*_REG packet");
                const auto kind =
                    (opcode == op_set_uconfig_reg) ? Pm4Kind::set_uconfig_reg : Pm4Kind::set_sh_reg;
                const uint32_t offset = p[1] & 0xFFFF;
                for(size_t i = 2; i < len; ++i)
                    emit(kind, offset + (i - 2), p[i], 0, 0);
                break;
            }
            case op_write_data:
            {
                if(len < 5) fail("short WRITE_DATA packet");
                const uint32_t dst_sel = (p[1] >> 8) & 0xF;
                const bool     no_incr = ((p[1] >> 16) & 0x1) != 0;
                if(dst_sel != write_dst_mmreg)
                {
                    emit(Pm4Kind::marker, 0, 0, dst_sel, 0);
                    break;
                }
                const uint64_t reg = (uint64_t{p[3]} << 32) | p[2];
                for(size_t i = 4; i < len; ++i)
                    emit(Pm4Kind::write_data_reg, no_incr ? reg : reg + (i - 4), p[i], 0, 0);
                break;
            }
            case op_copy_data:
            {
                if(len != 6) fail("COPY_DATA packet must be 6 dwords");
                const uint32_t src_sel = p[1] & 0xF;
                const uint32_t dst_sel = (p[1] >> 8) & 0xF;
                if(src_sel == copy_src_immediate &&
                   (dst_sel == copy_dst_mmreg || dst_sel == copy_dst_perfcounters))
                    emit(Pm4Kind::copy_data_imm, p[4], p[2], dst_sel, p[5]);
                else
                    emit(Pm4Kind::marker, 0, 0, (src_sel << 8) | dst_sel, 0);
                break;
            }
            case op_nop:
            case op_atomic_mem:
            case op_pred_exec:
            case op_wait_reg_mem:
            case op_event_write:
            case op_acquire_mem: emit(Pm4Kind::marker, 0, 0, 0, 0); break;
            default:
                fail("unexpected PM4 opcode " + hex(opcode) + " at dword " + std::to_string(pos));
        }
        pos += len;
        ++packet;
    }
    return out;
}

std::vector<uint32_t>
aql_pm4_ib_dwords(const void* aql_packet)
{
    const auto* pkt = static_cast<const amd_aql_pm4_ib_packet_t*>(aql_packet);
    if(pkt->pm4_ib_format != AMD_AQL_PM4_IB_FORMAT) fail("not an AMD AQL PM4-IB packet");

    const uint32_t* ib = pkt->pm4_ib_command;
    if((ib[0] >> 30) != 3 || ((ib[0] >> 8) & 0xFF) != op_indirect_buffer)
        fail("AQL packet does not carry an INDIRECT_BUFFER command");

    const uint64_t addr  = (uint64_t{ib[2]} << 32) | (ib[1] & ~0x3u);
    const size_t   words = ib[3] & 0xFFFFF;
    if(addr == 0 || words == 0) fail("empty indirect buffer");

    const auto* data = reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(addr));
    return std::vector<uint32_t>(data, data + words);
}

std::vector<Pm4Entry>
parse_aql_pm4_ib(const void* aql_packet)
{
    const auto dwords = aql_pm4_ib_dwords(aql_packet);
    return parse_pm4(dwords.data(), dwords.size());
}

std::vector<std::vector<uint32_t>>
write_data_payloads(const std::vector<Pm4Entry>& entries)
{
    std::map<uint32_t, std::vector<uint32_t>> by_packet;
    for(const auto& e : entries)
        if(e.kind == Pm4Kind::write_data_reg) by_packet[e.packet].push_back(e.value);

    std::vector<std::vector<uint32_t>> out;
    for(auto& [packet, values] : by_packet)
        if(values.size() > 1) out.push_back(std::move(values));
    return out;
}

std::string
to_string(const Pm4Entry& e)
{
    const char* kind = "marker";
    switch(e.kind)
    {
        case Pm4Kind::set_uconfig_reg: kind = "set_uconfig_reg"; break;
        case Pm4Kind::set_sh_reg: kind = "set_sh_reg"; break;
        case Pm4Kind::write_data_reg: kind = "write_data_reg"; break;
        case Pm4Kind::copy_data_imm: kind = "copy_data_imm"; break;
        case Pm4Kind::marker: break;
    }
    return std::string{kind} + " op=" + hex(e.opcode) + " reg=" + hex(e.reg) +
           " value=" + hex(e.value) + " aux=" + hex(e.aux) + " extra=" + hex(e.extra);
}

uint64_t
fnv1a(const uint32_t* dwords, size_t count)
{
    uint64_t hash = 0xcbf29ce484222325ull;
    for(size_t i = 0; i < count; ++i)
        for(int b = 0; b < 4; ++b)
        {
            hash ^= (dwords[i] >> (8 * b)) & 0xFF;
            hash *= 0x100000001b3ull;
        }
    return hash;
}

SpmLayout
read_layout(const aqlprofile_spm_buffer_desc_t& desc)
{
    if(desc.data == nullptr || desc.size < sizeof(SpmBufferDesc)) fail("invalid SPM descriptor");
    const auto* d = static_cast<const SpmBufferDesc*>(desc.data);
    if(d->version != 1) fail("unsupported SPM descriptor version " + std::to_string(d->version));

    SpmLayout layout;
    layout.global_lines = d->global_num_line;
    layout.se_lines     = d->se_num_line;
    layout.num_se       = d->num_se;
    layout.num_sa       = d->num_sa;
    layout.num_wgp      = d->num_wgp;
    layout.num_xcc      = d->num_xcc;
    layout.num_events   = d->num_events;
    // One sample is the global segment followed by one segment per shader engine. Each "line"
    // is 16 16-bit words (32 bytes), so a sample is (global lines + SE lines * SEs) * 16 words.
    layout.segment_words = size_t{layout.global_lines + layout.se_lines * layout.num_se} * 16;

    // The counter map follows the descriptor: one 16-bit entry per requested event, then one
    // extra entry for every additional shader array / WGP copy of a per-SA or per-WGP event.
    const auto* map   = reinterpret_cast<const uint16_t*>(d + 1);
    size_t      total = layout.num_events;
    for(size_t i = 0; i < layout.num_events; ++i)
    {
        const uint16_t m         = map[i];
        const size_t   sa_count  = (m & SPM_COUNTER_MAP_SA_FLAG) ? layout.num_sa : 1;
        const size_t   wgp_count = (m & SPM_COUNTER_MAP_WGP_FLAG) ? layout.num_wgp : 1;
        if(!(m & SPM_COUNTER_MAP_GLOBAL_FLAG)) total += sa_count * wgp_count - 1;
    }
    if(total > SPM_COUNTER_MAP_CAPACITY) fail("counter map larger than the descriptor page");
    layout.counter_map.assign(map, map + total);
    return layout;
}

std::vector<SpmSlot>
enumerate_slots(const SpmLayout& layout)
{
    // A slot is the word where one counter instance's value lives in a sample. Global events
    // have one slot in the global segment. Per-SE events have one slot per SE at the same
    // index inside each SE segment, plus one slot per extra SA/WGP copy, whose index comes
    // from the expanded entries at the end of the counter map. The SE/SA/WGP of each copy is
    // packed as (wgp << 24) | (sa << 16) | se, the same value the decoder reports.
    std::vector<SpmSlot> slots;
    const size_t         se_base = size_t{layout.global_lines} * 16;
    const size_t         se_step = size_t{layout.se_lines} * 16;
    size_t               i_exp   = layout.num_events;

    for(size_t i = 0; i < layout.num_events; ++i)
    {
        const uint16_t m         = layout.counter_map.at(i);
        const bool     is_global = (m & SPM_COUNTER_MAP_GLOBAL_FLAG) != 0;
        const bool     is_32bit  = (m & SPM_COUNTER_MAP_32BIT_FLAG) != 0;
        const size_t   index     = m & SPM_COUNTER_MAP_INDEX_MASK;
        const size_t   sa_count  = (m & SPM_COUNTER_MAP_SA_FLAG) ? layout.num_sa : 1;
        const size_t   wgp_count = (m & SPM_COUNTER_MAP_WGP_FLAG) ? layout.num_wgp : 1;

        if(is_global)
        {
            slots.push_back({i, -1, index, is_32bit});
            continue;
        }

        for(size_t se = 0; se < layout.num_se; ++se)
        {
            slots.push_back({i, static_cast<int>(se), index + se_base + se_step * se, is_32bit});
            size_t e = i_exp;
            for(size_t sa = 0; sa < sa_count; ++sa)
                for(size_t wgp = 0; wgp < wgp_count; ++wgp)
                {
                    if(sa == 0 && wgp == 0) continue;
                    const size_t expanded = layout.counter_map.at(e++) & SPM_COUNTER_MAP_INDEX_MASK;
                    const int    packed   = static_cast<int>((wgp << 24) | (sa << 16) | se);
                    slots.push_back({i, packed, expanded + se_base + se_step * se, is_32bit});
                }
        }
        i_exp += sa_count * wgp_count - 1;
    }
    return slots;
}

std::vector<std::string>
check_slot_layout(const SpmLayout& layout, const std::vector<SpmSlot>& slots)
{
    std::vector<std::string> problems;
    std::map<size_t, size_t> owner;  // word -> slot index
    auto                     claim = [&](size_t word, size_t slot) {
        if(word >= layout.segment_words)
            problems.push_back("slot " + std::to_string(slot) + " word " + std::to_string(word) +
                               " is outside the " + std::to_string(layout.segment_words) +
                               "-word sample");
        else if(word < timestamp_words)
            problems.push_back("slot " + std::to_string(slot) + " word " + std::to_string(word) +
                               " overlaps the timestamp");
        else if(auto [it, inserted] = owner.emplace(word, slot); !inserted)
            problems.push_back("slots " + std::to_string(it->second) + " and " +
                               std::to_string(slot) + " share word " + std::to_string(word));
    };
    for(size_t k = 0; k < slots.size(); ++k)
    {
        claim(slots[k].lo_word, k);
        if(slots[k].is_32bit) claim(slots[k].lo_word + hi_half_offset, k);
    }
    return problems;
}

std::vector<uint16_t>
encode_samples(const SpmLayout&                          layout,
               const std::vector<SpmSlot>&               slots,
               const std::vector<uint64_t>&              timestamps,
               const std::vector<std::vector<uint64_t>>& values)
{
    if(values.size() != timestamps.size()) fail("one value row per timestamp expected");

    // Writes what the RLC would: per sample, a 64-bit timestamp in the first four words, then
    // each slot's value. A 32-bit value is split, low half at the slot and high half
    // hi_half_offset words later.
    std::vector<uint16_t> words(layout.segment_words * timestamps.size(), 0);
    for(size_t s = 0; s < timestamps.size(); ++s)
    {
        uint16_t* sample = words.data() + s * layout.segment_words;
        for(size_t w = 0; w < timestamp_words; ++w)
            sample[w] = static_cast<uint16_t>(timestamps[s] >> (16 * w));

        if(values[s].size() != slots.size()) fail("one value per slot expected");
        for(size_t k = 0; k < slots.size(); ++k)
        {
            const uint64_t v         = values[s][k];
            sample[slots[k].lo_word] = static_cast<uint16_t>(v);
            if(slots[k].is_32bit)
                sample[slots[k].lo_word + hi_half_offset] = static_cast<uint16_t>(v >> 16);
        }
    }
    return words;
}

namespace
{
void
collect_decoded(uint64_t timestamp, uint64_t value, uint64_t index, int shader_engine, void* ud)
{
    static_cast<std::vector<DecodedValue>*>(ud)->push_back(
        DecodedValue{timestamp, value, index, shader_engine});
}
}  // namespace

hsa_status_t
decode_samples(const aqlprofile_spm_buffer_desc_t& desc,
               const std::vector<uint16_t>&        data,
               std::vector<DecodedValue>&          out)
{
    return aqlprofile_spm_decode_stream_v1(desc,
                                           collect_decoded,
                                           const_cast<uint16_t*>(data.data()),
                                           data.size() * sizeof(uint16_t),
                                           &out);
}

aqlprofile_agent_handle_t
register_agent(const Topology& topology)
{
    aqlprofile_agent_info_v1_t info{};
    info.agent_gfxip          = topology.gfxip;
    info.xcc_num              = topology.xcc_num;
    info.se_num               = topology.se_num;
    info.shader_arrays_per_se = topology.shader_arrays_per_se;
    info.cu_num               = topology.cu_num;
    // No such PCI domain, so the built-in register offsets are used. The offset table is cached
    // per (domain, location), so each gfxip needs its own location.
    static std::map<std::string, uint32_t> locations;
    const auto it    = locations.emplace(topology.gfxip, 0xFF00 + locations.size()).first;
    info.domain      = 0xFFFF;
    info.location_id = it->second;
    return aql_profile::RegisterAgent(&info);
}

hsa_status_t
host_alloc(void** ptr, uint64_t size, aqlprofile_buffer_desc_flags_t, void*)
{
    if(ptr == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    if(size == 0)
    {
        *ptr = nullptr;
        return HSA_STATUS_SUCCESS;
    }
    const size_t rounded = (size + 4095) & ~size_t{4095};
    *ptr                 = std::aligned_alloc(4096, rounded);
    if(*ptr == nullptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    std::memset(*ptr, 0, rounded);
    return HSA_STATUS_SUCCESS;
}

void
host_free(void* ptr, void*)
{
    std::free(ptr);
}

hsa_status_t
host_copy(void* dst, const void* src, size_t size, void*)
{
    if(size == 0) return HSA_STATUS_SUCCESS;
    if(dst == nullptr || src == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    std::memcpy(dst, src, size);
    return HSA_STATUS_SUCCESS;
}

SpmPacketSet::~SpmPacketSet()
{
    if(status == HSA_STATUS_SUCCESS && handle.handle != 0) aqlprofile_spm_delete_packets(handle);
}

std::unique_ptr<SpmPacketSet>
create_spm_packets(aqlprofile_agent_handle_t                  agent,
                   const std::vector<aqlprofile_pmc_event_t>& events,
                   uint64_t                                   sample_interval,
                   uint64_t                                   buffer_bytes)
{
    aqlprofile_spm_parameter_t params[] = {
        {AQLPROFILE_SPM_PARAMETER_TYPE_SAMPLE_INTERVAL, sample_interval},
        {AQLPROFILE_SPM_PARAMETER_TYPE_BUFFER_SIZE, buffer_bytes},
    };

    aqlprofile_spm_profile_t profile{};
    profile.aql_agent       = agent;
    profile.events          = events.data();
    profile.event_count     = events.size();
    profile.parameters      = params;
    profile.parameter_count = sizeof(params) / sizeof(params[0]);
    profile.alloc_cb        = host_alloc;
    profile.dealloc_cb      = host_free;
    profile.memcpy_cb       = host_copy;
    profile.userdata        = nullptr;

    auto set = std::make_unique<SpmPacketSet>();
    set->status =
        aqlprofile_spm_create_packets(&set->handle, &set->desc, &set->packets, profile, 0);
    return set;
}

ScopedEnv::ScopedEnv(const char* name, const char* value)
: name_{name}
{
    if(const char* old = std::getenv(name)) old_ = old;
    ::setenv(name, value, 1);
}

ScopedEnv::~ScopedEnv()
{
    if(old_)
        ::setenv(name_.c_str(), old_->c_str(), 1);
    else
        ::unsetenv(name_.c_str());
}
}  // namespace spm_test
