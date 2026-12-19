// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "registry.h"
#include "internal.hpp"

#include <inttypes.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <iterator>
#include <limits>
#include <thread>
#include <utility>

namespace rocprofiler::codeobj
{
namespace
{
class retry_policy
{
public:
    bool wait(bool sequence_is_odd)
    {
        ++attempts_;
        if(std::chrono::steady_clock::now() - start_ >= std::chrono::milliseconds{1000})
            return false;
        if(sequence_is_odd && attempts_ > 16)
        {
            const unsigned shift = std::min(attempts_ - 17, 4u);
            std::this_thread::sleep_for(std::chrono::microseconds{10 * (1ull << shift)});
        }
        else
            std::this_thread::yield();
        return true;
    }

private:
    unsigned                              attempts_ = 0;
    std::chrono::steady_clock::time_point start_    = std::chrono::steady_clock::now();
};

bool
read_seq(const target_memory& memory, uint64_t address, uint64_t& seq)
{
    return memory.read(address + offsetof(amd_code_object_registry_v1, seq), &seq, sizeof(seq));
}

enum class uri_result
{
    ok,
    error,
    cap_exceeded
};

uri_result
read_uri(const target_memory& memory,
         uint64_t             address,
         std::string&         output,
         uint64_t&            snapshot_bytes)
{
    uint64_t current = address;
    while(output.size() < max_uri_size)
    {
        const uint64_t page_remaining = 4096 - (current & 0xfff);
        const size_t   chunk          = static_cast<size_t>(
            std::min({uint64_t{256}, page_remaining, uint64_t{max_uri_size - output.size()}}));
        char buffer[256] = {};
        if(!memory.read(current, buffer, chunk)) return uri_result::error;
        const void*  nul    = std::memchr(buffer, '\0', chunk);
        const auto*  end    = static_cast<const char*>(nul);
        const size_t amount = nul != nullptr ? static_cast<size_t>(end - buffer) + 1 : chunk;
        if(snapshot_bytes > max_snapshot_uri_bytes ||
           amount > max_snapshot_uri_bytes - snapshot_bytes)
            return uri_result::cap_exceeded;
        snapshot_bytes += amount;
        if(nul != nullptr)
        {
            output.append(buffer, static_cast<size_t>(end - buffer));
            return uri_result::ok;
        }
        output.append(buffer, chunk);
        if(current > std::numeric_limits<uint64_t>::max() - chunk)
        {
            errno = EOVERFLOW;
            return uri_result::error;
        }
        current += chunk;
    }
    errno = EOVERFLOW;
    return uri_result::error;
}

owned_record
convert_entry(const amd_code_object_registry_entry_v1& entry, std::string uri)
{
    owned_record record;
    record.fields.size          = RCOT_CODE_OBJECT_V1_SIZE;
    record.fields.load_id       = entry.load_id;
    record.fields.executable    = entry.executable;
    record.fields.load_base     = entry.load_base;
    record.fields.load_size     = entry.load_size;
    record.fields.load_delta    = entry.load_delta;
    record.fields.elf_addr      = entry.elf_addr;
    record.fields.elf_size      = entry.elf_size;
    record.fields.hash          = entry.hash;
    record.fields.gpu_id        = entry.gpu_id;
    record.fields.context       = entry.context;
    record.fields.flags         = entry.flags;
    record.fields.file_dev      = entry.file_dev;
    record.fields.file_inode    = entry.file_inode;
    record.fields.file_mtime_ns = entry.file_mtime_ns;
    record.fields.marks         = RCOT_MARK_STATE;
    record.fields.reserved      = 0;
    record.uri                  = std::move(uri);
    return record;
}

bool
valid_layout(const amd_code_object_registry_v1& header)
{
    if(header.magic != AMD_CODE_OBJECT_REGISTRY_MAGIC ||
       header.version != AMD_CODE_OBJECT_REGISTRY_VERSION ||
       header.entry_size < sizeof(amd_code_object_registry_entry_v1) ||
       header.count > header.capacity || header.count > max_registry_entries ||
       (header.count != 0 && header.entries == 0))
        return false;
    return header.count <= max_registry_bytes / static_cast<uint64_t>(header.entry_size);
}
}  // namespace

int
read_registry(const target_memory&       memory,
              uint64_t                   address,
              std::vector<owned_record>& output,
              uint64_t&                  snapshot_uri_bytes)
{
    if(address > std::numeric_limits<uint64_t>::max() - sizeof(amd_code_object_registry_v1))
        return fail(
            RCOT_ERROR, "invalid registry address 0x%" PRIx64 " for pid %d", address, memory.pid());
    constexpr size_t uri_chunk = 256;
    constexpr size_t max_batch = 1024;
    auto             entries   = std::vector<uint8_t>{};
    auto             records   = std::vector<owned_record>{};
    auto             buffers   = std::vector<char>{};
    auto             regions   = std::vector<memory_region>{};
    retry_policy     retry;
    while(true)
    {
        uint64_t initial_seq = 0;
        if(!read_seq(memory, address, initial_seq))
        {
            char      text[256];
            const int error = errno;
            return fail(RCOT_ERROR,
                        "cannot read registry sequence at 0x%" PRIx64 " for pid %d: %s",
                        address + offsetof(amd_code_object_registry_v1, seq),
                        memory.pid(),
                        errno_text(error, text, sizeof(text)));
        }
        if((initial_seq & 1) != 0)
        {
            if(!retry.wait(true)) break;
            continue;
        }

        amd_code_object_registry_v1 header = {};
        if(!memory.read(address, &header, sizeof(header)))
        {
            char      text[256];
            const int error = errno;
            return fail(RCOT_ERROR,
                        "cannot read registry header at 0x%" PRIx64 " for pid %d: %s",
                        address,
                        memory.pid(),
                        errno_text(error, text, sizeof(text)));
        }
        if(header.seq != initial_seq)
        {
            if(!retry.wait((header.seq & 1) != 0)) break;
            continue;
        }
        uint64_t   observed_seq        = initial_seq;
        const auto changed_during_copy = [&]() {
            return header.count >= 64 && read_seq(memory, address, observed_seq) &&
                   observed_seq != initial_seq;
        };

        const bool layout_ok        = valid_layout(header);
        bool       attempt_changed  = false;
        int        copy_error       = 0;
        uint64_t   error_address    = 0;
        uint64_t   attempt_uri_size = snapshot_uri_bytes;
        bool       uri_cap_exceeded = false;
        records.clear();

        if(layout_ok && header.count != 0)
        {
            const size_t bytes = static_cast<size_t>(header.count * header.entry_size);
            entries.resize(bytes);
            if(!memory.read(header.entries, entries.data(), entries.size()))
            {
                copy_error    = errno;
                error_address = header.entries;
            }
            else if(changed_during_copy())
                attempt_changed = true;
        }

        if(copy_error == 0 && layout_ok && !attempt_changed)
        {
            records.reserve(static_cast<size_t>(header.count));
            for(uint64_t base = 0; base < header.count && copy_error == 0 && !uri_cap_exceeded;
                base += max_batch)
            {
                const size_t batch =
                    static_cast<size_t>(std::min<uint64_t>(max_batch, header.count - base));
                buffers.resize(batch * uri_chunk);
                regions.resize(batch);
                for(size_t i = 0; i < batch; ++i)
                {
                    uint64_t uri = 0;
                    std::memcpy(&uri,
                                entries.data() + (base + i) * header.entry_size +
                                    offsetof(amd_code_object_registry_entry_v1, uri),
                                sizeof(uri));
                    regions[i] = {uri,
                                  buffers.data() + i * uri_chunk,
                                  std::min(uri_chunk, 4096 - (uri & 0xfff))};
                }
                const bool batch_read = memory.readv(regions.data(), regions.size());
                if(changed_during_copy())
                {
                    attempt_changed = true;
                    break;
                }
                for(size_t i = 0; i < batch; ++i)
                {
                    amd_code_object_registry_entry_v1 entry = {};
                    std::memcpy(
                        &entry, entries.data() + (base + i) * header.entry_size, sizeof(entry));
                    const auto*  buffer = buffers.data() + i * uri_chunk;
                    const size_t chunk  = regions[i].size;
                    const void*  nul    = batch_read ? std::memchr(buffer, '\0', chunk) : nullptr;
                    std::string  uri;
                    uri_result   uri_status = uri_result::ok;
                    size_t       amount     = 0;
                    if(nul != nullptr)
                    {
                        amount = static_cast<size_t>(static_cast<const char*>(nul) - buffer) + 1;
                        uri.assign(buffer, amount - 1);
                    }
                    else if(batch_read)
                    {
                        amount = chunk;
                        uri.assign(buffer, chunk);
                    }
                    if(amount != 0)
                    {
                        if(attempt_uri_size > max_snapshot_uri_bytes ||
                           amount > max_snapshot_uri_bytes - attempt_uri_size)
                            uri_status = uri_result::cap_exceeded;
                        else
                            attempt_uri_size += amount;
                    }
                    if(uri_status == uri_result::ok && nul == nullptr)
                        uri_status = read_uri(memory,
                                              batch_read ? entry.uri + chunk : entry.uri,
                                              uri,
                                              attempt_uri_size);

                    if(uri_status == uri_result::cap_exceeded)
                    {
                        uri_cap_exceeded = true;
                        error_address    = entry.uri;
                        break;
                    }
                    if(uri_status == uri_result::error)
                    {
                        copy_error    = errno;
                        error_address = entry.uri;
                        break;
                    }
                    records.push_back(convert_entry(entry, std::move(uri)));
                }
            }
        }

        if(attempt_changed)
        {
            if(!retry.wait((observed_seq & 1) != 0)) break;
            continue;
        }
        uint64_t final_seq = 0;
        if(!read_seq(memory, address, final_seq))
        {
            char      text[256];
            const int error = errno;
            return fail(RCOT_ERROR,
                        "cannot re-read registry sequence at 0x%" PRIx64 " for pid %d: %s",
                        address + offsetof(amd_code_object_registry_v1, seq),
                        memory.pid(),
                        errno_text(error, text, sizeof(text)));
        }
        if(final_seq != initial_seq)
        {
            if(!retry.wait((final_seq & 1) != 0)) break;
            continue;
        }
        if(header.magic == 0 && header.version == 0 && header.entry_size == 0 && header.count == 0)
            return RCOT_NOT_FOUND;
        if(!layout_ok)
            return fail(RCOT_ERROR,
                        "invalid code-object registry at 0x%" PRIx64 " for pid %d: magic=0x%x "
                        "version=%u entry_size=%u count=%" PRIu64 " capacity=%" PRIu64,
                        address,
                        memory.pid(),
                        header.magic,
                        header.version,
                        header.entry_size,
                        header.count,
                        header.capacity);
        if(uri_cap_exceeded)
            return fail(RCOT_ERROR,
                        "code-object URI data at 0x%" PRIx64 " for pid %d exceeds the %llu "
                        "byte snapshot cap",
                        error_address,
                        memory.pid(),
                        static_cast<unsigned long long>(max_snapshot_uri_bytes));
        if(copy_error != 0)
        {
            char text[256];
            return fail(RCOT_ERROR,
                        "cannot copy registry data at 0x%" PRIx64 " for pid %d: %s",
                        error_address,
                        memory.pid(),
                        errno_text(copy_error, text, sizeof(text)));
        }
        snapshot_uri_bytes = attempt_uri_size;
        output.insert(output.end(),
                      std::make_move_iterator(records.begin()),
                      std::make_move_iterator(records.end()));
        return RCOT_OK;
    }

    return fail(RCOT_RETRY_LIMIT,
                "code-object registry at 0x%" PRIx64 " for pid %d did not reach a stable "
                "sequence within the retry budget",
                address,
                memory.pid());
}
}  // namespace rocprofiler::codeobj
