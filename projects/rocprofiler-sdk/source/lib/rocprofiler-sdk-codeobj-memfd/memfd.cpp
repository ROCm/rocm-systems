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

#include "internal.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

struct stored_object
{
    rocprofiler::codeobj::memfd::wire_object fields = {};
    std::string                              uri;
    int                                      memfd = -1;
};

struct rcmf_session_t
{
    enum class phase
    {
        begin,
        snapshot,
        live
    };

    rocprofiler::codeobj::memfd::file_descriptor socket;
    std::array<uint8_t, 16>                      uuid              = {};
    phase                                        current_phase     = phase::begin;
    uint64_t                                     watermark         = 0;
    uint64_t                                     last_sequence     = 0;
    uint64_t                                     archive_gap_count = 0;
    std::string                                  uri;
    std::unordered_map<uint64_t, rocprofiler::codeobj::memfd::file_descriptor> blobs;
    std::unordered_map<uint64_t, stored_object>                                objects;
};

namespace rocprofiler::codeobj::memfd
{
namespace
{
thread_local char last_error[2048] = {};

void
clear_error()
{
    last_error[0] = '\0';
}

enum class global_state : uint32_t
{
    loaded   = RCMF_STATE_LIVE,
    unloaded = RCMF_STATE_UNLOADED
};

std::mutex                                         global_mutex;
std::unordered_map<std::string, global_state>      global_loads;
std::unordered_map<pid_t, std::array<uint8_t, 16>> global_sessions;

std::array<uint8_t, 16>
pinned_session(pid_t pid)
{
    const std::lock_guard<std::mutex> lock{global_mutex};
    const auto                        it = global_sessions.find(pid);
    return it == global_sessions.end() ? std::array<uint8_t, 16>{} : it->second;
}

void
remember_session(pid_t pid, const std::array<uint8_t, 16>& uuid)
{
    const std::lock_guard<std::mutex> lock{global_mutex};
    global_sessions[pid] = uuid;
}

std::string
load_key(const std::array<uint8_t, 16>& uuid, uint64_t load_id)
{
    std::string key{reinterpret_cast<const char*>(uuid.data()), uuid.size()};
    key.append(reinterpret_cast<const char*>(&load_id), sizeof(load_id));
    return key;
}

uint32_t
global_status(const std::array<uint8_t, 16>& uuid, uint64_t load_id)
{
    const std::lock_guard<std::mutex> lock{global_mutex};
    const auto                        it = global_loads.find(load_key(uuid, load_id));
    return it == global_loads.end() ? 0 : static_cast<uint32_t>(it->second);
}

void
set_global_status(const std::array<uint8_t, 16>& uuid, uint64_t load_id, global_state state)
{
    const std::lock_guard<std::mutex> lock{global_mutex};
    global_loads[load_key(uuid, load_id)] = state;
}

struct dir_deleter
{
    void operator()(DIR* directory) const
    {
        if(directory != nullptr) (void) ::closedir(directory);
    }
};
using dir_ptr = std::unique_ptr<DIR, dir_deleter>;

std::string
socket_root()
{
    if(const char* configured = ::getenv("ROCM_CODEOBJ_SOCKET_DIR")) return configured;
    const char* runtime = ::getenv("XDG_RUNTIME_DIR");
    return std::string{runtime != nullptr ? runtime : "/tmp"} + "/rocm-codeobj-v1-" +
           std::to_string(::getuid());
}

int
connect_candidate(pid_t pid, const std::string& path, file_descriptor& output, bool& peer_mismatch)
{
    file_descriptor fd{::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)};
    if(!fd.is_open()) return RCMF_ERROR;
    sockaddr_un address = {};
    address.sun_family  = AF_UNIX;
    if(path.size() >= sizeof(address.sun_path)) return RCMF_ERROR;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    if(::connect(fd.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
        return errno == EACCES || errno == EPERM ? RCMF_PERMISSION_DENIED : RCMF_NOT_FOUND;
    ucred     peer = {};
    socklen_t size = sizeof(peer);
    if(::getsockopt(fd.get(), SOL_SOCKET, SO_PEERCRED, &peer, &size) != 0 || size != sizeof(peer) ||
       peer.pid != pid)
    {
        peer_mismatch = true;
        return RCMF_PERMISSION_DENIED;
    }
    output = std::move(fd);
    return RCMF_OK;
}

bool
socket_name_matches(const std::string& name, pid_t pid)
{
    if(name.compare(0, 4, "pid-") != 0) return false;
    const auto dash = name.find('-', 4);
    if(dash == std::string::npos || name.size() != dash + 38 ||
       name.compare(name.size() - 5, 5, ".sock") != 0)
        return false;
    int        candidate_pid = 0;
    const auto parsed        = std::from_chars(name.data() + 4, name.data() + dash, candidate_pid);
    if(parsed.ec != std::errc{} || parsed.ptr != name.data() + dash || candidate_pid != pid)
        return false;
    return std::all_of(name.data() + dash + 1, name.data() + dash + 33, [](char value) {
        return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
    });
}

int
open_session(pid_t pid, rcmf_session_t** out)
{
    const std::string root      = socket_root();
    struct stat       root_stat = {};
    if(::lstat(root.c_str(), &root_stat) != 0)
        return errno == EACCES || errno == EPERM ? RCMF_PERMISSION_DENIED : RCMF_NOT_FOUND;
    if(!S_ISDIR(root_stat.st_mode) || root_stat.st_uid != ::getuid() ||
       (root_stat.st_mode & 07777) != 0700)
        return RCMF_PERMISSION_DENIED;
    dir_ptr directory{::opendir(root.c_str())};
    if(!directory)
        return errno == EACCES || errno == EPERM ? RCMF_PERMISSION_DENIED : RCMF_NOT_FOUND;
    std::vector<std::string> candidates;
    while(auto* entry = ::readdir(directory.get()))
    {
        const std::string name = entry->d_name;
        if(socket_name_matches(name, pid)) candidates.emplace_back(root + "/" + name);
        if(candidates.size() >= 4096) break;
    }
    std::sort(candidates.begin(), candidates.end());

    bool peer_mismatch = false;
    int  final_status  = RCMF_NOT_FOUND;
    for(const auto& candidate : candidates)
    {
        struct stat socket_stat = {};
        if(::lstat(candidate.c_str(), &socket_stat) != 0) continue;
        if(!S_ISSOCK(socket_stat.st_mode) || socket_stat.st_uid != ::getuid() ||
           (socket_stat.st_mode & 07777) != 0600)
        {
            final_status = RCMF_PERMISSION_DENIED;
            continue;
        }
        file_descriptor socket;
        const int       status = connect_candidate(pid, candidate, socket, peer_mismatch);
        if(status == RCMF_NOT_FOUND) continue;
        if(status != RCMF_OK)
        {
            final_status = status;
            continue;
        }
        const auto pinned  = pinned_session(pid);
        wire_hello request = {};
        std::memcpy(&request.session_lo, pinned.data(), 8);
        std::memcpy(&request.session_hi, pinned.data() + 8, 8);
        request.version       = RCMF_WIRE_VERSION;
        const int send_status = send_hello(socket.get(), request, 5000);
        if(send_status != RCMF_OK) return send_status == RCMF_TIMEOUT ? RCMF_ERROR : send_status;
        received_message hello;
        const int        read_status = receive_message(socket.get(), 5000, hello);
        if(read_status == RCMF_EOF) return RCMF_NOT_FOUND;
        if(read_status != RCMF_OK) return read_status == RCMF_TIMEOUT ? RCMF_ERROR : read_status;
        if(hello.header.type != WIRE_HELLO || hello.header.sequence != 0 ||
           hello.payload.size() != sizeof(wire_hello))
            return fail(RCMF_ERROR, "publisher did not send a valid RCMF HELLO");
        wire_hello response = {};
        std::memcpy(&response, hello.payload.data(), sizeof(response));
        if(response.version != RCMF_WIRE_VERSION || response.flags != 0)
            return fail(RCMF_ERROR, "publisher returned an unsupported RCMF HELLO");
        std::array<uint8_t, 16> actual = {};
        std::memcpy(actual.data(), &response.session_lo, 8);
        std::memcpy(actual.data() + 8, &response.session_hi, 8);
        if(pinned != std::array<uint8_t, 16>{} && pinned != actual)
            return fail(RCMF_ERROR, "publisher session UUID changed across reconnect");
        auto session    = std::make_unique<rcmf_session_t>();
        session->socket = std::move(socket);
        session->uuid   = actual;
        remember_session(pid, actual);
        *out = session.release();
        return RCMF_OK;
    }
    return peer_mismatch ? RCMF_PERMISSION_DENIED : final_status;
}

int
check_sequence(rcmf_session_t* session, uint64_t sequence)
{
    if(session->current_phase == rcmf_session_t::phase::snapshot)
    {
        if(sequence > session->watermark)
            return fail(RCMF_ERROR, "snapshot event exceeds the watermark");
    }
    else if(session->current_phase == rcmf_session_t::phase::live)
    {
        if(sequence <= session->last_sequence)
            return fail(RCMF_ERROR, "non-monotonic live RCMF sequence");
        session->last_sequence = sequence;
    }
    else
        return fail(RCMF_ERROR, "event arrived before SNAPSHOT_BEGIN");
    return RCMF_OK;
}

void
fill_output(rcmf_session_t*    session,
            rcmf_object_t&     out,
            const wire_object& fields,
            int                memfd,
            const std::string& uri,
            uint64_t           sequence,
            uint32_t           type)
{
    out.size              = RCMF_OBJECT_V1_SIZE;
    out.type              = type;
    out.snapshot_complete = 0;
    out.sequence          = sequence;
    out.archive_gap_count = session->archive_gap_count;
    out.load_id           = fields.load_id;
    out.executable        = fields.executable;
    out.load_base         = fields.load_base;
    out.load_size         = fields.load_size;
    out.load_delta        = fields.load_delta;
    out.elf_size          = fields.elf_size;
    out.hash              = fields.hash;
    out.load_ns           = fields.load_ns;
    out.unload_ns         = fields.unload_ns;
    out.gpu_id            = fields.gpu_id;
    out.context           = fields.context;
    out.flags             = fields.flags;
    out.state             = fields.state;
    out.memfd             = memfd;
    session->uri          = uri;
    out.uri_size          = static_cast<uint32_t>(session->uri.size());
    out.uri               = session->uri.c_str();
}

int
remaining_timeout(std::chrono::steady_clock::time_point start, int timeout_ms)
{
    if(timeout_ms < 0) return -1;
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    return elapsed >= timeout_ms ? 0 : std::max(1, timeout_ms - static_cast<int>(elapsed));
}
}  // namespace

int
fail(int status, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    (void) std::vsnprintf(last_error, sizeof(last_error), format, args);
    va_end(args);
    return status;
}
}  // namespace rocprofiler::codeobj::memfd

using rocprofiler::codeobj::memfd::check_sequence;
using rocprofiler::codeobj::memfd::clear_error;
using rocprofiler::codeobj::memfd::compare_blobs;
using rocprofiler::codeobj::memfd::fail;
using rocprofiler::codeobj::memfd::fill_output;
using rocprofiler::codeobj::memfd::global_state;
using rocprofiler::codeobj::memfd::global_status;
using rocprofiler::codeobj::memfd::last_error;
using rocprofiler::codeobj::memfd::open_session;
using rocprofiler::codeobj::memfd::pinned_session;
using rocprofiler::codeobj::memfd::receive_message;
using rocprofiler::codeobj::memfd::received_message;
using rocprofiler::codeobj::memfd::remaining_timeout;
using rocprofiler::codeobj::memfd::remember_session;
using rocprofiler::codeobj::memfd::send_hello;
using rocprofiler::codeobj::memfd::set_global_status;
using rocprofiler::codeobj::memfd::verify_blob;
using rocprofiler::codeobj::memfd::verify_empty_blob;
using rocprofiler::codeobj::memfd::WIRE_ERROR;
using rocprofiler::codeobj::memfd::wire_gap;
using rocprofiler::codeobj::memfd::WIRE_GAP;
using rocprofiler::codeobj::memfd::wire_object;
using rocprofiler::codeobj::memfd::WIRE_OBJECT;
using rocprofiler::codeobj::memfd::WIRE_SNAPSHOT_BEGIN;
using rocprofiler::codeobj::memfd::WIRE_SNAPSHOT_END;
using rocprofiler::codeobj::memfd::wire_unload;
using rocprofiler::codeobj::memfd::WIRE_UNLOAD;
using rocprofiler::codeobj::memfd::wire_watermark;

extern "C" int
rcmf_open(pid_t pid, rcmf_session_t** out)
{
    clear_error();
    if(out == nullptr || pid <= 0)
        return fail(RCMF_INVALID_ARGUMENT, "rcmf_open requires a positive pid and output pointer");
    *out = nullptr;
    try
    {
        const int status = open_session(pid, out);
        if(status == RCMF_NOT_FOUND) return fail(status, "no live RCMF publisher for pid %d", pid);
        if(status == RCMF_PERMISSION_DENIED)
            return fail(
                status, "permission or peer mismatch opening RCMF publisher for pid %d", pid);
        if(status == RCMF_ERROR && last_error[0] == '\0')
            return fail(status, "failed to open RCMF publisher for pid %d", pid);
        return status;
    } catch(const std::bad_alloc&)
    {
        return fail(RCMF_ERROR, "out of memory opening RCMF publisher for pid %d", pid);
    } catch(...)
    {
        return fail(RCMF_ERROR, "unexpected failure opening RCMF publisher for pid %d", pid);
    }
}

extern "C" int
rcmf_read(rcmf_session_t* session, rcmf_object_t* out, int timeout_ms)
{
    clear_error();
    if(session == nullptr || out == nullptr || timeout_ms < -1)
        return fail(RCMF_INVALID_ARGUMENT, "invalid RCMF session, output, or timeout");
    if(out->size != RCMF_OBJECT_V1_SIZE)
        return fail(RCMF_INVALID_ARGUMENT, "out->size must be RCMF_OBJECT_V1_SIZE");
    const auto start = std::chrono::steady_clock::now();
    try
    {
        while(true)
        {
            received_message message;
            const int        status = receive_message(
                session->socket.get(), remaining_timeout(start, timeout_ms), message);
            if(status == RCMF_EOF && session->current_phase != rcmf_session_t::phase::live)
                return fail(RCMF_ERROR, "publisher exited during snapshot");
            if(status != RCMF_OK) return status;
            if(message.header.type == WIRE_ERROR)
            {
                std::string text;
                text.assign(reinterpret_cast<const char*>(message.payload.data()),
                            message.payload.size());
                return fail(RCMF_ERROR, "publisher error: %s", text.c_str());
            }
            if(message.header.type == WIRE_SNAPSHOT_BEGIN)
            {
                wire_watermark begin = {};
                std::memcpy(&begin, message.payload.data(), sizeof(begin));
                if(session->current_phase != rcmf_session_t::phase::begin ||
                   message.header.sequence != begin.sequence)
                    return fail(RCMF_ERROR, "invalid SNAPSHOT_BEGIN watermark");
                session->watermark         = begin.sequence;
                session->archive_gap_count = begin.archive_gap_count;
                session->current_phase     = rcmf_session_t::phase::snapshot;
                continue;
            }
            if(message.header.type == WIRE_SNAPSHOT_END)
            {
                wire_watermark end = {};
                std::memcpy(&end, message.payload.data(), sizeof(end));
                if(session->current_phase != rcmf_session_t::phase::snapshot ||
                   message.header.sequence != end.sequence || end.sequence != session->watermark)
                    return fail(RCMF_ERROR, "SNAPSHOT_END watermark mismatch");
                session->last_sequence     = end.sequence;
                session->archive_gap_count = end.archive_gap_count;
                session->current_phase     = rcmf_session_t::phase::live;
                session->uri.clear();
                rcmf_object_t result     = {};
                result.size              = RCMF_OBJECT_V1_SIZE;
                result.type              = RCMF_EVENT_SNAPSHOT_END;
                result.snapshot_complete = end.archive_gap_count == 0 ? 1u : 0u;
                result.sequence          = end.sequence;
                result.archive_gap_count = end.archive_gap_count;
                result.memfd             = -1;
                result.uri               = session->uri.c_str();
                *out                     = result;
                return RCMF_OK;
            }
            const int sequence_status = check_sequence(session, message.header.sequence);
            if(sequence_status != RCMF_OK) return sequence_status;
            if(message.header.type == WIRE_GAP)
            {
                wire_gap gap = {};
                std::memcpy(&gap, message.payload.data(), sizeof(gap));
                if(session->current_phase == rcmf_session_t::phase::begin ||
                   gap.archive_gap_count == 0 || gap.reserved != 0 ||
                   gap.kind < RCMF_WIRE_GAP_ARCHIVE || gap.kind > RCMF_WIRE_GAP_URI)
                    return fail(RCMF_ERROR, "invalid GAP event");
                session->archive_gap_count = gap.archive_gap_count;
                session->uri.assign(
                    reinterpret_cast<const char*>(message.payload.data() + sizeof(gap)),
                    message.payload.size() - sizeof(gap));
                rcmf_object_t result     = {};
                result.size              = RCMF_OBJECT_V1_SIZE;
                result.type              = RCMF_EVENT_GAP;
                result.sequence          = message.header.sequence;
                result.archive_gap_count = gap.archive_gap_count;
                result.state             = gap.kind;
                result.memfd             = -1;
                result.uri_size          = static_cast<uint32_t>(session->uri.size());
                result.uri               = session->uri.c_str();
                *out                     = result;
                return RCMF_OK;
            }

            if(message.header.type == WIRE_OBJECT)
            {
                wire_object fields = {};
                std::memcpy(&fields, message.payload.data(), sizeof(fields));
                if(fields.uri_size != message.payload.size() - sizeof(fields) ||
                   (fields.state != RCMF_STATE_LIVE && fields.state != RCMF_STATE_UNLOADED) ||
                   fields.elf_size > RCMF_MAX_ELF_SIZE || (fields.flags & ~0xfu) != 0 ||
                   ((fields.flags & RCMF_FLAG_URI_OMITTED) != 0 && fields.uri_size != 0))
                    return fail(RCMF_ERROR, "invalid OBJECT metadata or URI bounds");
                std::string uri;
                uri.assign(reinterpret_cast<const char*>(message.payload.data() + sizeof(fields)),
                           fields.uri_size);
                if(uri.find('\0') != std::string::npos)
                    return fail(RCMF_ERROR, "OBJECT URI contains a NUL byte");
                rcmf_object_t result = {};
                fill_output(
                    session, result, fields, -1, uri, message.header.sequence, RCMF_EVENT_OBJECT);
                if(global_status(session->uuid, fields.load_id) != 0) continue;
                if((fields.flags & RCMF_FLAG_NO_BYTES) != 0)
                {
                    if(verify_empty_blob(message.memfd.get()) != 1)
                        return fail(RCMF_ERROR, "NO_BYTES object has an invalid empty memfd");
                    set_global_status(session->uuid,
                                      fields.load_id,
                                      fields.state == RCMF_STATE_UNLOADED ? global_state::unloaded
                                                                          : global_state::loaded);
                    session->objects[fields.load_id] = stored_object{fields, uri, -1};
                    *out                             = result;
                    return fail(RCMF_NO_BYTES, "publisher retained metadata without bytes");
                }
                if(verify_blob(message.memfd.get(), fields.elf_size, fields.hash) != 1)
                {
                    *out = result;
                    return fail(RCMF_NO_BYTES,
                                "ELF size, seal, or hash mismatch for load %llu",
                                static_cast<unsigned long long>(fields.load_id));
                }
                int        fd       = message.memfd.get();
                const auto existing = session->blobs.find(fields.hash);
                if(existing == session->blobs.end())
                    session->blobs.emplace(fields.hash, message.memfd.release());
                else
                {
                    if(compare_blobs(
                           existing->second.get(), message.memfd.get(), fields.elf_size) != 1)
                    {
                        *out = result;
                        return fail(RCMF_NO_BYTES,
                                    "hash collision for load %llu",
                                    static_cast<unsigned long long>(fields.load_id));
                    }
                    fd = existing->second.get();
                }
                set_global_status(session->uuid,
                                  fields.load_id,
                                  fields.state == RCMF_STATE_UNLOADED ? global_state::unloaded
                                                                      : global_state::loaded);
                session->objects[fields.load_id] = stored_object{fields, uri, fd};
                fill_output(
                    session, result, fields, fd, uri, message.header.sequence, RCMF_EVENT_OBJECT);
                *out = result;
                return RCMF_OK;
            }
            if(message.header.type == WIRE_UNLOAD)
            {
                wire_unload unload = {};
                std::memcpy(&unload, message.payload.data(), sizeof(unload));
                const uint32_t state = global_status(session->uuid, unload.load_id);
                if(state == 0) return fail(RCMF_ERROR, "UNLOAD for unknown load id");
                if(state == RCMF_STATE_UNLOADED) continue;
                set_global_status(session->uuid, unload.load_id, global_state::unloaded);
                const auto object = session->objects.find(unload.load_id);
                if(object == session->objects.end()) continue;
                object->second.fields.state     = RCMF_STATE_UNLOADED;
                object->second.fields.unload_ns = unload.unload_ns;
                rcmf_object_t result            = {};
                fill_output(session,
                            result,
                            object->second.fields,
                            object->second.memfd,
                            object->second.uri,
                            message.header.sequence,
                            RCMF_EVENT_UNLOAD);
                *out = result;
                return RCMF_OK;
            }
            return fail(RCMF_ERROR, "unexpected RCMF message type");
        }
    } catch(const std::bad_alloc&)
    {
        return fail(RCMF_ERROR, "out of memory reading RCMF event");
    } catch(...)
    {
        return fail(RCMF_ERROR, "unexpected failure reading RCMF event");
    }
}

extern "C" void
rcmf_close(rcmf_session_t* session)
{
    delete session;
}

extern "C" const char*
rcmf_last_error(void)
{
    return last_error;
}
