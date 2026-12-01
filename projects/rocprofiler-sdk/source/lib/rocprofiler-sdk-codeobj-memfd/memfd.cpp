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
#include <poll.h>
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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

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

    pid_t                                        pid = -1;
    rocprofiler::codeobj::memfd::file_descriptor socket;
    std::array<uint8_t, 16>                      uuid              = {};
    phase                                        current_phase     = phase::begin;
    bool                                         poisoned          = false;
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
    const char* configured = ::getenv("ROCM_CODEOBJ_SOCKET_DIR");
    if(configured != nullptr && configured[0] != '\0') return configured;
    const char* runtime = ::getenv("XDG_RUNTIME_DIR");
    const char* base    = runtime != nullptr && runtime[0] != '\0' ? runtime : "/tmp";
    return std::string{base} + "/rocm-codeobj-v1-" + std::to_string(::getuid());
}

int
socket_error(int error)
{
    if(error == EACCES || error == EPERM || error == ELOOP || error == ENOTDIR)
        return RCMF_PERMISSION_DENIED;
    if(error == ENOENT || error == ECONNREFUSED) return RCMF_NOT_FOUND;
    return RCMF_ERROR;
}

int
connect_candidate(pid_t pid, const std::string& path, file_descriptor& output, bool& peer_mismatch)
{
    file_descriptor fd{::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0)};
    if(!fd.is_open()) return RCMF_ERROR;
    sockaddr_un address = {};
    address.sun_family  = AF_UNIX;
    if(path.size() >= sizeof(address.sun_path)) return RCMF_ERROR;
    std::memcpy(address.sun_path, path.c_str(), path.size() + 1);
    if(::connect(fd.get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
    {
        if(errno != EINPROGRESS && errno != EAGAIN && errno != EINTR) return socket_error(errno);
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds{5};
        while(true)
        {
            const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                limit - std::chrono::steady_clock::now());
            if(remaining.count() <= 0) return RCMF_TIMEOUT;
            pollfd    descriptor = {fd.get(), POLLOUT, 0};
            const int ready      = ::poll(&descriptor, 1, static_cast<int>(remaining.count()));
            if(ready < 0 && errno == EINTR) continue;
            if(ready < 0) return RCMF_ERROR;
            if(ready == 0) return RCMF_TIMEOUT;
            int       error = 0;
            socklen_t size  = sizeof(error);
            if(::getsockopt(fd.get(), SOL_SOCKET, SO_ERROR, &error, &size) != 0) return RCMF_ERROR;
            if(error != 0) return socket_error(error);
            break;
        }
    }
    ucred     peer = {};
    socklen_t size = sizeof(peer);
    if(::getsockopt(fd.get(), SOL_SOCKET, SO_PEERCRED, &peer, &size) != 0 || size != sizeof(peer) ||
       peer.pid != pid || peer.uid != ::getuid())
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
connect_publisher(pid_t pid, const std::array<uint8_t, 16>& pinned, rcmf_session_t* session)
{
    const std::string root = socket_root();
    file_descriptor root_fd{::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)};
    if(!root_fd.is_open()) return socket_error(errno);
    struct stat root_stat = {};
    if(::fstat(root_fd.get(), &root_stat) != 0) return RCMF_ERROR;
    if(!S_ISDIR(root_stat.st_mode) || root_stat.st_uid != ::getuid() ||
       (root_stat.st_mode & 07777) != 0700)
        return RCMF_PERMISSION_DENIED;
    const int root_number = root_fd.get();
    dir_ptr   directory{::fdopendir(root_number)};
    if(!directory) return socket_error(errno);
    (void) root_fd.release();

    std::vector<std::string> candidates;
    while(auto* entry = ::readdir(directory.get()))
    {
        const std::string name = entry->d_name;
        if(socket_name_matches(name, pid)) candidates.push_back(name);
        if(candidates.size() >= 4096) break;
    }
    std::sort(candidates.begin(), candidates.end());

    bool peer_mismatch = false;
    int  final_status  = RCMF_NOT_FOUND;
    for(const auto& name : candidates)
    {
        struct stat socket_stat = {};
        if(::fstatat(root_number, name.c_str(), &socket_stat, AT_SYMLINK_NOFOLLOW) != 0) continue;
        if(!S_ISSOCK(socket_stat.st_mode) || socket_stat.st_uid != ::getuid() ||
           (socket_stat.st_mode & 07777) != 0600)
        {
            final_status = RCMF_PERMISSION_DENIED;
            continue;
        }
        std::string path = root;
        path.append("/").append(name);
        file_descriptor socket;
        const int       status = connect_candidate(pid, path, socket, peer_mismatch);
        if(status != RCMF_OK)
        {
            if(status != RCMF_NOT_FOUND) final_status = status;
            continue;
        }
        wire_hello request = {};
        std::memcpy(&request.session_lo, pinned.data(), 8);
        std::memcpy(&request.session_hi, pinned.data() + 8, 8);
        request.version       = RCMF_WIRE_VERSION;
        const int send_status = send_hello(socket.get(), request, 5000);
        if(send_status != RCMF_OK)
        {
            final_status = send_status == RCMF_TIMEOUT ? RCMF_ERROR : send_status;
            continue;
        }
        received_message hello;
        const int        read_status = receive_message(socket.get(), 5000, hello);
        if(read_status != RCMF_OK)
        {
            final_status = read_status == RCMF_EOF ? RCMF_NOT_FOUND : RCMF_ERROR;
            continue;
        }
        if(hello.header.type != WIRE_HELLO || hello.header.sequence != 0 ||
           hello.payload.size() != sizeof(wire_hello))
        {
            final_status = RCMF_ERROR;
            continue;
        }
        wire_hello response = {};
        std::memcpy(&response, hello.payload.data(), sizeof(response));
        if(response.version != RCMF_WIRE_VERSION || response.flags != 0)
        {
            final_status = RCMF_ERROR;
            continue;
        }
        std::array<uint8_t, 16> actual = {};
        std::memcpy(actual.data(), &response.session_lo, 8);
        std::memcpy(actual.data() + 8, &response.session_hi, 8);
        if(actual == std::array<uint8_t, 16>{})
            return fail(RCMF_ERROR, "publisher sent a zero UUID");
        if(pinned != std::array<uint8_t, 16>{} && pinned != actual)
            return fail(RCMF_ERROR, "publisher session UUID changed across reconnect");
        session->pid    = pid;
        session->socket = std::move(socket);
        session->uuid   = actual;
        return RCMF_OK;
    }
    return peer_mismatch ? RCMF_PERMISSION_DENIED : final_status;
}

int
check_sequence(rcmf_session_t* session, uint64_t sequence)
{
    if(session->current_phase == rcmf_session_t::phase::snapshot)
    {
        if(sequence > session->watermark) return RCMF_ERROR;
    }
    else if(session->current_phase == rcmf_session_t::phase::live)
    {
        if(sequence <= session->last_sequence) return RCMF_ERROR;
        session->last_sequence = sequence;
    }
    else
        return RCMF_ERROR;
    return RCMF_OK;
}

void
fill_output(rcmf_session_t&      session,
            rcmf_object_t&       out,
            const stored_object& object,
            uint64_t             sequence,
            uint32_t             type)
{
    const auto& fields    = object.fields;
    out.size              = RCMF_OBJECT_V1_SIZE;
    out.type              = type;
    out.snapshot_complete = 0;
    out.sequence          = sequence;
    out.archive_gap_count = session.archive_gap_count;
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
    out.memfd             = object.memfd;
    out.reserved          = 0;
    session.uri           = object.uri;
    out.uri_size          = static_cast<uint32_t>(session.uri.size());
    out.uri               = session.uri.c_str();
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

int
protocol_fail(rcmf_session_t* session, const char* format, ...)
{
    session->poisoned = true;
    va_list args;
    va_start(args, format);
    (void) std::vsnprintf(last_error, sizeof(last_error), format, args);
    va_end(args);
    return RCMF_ERROR;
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

using namespace rocprofiler::codeobj::memfd;

extern "C" int
rcmf_open(pid_t pid, rcmf_session_t** out)
{
    clear_error();
    if(out == nullptr || pid <= 0)
        return fail(RCMF_INVALID_ARGUMENT, "rcmf_open requires a positive pid and output pointer");
    *out = nullptr;
    try
    {
        auto      session = std::make_unique<rcmf_session_t>();
        const int status  = connect_publisher(pid, {}, session.get());
        if(status == RCMF_OK) *out = session.release();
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
rcmf_reconnect(rcmf_session_t* session)
{
    clear_error();
    if(session == nullptr) return fail(RCMF_INVALID_ARGUMENT, "invalid RCMF session");
    session->socket.reset();
    session->current_phase     = rcmf_session_t::phase::begin;
    session->poisoned          = false;
    session->watermark         = 0;
    session->last_sequence     = 0;
    session->archive_gap_count = 0;
    session->uri.clear();
    try
    {
        const int status = connect_publisher(session->pid, session->uuid, session);
        if(status == RCMF_OK) return status;
        if(status == RCMF_NOT_FOUND)
            return fail(status, "no live RCMF publisher for pid %d", session->pid);
        if(status == RCMF_PERMISSION_DENIED)
            return fail(status,
                        "permission or peer mismatch reconnecting RCMF publisher for pid %d",
                        session->pid);
        if(status == RCMF_ERROR && last_error[0] == '\0')
            return fail(status, "failed to reconnect RCMF publisher for pid %d", session->pid);
        return status;
    } catch(const std::bad_alloc&)
    {
        return fail(
            RCMF_ERROR, "out of memory reconnecting RCMF publisher for pid %d", session->pid);
    } catch(...)
    {
        return fail(
            RCMF_ERROR, "unexpected failure reconnecting RCMF publisher for pid %d", session->pid);
    }
}

extern "C" int
rcmf_read(rcmf_session_t* session, rcmf_object_t* out, int timeout_ms)
{
    clear_error();
    if(session == nullptr || out == nullptr || timeout_ms < -1)
        return fail(RCMF_INVALID_ARGUMENT, "invalid RCMF session, output, or timeout");
    if(out->size < RCMF_OBJECT_V1_SIZE)
        return fail(RCMF_INVALID_ARGUMENT, "out->size is smaller than RCMF_OBJECT_V1_SIZE");
    if(!session->socket.is_open()) return fail(RCMF_ERROR, "RCMF session is not connected");
    if(session->poisoned) return fail(RCMF_ERROR, "RCMF session is poisoned by a protocol error");
    const auto start = std::chrono::steady_clock::now();
    try
    {
        while(true)
        {
            received_message message;
            const int        status = receive_message(
                session->socket.get(), remaining_timeout(start, timeout_ms), message);
            if(status == RCMF_ERROR)
            {
                session->poisoned = true;
                return status;
            }
            if(status == RCMF_EOF && session->current_phase != rcmf_session_t::phase::live)
                return protocol_fail(session, "publisher exited during snapshot");
            if(status != RCMF_OK) return status;
            if(message.header.type == WIRE_ERROR)
            {
                std::string text;
                text.assign(reinterpret_cast<const char*>(message.payload.data()),
                            message.payload.size());
                return protocol_fail(session, "publisher error: %s", text.c_str());
            }
            if(message.header.type == WIRE_SNAPSHOT_BEGIN)
            {
                wire_watermark begin = {};
                std::memcpy(&begin, message.payload.data(), sizeof(begin));
                if(session->current_phase != rcmf_session_t::phase::begin ||
                   message.header.sequence != begin.sequence)
                    return protocol_fail(session, "invalid SNAPSHOT_BEGIN watermark");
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
                   message.header.sequence != end.sequence || end.sequence != session->watermark ||
                   end.archive_gap_count != session->archive_gap_count)
                    return protocol_fail(session, "SNAPSHOT_END watermark or gap mismatch");
                session->last_sequence = end.sequence;
                session->current_phase = rcmf_session_t::phase::live;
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
            if(message.header.type == WIRE_UNLOAD &&
               session->current_phase != rcmf_session_t::phase::live)
                return protocol_fail(session, "UNLOAD arrived outside the live phase");
            if(check_sequence(session, message.header.sequence) != RCMF_OK)
                return protocol_fail(session, "non-monotonic or out-of-phase RCMF sequence");
            if(message.header.type == WIRE_GAP)
            {
                wire_gap gap = {};
                std::memcpy(&gap, message.payload.data(), sizeof(gap));
                const char* detail =
                    reinterpret_cast<const char*>(message.payload.data() + sizeof(gap));
                const size_t detail_size = message.payload.size() - sizeof(gap);
                if(gap.reserved != 0 || gap.kind < RCMF_GAP_ARCHIVE ||
                   gap.kind > RCMF_GAP_URI_OMITTED ||
                   (gap.kind != RCMF_GAP_DELIVERY && gap.archive_gap_count == 0) ||
                   std::find(detail, detail + detail_size, '\0') != detail + detail_size)
                    return protocol_fail(session, "invalid GAP event");
                if(gap.kind != RCMF_GAP_DELIVERY)
                    session->archive_gap_count = gap.archive_gap_count;
                session->uri.assign(detail, detail_size);
                rcmf_object_t result     = {};
                result.size              = RCMF_OBJECT_V1_SIZE;
                result.type              = RCMF_EVENT_GAP;
                result.sequence          = message.header.sequence;
                result.archive_gap_count = session->archive_gap_count;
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
                if(fields.load_id == 0 ||
                   fields.uri_size != message.payload.size() - sizeof(fields) ||
                   (fields.state != RCMF_STATE_LIVE && fields.state != RCMF_STATE_UNLOADED) ||
                   fields.elf_size > RCMF_MAX_ELF_SIZE || (fields.flags & ~0xfu) != 0 ||
                   ((fields.flags & RCMF_FLAG_URI_OMITTED) != 0 && fields.uri_size != 0))
                    return protocol_fail(session, "invalid OBJECT metadata or URI bounds");
                std::string uri;
                uri.assign(reinterpret_cast<const char*>(message.payload.data() + sizeof(fields)),
                           fields.uri_size);
                if(uri.find('\0') != std::string::npos)
                    return protocol_fail(session, "OBJECT URI contains a NUL byte");
                const auto     previous   = session->objects.find(fields.load_id);
                const bool     had_object = previous != session->objects.end();
                const uint32_t old_state  = had_object ? previous->second.fields.state : 0;
                if(had_object && old_state == RCMF_STATE_UNLOADED &&
                   fields.state == RCMF_STATE_LIVE)
                    return protocol_fail(session, "OBJECT transitioned UNLOADED to LIVE");
                const bool publisher_no_bytes = (fields.flags & RCMF_FLAG_NO_BYTES) != 0;
                bool       client_no_bytes    = false;
                int        fd                 = -1;
                if(publisher_no_bytes)
                {
                    if(verify_empty_blob(message.memfd.get()) != 1)
                        return protocol_fail(session, "NO_BYTES object has an invalid empty memfd");
                }
                else if(verify_blob(message.memfd.get(), fields.elf_size, fields.hash) != 1)
                    client_no_bytes = true;
                else
                {
                    fd                  = message.memfd.get();
                    const auto existing = session->blobs.find(fields.hash);
                    if(existing == session->blobs.end())
                        session->blobs.emplace(fields.hash, std::move(message.memfd));
                    else if(compare_blobs(
                                existing->second.get(), message.memfd.get(), fields.elf_size) != 1)
                        client_no_bytes = true;
                    else
                        fd = existing->second.get();
                }
                if(client_no_bytes)
                {
                    fields.flags |= RCMF_FLAG_NO_BYTES;
                    fd = -1;
                }
                stored_object updated{fields, uri, fd};
                if(had_object && fd == -1 && previous->second.memfd >= 0)
                {
                    updated.memfd = previous->second.memfd;
                    updated.fields.flags &= ~static_cast<uint32_t>(RCMF_FLAG_NO_BYTES);
                }
                const bool transition = had_object && old_state == RCMF_STATE_LIVE &&
                                        fields.state == RCMF_STATE_UNLOADED;
                const bool changed = !had_object || old_state != fields.state;
                session->objects.insert_or_assign(fields.load_id, std::move(updated));
                if(!changed) continue;
                const auto& object = session->objects.find(fields.load_id)->second;
                fill_output(*session,
                            *out,
                            object,
                            message.header.sequence,
                            transition ? RCMF_EVENT_UNLOAD : RCMF_EVENT_OBJECT);
                if(!transition && (client_no_bytes || publisher_no_bytes))
                    return fail(RCMF_NO_BYTES,
                                "code object bytes unavailable for load %llu",
                                static_cast<unsigned long long>(fields.load_id));
                return RCMF_OK;
            }
            if(message.header.type == WIRE_UNLOAD)
            {
                wire_unload unload = {};
                std::memcpy(&unload, message.payload.data(), sizeof(unload));
                const auto object = session->objects.find(unload.load_id);
                if(unload.load_id == 0 || object == session->objects.end())
                    return protocol_fail(session, "UNLOAD for unknown load id");
                if(object->second.fields.state == RCMF_STATE_UNLOADED) continue;
                object->second.fields.state     = RCMF_STATE_UNLOADED;
                object->second.fields.unload_ns = unload.unload_ns;
                fill_output(
                    *session, *out, object->second, message.header.sequence, RCMF_EVENT_UNLOAD);
                return RCMF_OK;
            }
            return protocol_fail(session, "unexpected RCMF message type");
        }
    } catch(const std::bad_alloc&)
    {
        return protocol_fail(session, "out of memory reading RCMF event");
    } catch(...)
    {
        return protocol_fail(session, "unexpected failure reading RCMF event");
    }
}

extern "C" void
rcmf_close(rcmf_session_t* session)
{
    clear_error();
    delete session;
}

extern "C" const char*
rcmf_last_error(void)
{
    return last_error;
}
