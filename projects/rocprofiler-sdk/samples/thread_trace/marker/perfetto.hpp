// SPDX-License-Identifier: MIT
// Minimal writer for the Perfetto protobuf trace format (.pftrace).
//
// Encodes only what marker-trace needs: track descriptors (processes, threads,
// named child tracks) and track events (slice begin/end, instants) with
// interned names and simple debug annotations. Field numbers follow
// perfetto/protos/perfetto/trace/{trace_packet,track_event/*}.proto.
//
// Timestamps are CLOCK_BOOTTIME nanoseconds, the trace's default clock and the
// clock of rocprofiler-sdk timestamps.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace marker_trace::perfetto
{
/// Builds one protobuf message.
class Message
{
public:
    void varint(uint32_t field, uint64_t value)
    {
        raw((uint64_t{field} << 3) | 0);
        raw(value);
    }
    void bytes(uint32_t field, std::string_view value)
    {
        raw((uint64_t{field} << 3) | 2);
        raw(value.size());
        data.append(value);
    }
    void fixed64(uint32_t field, uint64_t value)
    {
        raw((uint64_t{field} << 3) | 1);
        for(int i = 0; i < 8; ++i)
            data.push_back(static_cast<char>(value >> (8 * i)));
    }
    void               message(uint32_t field, const Message& value) { bytes(field, value.data); }
    const std::string& str() const { return data; }

private:
    void raw(uint64_t value)
    {
        do
        {
            uint8_t byte = value & 0x7F;
            value >>= 7;
            data.push_back(static_cast<char>(value ? byte | 0x80 : byte));
        } while(value);
    }

    std::string data;
};

struct Annotation
{
    std::string name;
    bool        is_string = false;
    uint64_t    number    = 0;
    std::string text;

    static Annotation uint(std::string name, uint64_t value)
    {
        return {std::move(name), false, value, {}};
    }
    static Annotation string(std::string name, std::string value)
    {
        return {std::move(name), true, 0, std::move(value)};
    }
};

class Writer
{
public:
    explicit Writer(const std::string& path)
    : file(std::fopen(path.c_str(), "wb"), &std::fclose)
    {
        if(!file) throw std::runtime_error("cannot create " + path);
        // Interned names are valid from here on.
        Message packet;
        packet.varint(TrustedSequenceId, Sequence);
        packet.varint(SequenceFlags, SeqIncrementalStateCleared);
        write(packet);
    }
    void finish()
    {
        if(std::fclose(file.release()) != 0)
            throw std::runtime_error("cannot flush the Perfetto trace");
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    uint64_t process(uint64_t pid, std::string_view name)
    {
        Message process;
        process.varint(1, pid);  // pid
        process.bytes(6, name);  // process_name
        Message        track;
        const uint64_t uuid = next_uuid++;
        track.varint(1, uuid);
        track.message(3, process);
        descriptor(track);
        return uuid;
    }

    uint64_t thread(uint64_t pid, uint64_t tid, std::string_view name)
    {
        Message thread;
        thread.varint(1, pid);  // pid
        thread.varint(2, tid);  // tid
        thread.bytes(5, name);  // thread_name
        Message        track;
        const uint64_t uuid = next_uuid++;
        track.varint(1, uuid);
        track.message(4, thread);
        descriptor(track);
        return uuid;
    }

    /// A named track nested under another track, e.g. a GPU process.
    uint64_t track(uint64_t parent, std::string_view name)
    {
        Message        track;
        const uint64_t uuid = next_uuid++;
        track.varint(1, uuid);
        track.bytes(2, name);
        track.varint(5, parent);
        descriptor(track);
        return uuid;
    }

    /// A counter track nested under another track.
    uint64_t counter_track(uint64_t parent, std::string_view name)
    {
        Message        track;
        const uint64_t uuid = next_uuid++;
        track.varint(1, uuid);
        track.bytes(2, name);
        track.varint(5, parent);
        track.message(8, Message{});  // counter: CounterDescriptor
        descriptor(track);
        return uuid;
    }

    void counter(uint64_t track, uint64_t ns, int64_t value)
    {
        Message event;
        event.varint(30, static_cast<uint64_t>(value));  // counter_value (int64)
        counter_event(track, ns, event);
    }
    void counter(uint64_t track, uint64_t ns, double value)
    {
        Message  event;
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        event.fixed64(44, bits);  // double_counter_value
        counter_event(track, ns, event);
    }

    void begin(uint64_t                       track,
               uint64_t                       ns,
               std::string_view               name,
               const std::vector<Annotation>& args = {})
    {
        event(TypeSliceBegin, track, ns, name, args);
    }
    void end(uint64_t track, uint64_t ns) { event(TypeSliceEnd, track, ns, {}, {}); }
    void instant(uint64_t                       track,
                 uint64_t                       ns,
                 std::string_view               name,
                 const std::vector<Annotation>& args = {})
    {
        event(TypeInstant, track, ns, name, args);
    }

private:
    void counter_event(uint64_t track, uint64_t ns, Message& event)
    {
        event.varint(9, TypeCounter);  // type
        event.varint(11, track);       // track_uuid
        Message packet;
        packet.varint(Timestamp, ns);
        packet.varint(TrustedSequenceId, Sequence);
        packet.message(TrackEvent, event);
        write(packet);
    }

    // TracePacket fields.
    static constexpr uint32_t Timestamp = 8, TrustedSequenceId = 10, TrackEvent = 11,
                              InternedData = 12, SequenceFlags = 13, TrackDescriptor = 60;
    static constexpr uint64_t SeqIncrementalStateCleared = 1, SeqNeedsIncrementalState = 2;
    static constexpr uint64_t TypeSliceBegin = 1, TypeSliceEnd = 2, TypeInstant = 3,
                              TypeCounter = 4;
    static constexpr uint32_t Sequence    = 1;

    void descriptor(const Message& track)
    {
        Message packet;
        packet.message(TrackDescriptor, track);
        write(packet);
    }

    /// Returns the interned ID of `name`, adding it to `interned` when new.
    uint64_t intern(std::unordered_map<std::string, uint64_t>& table,
                    uint32_t                                   field,
                    std::string_view                           name,
                    Message&                                   interned,
                    bool&                                      any)
    {
        auto [it, inserted] = table.try_emplace(std::string(name), table.size() + 1);
        if(inserted)
        {
            Message entry;
            entry.varint(1, it->second);  // iid
            entry.bytes(2, name);         // name
            interned.message(field, entry);
            any = true;
        }
        return it->second;
    }

    void event(uint64_t                       type,
               uint64_t                       track,
               uint64_t                       ns,
               std::string_view               name,
               const std::vector<Annotation>& args)
    {
        Message interned;
        bool    any = false;
        Message event;
        event.varint(9, type);    // type
        event.varint(11, track);  // track_uuid
        if(type != TypeSliceEnd)
            event.varint(10, intern(event_names, 2, name, interned, any));  // name_iid
        for(const auto& arg : args)
        {
            Message annotation;
            annotation.varint(1, intern(annotation_names, 3, arg.name, interned, any));  // name_iid
            if(arg.is_string)
                annotation.bytes(6, arg.text);  // string_value
            else
                annotation.varint(3, arg.number);  // uint_value
            event.message(4, annotation);          // debug_annotations
        }

        Message packet;
        packet.varint(Timestamp, ns);
        packet.varint(TrustedSequenceId, Sequence);
        packet.varint(SequenceFlags, SeqNeedsIncrementalState);
        if(any) packet.message(InternedData, interned);
        packet.message(TrackEvent, event);
        write(packet);
    }

    void write(const Message& packet)
    {
        Message trace;
        trace.message(1, packet);  // Trace.packet
        if(std::fwrite(trace.str().data(), 1, trace.str().size(), file.get()) != trace.str().size())
            throw std::runtime_error("cannot write the Perfetto trace");
    }

    std::unique_ptr<std::FILE, int (*)(std::FILE*)> file;
    uint64_t                                        next_uuid = 1;
    std::unordered_map<std::string, uint64_t>       event_names;
    std::unordered_map<std::string, uint64_t>       annotation_names;
};
}  // namespace marker_trace::perfetto
