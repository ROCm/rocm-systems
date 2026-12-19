// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocm_smi/rocm_smi_evt_notif.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

#include "rocm_smi/rocm_smi.h"

namespace amd::smi {

namespace {

constexpr const char* kNotAvailable = "N/A";

// Counts the values a scanf format stores, which is also the number of sscanf arguments.
constexpr int CountConversions(const char* format) {
  int count = 0;
  for (const char* p = format; *p != '\0'; ++p) {
    if (*p != '%') {
      continue;
    }
    ++p;
    if (*p == '\0') {
      break;
    }
    if (*p != '%' && *p != '*') {  // "%%" is a literal percent, "%*" stores nothing
      ++count;
    }
  }
  return count;
}
static_assert(CountConversions("%x:%255[^\n]\n") == 2, "two conversions");
static_assert(CountConversions("%d%%") == 1, "%% is not a conversion");
static_assert(CountConversions("%*d %d") == 1, "%* is not counted");
static_assert(CountConversions("%x%*1[ ]%255[^\n]") == 2, "%*1[ ] is not counted");

// What a message builder carries from one Add...() call to the next.
struct EvtMessageState {
  int fields_converted = 0;  // sscanf's return value: the fields it converted, or EOF
  int fields_required = 0;
  bool remaining_optional = false;
  std::string missing_required;  // labels of the required fields sscanf did not convert
  std::string text;
};

// Formats the fields of one KFD event line. sscanf converts fields left to right and returns how
// many it converted, so field n is valid only if n <= that count; later fields read N/A.
//
// FormatValueCount is how many values the sscanf format stores and AddedFieldCount how many
// Add...() calls came before. Each call returns a builder with the count one higher, so
// BuildAndCheckRequiredFields() compiles only when the two are equal. To add or change an event,
// see the note above FormatEvtNotifMessage().
template <int FormatValueCount, int AddedFieldCount = 0>
class [[nodiscard]] EvtMessageBuilder {
  // The builder that adds the field after this one: same format, one more field added.
  using NextFieldBuilder = EvtMessageBuilder<FormatValueCount, AddedFieldCount + 1>;

 public:
  // `sscanf_result` is sscanf's return value: the fields it converted, or EOF.
  explicit EvtMessageBuilder(int sscanf_result) { state_.fields_converted = sscanf_result; }

  template <typename T>
  NextFieldBuilder AddDecimal(const char* label, T value) {
    return AddCheckedField(label, std::to_string(value));
  }

  template <typename T>
  NextFieldBuilder AddHex(const char* label, T value) {
    std::ostringstream os;
    os << "0x" << std::hex << value;
    return AddCheckedField(label, os.str());
  }

  NextFieldBuilder AddChar(const char* label, char value) {
    return AddCheckedField(label, std::string(1, value));
  }

  // For text the kernel may leave empty, such as a task name: never N/A and never required.
  NextFieldBuilder AddText(const char* label, const char* value) {
    AppendLabelAndValue(label, value);
    return StartNextField();
  }

  // Fields added after this call may be missing without being an error.
  EvtMessageBuilder MarkRemainingOptional() {
    state_.remaining_optional = true;
    return EvtMessageBuilder(std::move(state_));
  }

  // Returns the text, with a parse error if sscanf converted fewer fields than are required.
  EvtNotifResult BuildAndCheckRequiredFields(const char* event_name) const {
    static_assert(AddedFieldCount == FormatValueCount,
                  "the number of Add...() calls must equal the number of values the sscanf format "
                  "stores");
    EvtNotifResult result{state_.text, event_name, {}};
    if (state_.fields_converted < state_.fields_required) {
      // sscanf returns EOF when the line has no data, and 0 when its first field does not match.
      if (state_.fields_converted == EOF) {
        result.parse_error = "no data after the event number; missing required fields ";
      } else if (state_.fields_converted == 0) {
        result.parse_error = std::string("line does not match the ") + event_name +
                             " format; missing required fields ";
      } else {
        result.parse_error = "line has " + std::to_string(state_.fields_converted) + " of " +
                             std::to_string(state_.fields_required) + " required fields; missing ";
      }
      result.parse_error += state_.missing_required;
    }
    return result;
  }

 private:
  template <int, int>
  friend class EvtMessageBuilder;

  explicit EvtMessageBuilder(EvtMessageState state) : state_(std::move(state)) {}

  // Hands this builder's state to the builder for the next field.
  NextFieldBuilder StartNextField() { return NextFieldBuilder(std::move(state_)); }

  NextFieldBuilder AddCheckedField(const char* label, const std::string& value) {
    constexpr int field_number = AddedFieldCount + 1;
    if (!state_.remaining_optional) {
      state_.fields_required = field_number;
    }
    const bool was_converted = field_number <= state_.fields_converted;
    if (!was_converted && !state_.remaining_optional) {
      if (!state_.missing_required.empty()) {
        state_.missing_required += ", ";
      }
      state_.missing_required += label;
    }
    AppendLabelAndValue(label, was_converted ? value : std::string(kNotAvailable));
    return StartNextField();
  }

  void AppendLabelAndValue(const char* label, const std::string& value) {
    if (!state_.text.empty()) {
      state_.text += "  ";
    }
    state_.text += label;
    state_.text += ": ";
    state_.text += value;
  }

  EvtMessageState state_;
};

}  // namespace

// Runs sscanf with a literal format (so the compiler still checks the argument types) and starts
// a builder that knows, at compile time, how many values that format stores.
#define EVT_SCAN(message, format, ...) \
  EvtMessageBuilder<CountConversions(format)>(sscanf((message), format, __VA_ARGS__))

// Each sscanf format below mirrors the matching KFD_EVENT_FMT_* macro in the kernel's
// kfd_ioctl.h; widths and bases (%lx is hex, 64-bit) must match it.
//
// Match what the kernel prints, not how its macro would be scanned. Use a literal character where
// the kernel prints one (the ':' in VMFAULT). Where it prints one space before free text, use
// %*1[ ] and then %255[^\n]: a plain space in a scanf format skips any amount of whitespace, so
// it drops a name's leading spaces. Capture that text with AddText().
//
// Each event's case scans the payload with EVT_SCAN, then chains one Add...() call per value and
// ends with BuildAndCheckRequiredFields():
//   EvtMessageBuilder builder = EVT_SCAN(message, "%x:%255[^\n]\n", &pid, task_name);
//   return builder.AddDecimal("PID", pid).AddText("task name", task_name)
//       .BuildAndCheckRequiredFields("VMFAULT");
// Each call adds "<label>: <value>", two spaces apart, so this reads "PID: 6699  task name: myapp".
//
// To add or change an event, keep the Add...() calls in the order of the sscanf arguments. Put a
// field that older kernels do not send, or that a newer kernel appends, after
// MarkRemainingOptional(), so older kernels' lines stay valid. Then update the event's tests in
// kfd_event_formats_test.cc.
EvtNotifResult FormatEvtNotifMessage(uint32_t event, const std::string& payload) {
  const char* message = payload.c_str();

  switch (event) {
    case RSMI_EVT_NOTIF_NONE:
      return {"Event type None received", "NONE", ""};
    case RSMI_EVT_NOTIF_VMFAULT: {
      uint32_t pid = 0;
      char task_name[MAX_EVENT_NOTIFICATION_MSG_SIZE];
      memset(task_name, '\0', MAX_EVENT_NOTIFICATION_MSG_SIZE);

      EvtMessageBuilder builder = EVT_SCAN(message, "%x:%255[^\n]\n", &pid, task_name);
      return builder.AddDecimal("PID", pid)
          .AddText("task name", task_name)
          .BuildAndCheckRequiredFields("VMFAULT");
    }
    case RSMI_EVT_NOTIF_THERMAL_THROTTLE: {
      uint64_t bitmask = 0;
      uint64_t counter = 0;

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRIx64 ":%" PRIx64 "\n", &bitmask, &counter);
      return builder.AddHex("bitmask", bitmask)
          .AddHex("counter", counter)
          .BuildAndCheckRequiredFields("THERMAL_THROTTLE");
    }
    case RSMI_EVT_NOTIF_GPU_PRE_RESET: {
      uint32_t reset_seq_num = 0;
      char reset_cause[MAX_EVENT_NOTIFICATION_MSG_SIZE];
      memset(reset_cause, '\0', MAX_EVENT_NOTIFICATION_MSG_SIZE);

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%x%*1[ ]%255[^\n]", &reset_seq_num, reset_cause);
      return builder.AddDecimal("reset sequence number", reset_seq_num)
          .AddText("reset cause", reset_cause)
          .BuildAndCheckRequiredFields("GPU_PRE_RESET");
    }
    case RSMI_EVT_NOTIF_GPU_POST_RESET: {
      uint32_t reset_seq_num = 0;

      // The cause that follows the sequence number is not reported for a post-reset.
      EvtMessageBuilder builder = EVT_SCAN(message, "%x %*[^\n]\n", &reset_seq_num);
      return builder.AddDecimal("reset sequence number", reset_seq_num)
          .BuildAndCheckRequiredFields("GPU_POST_RESET");
    }
    case RSMI_EVT_NOTIF_EVENT_MIGRATE_START: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint64_t start = 0;
      uint64_t size = 0;
      uint32_t from = 0;
      uint32_t to = 0;
      uint32_t prefetch_loc = 0;
      uint32_t preferred_loc = 0;
      int32_t migrate_trigger = 0;

      EvtMessageBuilder builder = EVT_SCAN(
          message, "%" PRId64 " -%d @%" PRIx64 "(%" PRIx64 ") %x->%x %x:%x %d\n", &ns, &pid, &start,
          &size, &from, &to, &prefetch_loc, &preferred_loc, &migrate_trigger);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("start", start)
          .AddHex("size", size)
          .AddHex("from", from)
          .AddHex("to", to)
          .AddHex("prefetch_loc", prefetch_loc)
          .AddHex("preferred_loc", preferred_loc)
          .AddDecimal("migrate_trigger", migrate_trigger)
          .BuildAndCheckRequiredFields("MIGRATE_START");
    }
    case RSMI_EVT_NOTIF_EVENT_MIGRATE_END: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint64_t start = 0;
      uint64_t size = 0;
      uint32_t from = 0;
      uint32_t to = 0;
      int32_t migrate_trigger = 0;
      int32_t error_code = 0;

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRId64 " -%d @%" PRIx64 "(%" PRIx64 ") %x->%x %d %d\n", &ns, &pid,
                   &start, &size, &from, &to, &migrate_trigger, &error_code);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("start", start)
          .AddHex("size", size)
          .AddHex("from", from)
          .AddHex("to", to)
          .AddDecimal("migrate_trigger", migrate_trigger)
          .MarkRemainingOptional()  // kernels before error_code was added do not send it
          .AddDecimal("error_code", error_code)
          .BuildAndCheckRequiredFields("MIGRATE_END");
    }
    case RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_START: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint64_t addr = 0;
      uint32_t node = 0;
      char rw = '\0';

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRId64 " -%d @%" PRIx64 "(%x) %c\n", &ns, &pid, &addr, &node, &rw);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("addr", addr)
          .AddHex("node", node)
          .AddChar("rw", rw)
          .BuildAndCheckRequiredFields("PAGE_FAULT_START");
    }
    case RSMI_EVT_NOTIF_EVENT_PAGE_FAULT_END: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint64_t addr = 0;
      uint32_t node = 0;
      char migrate_update = '\0';

      EvtMessageBuilder builder = EVT_SCAN(message, "%" PRId64 " -%d @%" PRIx64 "(%x) %c\n", &ns,
                                           &pid, &addr, &node, &migrate_update);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("addr", addr)
          .AddHex("node", node)
          .AddChar("migrate_update", migrate_update)
          .BuildAndCheckRequiredFields("PAGE_FAULT_END");
    }
    case RSMI_EVT_NOTIF_EVENT_QUEUE_EVICTION: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint32_t node = 0;
      int32_t evict_trigger = 0;

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRId64 " -%d %x %d\n", &ns, &pid, &node, &evict_trigger);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("node", node)
          .AddDecimal("evict_trigger", evict_trigger)
          .BuildAndCheckRequiredFields("QUEUE_EVICTION");
    }
    case RSMI_EVT_NOTIF_EVENT_QUEUE_RESTORE: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint32_t node = 0;
      char rescheduled = '\0';

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRId64 " -%d %x %c\n", &ns, &pid, &node, &rescheduled);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("node", node)
          .MarkRemainingOptional()  // kernels before the rescheduled flag do not send it
          .AddChar("rescheduled", rescheduled)
          .BuildAndCheckRequiredFields("QUEUE_RESTORE");
    }
    case RSMI_EVT_NOTIF_EVENT_UNMAP_FROM_GPU: {
      int64_t ns = 0;
      int32_t pid = 0;
      uint64_t addr = 0;
      uint64_t size = 0;
      uint32_t node = 0;
      int32_t unmap_trigger = 0;

      EvtMessageBuilder builder =
          EVT_SCAN(message, "%" PRId64 " -%d @%" PRIx64 "(%" PRIx64 ") %x %d\n", &ns, &pid, &addr,
                   &size, &node, &unmap_trigger);
      return builder.AddDecimal("ns", ns)
          .AddDecimal("pid", pid)
          .AddHex("addr", addr)
          .AddHex("size", size)
          .AddHex("node", node)
          .AddDecimal("unmap_trigger", unmap_trigger)
          .BuildAndCheckRequiredFields("UNMAP_FROM_GPU");
    }
    case RSMI_EVT_NOTIF_EVENT_PROCESS_START:
    case RSMI_EVT_NOTIF_EVENT_PROCESS_END: {
      uint32_t pid = 0;
      char task[MAX_EVENT_NOTIFICATION_MSG_SIZE];
      memset(task, '\0', MAX_EVENT_NOTIFICATION_MSG_SIZE);

      EvtMessageBuilder builder = EVT_SCAN(message, "%x%*1[ ]%255[^\n]", &pid, task);
      return builder.AddDecimal("PID", pid)
          .AddText("task", task)
          .BuildAndCheckRequiredFields("PROCESS");
    }
    default:
      return {"Unknown event received", "UNKNOWN", ""};
  }
}

#undef EVT_SCAN

}  // namespace amd::smi
