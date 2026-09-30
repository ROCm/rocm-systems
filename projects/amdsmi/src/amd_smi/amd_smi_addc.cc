// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amd_smi/impl/amd_smi_addc.h"

#include <atomic>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <vector>

#include "addc/lib_c.h"
#include "amd_smi/impl/amd_smi_addc_testing.h"
#include "amd_smi/impl/amd_smi_cper.h"
#include "rocm_smi/rocm_smi_logger.h"

namespace {

struct ContextDeleter_t {
  auto operator()(addc_context_t* context) const -> void { addc_context_destroy(context); }
};
using Context_t = std::unique_ptr<addc_context_t, ContextDeleter_t>;

constexpr size_t kInitialAfidCapacity = 16;

// Strict mode rejects a record that would need repair, so a malformed record
// never yields an AFID it did not carry. The context is read-only after
// creation and safe to share across threads. Only a created context is kept:
// after a failed creation (addc returns NULL when it runs out of memory) a
// later call tries again.
std::mutex g_context_mutex;
Context_t g_context_owner;
std::atomic<addc_context_t*> g_context{nullptr};

auto get_context() -> addc_context_t* {
  auto* context = g_context.load(std::memory_order_acquire);
  if (context != nullptr) {
    return context;
  }
  const auto lock = std::lock_guard<std::mutex>{g_context_mutex};
  context = g_context.load(std::memory_order_relaxed);
  if (context == nullptr) {
    auto options = addc_context_options_t{};
    options.struct_size = sizeof(options);
    options.parse_mode = ADDC_PARSE_MODE_STRICT;
    g_context_owner.reset(addc_context_create_with_options(&options));
    context = g_context_owner.get();
    g_context.store(context, std::memory_order_release);
  }
  return context;
}

const AddcApi_t kRealAddcApi = {get_context, addc_cper_get_summary_ex, addc_cper_decode_json_ex};

// Rebound only by addc_set_api_for_testing(); production never writes it.
const AddcApi_t* g_addc_api = &kRealAddcApi;

auto make_error_info() -> addc_error_info_t {
  auto info = addc_error_info_t{};
  info.struct_size = sizeof(info);
  return info;
}

auto to_amdsmi_status(addc_status_t status) -> amdsmi_status_t {
  switch (status) {
    case ADDC_STATUS_SUCCESS:
      return AMDSMI_STATUS_SUCCESS;
    case ADDC_STATUS_INVALID_ARGUMENT:
      return AMDSMI_STATUS_INVAL;
    case ADDC_STATUS_PARSE_ERROR:
    case ADDC_STATUS_DECODE_ERROR:
      return AMDSMI_STATUS_UNEXPECTED_DATA;
    case ADDC_STATUS_INSUFFICIENT_SIZE:
      return AMDSMI_STATUS_INSUFFICIENT_SIZE;
    case ADDC_STATUS_OUT_OF_RESOURCES:
      return AMDSMI_STATUS_OUT_OF_RESOURCES;
    case ADDC_STATUS_INTERNAL_ERROR:
      return AMDSMI_STATUS_INTERNAL_EXCEPTION;
    case ADDC_STATUS_UNSUPPORTED:
      return AMDSMI_STATUS_NOT_SUPPORTED;
    case ADDC_STATUS_IO_ERROR:
      return AMDSMI_STATUS_IO;
  }
  return AMDSMI_STATUS_UNKNOWN_ERROR;
}

// Formats and logs an error only when logging is on, so an error path allocates nothing while it
// is off. A message that cannot be formatted is dropped instead of escaping.
template <typename Format_t>
auto log_error(const Format_t& format) noexcept -> void {
  try {
    auto* logger = ROCmLogging::Logger::getInstance();
    if (!logger->isLoggerEnabled()) {
      return;
    }
    auto ss = std::ostringstream{};
    format(ss);
    const auto text = ss.str();
    logger->error(text.c_str());
  } catch (...) {
  }
}

auto log_failure(const char* operation, addc_status_t status,
                 const addc_error_info_t& info) noexcept -> void {
  // Not logged: after an allocation failure, formatting a message would allocate again.
  if (status == ADDC_STATUS_OUT_OF_RESOURCES) {
    return;
  }
  log_error([&](std::ostringstream& ss) {
    ss << "[CPER] " << operation << " failed: " << addc_status_string(status)
       << ", stage: " << info.source;
    if ((info.flags & ADDC_ERROR_INFO_HAS_OFFSET) != 0) {
      ss << ", byte offset: " << info.byte_offset;
    }
    ss << ", " << info.message << "\n";
  });
}

// addc reports a size problem as a parse error; the public API reports UNEXPECTED_SIZE.
// On success, *record_size is the header's record_length: addc rejects bytes after the record.
auto check_record_size(const void* cper, size_t size, size_t* record_size) noexcept
    -> amdsmi_status_t {
  if ((cper == nullptr) || (size == 0)) {
    log_error([](std::ostringstream& ss) {
      ss << "[CPER] record buffer must be non-null and non-empty\n";
    });
    return AMDSMI_STATUS_INVAL;
  }
  if (size < sizeof(amdsmi_cper_hdr_t)) {
    log_error([&](std::ostringstream& ss) {
      ss << "[CPER] buffer size " << size << " is smaller than the header ("
         << sizeof(amdsmi_cper_hdr_t) << ")\n";
    });
    return AMDSMI_STATUS_UNEXPECTED_SIZE;
  }
  const auto* header = static_cast<const amdsmi_cper_hdr_t*>(cper);
  if ((header->record_length < sizeof(amdsmi_cper_hdr_t)) || (header->record_length > size)) {
    log_error([&](std::ostringstream& ss) {
      ss << "[CPER] record length " << header->record_length << " does not fit the buffer size "
         << size << "\n";
    });
    return AMDSMI_STATUS_UNEXPECTED_SIZE;
  }
  *record_size = header->record_length;
  return AMDSMI_STATUS_SUCCESS;
}

// The crashdump section amdgpu_cper_entry_fill_fatal_section() writes: one register context that
// ends after fatal_err.
constexpr uint8_t kCrashdumpGuid[] = {0x78, 0x0c, 0xac, 0x32, 0x23, 0x26, 0xf6, 0x48,
                                      0xb0, 0xd0, 0x73, 0x65, 0x72, 0x5f, 0xd6, 0xae};
constexpr uint16_t kCrashContextType = 1;
constexpr size_t kFatalRegistersSize = sizeof(cper_sec_crashdump_data{}.dump.fatal_err);
constexpr size_t kFatalSectionSize =
    (offsetof(cper_sec_crashdump, data) + offsetof(cper_sec_crashdump_data, dump) +
     kFatalRegistersSize);
// Bits 8-13 of the section's first word count its register contexts.
constexpr uint64_t kOneContext = (uint64_t{1} << 8);

// Record fields sit at record-supplied offsets, so they may be unaligned.
template <typename Value_t>
auto load(const uint8_t* bytes) -> Value_t {
  auto value = Value_t{};
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

auto is_uncounted_fatal_section(const uint8_t* section) -> bool {
  const auto* data = (section + offsetof(cper_sec_crashdump, data));
  return ((load<uint64_t>(section + offsetof(cper_sec_crashdump, reserved1)) == 0) &&
          (load<uint16_t>(data + offsetof(cper_sec_crashdump_data, reg_ctx_type)) ==
           kCrashContextType) &&
          (load<uint16_t>(data + offsetof(cper_sec_crashdump_data, reg_arr_size)) ==
           kFatalRegistersSize));
}

// amdgpu leaves the context count of its fatal sections at zero, which strict parsing rejects.
// Returns the record to decode: the caller's own bytes, or *copy with the count filled in when
// a section has exactly the shape amdgpu writes.
auto count_amdgpu_fatal_contexts(const void* cper, size_t record_size, std::vector<uint8_t>* copy)
    -> const uint8_t* {
  const auto* bytes = static_cast<const uint8_t*>(cper);
  const auto section_count = load<uint16_t>(bytes + offsetof(amdsmi_cper_hdr_t, sec_cnt));
  const auto table_end = (sizeof(amdsmi_cper_hdr_t) + (section_count * sizeof(cper_sec_desc)));
  if (table_end > record_size) {
    return bytes;
  }
  for (auto i = size_t{0}; i < section_count; ++i) {
    const auto section =
        load<cper_sec_desc>(bytes + sizeof(amdsmi_cper_hdr_t) + (i * sizeof(cper_sec_desc)));
    const auto offset = size_t{section.sec_offset};
    const auto is_inside = ((offset >= table_end) && (offset <= record_size) &&
                            ((record_size - offset) >= kFatalSectionSize));
    if (!is_inside || (section.sec_length != kFatalSectionSize) ||
        (std::memcmp(&section.sec_type, kCrashdumpGuid, sizeof(kCrashdumpGuid)) != 0) ||
        !is_uncounted_fatal_section(bytes + offset)) {
      continue;
    }
    if (copy->empty()) {
      copy->assign(bytes, (bytes + record_size));
    }
    std::memcpy((copy->data() + offset + offsetof(cper_sec_crashdump, reserved1)), &kOneContext,
                sizeof(kOneContext));
  }
  return copy->empty() ? bytes : copy->data();
}

// The status boundary of every adapter call: no exception leaves it, and none is reported by
// allocating after an allocation failure.
template <typename Operation_t>
auto run_contained(const char* operation, const Operation_t& run) noexcept -> amdsmi_status_t {
  try {
    return run();
  } catch (const std::bad_alloc&) {
    return AMDSMI_STATUS_OUT_OF_RESOURCES;
  } catch (const std::exception& error) {
    log_error([&](std::ostringstream& ss) {
      ss << "[CPER] " << operation << " raised an exception: " << error.what() << "\n";
    });
    return AMDSMI_STATUS_INTERNAL_EXCEPTION;
  } catch (...) {
    return AMDSMI_STATUS_INTERNAL_EXCEPTION;
  }
}

}  // namespace

auto cper_get_afids(const void* cper, size_t size, std::vector<int>* afids) -> amdsmi_status_t {
  afids->clear();
  auto record_size = size_t{0};
  const auto record_status = check_record_size(cper, size, &record_size);
  if (record_status != AMDSMI_STATUS_SUCCESS) {
    return record_status;
  }
  auto* context = g_addc_api->get_context();
  if (context == nullptr) {
    return AMDSMI_STATUS_OUT_OF_RESOURCES;
  }

  const auto* bytes = static_cast<const uint8_t*>(cper);
  try {
    // Most records yield a few AFIDs; grow only when addc reports a larger count.
    auto entries = std::vector<addc_cper_summary_entry_t>(kInitialAfidCapacity);
    auto count = entries.size();
    auto info = make_error_info();
    auto status = g_addc_api->get_summary(context, bytes, record_size, nullptr, entries.data(),
                                          &count, &info);
    if (status == ADDC_STATUS_INSUFFICIENT_SIZE) {
      entries.assign(count, addc_cper_summary_entry_t{});
      info = make_error_info();
      status = g_addc_api->get_summary(context, bytes, record_size, nullptr, entries.data(), &count,
                                       &info);
      // The record is the same on both calls, so a second size request means addc misreported
      // the count.
      if (status == ADDC_STATUS_INSUFFICIENT_SIZE) {
        log_failure("AFID decode", status, info);
        return AMDSMI_STATUS_INTERNAL_EXCEPTION;
      }
    }
    if (status != ADDC_STATUS_SUCCESS) {
      log_failure("AFID decode", status, info);
      return to_amdsmi_status(status);
    }
    // Reserve first so an allocation failure cannot leave the list half filled.
    afids->reserve(count);
    for (auto i = size_t{0}; i < count; ++i) {
      afids->push_back(entries[i].afid);
    }
  } catch (const std::bad_alloc&) {
    // Not logged: formatting a message would allocate again.
    return AMDSMI_STATUS_OUT_OF_RESOURCES;
  } catch (const std::exception& error) {
    auto ss = std::ostringstream{};
    ss << "[CPER] AFID decode raised an exception: " << error.what() << "\n";
    LOG_ERROR(ss);
    return AMDSMI_STATUS_INTERNAL_EXCEPTION;
  }
  return AMDSMI_STATUS_SUCCESS;
}

auto cper_get_report_json(const void* cper, size_t size, char* json, uint32_t* json_size)
    -> amdsmi_status_t {
  return run_contained("JSON report", [&]() -> amdsmi_status_t {
    if (json_size == nullptr) {
      return AMDSMI_STATUS_INVAL;
    }
    auto record_size = size_t{0};
    const auto record_status = check_record_size(cper, size, &record_size);
    if (record_status != AMDSMI_STATUS_SUCCESS) {
      return record_status;
    }
    auto* context = g_addc_api->get_context();
    if (context == nullptr) {
      return AMDSMI_STATUS_OUT_OF_RESOURCES;
    }

    auto copy = std::vector<uint8_t>{};
    const auto* record = count_amdgpu_fatal_contexts(cper, record_size, &copy);
    // A size query passes no buffer; its *json_size is output only and may be uninitialized.
    auto capacity = (json != nullptr) ? static_cast<size_t>(*json_size) : size_t{0};
    auto info = make_error_info();
    const auto status =
        g_addc_api->decode_json(context, record, record_size, nullptr, json, &capacity, &info);
    // A too-small buffer is the expected first step of the two-call contract, not a failure.
    const auto is_size_reported =
        ((status == ADDC_STATUS_SUCCESS) || (status == ADDC_STATUS_INSUFFICIENT_SIZE));
    if (!is_size_reported) {
      log_failure("JSON report", status, info);
      return to_amdsmi_status(status);
    }
    if (capacity > std::numeric_limits<uint32_t>::max()) {
      return AMDSMI_STATUS_OUT_OF_RESOURCES;
    }
    *json_size = static_cast<uint32_t>(capacity);
    return to_amdsmi_status(status);
  });
}

auto addc_set_api_for_testing(const AddcApi_t* api) -> void {
  g_addc_api = (api != nullptr) ? api : &kRealAddcApi;
}
