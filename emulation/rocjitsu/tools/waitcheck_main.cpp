// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "json_output.h"
#include "rocjitsu/cli.h"
#include "rocjitsu/code/analysis/waitcheck.h"
#include "rocjitsu/code/executable.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/target_registry.h"
#include "util/utf8.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

using namespace rocjitsu;

std::string_view waitcheck_target_name(rj_code_target_id_t target) {
  const auto *gpu = default_isa_target_registry().find_target(target);
  return gpu ? gpu->id : "unknown";
}

namespace {

constexpr int kUsageError = 1;
constexpr int kInputError = 2;
constexpr int kHazardDetected = 4;
constexpr uint32_t kMaxJobs = 16;
constexpr size_t kBytesPerMiB = 1024 * 1024;
constexpr size_t kKernelBatchSize = 4;
constexpr size_t kAllocatorTrimKernelCadence = 8;

using cli::write_json_string;

[[nodiscard]] std::vector<rj_code_target_id_t> supported_targets() {
  std::vector<rj_code_target_id_t> targets;
  for (const auto &model : default_isa_target_registry().targets()) {
    for (const auto &target : model.bindings) {
      if (waitcheck_arch_for_target(target.public_id) != IsaFamily::Invalid) {
        targets.push_back(target.public_id);
      }
    }
  }
  return targets;
}

struct CliOptions {
  std::vector<std::string> input_paths;
  std::optional<rj_code_target_id_t> target;
  std::optional<uint32_t> code_object_index;
  std::optional<uint64_t> kernel_entry;
  std::optional<uint32_t> wave_size;
  std::optional<size_t> max_cfg_event_bytes;
  size_t max_diagnostics = 32;
  std::optional<std::string> diagnostics_jsonl_path;
  std::optional<std::string> counter_parity_jsonl_path;
  bool list_kernels = false;
  bool exhaustive = false;
  bool summary_only = false;
  bool check_counter_parity = false;
  bool assume_trap_two_aborts = false;
  bool assume_gfx101x_scalar_invalidations = false;
  bool no_fail = false;
  bool show_help = false;
  uint32_t jobs = 1;
};

struct ScanTotals {
  uint32_t inputs = 0;
  uint32_t ignored = 0;
  uint32_t analysis_errors = 0;
  uint32_t code_objects_discovered = 0;
  uint32_t code_objects = 0;
  size_t kernels_discovered = 0;
  size_t kernels_analyzed = 0;
  size_t instructions_analyzed = 0;
  size_t memory_events_tracked = 0;
  size_t diagnostics = 0;
  size_t counter_parity_fields = 0;
  size_t counter_parity_exact = 0;
  size_t counter_underaccounting = 0;
  size_t counter_unmodeled_waits = 0;
  size_t counter_parity_indeterminate_groups = 0;

  // Include each completed entry once, even when recovered from a partial image.
  void count_completed_work(const WaitcheckReport &report) {
    kernels_analyzed += report.kernels_analyzed;
    instructions_analyzed += report.instructions_analyzed;
    memory_events_tracked += report.memory_events_tracked;
    diagnostics += report.diagnostics_observed;
  }
};

struct CodeObjectAnalysis {
  WaitcheckReport report;
  std::string error;
};

template <typename Function> void parallel_for(size_t count, uint32_t jobs, Function &&function) {
  if (count == 0) {
    return;
  }
  const size_t worker_count = std::min<size_t>(count, jobs);
  if (worker_count == 1) {
    for (size_t index = 0; index < count; ++index) {
      function(index);
    }
    return;
  }

  std::atomic<size_t> next_index = 0;
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  for (size_t worker = 0; worker < worker_count; ++worker) {
    workers.emplace_back([&] {
      while (true) {
        const size_t index = next_index.fetch_add(1, std::memory_order_relaxed);
        if (index >= count) {
          return;
        }
        function(index);
      }
    });
  }
  for (std::thread &worker : workers) {
    worker.join();
  }
}

void print_supported_targets(std::ostream &os) {
  std::string_view separator;
  for (auto target : supported_targets()) {
    os << separator << waitcheck_target_name(target);
    separator = ", ";
  }
}

[[nodiscard]] std::string_view access_name(WaitcheckAccessKind access) {
  switch (access) {
  case WaitcheckAccessKind::Use:
    return "use";
  case WaitcheckAccessKind::Def:
    return "def";
  case WaitcheckAccessKind::MemoryOrder:
    return "memory-order";
  case WaitcheckAccessKind::ProgramEnd:
    return "program-end";
  case WaitcheckAccessKind::ControlTransfer:
    return "control-transfer";
  }
  return "unknown";
}

[[nodiscard]] std::string_view register_class_name(RegClass reg_class) {
  switch (reg_class) {
  case RegClass::SGPR:
    return "sgpr";
  case RegClass::VGPR:
    return "vgpr";
  case RegClass::ACC_VGPR:
    return "acc-vgpr";
  case RegClass::EXEC:
    return "exec";
  case RegClass::VCC:
    return "vcc";
  case RegClass::SCC:
    return "scc";
  case RegClass::M0:
    return "m0";
  case RegClass::FLAT_SCRATCH:
    return "flat-scratch";
  case RegClass::TTMP:
    return "ttmp";
  case RegClass::MODE:
    return "mode";
  case RegClass::PC:
    return "pc";
  }
  return "unknown";
}

[[nodiscard]] std::string_view instruction_mnemonic(std::string_view disassembly) {
  return disassembly.substr(0, disassembly.find_first_of(" \t"));
}

[[nodiscard]] std::string hex_value(uint64_t value) {
  std::ostringstream os;
  os << "0x" << std::hex << value;
  return os.str();
}

[[nodiscard]] std::string shell_quote(std::string_view value) {
  std::string result = "'";
  for (char ch : value) {
    if (ch == '\'') {
      result += "'\\''";
    } else {
      result += ch;
    }
  }
  result += '\'';
  return result;
}

template <typename Diagnostic>
[[nodiscard]] const WaitcheckKernelInfo *
matching_kernel(std::span<const WaitcheckKernelInfo> kernels, const Diagnostic &diagnostic) {
  if (!diagnostic.has_kernel) {
    return kernels.size() == 1 ? &kernels.front() : nullptr;
  }
  const auto entries = std::ranges::equal_range(kernels, diagnostic.kernel_entry_offset, {},
                                                &WaitcheckKernelInfo::entry_offset);
  const auto match = std::ranges::find(entries, diagnostic.kernel_name, &WaitcheckKernelInfo::name);
  return match == entries.end() ? nullptr : &*match;
}

// Keep the shell and argv forms of both diagnostic streams in sync.
void write_reproducer(std::ostream &output, std::span<const std::string> arguments,
                      const CliOptions &options, std::optional<uint64_t> kernel_entry,
                      std::optional<uint32_t> wave_size, std::string_view input_path) {
  output << ",\"repro_argv\":[";
  std::string command;
  const auto append = [&](std::string_view value) {
    if (!command.empty()) {
      output << ',';
      command += ' ';
    }
    write_json_string(output, value);
    command += shell_quote(value);
  };
  for (const auto &argument : arguments) {
    append(argument);
  }
  append("--no-fail");
  append("--max-diagnostics");
  append("4294967295");
  if (options.max_cfg_event_bytes) {
    append("--max-cfg-event-mib");
    append(std::to_string(*options.max_cfg_event_bytes / kBytesPerMiB));
  }
  if (options.assume_trap_two_aborts) {
    append("--assume-trap-two-aborts");
  }
  if (options.assume_gfx101x_scalar_invalidations)
    append("--assume-gfx101x-scalar-invalidations");
  if (kernel_entry) {
    append("--kernel-entry");
    append(hex_value(*kernel_entry));
  }
  if (wave_size) {
    append("--wave-size");
    append(std::to_string(*wave_size));
  }
  output << ",\"--\"";
  command += " --";
  append(input_path);
  output << "],\"repro_command\":";
  write_json_string(output, command);
}

class JsonlWriter {
public:
  JsonlWriter(std::ostream &output, std::string tool_path, const CliOptions &options)
      : output_(output), tool_path_(std::move(tool_path)), options_(options) {}

  template <typename Diagnostic>
  void write(std::string_view input_path, rj_code_target_id_t target, uint32_t code_object_index,
             std::span<const WaitcheckKernelInfo> kernels,
             const std::vector<Diagnostic> &diagnostics) {
    if (diagnostics.empty()) {
      return;
    }
    constexpr bool parity = std::is_same_v<Diagnostic, WaitcheckCounterUnderaccountingDiagnostic>;
    const std::string target_name(waitcheck_target_name(target));
    std::vector<std::string> args{tool_path_, "--target", target_name, "--code-object-index",
                                  std::to_string(code_object_index)};
    if constexpr (parity) {
      args.emplace_back("--check-counter-parity");
    }

    const std::lock_guard lock(mutex_);
    for (const auto &diagnostic : diagnostics) {
      const WaitcheckKernelInfo *kernel = matching_kernel(kernels, diagnostic);
      if constexpr (parity) {
        output_ << "{\"schema\":\"rj-waitcheck-counter-parity-v1\",\"kind\":";
        write_json_string(output_, diagnostic.has_required_dependency
                                       ? "modeled-counter-underaccounting"
                                       : "unmodeled-emitted-wait");
      } else {
        output_ << "{\"schema\":\"rj-waitcheck-diagnostic-v1\"";
      }
      output_ << ",\"input\":";
      write_json_string(output_, input_path);
      output_ << ",\"target\":";
      write_json_string(output_, target_name);
      output_ << ",\"code_object_index\":" << code_object_index << ",\"kernel_name\":";
      if (kernel) {
        write_json_string(output_, kernel->name);
        output_ << ",\"kernel_entry\":" << kernel->entry_offset << ",\"kernel_entry_hex\":";
        write_json_string(output_, hex_value(kernel->entry_offset));
        output_ << ",\"wavefront_size\":" << kernel->wavefront_size;
      } else {
        output_ << "null,\"kernel_entry\":null,\"kernel_entry_hex\":null,\"wavefront_size\":null";
      }
      output_ << ",\"counter\":";
      if (diagnostic.counter == rocjitsu::amdgpu::WaitCounterKind::Count)
        write_json_string(output_, "instruction-spacing");
      else
        write_json_string(output_, wait_counter_name(diagnostic.counter));
      write_details(diagnostic);
      output_ << ",\"message\":";
      write_json_string(output_, diagnostic.message);

      // Preserve the analyzed scope for a shared wait. Checking only one entry
      // could make a necessary wait look stronger than required.
      auto entry = options_.kernel_entry;
      auto wave = options_.wave_size;
      if (kernel && (!parity || kernels.size() == 1)) {
        entry = kernel->entry_offset;
        wave = kernel->wavefront_size;
      }
      write_reproducer(output_, args, options_, entry, wave, input_path);
      output_ << "}\n";
    }
    output_.flush();
  }

private:
  void write_details(const WaitcheckDiagnostic &diagnostic) {
    output_ << ",\"access\":";
    write_json_string(output_, access_name(diagnostic.access));
    output_ << ",\"register\":{\"class\":";
    write_json_string(output_, register_class_name(diagnostic.reg.cls));
    output_ << ",\"index\":" << diagnostic.reg.index
            << ",\"width\":" << static_cast<uint32_t>(diagnostic.reg.width)
            << "},\"required_count\":" << diagnostic.required_count << ",\"section\":";
    write_json_string(output_, diagnostic.section_name);
    output_ << ",\"section_offset\":" << diagnostic.section_offset << ",\"section_offset_hex\":";
    write_json_string(output_, hex_value(diagnostic.section_offset));
    output_ << ",\"file_offset\":" << diagnostic.file_offset
            << ",\"producer_section_offset\":" << diagnostic.producer_section_offset
            << ",\"producer_section_offset_hex\":";
    write_json_string(output_, hex_value(diagnostic.producer_section_offset));
    output_ << ",\"producer_file_offset\":" << diagnostic.producer_file_offset
            << ",\"instruction\":";
    write_json_string(output_, diagnostic.instruction);
    output_ << ",\"producer_instruction\":";
    write_json_string(output_, diagnostic.producer_instruction);
  }

  void write_details(const WaitcheckCounterUnderaccountingDiagnostic &diagnostic) {
    output_ << ",\"emitted_count\":" << diagnostic.emitted_count
            << ",\"required_count\":" << diagnostic.required_count
            << ",\"has_required_dependency\":"
            << (diagnostic.has_required_dependency ? "true" : "false") << ",\"access\":";
    if (diagnostic.has_required_dependency) {
      write_json_string(output_, access_name(diagnostic.access));
    } else {
      output_ << "null";
    }
    output_ << ",\"register\":";
    if (diagnostic.has_required_dependency) {
      output_ << "{\"class\":";
      write_json_string(output_, register_class_name(diagnostic.reg.cls));
      output_ << ",\"index\":" << diagnostic.reg.index
              << ",\"width\":" << static_cast<uint32_t>(diagnostic.reg.width) << "}";
    } else {
      output_ << "null";
    }
    output_ << ",\"section\":";
    write_json_string(output_, diagnostic.section_name);
    output_ << ",\"wait_section_offset\":" << diagnostic.wait_section_offset
            << ",\"wait_section_offset_hex\":";
    write_json_string(output_, hex_value(diagnostic.wait_section_offset));
    output_ << ",\"wait_file_offset\":" << diagnostic.wait_file_offset << ",\"wait_instruction\":";
    write_json_string(output_, diagnostic.wait_instruction);
    output_ << ",\"consumer_section_offset\":" << diagnostic.consumer_section_offset
            << ",\"consumer_section_offset_hex\":";
    write_json_string(output_, hex_value(diagnostic.consumer_section_offset));
    output_ << ",\"consumer_file_offset\":" << diagnostic.consumer_file_offset
            << ",\"consumer_class\":";
    write_json_string(output_, instruction_mnemonic(diagnostic.consumer_instruction));
    output_ << ",\"consumer_instruction\":";
    write_json_string(output_, diagnostic.consumer_instruction);
    if (!diagnostic.has_required_dependency) {
      output_
          << ",\"producer_section_offset\":null,\"producer_section_offset_hex\":null,"
             "\"producer_file_offset\":null,\"producer_instruction\":null,\"producer_class\":null";
      return;
    }
    output_ << ",\"producer_section_offset\":" << diagnostic.producer_section_offset
            << ",\"producer_section_offset_hex\":";
    write_json_string(output_, hex_value(diagnostic.producer_section_offset));
    output_ << ",\"producer_file_offset\":" << diagnostic.producer_file_offset
            << ",\"producer_instruction\":";
    write_json_string(output_, diagnostic.producer_instruction);
    output_ << ",\"producer_class\":";
    write_json_string(output_, instruction_mnemonic(diagnostic.producer_instruction));
  }

  std::ostream &output_;
  std::string tool_path_;
  const CliOptions &options_;
  std::mutex mutex_;
};

[[nodiscard]] std::optional<rj_code_target_id_t> parse_target(std::string_view value) {
  const auto *target = default_isa_target_registry().find_target(value);
  if (target && waitcheck_arch_for_target(target->public_id) != IsaFamily::Invalid) {
    return target->public_id;
  }
  return std::nullopt;
}

// Waitcheck accepts hexadecimal offsets and counts as well as decimal values.
class CountFlag final : public cli::Flag {
public:
  CountFlag(cli::FlagInfo info, uint64_t minimum, uint64_t maximum)
      : Flag(std::move(info)), minimum_(minimum), maximum_(maximum) {}
  std::optional<uint64_t> value() const { return value_; }
  std::string format_value() const override { return value_ ? std::to_string(*value_) : "unset"; }

private:
  util::Result parse_value(std::string_view text, util::DiagnosticEmitter diagnostic) override {
    uint64_t value = 0;
    if (text.starts_with("0x") || text.starts_with("0X")) {
      const char *end = text.data() + text.size();
      auto [next, error] = std::from_chars(text.data() + 2, end, value, 16);
      if (error != std::errc{} || next != end) {
        return diagnostic.emit() << "expected hexadecimal integer, got '" << text << "'";
      }
    } else {
      const auto parsed = cli::parse_uint(text, diagnostic);
      if (parsed.failed()) {
        return util::Result::failure();
      }
      value = parsed.value();
    }
    if (value < minimum_ || value > maximum_) {
      return diagnostic.emit() << "expected " << minimum_ << "-" << maximum_ << ", got " << text;
    }
    value_ = value;
    return util::Result::success();
  }
  uint64_t minimum_;
  uint64_t maximum_;
  std::optional<uint64_t> value_;
};

// Absence is distinct from an explicitly empty target, path, or wave selector.
class NonemptyFlag final : public cli::Flag {
public:
  using Flag::Flag;
  const std::optional<std::string> &value() const { return value_; }
  std::string format_value() const override { return value_.value_or("unset"); }

private:
  util::Result parse_value(std::string_view text, util::DiagnosticEmitter diagnostic) override {
    if (text.empty()) {
      return diagnostic.emit() << "value cannot be empty";
    }
    value_ = text;
    return util::Result::success();
  }
  std::optional<std::string> value_;
};

[[nodiscard]] bool parse_args(int argc, char **argv, CliOptions &options) {
  cli::Command command{"rj_waitcheck"};
  command.set_positional_usage("INPUT...");
  auto report = [](std::string_view message) { std::cerr << message << "\n"; };
  util::DiagnosticEmitter diagnostic(report);
  const auto switch_flag = [](std::string name, std::string description,
                              std::vector<std::string> aliases = {}) {
    return std::make_shared<cli::BoolFlag>(cli::FlagInfo{
        std::move(name), std::move(aliases), std::move(description), cli::ValueMode::Switch});
  };
  const auto text_flag = [](std::string name, std::string placeholder, std::string description) {
    return std::make_shared<NonemptyFlag>(cli::FlagInfo{std::move(name),
                                                        {},
                                                        std::move(description),
                                                        cli::ValueMode::Required,
                                                        std::move(placeholder)});
  };
  const auto count = [](std::string name, std::string description, uint64_t min, uint64_t max,
                        std::vector<std::string> aliases = {}) {
    return std::make_shared<CountFlag>(cli::FlagInfo{std::move(name), std::move(aliases),
                                                     std::move(description),
                                                     cli::ValueMode::Required, "N"},
                                       min, max);
  };
  auto target = text_flag("--target", "TARGET", "Select a GPU (default: all supported targets)");
  auto index = count("--code-object-index",
                     "Select one image by its per-target index (default: all)", 0, UINT32_MAX);
  auto entry = count("--kernel-entry", "Select a .text entry for merged descriptor-group analysis",
                     0, UINT64_MAX);
  auto wave = text_flag("--wave-size", "32|64",
                        "With --kernel-entry, select a descriptor wave size or supply one for a "
                        "descriptorless entry");
  auto list_kernels =
      switch_flag("--list-kernels", "List code objects and kernels as JSONL and exit");
  auto exhaustive =
      switch_flag("--exhaustive", "Strict recursive target sweep with completeness totals");
  auto jobs = count("--jobs", "Analyze up to N kernel batches in parallel (default: 1)", 1,
                    kMaxJobs, {"-j"});
  const size_t default_cfg_event_bytes = WaitcheckOptions{}.max_cfg_event_bytes;
  auto cfg_event_limit = count("--max-cfg-event-mib",
                               "Pending-event storage limit per CFG in MiB (default: " +
                                   std::to_string(default_cfg_event_bytes / kBytesPerMiB) + ")",
                               1, std::numeric_limits<size_t>::max() / kBytesPerMiB);
  auto limit = count("--max-diagnostics", "Limit collected and printed diagnostics (default: 32)",
                     0, UINT32_MAX);
  auto diagnostics =
      text_flag("--diagnostics-jsonl", "PATH", "Write all per-kernel diagnostics as JSONL");
  auto parity_output =
      text_flag("--counter-parity-jsonl", "PATH", "Write all counter-parity findings as JSONL");
  auto parity =
      switch_flag("--check-counter-parity", "Compare emitted waits with modeled requirements");
  auto trap_abort =
      switch_flag("--assume-trap-two-aborts", "Assume software trap ID 2 always aborts its wave");
  auto scalar_inv =
      switch_flag("--assume-gfx101x-scalar-invalidations",
                  "Assume gfx101x BUFFER_GL0_INV and BUFFER_GL1_INV do not read EXEC");
  auto summary = switch_flag("--summary-only", "Print only final batch totals");
  auto no_fail = switch_flag("--no-fail", "Return success even when hazards are reported");
  auto help = switch_flag("--help", "Show this help", {"-h"});
  if (command
          .add_flags("Options",
                     {target, index, entry, wave, list_kernels, exhaustive, jobs, cfg_event_limit,
                      limit, diagnostics, parity_output, parity, trap_abort, scalar_inv, summary,
                      no_fail, help},
                     diagnostic)
          .failed()) {
    return false;
  }

  const std::vector<std::string_view> arguments(argv + 1, argv + argc);
  auto parsed = cli::parse(command, arguments, diagnostic);
  if (parsed.failed()) {
    return false;
  }
  options.input_paths = std::move(parsed.value().positional);
  if (help->value()) {
    options.show_help = true;
    std::cout << cli::format_help(command) << "\nSupported target names: ";
    print_supported_targets(std::cout);
    std::cout << ".\n";
    return true;
  }
  if (target->value()) {
    options.target = parse_target(*target->value());
    if (!options.target) {
      std::cerr << "invalid target: " << *target->value() << "\n";
      return false;
    }
  }
  if (wave->value()) {
    if (*wave->value() != "32" && *wave->value() != "64") {
      std::cerr << "--wave-size requires 32 or 64\n";
      return false;
    }
    options.wave_size = *wave->value() == "32" ? 32 : 64;
  }
  options.code_object_index = index->value();
  options.kernel_entry = entry->value();
  options.list_kernels = list_kernels->value();
  options.exhaustive = exhaustive->value();
  options.jobs = jobs->value().value_or(options.jobs);
  if (const auto mib = cfg_event_limit->value()) {
    const size_t bytes = static_cast<size_t>(*mib) * kBytesPerMiB;
    if (bytes != default_cfg_event_bytes) {
      options.max_cfg_event_bytes = bytes;
    }
  }
  options.max_diagnostics = limit->value().value_or(options.max_diagnostics);
  options.diagnostics_jsonl_path = diagnostics->value();
  options.counter_parity_jsonl_path = parity_output->value();
  options.assume_trap_two_aborts = trap_abort->value();
  options.assume_gfx101x_scalar_invalidations = scalar_inv->value();
  options.check_counter_parity = parity->value() || options.counter_parity_jsonl_path.has_value();
  options.summary_only = summary->value();
  options.no_fail = no_fail->value();

  if (options.wave_size && !options.kernel_entry) {
    std::cerr << "--wave-size requires --kernel-entry\n";
    return false;
  }
  if (options.exhaustive && !options.target) {
    std::cerr << "--exhaustive requires --target\n";
    return false;
  }
  if (options.exhaustive && (options.code_object_index || options.kernel_entry)) {
    std::cerr << "--exhaustive cannot select a single code object or kernel\n";
    return false;
  }
  if ((options.code_object_index || options.kernel_entry) && options.input_paths.size() != 1) {
    std::cerr << "selecting a code object or kernel requires one input\n";
    return false;
  }
  if (options.list_kernels &&
      (options.exhaustive || options.kernel_entry || options.diagnostics_jsonl_path ||
       options.check_counter_parity || options.assume_trap_two_aborts ||
       options.assume_gfx101x_scalar_invalidations || options.summary_only || options.no_fail ||
       jobs->value() || limit->value() || cfg_event_limit->value())) {
    std::cerr << "--list-kernels only accepts --target and --code-object-index\n";
    return false;
  }
  if (limit->value() && (options.diagnostics_jsonl_path || options.counter_parity_jsonl_path)) {
    std::cerr << "lossless JSONL output cannot be combined with --max-diagnostics\n";
    return false;
  }
  return true;
}

[[nodiscard]] bool expand_recursive_inputs(CliOptions &options, std::string &error) {
  if (!options.exhaustive) {
    return true;
  }

  std::vector<std::string> expanded;
  for (const std::string &input_path : options.input_paths) {
    const std::filesystem::path path(input_path);
    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec)) {
      expanded.push_back(input_path);
      continue;
    }

    std::vector<std::string> directory_files;
    std::filesystem::recursive_directory_iterator it(path, ec), end;
    while (!ec && it != end) {
      if (it->is_regular_file(ec)) {
        bool previous_report = false;
        for (const auto &report :
             {options.diagnostics_jsonl_path, options.counter_parity_jsonl_path}) {
          std::error_code alias_error;
          if (report && std::filesystem::equivalent(it->path(), *report, alias_error)) {
            previous_report = true;
            break;
          }
        }
        // A repeated recursive sweep can write into its own corpus directory.
        // Skip only a prior waitcheck JSONL stream. Other files, including
        // standalone HIP bundles, stay in the input-alias protection set.
        bool reusable_report = false;
        if (previous_report) {
          std::ifstream stream(it->path(), std::ios::binary);
          if (stream) {
            constexpr std::string_view diagnostic_prefix =
                "{\"schema\":\"rj-waitcheck-diagnostic-v1\",";
            constexpr std::string_view parity_prefix =
                "{\"schema\":\"rj-waitcheck-counter-parity-v1\",";
            std::array<char, 64> prefix{};
            stream.read(prefix.data(), prefix.size());
            const std::string_view head(prefix.data(), static_cast<size_t>(stream.gcount()));
            reusable_report = (head.empty() && stream.eof()) ||
                              head.starts_with(diagnostic_prefix) ||
                              head.starts_with(parity_prefix);
          }
        }
        if (!reusable_report) {
          directory_files.push_back(it->path().string());
        }
      }
      if (ec) {
        error = it->path().string() + ": failed to inspect directory entry: " + ec.message();
        return false;
      }
      it.increment(ec);
    }
    if (ec) {
      error = input_path + ": failed to recurse input directory: " + ec.message();
      return false;
    }
    std::sort(directory_files.begin(), directory_files.end());
    expanded.insert(expanded.end(), directory_files.begin(), directory_files.end());
  }

  if (expanded.empty()) {
    error = "no regular files found under recursive input paths";
    return false;
  }
  options.input_paths = std::move(expanded);
  return true;
}

bool list_kernels(const AmdGpuCodeObject &code_object, std::string_view input_path,
                  rj_code_target_id_t target, uint32_t index) {
  WaitcheckKernelCoverage coverage;
  const auto kernels = waitcheck_kernels_exact(code_object, &coverage);
  if (!coverage.error.empty()) {
    std::cerr << input_path << ": " << coverage.error << "\n";
    return false;
  }
  for (const auto &kernel : kernels) {
    if (!util::is_valid_utf8(kernel.name)) {
      std::cerr << input_path << ": kernel name is not valid UTF-8 for JSON output\n";
      return false;
    }
  }
  const auto groups = waitcheck_kernels(code_object);
  std::cout << "{\"schema\":\"rj-waitcheck-corpus-inventory-v1\",\"kind\":";
  write_json_string(std::cout, "code-object");
  std::cout << ",\"input\":";
  write_json_string(std::cout, input_path);
  std::cout << ",\"target\":";
  write_json_string(std::cout, waitcheck_target_name(target));
  std::cout << ",\"code_object_index\":" << index << ",\"kernel_count\":" << kernels.size()
            << ",\"analysis_group_count\":" << groups.size() << "}\n";
  for (const WaitcheckKernelInfo &kernel : kernels) {
    const auto entries = std::ranges::equal_range(groups, kernel.entry_offset, {},
                                                  &WaitcheckKernelInfo::entry_offset);
    const auto group =
        std::ranges::find(entries, kernel.wavefront_size, &WaitcheckKernelInfo::wavefront_size);
    if (group == entries.end()) {
      std::cerr << input_path << ": exact kernel descriptor has no analysis group\n";
      return false;
    }
    std::cout << "{\"schema\":\"rj-waitcheck-corpus-inventory-v1\",\"kind\":";
    write_json_string(std::cout, "kernel");
    std::cout << ",\"input\":";
    write_json_string(std::cout, input_path);
    std::cout << ",\"target\":";
    write_json_string(std::cout, waitcheck_target_name(target));
    std::cout << ",\"code_object_index\":" << index << ",\"kernel_name\":";
    write_json_string(std::cout, kernel.name);
    std::cout << ",\"descriptor_vaddr\":" << kernel.descriptor_vaddr
              << ",\"kernel_entry\":" << kernel.entry_offset << ",\"kernel_entry_hex\":";
    write_json_string(std::cout, hex_value(kernel.entry_offset));
    std::cout << ",\"code_size\":" << kernel.code_size
              << ",\"wavefront_size\":" << kernel.wavefront_size << ",\"analysis_group_name\":";
    write_json_string(std::cout, group->name);
    std::cout << ",\"analysis_group_descriptor_vaddrs\":[" << group->descriptor_vaddr;
    for (uint64_t alias : group->alias_descriptor_vaddrs) {
      std::cout << ',' << alias;
    }
    std::cout << "]}\n";
  }
  return true;
}

void print_diagnostics(const std::string &input_path, rj_code_target_id_t target,
                       uint32_t code_object_index, std::span<const WaitcheckDiagnostic> diagnostics,
                       bool provisional = false) {
  for (const auto &diag : diagnostics) {
    std::cout << input_path << ":" << waitcheck_target_name(target) << "[" << code_object_index
              << "]";
    if (diag.has_kernel) {
      std::cout << ":kernel=" << diag.kernel_name << "@.text+"
                << hex_value(diag.kernel_entry_offset);
    }
    std::cout << ":" << diag.section_name << "+" << hex_value(diag.section_offset) << ": "
              << (provisional ? "provisional: " : "") << diag.message << "\n";
    std::cout << "  producer " << diag.section_name << "+"
              << hex_value(diag.producer_section_offset) << ": " << diag.producer_instruction
              << "\n";
    std::cout << "  consumer " << diag.section_name << "+" << hex_value(diag.section_offset) << ": "
              << diag.instruction << "\n";
  }
}

void print_omitted_diagnostics(size_t omitted) {
  if (omitted != 0) {
    std::cout << "omitted " << omitted << " diagnostic(s) after limit\n";
  }
}

void print_counter_underaccounting(const std::string &input_path, rj_code_target_id_t target,
                                   uint32_t code_object_index, const WaitcheckReport &report,
                                   size_t max_diagnostics) {
  const size_t limit = std::min(max_diagnostics, report.counter_underaccounting_diagnostics.size());
  for (size_t i = 0; i < limit; ++i) {
    const auto &diag = report.counter_underaccounting_diagnostics[i];
    std::cout << input_path << ":" << waitcheck_target_name(target) << "[" << code_object_index
              << "]";
    if (diag.has_kernel) {
      std::cout << ":kernel=" << diag.kernel_name << "@.text+"
                << hex_value(diag.kernel_entry_offset);
    }
    std::cout << ":" << diag.section_name << "+" << hex_value(diag.wait_section_offset)
              << ": counter under-accounting: " << diag.message << "\n";
    std::cout << "  wait " << diag.section_name << "+" << hex_value(diag.wait_section_offset)
              << ": " << diag.wait_instruction << "\n";
    if (diag.has_required_dependency) {
      std::cout << "  producer " << diag.section_name << "+"
                << hex_value(diag.producer_section_offset) << ": " << diag.producer_instruction
                << "\n";
    } else {
      std::cout << "  producer <no modeled dependency>\n";
    }
    std::cout << "  consumer " << diag.section_name << "+"
              << hex_value(diag.consumer_section_offset) << ": " << diag.consumer_instruction
              << "\n";
  }
  if (report.counter_underaccounting_diagnostics.size() > limit) {
    std::cout << "omitted " << (report.counter_underaccounting_diagnostics.size() - limit)
              << " additional counter-underaccounting diagnostic(s)\n";
  } else if (report.counter_parity_diagnostics_truncated) {
    std::cout << "omitted additional counter-underaccounting diagnostic(s) after limit\n";
  }
}

void print_summary(const std::string &input_path, rj_code_target_id_t target,
                   uint32_t code_object_index, const WaitcheckReport &report,
                   const CliOptions &options) {
  std::cout << "rj_waitcheck: " << input_path << ":" << waitcheck_target_name(target) << "["
            << code_object_index << "]";
  if (options.kernel_entry) {
    std::cout << ":kernel=.text+" << hex_value(*options.kernel_entry);
  }
  std::cout << ": instructions=" << report.instructions_analyzed
            << " memory-events=" << report.memory_events_tracked
            << " diagnostics=" << report.diagnostics_observed;
  if (options.check_counter_parity) {
    std::cout << " parity-fields=" << report.counter_parity_fields_checked
              << " parity-exact=" << report.counter_parity_exact << " counter-underaccounting="
              << (report.counter_underaccounting_observed - report.counter_unmodeled_wait_observed)
              << " unmodeled-waits=" << report.counter_unmodeled_wait_observed
              << " parity-indeterminate=" << report.counter_parity_indeterminate_groups;
  }
  if (options.assume_trap_two_aborts) {
    std::cout << " trap-two=abort";
  }
  if (options.assume_gfx101x_scalar_invalidations)
    std::cout << " gfx101x-invalidations=scalar";
  std::cout << "\n";
}

void ignore_input(const std::string &input_path, std::string_view reason, ScanTotals &totals,
                  bool quiet = false) {
  ++totals.ignored;
  if (quiet) {
    return;
  }
  std::cout << "rj_waitcheck: " << input_path << ": ignored: " << reason << "\n";
}

void record_analysis_error(const std::string &input_path, std::string_view reason,
                           ScanTotals &totals) {
  ++totals.analysis_errors;
  std::cerr << "rj_waitcheck: " << input_path << ": analysis error: " << reason << "\n";
}

[[nodiscard]] WaitcheckOptions make_analysis_options(const CliOptions &options) {
  constexpr size_t lossless = std::numeric_limits<size_t>::max();
  const size_t print_limit = options.summary_only ? 0 : options.max_diagnostics;
  WaitcheckOptions analysis_options;
  analysis_options.max_diagnostics = options.diagnostics_jsonl_path ? lossless : print_limit;
  analysis_options.max_counter_parity_diagnostics =
      options.counter_parity_jsonl_path ? lossless : print_limit;
  analysis_options.check_counter_parity = options.check_counter_parity;
  analysis_options.assume_trap_two_aborts = options.assume_trap_two_aborts;
  analysis_options.assume_gfx101x_scalar_invalidations =
      options.assume_gfx101x_scalar_invalidations;
  if (options.max_cfg_event_bytes) {
    analysis_options.max_cfg_event_bytes = *options.max_cfg_event_bytes;
  }
  analysis_options.fallback_wavefront_size = options.wave_size;
  return analysis_options;
}

[[nodiscard]] CodeObjectAnalysis
run_code_object_analysis(const CliOptions &options, rj_code_target_id_t target,
                         uint32_t code_object_index, const WaitcheckImage &image,
                         size_t first_kernel, size_t kernel_count) {
  CodeObjectAnalysis result;
  WaitcheckOptions analysis_options = make_analysis_options(options);
  const bool partial = !options.kernel_entry && !image.complete();
  if (partial && !options.check_counter_parity) {
    // Recovery checks each group once. A whole-image scan here would
    // accumulate diagnostics for every kernel only to discard them.
    auto coverage = image.coverage();
    result.report.arch = waitcheck_arch_for_target(target);
    result.report.complete = false;
    result.report.analysis_error = std::move(coverage.error);
    result.report.kernels_discovered = image.kernels().size() + coverage.unindexed;
  } else if (kernel_count) {
    result.report = image.analyze_batch(first_kernel, kernel_count, analysis_options);
  } else {
    if (partial) {
      // Keep parity counts, but no rows are publishable from this pass.
      analysis_options.max_diagnostics = 0;
      analysis_options.max_counter_parity_diagnostics = 0;
    }
    result.report = image.analyze(analysis_options, options.kernel_entry, options.wave_size);
  }
  if (!result.report.supported || !result.report.complete) {
    result.error = "waitcheck analysis failed for " + std::string(waitcheck_target_name(target)) +
                   "[" + std::to_string(code_object_index) + "]";
    if (!result.report.analysis_error.empty()) {
      result.error += ": " + result.report.analysis_error;
    }
  }
  return result;
}

[[nodiscard]] bool merge_code_object_analysis(const CliOptions &options,
                                              const std::string &input_path,
                                              rj_code_target_id_t target,
                                              uint32_t code_object_index,
                                              const CodeObjectAnalysis &result, ScanTotals &totals,
                                              std::string &error) {
  const WaitcheckReport &report = result.report;
  ++totals.code_objects_discovered;
  totals.kernels_discovered += report.kernels_discovered;
  totals.counter_parity_indeterminate_groups += report.counter_parity_indeterminate_groups;
  if (!report.supported || !report.complete) {
    error = result.error;
    return false;
  }

  ++totals.code_objects;
  totals.count_completed_work(report);
  totals.counter_parity_fields += report.counter_parity_fields_checked;
  totals.counter_parity_exact += report.counter_parity_exact;
  totals.counter_underaccounting += report.counter_underaccounting_observed;
  totals.counter_unmodeled_waits += report.counter_unmodeled_wait_observed;

  if (!options.summary_only) {
    print_summary(input_path, target, code_object_index, report, options);
    if (!options.diagnostics_jsonl_path) {
      print_diagnostics(input_path, target, code_object_index, report.diagnostics);
      print_omitted_diagnostics(report.diagnostics_observed - report.diagnostics.size());
    }
    if (options.check_counter_parity && !options.counter_parity_jsonl_path) {
      print_counter_underaccounting(input_path, target, code_object_index, report,
                                    options.max_diagnostics);
    }
  }
  return true;
}

// Only ordinary hazards can be recovered independently. A parity proof for
// a shared wait requires every entry that can reach it.
void recover_kernel_hazards(const CliOptions &options, const std::string &input_path,
                            rj_code_target_id_t target, uint32_t code_object_index,
                            const WaitcheckImage &image,
                            std::span<const WaitcheckKernelInfo> kernels, ScanTotals &totals,
                            JsonlWriter *diagnostic_writer) {
  WaitcheckOptions recovery = make_analysis_options(options);
  recovery.check_counter_parity = false;
  size_t omitted = 0;
  for (const WaitcheckKernelInfo &kernel : kernels) {
    if ((options.kernel_entry && *options.kernel_entry != kernel.entry_offset) ||
        (options.wave_size && *options.wave_size != kernel.wavefront_size)) {
      continue;
    }
    // Use the same entry and wave as repro_argv. An unindexed descriptor
    // may belong to this group even if another descriptor was indexed.
    const WaitcheckReport partial =
        image.analyze(recovery, kernel.entry_offset, kernel.wavefront_size);
    if (!partial.supported || !partial.complete) {
      continue;
    }
    recovery.max_diagnostics -= partial.diagnostics.size();
    if (diagnostic_writer) {
      diagnostic_writer->write(input_path, target, code_object_index, {&kernel, 1},
                               partial.diagnostics);
    } else if (!options.summary_only) {
      print_diagnostics(input_path, target, code_object_index, partial.diagnostics);
      omitted += partial.diagnostics_observed - partial.diagnostics.size();
    }
    totals.count_completed_work(partial);
  }
  if (!diagnostic_writer && !options.summary_only) {
    print_omitted_diagnostics(omitted);
  }
}

void merge_kernel_analysis(CodeObjectAnalysis &code_object_result,
                           const CodeObjectAnalysis &kernel_result, size_t max_diagnostics) {
  WaitcheckReport &combined = code_object_result.report;
  const WaitcheckReport &kernel = kernel_result.report;
  if (combined.arch == rocjitsu::IsaFamily::Invalid) {
    combined.arch = kernel.arch;
  }
  combined.instructions_analyzed += kernel.instructions_analyzed;
  combined.memory_events_tracked += kernel.memory_events_tracked;
  combined.kernels_discovered += kernel.kernels_discovered;
  combined.kernels_analyzed += kernel.kernels_analyzed;
  combined.diagnostics_observed += kernel.diagnostics_observed;
  combined.diagnostics_truncated = combined.diagnostics_truncated || kernel.diagnostics_truncated;
  combined.counter_parity_wait_groups += kernel.counter_parity_wait_groups;
  combined.counter_parity_fields_checked += kernel.counter_parity_fields_checked;
  combined.counter_parity_exact += kernel.counter_parity_exact;
  combined.counter_underaccounting_observed += kernel.counter_underaccounting_observed;
  combined.counter_unmodeled_wait_observed += kernel.counter_unmodeled_wait_observed;
  combined.counter_parity_indeterminate_groups += kernel.counter_parity_indeterminate_groups;
  combined.counter_parity_diagnostics_truncated =
      combined.counter_parity_diagnostics_truncated || kernel.counter_parity_diagnostics_truncated;

  for (const WaitcheckDiagnostic &diagnostic : kernel.diagnostics) {
    if (combined.diagnostics.size() >= max_diagnostics) {
      combined.diagnostics_truncated = true;
      break;
    }
    combined.diagnostics.push_back(diagnostic);
  }
  for (const auto &diagnostic : kernel.counter_underaccounting_diagnostics) {
    if (combined.counter_underaccounting_diagnostics.size() >= max_diagnostics) {
      combined.counter_parity_diagnostics_truncated = true;
      break;
    }
    combined.counter_underaccounting_diagnostics.push_back(diagnostic);
  }

  combined.complete &= kernel.complete;
  if ((!kernel.supported || !kernel.complete) && code_object_result.error.empty()) {
    combined.supported &= kernel.supported;
    combined.analysis_error = kernel.analysis_error;
    code_object_result.error = kernel_result.error;
  }
}

void scan_input(const CliOptions &options, const std::string &input_path, ScanTotals &totals,
                JsonlWriter *diagnostic_writer, JsonlWriter *counter_parity_writer) {
  Executable executable(input_path);
  if (!executable.is_valid()) {
    if (executable.read_failed()) {
      record_analysis_error(input_path, "could not read input", totals);
    } else if (executable.gpu_payload_recognized()) {
      record_analysis_error(input_path, "recognized GPU input failed to parse", totals);
    } else if (options.exhaustive) {
      ignore_input(input_path, "not a supported executable or code object", totals,
                   options.summary_only);
    } else {
      record_analysis_error(input_path, "failed to parse input executable or code object", totals);
    }
    return;
  }

  struct CodeObjectTask {
    rj_code_target_id_t target;
    uint32_t index;
    const AmdGpuCodeObject *code_object;
    std::unique_ptr<WaitcheckImage> image;
    bool whole_object;
    std::vector<size_t> work_item_indices;
  };
  struct WorkItem {
    size_t code_object_task = 0;
    size_t first_kernel = 0;
    size_t kernel_count = 0;
  };
  std::vector<CodeObjectTask> code_object_tasks;
  std::vector<WorkItem> work_items;
  for (rj_code_target_id_t target : supported_targets()) {
    if (options.target && *options.target != target) {
      continue;
    }

    const uint32_t count = executable.num_code_objects(target);
    for (uint32_t index = 0; index < count; ++index) {
      if (options.code_object_index && index != *options.code_object_index) {
        continue;
      }
      code_object_tasks.push_back(
          {target, index, executable.code_object(target, index), {}, false, {}});
    }
  }
  if (code_object_tasks.empty()) {
    const std::string reason =
        options.target ? "no matching " + std::string(waitcheck_target_name(*options.target)) +
                             " code objects found"
                       : "no matching supported code objects found";
    if (options.exhaustive) {
      ignore_input(input_path, reason, totals, options.summary_only);
    } else {
      record_analysis_error(input_path, reason, totals);
    }
    return;
  }
  if (code_object_tasks.size() > 1 && (options.code_object_index || options.kernel_entry)) {
    record_analysis_error(input_path,
                          "ambiguous selection; specify --target and --code-object-index", totals);
    return;
  }
  if ((options.list_kernels || diagnostic_writer || counter_parity_writer) &&
      !util::is_valid_utf8(input_path)) {
    record_analysis_error(input_path, "input path is not valid UTF-8 for JSON output", totals);
    return;
  }
  if (options.list_kernels) {
    for (const auto &task : code_object_tasks) {
      if (!list_kernels(*task.code_object, input_path, task.target, task.index)) {
        ++totals.analysis_errors;
      }
    }
    return;
  }
  for (auto &task : code_object_tasks) {
    task.image =
        std::make_unique<WaitcheckImage>(*task.code_object, waitcheck_arch_for_target(task.target));
    if (diagnostic_writer || counter_parity_writer) {
      for (const auto &kernel : task.image->kernels()) {
        if ((!options.kernel_entry || kernel.entry_offset == *options.kernel_entry) &&
            (!options.wave_size || kernel.wavefront_size == *options.wave_size) &&
            !util::is_valid_utf8(kernel.name)) {
          record_analysis_error(input_path, "kernel name is not valid UTF-8 for JSON output",
                                totals);
          return;
        }
      }
    }
    // Selected entries need scoped descriptor checks. Batching would also hide
    // unindexed descriptors, so fall back to object analysis for partial indexes.
    task.whole_object =
        options.kernel_entry || task.image->kernels().empty() || !task.image->complete();
  }

  // Interleave small bounded kernel batches from different code objects.
  // Generated libraries often place many pathological special-function
  // kernels next to one another, so a large adjacent batch can pin every
  // worker. Four kernels retain analyzer/decoder reuse while bounding that
  // imbalance. Lossless writers use one kernel per item for unambiguous
  // identity.
  const size_t kernel_batch_size =
      diagnostic_writer || counter_parity_writer ? 1 : kKernelBatchSize;
  [[maybe_unused]] const size_t allocator_trim_work_cadence =
      std::max<size_t>(1, kAllocatorTrimKernelCadence / kernel_batch_size);
  size_t max_batch_count = 0;
  for (size_t task_index = 0; task_index < code_object_tasks.size(); ++task_index) {
    CodeObjectTask &task = code_object_tasks[task_index];
    // Parity for one physical wait is shared across every entry that reaches
    // it. Keep all entries in one analyzer so a stronger requirement in one
    // entry can veto a weaker threshold proposed by another.
    if (task.whole_object || options.check_counter_parity) {
      task.work_item_indices.push_back(work_items.size());
      const size_t kernel_count = task.whole_object ? 0 : task.image->kernels().size();
      work_items.push_back({task_index, 0, kernel_count});
    } else {
      max_batch_count =
          std::max(max_batch_count,
                   (task.image->kernels().size() + kernel_batch_size - 1) / kernel_batch_size);
    }
  }
  for (size_t batch_index = 0; batch_index < max_batch_count; ++batch_index) {
    for (size_t task_index = 0; task_index < code_object_tasks.size(); ++task_index) {
      CodeObjectTask &task = code_object_tasks[task_index];
      const size_t first_kernel = batch_index * kernel_batch_size;
      if (task.whole_object || options.check_counter_parity ||
          first_kernel >= task.image->kernels().size()) {
        continue;
      }
      task.work_item_indices.push_back(work_items.size());
      work_items.push_back(
          {task_index, first_kernel,
           std::min(kernel_batch_size, task.image->kernels().size() - first_kernel)});
    }
  }

  std::vector<CodeObjectAnalysis> work_results(work_items.size());
  parallel_for(work_items.size(), options.jobs, [&](size_t work_index) {
    const WorkItem &work = work_items[work_index];
    const CodeObjectTask &task = code_object_tasks[work.code_object_task];
    const auto batch = task.image->kernels().subspan(work.first_kernel, work.kernel_count);
    auto identities = task.whole_object ? task.image->kernels() : batch;
    work_results[work_index] = run_code_object_analysis(
        options, task.target, task.index, *task.image, work.first_kernel, work.kernel_count);
    auto &report = work_results[work_index].report;
    if (options.kernel_entry) {
      // Discovery sorts groups by entry. With no wave selector the API counts
      // all indexed entries, but a CLI replay should count only the requested
      // groups and unindexed descriptors that could belong to that entry.
      const auto matches = std::ranges::equal_range(identities, *options.kernel_entry, {},
                                                    &WaitcheckKernelInfo::entry_offset);
      if (!options.wave_size && report.kernels_discovered >= identities.size()) {
        report.kernels_discovered -= identities.size() - matches.size();
      }
      identities = std::span{matches};
      if (options.wave_size) {
        const auto mode =
            std::ranges::find(identities, *options.wave_size, &WaitcheckKernelInfo::wavefront_size);
        identities = mode == identities.end() ? std::span<const WaitcheckKernelInfo>{}
                                              : std::span{&*mode, 1};
      }
    }
    if (diagnostic_writer) {
      if (report.supported && report.complete) {
        diagnostic_writer->write(input_path, task.target, task.index, identities,
                                 report.diagnostics);
      }
      // Lossless runs can materialize many diagnostics for one kernel. Drop
      // both their strings and the vector allocation before trimming the
      // worker arena; clear() alone retains one high-water capacity in every
      // work-result slot until the whole executable finishes.
      std::vector<WaitcheckDiagnostic>().swap(report.diagnostics);
    }
    if (counter_parity_writer) {
      if (report.supported && report.complete) {
        counter_parity_writer->write(input_path, task.target, task.index, identities,
                                     report.counter_underaccounting_diagnostics);
      }
      std::vector<WaitcheckCounterUnderaccountingDiagnostic>().swap(
          report.counter_underaccounting_diagnostics);
    }
#if defined(__GLIBC__)
    // malloc_trim takes the process-wide allocator lock. Trimming after
    // every small work item serializes the worker pool. A bounded
    // kernel-count cadence still returns pathological CFG arenas during a
    // sweep without putting allocator maintenance on the hot path.
    if (work.kernel_count != 0 && work_index % allocator_trim_work_cadence == 0) {
      malloc_trim(0);
    }
#endif
  });

  for (const CodeObjectTask &task : code_object_tasks) {
    CodeObjectAnalysis result;
    for (size_t work_index : task.work_item_indices) {
      CodeObjectAnalysis &work_result = work_results[work_index];
      if (task.whole_object) {
        result = std::move(work_result);
      } else {
        // JSONL writers have already released their payloads. Every remaining
        // stream is subject to the per-object limit for printed diagnostics.
        merge_kernel_analysis(result, work_result, options.max_diagnostics);
      }
    }
    if ((!result.report.supported || !result.report.complete) &&
        result.report.kernels_discovered != 0) {
      if (diagnostic_writer && !task.whole_object) {
        // Successful batches already published their rows. Even a one-entry
        // batch can fail an object-wide check that the selected entry passes.
        for (size_t work_index : task.work_item_indices) {
          const WaitcheckReport &partial = work_results[work_index].report;
          if (partial.supported && partial.complete) {
            totals.count_completed_work(partial);
          } else {
            const WorkItem &work = work_items[work_index];
            const auto batch = task.image->kernels().subspan(work.first_kernel, work.kernel_count);
            recover_kernel_hazards(options, input_path, task.target, task.index, *task.image, batch,
                                   totals, diagnostic_writer);
          }
        }
      } else {
        recover_kernel_hazards(options, input_path, task.target, task.index, *task.image,
                               task.image->kernels(), totals, diagnostic_writer);
      }
    }
    std::string error;
    if (merge_code_object_analysis(options, input_path, task.target, task.index, result, totals,
                                   error)) {
      continue;
    }
    const WaitcheckReport &report = result.report;
    if (options.kernel_entry && options.wave_size && report.supported &&
        report.kernels_discovered == 0 && report.diagnostics_observed != 0 &&
        !options.summary_only && !diagnostic_writer) {
      // An explicit entry and wave size allow decoding without a descriptor,
      // but the unknown register allocation makes these hazards provisional.
      std::cout << "rj_waitcheck: " << input_path << ":" << waitcheck_target_name(task.target)
                << "[" << task.index << "]:kernel=.text+" << hex_value(*options.kernel_entry)
                << ": provisional hazards=" << report.diagnostics_observed << "\n";
      print_diagnostics(input_path, task.target, task.index, report.diagnostics,
                        /*provisional=*/true);
      print_omitted_diagnostics(report.diagnostics_observed - report.diagnostics.size());
    }
    record_analysis_error(input_path, error, totals);
  }
}

[[nodiscard]] std::optional<std::filesystem::path> resolve_path(const std::filesystem::path &path) {
  std::error_code error;
  const auto absolute = std::filesystem::absolute(path, error);
  if (!error) {
    auto resolved = std::filesystem::weakly_canonical(absolute, error);
    if (!error) {
      return resolved;
    }
  }
  std::cerr << path << ": " << error.message() << "\n";
  return std::nullopt;
}

int run_waitcheck(int argc, char **argv) {
  CliOptions options;
  if (!parse_args(argc, argv, options)) {
    return kUsageError;
  }

  if (options.show_help) {
    return 0;
  }

  if (options.input_paths.empty() ||
      std::ranges::any_of(options.input_paths, &std::string::empty)) {
    std::cerr << "input path is required\n";
    return kUsageError;
  }
  if ((options.diagnostics_jsonl_path || options.counter_parity_jsonl_path) &&
      !util::is_valid_utf8(argv[0])) {
    std::cerr << "executable path is not valid UTF-8 for JSON replay\n";
    return kInputError;
  }
  std::string expansion_error;
  if (!expand_recursive_inputs(options, expansion_error)) {
    std::cerr << expansion_error << "\n";
    return kInputError;
  }

  std::vector<std::filesystem::path> protected_paths(options.input_paths.begin(),
                                                     options.input_paths.end());
  for (const auto &report : {options.diagnostics_jsonl_path, options.counter_parity_jsonl_path}) {
    if (!report) {
      continue;
    }
    const auto output = resolve_path(*report);
    if (!output) {
      return kInputError;
    }
    for (const auto &path : protected_paths) {
      const auto existing = resolve_path(path);
      if (!existing) {
        return kInputError;
      }
      std::error_code error;
      if (*existing == *output || std::filesystem::equivalent(path, *report, error)) {
        std::cerr << "JSONL output path aliases an input or another report: " << *report << "\n";
        return kInputError;
      }
    }
    protected_paths.emplace_back(*report);
  }
  std::ofstream diagnostic_output;
  std::unique_ptr<JsonlWriter> diagnostic_writer;
  if (options.diagnostics_jsonl_path) {
    diagnostic_output.open(*options.diagnostics_jsonl_path,
                           std::ios::binary | std::ios::out | std::ios::trunc);
    if (!diagnostic_output) {
      std::cerr << "failed to open diagnostics JSONL output: " << *options.diagnostics_jsonl_path
                << "\n";
      return kInputError;
    }
    diagnostic_writer =
        std::make_unique<JsonlWriter>(diagnostic_output, std::string(argv[0]), options);
  }
  if (options.diagnostics_jsonl_path && options.counter_parity_jsonl_path) {
    // Opening the first report can materialize a dangling symlink target.
    // Recheck before the second writer can truncate that same file.
    std::error_code alias_error;
    if (std::filesystem::equivalent(*options.diagnostics_jsonl_path,
                                    *options.counter_parity_jsonl_path, alias_error)) {
      std::cerr << "JSONL output path aliases an input or another report: "
                << *options.counter_parity_jsonl_path << "\n";
      return kInputError;
    }
  }
  std::ofstream counter_parity_output;
  std::unique_ptr<JsonlWriter> counter_parity_writer;
  if (options.counter_parity_jsonl_path) {
    counter_parity_output.open(*options.counter_parity_jsonl_path,
                               std::ios::binary | std::ios::out | std::ios::trunc);
    if (!counter_parity_output) {
      std::cerr << "failed to open counter-parity JSONL output: "
                << *options.counter_parity_jsonl_path << "\n";
      return kInputError;
    }
    counter_parity_writer =
        std::make_unique<JsonlWriter>(counter_parity_output, std::string(argv[0]), options);
  }

  ScanTotals totals;
  for (const std::string &input_path : options.input_paths) {
    ++totals.inputs;
    scan_input(options, input_path, totals, diagnostic_writer.get(), counter_parity_writer.get());
  }
  if (options.list_kernels) {
    return totals.analysis_errors ? kInputError : 0;
  }
  for (auto *output : {&diagnostic_output, &counter_parity_output}) {
    if (output->is_open()) {
      output->close();
      if (!*output) {
        std::cerr << "failed to write JSONL output\n";
        return kInputError;
      }
    }
  }

  if (totals.analysis_errors == 0 && totals.code_objects_discovered == 0) {
    record_analysis_error("rj_waitcheck", "no matching code objects", totals);
  }
  const bool incomplete = totals.analysis_errors != 0 ||
                          totals.code_objects != totals.code_objects_discovered ||
                          totals.kernels_analyzed != totals.kernels_discovered;
  if (options.exhaustive || options.summary_only || totals.inputs > 1 ||
      totals.code_objects_discovered > 1 || incomplete) {
    if (options.exhaustive) {
      std::cout << "rj_waitcheck: exhaustive files=" << totals.inputs
                << " ignored=" << totals.ignored;
    } else {
      std::cout << "rj_waitcheck: scanned inputs=" << totals.inputs;
    }
    std::cout << " code-objects=" << totals.code_objects << "/" << totals.code_objects_discovered
              << " kernels=" << totals.kernels_analyzed << "/" << totals.kernels_discovered
              << " instructions=" << totals.instructions_analyzed
              << " memory-events=" << totals.memory_events_tracked
              << " diagnostics=" << (incomplete ? ">=" : "") << totals.diagnostics;
    if (options.check_counter_parity) {
      std::cout << " parity-fields=" << totals.counter_parity_fields
                << " parity-exact=" << totals.counter_parity_exact << " counter-underaccounting="
                << (totals.counter_underaccounting - totals.counter_unmodeled_waits)
                << " unmodeled-waits=" << totals.counter_unmodeled_waits
                << " parity-indeterminate=" << totals.counter_parity_indeterminate_groups;
    }
    std::cout << " analysis-errors=" << totals.analysis_errors;
    if (options.assume_trap_two_aborts) {
      std::cout << " trap-two=abort";
    }
    if (options.assume_gfx101x_scalar_invalidations)
      std::cout << " gfx101x-invalidations=scalar";
    std::cout << "\n";
  }
  if (incomplete) {
    return kInputError;
  }

  if (totals.diagnostics != 0 && !options.no_fail) {
    return kHazardDetected;
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  const int status = run_waitcheck(argc, argv);
  if (!std::cout.flush()) {
    std::cerr << "failed to write standard output\n";
    return kInputError;
  }
  return status;
}
