// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/cli.h"
#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/file_io.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/patch/fault_injection/atomic_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/atomic_wrong_address.h"
#include "rocjitsu/code/patch/fault_injection/barrier_id_scope.h"
#include "rocjitsu/code/patch/fault_injection/barrier_participant_count.h"
#include "rocjitsu/code/patch/fault_injection/drop_barrier.h"
#include "rocjitsu/code/patch/fault_injection/lds_wrong_address.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_weaken_order.h"
#include "rocjitsu/code/patch/fault_injection/ordinary_wrong_address.h"
#include "rocjitsu/isa/target_registry.h"

#include <algorithm>
#include <charconv>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace rocjitsu;

constexpr size_t kMaxImageBytes = 256 * 1024 * 1024;
namespace cli = rocjitsu::cli;

constexpr std::string_view kMutationHelp =
    "\n"
    "List sites for the selected kind and exact kernel entry in this input.\n"
    "--exact is the .text-relative byte offset from --list, decimal or 0x hex:\n"
    "the first member of a barrier, or the LDS instruction. For atomic sites, it selects\n"
    "the complete atomic instruction. Exact takes precedence\n"
    "over the zero-based --ordinal (default 0); invalid exact never falls back.\n"
    "BarrierIdScope requires --exact SIGNAL and --barrier-id ID (no ordinal).\n"
    "Use --dry-run to preview edits. RDNA4 admits -2 as a destination,\n"
    "CDNA5 admits -1 through -4. IDs -2 and -4 are trap-only destinations.\n"
    "BarrierIdScope --named retargets init, every join, signal and wait to a different\n"
    "CDNA5 workgroup ID (1..16). Leave stays fixed. Preview and emission warn if\n"
    "either ID exceeds the descriptor allocation (NAMED_BAR_CNT).\n"
    "BarrierParticipantCount requires --exact SIGNAL and --participant-count N (1..63,\n"
    "different from source). CDNA5 wave32 literal M0 setup only. Masks are unsupported.\n"
    "Split pairs count as one barrier. For DropBarrier use --exact A and\n"
    "--companion-exact B to drop two complete barriers in source order as one mutation.\n"
    "DropBarrier --named selects a CDNA5 immediate lifecycle (ID 1..16) by signal\n"
    "offset or named ordinal. Only the completing signal and wait are dropped.\n"
    "All barriers must be contiguous named runs in a wave32 user kernel.\n"
    "This profile requires the wait immediate to match the joined ID.\n"
    "M0-sourced IDs are excluded. Offline checks do not verify descriptor allocation\n"
    "of the ID, multi-wave workgroups or the participant count read from M0.\n"
    "All participating waves must finish init before the first required signal.\n"
    "A late init resets the shared signal count and can hang the original kernel.\n"
    "DropBarrier --physical lists or selects individual instructions in source order.\n"
    "Use --exact or --ordinal with --physical. RDNA4 also accepts kernels whose\n"
    "only barriers are standalone wait 0 instructions.\n"
    "Selecting either half of a complete pair requires --allow-destructive even for\n"
    "--dry-run. A partial Drop can hang the workload. ROCclr helpers are excluded.\n"
    "--target only asserts the source identity; it cannot override the ELF.\n"
    "Input: extracted little-endian AMDHSA ET_DYN ELF64, at most 256 MiB.\n"
    "Complete builtin split pairs: RDNA4 workgroup; CDNA5 workgroup/cluster.\n"
    "Full s_barrier singletons: RDNA3/CDNA3/CDNA4. See --capabilities for linked\n"
    "concrete target/wave admission. Default logical Drop rejects partial/named/dynamic barriers\n"
    "and shared owners/helpers. Multiple .text sections are not supported.\n"
    "Trap-handler source IDs are rejected. Cluster barriers require a clustered\n"
    "dispatch that activates cluster semantics.\n"
    "LdsWrongAddress admits gfx1100/gfx1200/gfx1201 wave32/wave64 scalar and two-address\n"
    "loads/stores, gfx942/gfx950 wave64 scalar and read2/write2 forms, and\n"
    "gfx1250 wave32 scalar loads/stores and gfx1251 wave32 scalar/two-address forms.\n"
    "Scalar widths: b32/b64/b96/b128.\n"
    "Two-address widths: b32/b64, including stride64 forms, except on gfx1250.\n"
    "Selected subword and transpose forms are also supported.\n"
    "See --capabilities for exact forms. It requires a distinct\n"
    "allocated --address-vgpr for mutation.\n"
    "This argument is an encoded selector; allocation uses the address bank.\n"
    "LDS output lists every affected owner when a helper is shared.\n"
    "Discovery can succeed while replacement growth or branch range prevents emission.\n"
    "The caller supplies its runtime value.\n"
    "AtomicWrongAddress lists all owned atomic sites before form admission.\n"
    "Mutation currently supports gfx1250/gfx1251 wave32 and gfx1200/gfx1201\n"
    "wave32/wave64 flat/global/buffer forms; see --capabilities. It requires a positive\n"
    "--address-delta, at most 8388607 bytes, divisible by four and preserving\n"
    "the operation's natural alignment (8 bytes for 64-bit, 4 for 32-bit and\n"
    "packed pairs; CAS uses the memory element width). The caller must supply\n"
    "an aligned original address and valid source and mutant addresses. Only the\n"
    "immediate offset changes; data, returning behavior, modifiers and waits remain.\n"
    "An unsupported selected form fails without renumbering atomic ordinals.\n"
    "CDNA5 and RDNA4 buffer atomics require a nonnegative original immediate offset.\n"
    "gfx942/gfx950 wave64 and gfx1100 wave32/wave64 flat/global/buffer\n"
    "atomics use their native\n"
    "unsigned12 or signed13 immediate limits.\n"
    "32-bit DS atomics are also supported on gfx942/gfx950 wave64 and\n"
    "gfx1100 wave32/wave64, as well as the modern targets above. DS mutation\n"
    "increments only raw offset0 and requires an aligned result without carry.\n"
    "For two-address exchange this retains the original element-offset policy.\n"
    "AtomicWeakenOrder lists all owned atomic sites in pristine source order and\n"
    "replaces the selected edge's wait/cache instructions with s_nop 0.\n"
    "Edges match machine instruction patterns. A volatile store's wait can match\n"
    "release even for an acquire-only source atomic. The default --order-edge any\n"
    "selects release when present, else acquire. Use --order-edge acquire to test\n"
    "acquire specifically, or --order-edge release to require release. Admits gfx1201\n"
    "wave32/wave64 and gfx1250 wave32 flat/global/buffer atomics, and gfx950/gfx942\n"
    "wave64 and gfx1100 wave32/wave64 flat/global atomics; see --capabilities.\n"
    "CDNA5 requires a store drain after global_wb and a load drain after global_inv.\n"
    "CDNA3/CDNA4 require vmcnt(0) after buffer_wbl2 sc1. Release removes the\n"
    "writeback and LDS-draining waits, including combined vmcnt(0) lgkmcnt(0),\n"
    "and preserves VM-only waits. Acquire removes buffer_inv sc1.\n"
    "RDNA3 release removes the LGKM drain for a recognized LDS store or the VS\n"
    "drain for a vector store pattern. Only the first atomic may step over a\n"
    "leading s_clause. Acquire removes the complete ordered\n"
    "buffer_gl1_inv + buffer_gl0_inv pair atomically. DS atomics remain listed at\n"
    "their source ordinal and fail closed on apply. The atomic data instruction\n"
    "(including TH/return, scope, and offset) and instructions outside the selected\n"
    "members are preserved. ReplaceWithInst trampolines may grow .text,\n"
    "adjust ELF layout, and update descriptor relative entry offsets while\n"
    "preserving resolved kernel entries and all other descriptor fields.\n"
    "OrdinaryWrongAddress lists only bounded acquire-qualified GLOBAL 32-bit loads,\n"
    "using global_load_b32 or global_load_dword with exact wait/cache members\n"
    "and complete affected owners.\n"
    "Mutation supports gfx1250/gfx1251 wave32 profile Cdna5GlobalB32 and\n"
    "gfx1200/gfx1201 wave32/wave64 profile Rdna4GlobalB32; see --capabilities\n"
    "and each listed address_supported value.\n"
    "gfx950/gfx942 wave64 profile Cdna34GlobalDword uses waitcnt vmcnt(0)+buffer_inv.\n"
    "gfx1100 wave32/wave64 profile Rdna3GlobalB32Pair requires waitcnt vmcnt(0)\n"
    "and the complete ordered buffer_gl1_inv + buffer_gl0_inv acquire pair.\n"
    "Legacy GLOBAL loads require at least Agent scope; encoded cache flags are preserved.\n"
    "For ordinary sites --exact selects the qualified load and --ordinal counts\n"
    "qualified loads only. Mutation requires a positive, four-byte-aligned\n"
    "--address-delta, at most 8388607 bytes; the native signed sum must fit and align.\n"
    "Modern profiles use signed24; legacy profiles use signed13.\n"
    "Only the load offset changes; cache/wait/bookkeeping, data and scope remain.\n"
    "CDNA5 scale_offset is preserved; the immediate and delta remain byte offsets.\n"
    "GLOBAL 32-bit acquire loads are eligible for OrdinaryWeakenOrder only when\n"
    "their cache boundary is exclusive to that load. The tool also excludes\n"
    "loads with a redundant covering invalidate before the next payload read.\n"
    "The recipe replaces each selected invalidate with s_nop 0,\n"
    "preserving the load, waits and unrelated cache operations. On RDNA3 it\n"
    "replaces buffer_gl1_inv and buffer_gl0_inv together as one logical mutation.\n"
    "ReplaceWithInst trampolines may grow .text, adjust ELF layout and update\n"
    "descriptor-relative entry offsets while preserving resolved kernel entries\n"
    "and all other descriptor fields. --exact selects a listed load offset.\n"
    "--ordinal counts only listed loads. --address-vgpr and --address-delta are\n"
    "rejected. The listing reports order_supported=1 for eligible loads. The\n"
    "tool checks all replacements together when applying the mutation.\n"
    "Output must be new; existing files, aliases and in-place mutation are refused.\n"
    "Host transformation only; no GPU execution or detector qualification.\n";

std::string_view ordinary_profile_name(OrdinaryAcquireProfile profile) {
  switch (profile) {
  case OrdinaryAcquireProfile::Cdna5GlobalB32:
    return "Cdna5GlobalB32";
  case OrdinaryAcquireProfile::Rdna4GlobalB32:
    return "Rdna4GlobalB32";
  case OrdinaryAcquireProfile::Cdna34GlobalDword:
    return "Cdna34GlobalDword";
  case OrdinaryAcquireProfile::Rdna3GlobalB32Pair:
    return "Rdna3GlobalB32Pair";
  }
  return "Unknown";
}

bool ordinary_address_supported(rj_code_target_id_t target, IsaFamily family,
                                const OrdinaryAcquireSite &site,
                                std::span<const OrdinaryWrongAddressCapability> capabilities,
                                std::span<const KernelDescriptorInfo> kernels) {
  if (site.affected_owners.empty()) {
    return false;
  }
  const int32_t maximum_offset = (site.profile == OrdinaryAcquireProfile::Cdna34GlobalDword ||
                                  site.profile == OrdinaryAcquireProfile::Rdna3GlobalB32Pair)
                                     ? 0xfff
                                     : 0x7fffff;
  // The native recipe requires aligned offsets and room for at least +4 bytes.
  if (site.byte_offset % 4 != 0 || site.byte_offset > maximum_offset - 4) {
    return false;
  }
  for (const FaultMutationOwner &owner : site.affected_owners) {
    const auto matches_owner = [&](const KernelDescriptorInfo &kernel) {
      return kernel.kernel_name == owner.entry && kernel.entry_text_offset == owner.entry_offset &&
             kernel.descriptor_file_offset == owner.descriptor_file_offset;
    };
    if (std::ranges::count_if(kernels, matches_owner) != 1) {
      return false;
    }
    const std::span<const KernelDescriptorInfo>::iterator kernel =
        std::ranges::find_if(kernels, matches_owner);
    const uint32_t wave = kernel_wavefront_size(family, kernel->descriptor);
    if (std::ranges::none_of(capabilities, [&](const OrdinaryWrongAddressCapability &capability) {
          return capability.target == target && capability.wave_size == wave &&
                 capability.profile == site.profile;
        })) {
      return false;
    }
  }
  return true;
}

util::FailureOr<uint64_t> parse_number(std::string_view text, util::DiagnosticEmitter diagnostic) {
  if (!text.starts_with("0x")) {
    return cli::parse_uint(text, diagnostic);
  }
  text.remove_prefix(2);
  uint64_t number = 0;
  const std::from_chars_result parsed =
      std::from_chars(text.data(), text.data() + text.size(), number, 16);
  if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
    return diagnostic.emit() << "expected an unsigned decimal or 0x hexadecimal integer";
  }
  return number;
}

// Mutation requests reject repeated options and empty values rather than using
// the shared parser's last-value-wins policy, which could silently select a new site.
template <typename T> class MutationFlag final : public cli::Flag {
public:
  explicit MutationFlag(cli::FlagInfo info) : Flag(std::move(info)) {}
  const std::optional<T> &value() const { return value_; }
  bool allows_switch_mode() const override { return std::is_same_v<T, bool>; }
  std::string format_value() const override {
    if (!value_) {
      return "unset";
    }
    if constexpr (std::is_same_v<T, std::string>) {
      return *value_;
    } else if constexpr (std::is_same_v<T, bool>) {
      return *value_ ? "true" : "false";
    } else {
      return std::to_string(*value_);
    }
  }

private:
  util::Result parse_value(std::string_view text, util::DiagnosticEmitter diagnostic) override {
    if (value_) {
      return diagnostic.emit() << "duplicate option";
    }
    if (text.empty() || text.starts_with("--")) {
      return diagnostic.emit() << "requires a nonempty value";
    }
    if constexpr (std::is_same_v<T, std::string>) {
      value_ = std::string(text);
    } else if constexpr (std::is_same_v<T, bool>) {
      if (text != "true") {
        return diagnostic.emit() << "expected a bare switch or '=true'";
      }
      value_ = true;
    } else {
      const util::FailureOr<uint64_t> number = parse_number(text, diagnostic);
      if (number.failed()) {
        return util::Result::failure();
      }
      value_ = number.value();
    }
    return util::Result::success();
  }
  std::optional<T> value_;
};

// Exclusive creation also protects aliases and destinations created after argument parsing.
// A failed write/close removes our incomplete output and never reports a mutant.
bool write_new_file(const char *path, std::span<const uint8_t> image) {
  std::FILE *file = std::fopen(path, "wbx");
  if (!file) {
    return false;
  }
  const bool written = std::fwrite(image.data(), 1, image.size(), file) == image.size();
  const bool closed = std::fclose(file) == 0;
  if (!written || !closed) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return false;
  }
  return true;
}

int reject(std::string_view message) {
  std::cerr << "rj_code_mutate: " << message << '\n';
  return 2;
}

std::string_view error_code_name(FaultMutationErrorCode code) {
  switch (code) {
  case FaultMutationErrorCode::None:
    return "None";
  case FaultMutationErrorCode::BadIdentity:
    return "BadIdentity";
  case FaultMutationErrorCode::UnsupportedTarget:
    return "UnsupportedTarget";
  case FaultMutationErrorCode::UnsupportedForm:
    return "UnsupportedForm";
  case FaultMutationErrorCode::AmbiguousSelection:
    return "AmbiguousSelection";
  case FaultMutationErrorCode::IncompleteSelection:
    return "IncompleteSelection";
  case FaultMutationErrorCode::InvalidParameters:
    return "InvalidParameters";
  case FaultMutationErrorCode::ValidationFailure:
    return "ValidationFailure";
  case FaultMutationErrorCode::NoCandidates:
    return "NoCandidates";
  case FaultMutationErrorCode::OrdinalOutOfRange:
    return "OrdinalOutOfRange";
  }
  return "Unknown";
}

int reject(const FaultMutationError &error, std::string_view operation,
           std::optional<uint64_t> known_offset = std::nullopt) {
  std::cerr << "rj_code_mutate: " << operation << " failed: code=" << error_code_name(error.code);
  // Library offsets do not encode presence; callers supply a known CLI coordinate explicitly.
  if (known_offset.has_value()) {
    std::cerr << " offset=" << *known_offset;
  }
  std::cerr << ' ' << error.message << '\n';
  return 2;
}

int finish_stdout() {
  std::cout.flush();
  if (!std::cout) {
    std::cerr << "rj_code_mutate: cannot write/flush stdout\n";
    return 3;
  }
  return 0;
}

int run(int argc, char **argv) {
  cli::Command command("rj_code_mutate");
  command.set_positional_usage("");
  auto input_flag =
      std::make_shared<MutationFlag<std::string>>(cli::FlagInfo{.name = "--input",
                                                                .aliases = {},
                                                                .description = "Input code object",
                                                                .value_placeholder = "FILE"});
  auto kernel_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--kernel",
                    .aliases = {},
                    .description = "Exact descriptor-derived entry",
                    .value_placeholder = "ENTRY"});
  auto output_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--output",
                    .aliases = {},
                    .description = "Create a new mutant file",
                    .value_placeholder = "NEW-FILE"});
  auto kind_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--kind",
                    .aliases = {},
                    .description = "Mutation kind (default: DropBarrier)",
                    .value_placeholder = "KIND"});
  auto target_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--target",
                    .aliases = {},
                    .description = "Assert the source target",
                    .value_placeholder = "GFX-NAME"});
  auto exact_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--exact",
                    .aliases = {},
                    .description = "Exact site .text byte offset",
                    .value_placeholder = "TEXT-OFFSET"});
  auto named_flag = std::make_shared<MutationFlag<bool>>(
      cli::FlagInfo{.name = "--named",
                    .aliases = {},
                    .description = "Select a named DropBarrier or BarrierIdScope lifecycle",
                    .value_mode = cli::ValueMode::Switch});
  auto physical_flag = std::make_shared<MutationFlag<bool>>(
      cli::FlagInfo{.name = "--physical",
                    .aliases = {},
                    .description = "Select one physical DropBarrier instruction",
                    .value_mode = cli::ValueMode::Switch});
  auto destructive_flag = std::make_shared<MutationFlag<bool>>(
      cli::FlagInfo{.name = "--allow-destructive",
                    .aliases = {},
                    .description = "Permit a physical half-pair Drop (may hang)",
                    .value_mode = cli::ValueMode::Switch});
  auto barrier_id_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--barrier-id",
                    .aliases = {},
                    .description = "Destination ID for BarrierIdScope",
                    .value_placeholder = "ID"});
  auto count_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--participant-count",
                    .aliases = {},
                    .description = "Target count for BarrierParticipantCount",
                    .value_placeholder = "N"});
  auto mask_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--participant-mask",
                    .aliases = {},
                    .description = "Unsupported for literal M0 barriers (count only)",
                    .value_placeholder = "MASK"});
  auto dry_run_flag = std::make_shared<MutationFlag<bool>>(cli::FlagInfo{
      .name = "--dry-run",
      .aliases = {},
      .description = "Preview a physical Drop, barrier ID or participant count change",
      .value_mode = cli::ValueMode::Switch});
  auto companion_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--companion-exact",
                    .aliases = {},
                    .description = "Second complete DropBarrier offset (requires --exact)",
                    .value_placeholder = "TEXT-OFFSET"});
  auto ordinal_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--ordinal",
                    .aliases = {},
                    .description = "Site ordinal (default: 0)",
                    .value_placeholder = "N"});
  auto address_vgpr_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--address-vgpr",
                    .aliases = {},
                    .description = "Encoded LDS address VGPR selector",
                    .value_placeholder = "N"});
  auto address_delta_flag = std::make_shared<MutationFlag<uint64_t>>(
      cli::FlagInfo{.name = "--address-delta",
                    .aliases = {},
                    .description = "Positive atomic or ordinary byte delta preserving alignment",
                    .value_placeholder = "N"});
  auto order_edge_flag = std::make_shared<MutationFlag<std::string>>(
      cli::FlagInfo{.name = "--order-edge",
                    .aliases = {},
                    .description = "Atomic ordering edge to weaken (any|release|acquire)",
                    .value_placeholder = "EDGE"});
  auto list_flag = std::make_shared<MutationFlag<bool>>(
      cli::FlagInfo{.name = "--list",
                    .aliases = {},
                    .description = "List sites for the selected mutation kind",
                    .value_mode = cli::ValueMode::Switch});
  auto capabilities_flag = std::make_shared<MutationFlag<bool>>(
      cli::FlagInfo{.name = "--capabilities",
                    .aliases = {},
                    .description = "List supported target/wave forms and exit",
                    .value_mode = cli::ValueMode::Switch});
  auto help_flag =
      std::make_shared<MutationFlag<bool>>(cli::FlagInfo{.name = "--help",
                                                         .aliases = {},
                                                         .description = "Show help and exit",
                                                         .value_mode = cli::ValueMode::Switch});
  auto report = [](std::string_view message) { std::cerr << message << '\n'; };
  util::DiagnosticEmitter diagnostic(report);
  if (command
          .add_flags("Mutation",
                     {input_flag, kernel_flag, output_flag, kind_flag, target_flag, exact_flag,
                      named_flag, physical_flag, destructive_flag, dry_run_flag, barrier_id_flag,
                      count_flag, mask_flag, companion_flag, ordinal_flag, address_vgpr_flag,
                      address_delta_flag, order_edge_flag, list_flag},
                     diagnostic)
          .failed() ||
      command.add_flags("Information", {capabilities_flag, help_flag}, diagnostic).failed()) {
    return 2;
  }
  const std::vector<std::string_view> arguments(argv + 1, argv + argc);
  const util::FailureOr<cli::ParsedArguments> parsed = cli::parse(command, arguments, diagnostic);
  if (parsed.failed()) {
    return 2;
  }
  if (!parsed.value().positional.empty() || parsed.value().saw_separator) {
    return reject("positional arguments are not supported");
  }
  if ((help_flag->value() || capabilities_flag->value()) && argc != 2) {
    return reject("--help and --capabilities must be used alone");
  }
  if (help_flag->value()) {
    std::cout << cli::format_help(command) << kMutationHelp;
    return finish_stdout();
  }
  if (capabilities_flag->value()) {
    for (const FaultMutationCapability &capability : fault_mutation_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      if (capability.form == StaticBarrierForm::BuiltinSplitPair) {
        std::cout << "kind=BarrierIdScope target=" << target->id << " wave=" << capability.wave_size
                  << " form=split-pair exact=signal destinations="
                  << (capability.architecture == IsaFamily::Cdna5 ? "-1,-2,-3,-4" : "-2")
                  << " admission=canonical-user-pair,different-id\n";
      }
      if (capability.named_drop) {
        std::cout
            << "kind=BarrierParticipantCount target=" << target->id
            << " wave=" << capability.wave_size
            << " form=literal-m0 exact=signal counts=1..63 admission=named-1..16,different-count\n";
        std::cout << "kind=BarrierIdScope target=" << target->id << " wave=" << capability.wave_size
                  << " form=named-lifecycle exact=signal destinations=1..16 "
                     "admission=immediate,different-id\n";
      }
      std::cout << "kind=DropBarrier target=" << target->id << " wave=" << capability.wave_size
                << " form="
                << (capability.form == StaticBarrierForm::BuiltinSplitPair ? "split-pair"
                                                                           : "full-singleton")
                << " named=" << (capability.named_drop ? "immediate-1..16" : "none") << " physical="
                << (capability.physical_forms.empty() ? "none" : capability.physical_forms)
                << " admission=" << capability.admission << '\n';
    }
    for (const LdsCapability &capability : lds_wrong_address_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      std::cout << "kind=LdsWrongAddress target=" << target->id << " wave=" << capability.wave_size
                << " form=" << capability.form << " admission=proven-all-owners\n";
    }
    for (const AtomicCapability &capability : atomic_wrong_address_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      std::cout << "kind=AtomicWrongAddress target=" << target->id
                << " wave=" << capability.wave_size << " form=" << capability.form
                << " admission=proven-all-owners\n";
    }
    for (const AtomicOrderCapability &capability : atomic_weaken_order_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      std::cout << "kind=AtomicWeakenOrder target=" << target->id
                << " wave=" << capability.wave_size << " family=" << capability.family
                << " admission=proven-all-owners\n";
    }
    for (const OrdinaryWrongAddressCapability &capability : ordinary_wrong_address_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      std::cout << "kind=OrdinaryWrongAddress target=" << target->id
                << " wave=" << capability.wave_size
                << " profile=" << ordinary_profile_name(capability.profile)
                << " admission=proven-all-owners\n";
    }
    for (const OrdinaryWeakenOrderCapability &capability : ordinary_weaken_order_capabilities()) {
      const IsaTargetBinding *target = default_isa_target_registry().find_target(capability.target);
      std::cout << "kind=OrdinaryWeakenOrder target=" << target->id
                << " wave=" << capability.wave_size
                << " profile=" << ordinary_profile_name(capability.profile)
                << " admission=proven-all-owners\n";
    }
    return finish_stdout();
  }
  const std::string input = input_flag->value().value_or("");
  const std::string output = output_flag->value().value_or("");
  const std::string kernel = kernel_flag->value().value_or("");
  const std::string kind = kind_flag->value().value_or("DropBarrier");
  const std::string target_assertion = target_flag->value().value_or("");
  const std::optional<uint64_t> exact = exact_flag->value();
  const uint64_t requested_ordinal = ordinal_flag->value().value_or(0);
  if (requested_ordinal > SIZE_MAX) {
    return reject("invalid unsigned integer for --ordinal");
  }
  const size_t ordinal = static_cast<size_t>(requested_ordinal);
  std::optional<uint32_t> address_vgpr = std::nullopt;
  if (address_vgpr_flag->value()) {
    const uint64_t requested_address_vgpr = *address_vgpr_flag->value();
    if (requested_address_vgpr > UINT32_MAX) {
      return reject("invalid unsigned integer for --address-vgpr");
    }
    address_vgpr = static_cast<uint32_t>(requested_address_vgpr);
  }
  std::optional<uint32_t> address_delta = std::nullopt;
  if (address_delta_flag->value()) {
    const uint64_t requested_address_delta = *address_delta_flag->value();
    if (requested_address_delta > UINT32_MAX) {
      return reject("invalid unsigned integer for --address-delta");
    }
    address_delta = static_cast<uint32_t>(requested_address_delta);
  }
  const bool list = list_flag->value().value_or(false);
  const std::optional<uint64_t> companion = companion_flag->value();
  const bool physical = physical_flag->value().value_or(false);
  const bool destructive = destructive_flag->value().value_or(false);
  const bool dry_run = dry_run_flag->value().value_or(false);
  const bool named = named_flag->value().value_or(false);
  const bool participants = kind == "BarrierParticipantCount";
  if ((count_flag->value() || mask_flag->value()) && (!participants || list)) {
    return reject("participant options require a BarrierParticipantCount mutation");
  }
  if (participants && !list &&
      (!exact || ordinal_flag->value() || (!count_flag->value() && !mask_flag->value()) ||
       count_flag->value().value_or(0) > UINT32_MAX ||
       mask_flag->value().value_or(0) > UINT32_MAX)) {
    return reject(
        "BarrierParticipantCount requires --exact and --participant-count without --ordinal");
  }
  const bool retarget = kind == "BarrierIdScope";
  const BarrierIdProfile id_profile = named ? BarrierIdProfile::Named : BarrierIdProfile::Builtin;
  if (named && ((!retarget && kind != "DropBarrier") || physical || companion)) {
    return reject(
        "--named requires DropBarrier or BarrierIdScope without --physical or --companion-exact");
  }
  if (physical && (kind != "DropBarrier" || companion)) {
    return reject("--physical requires DropBarrier without --companion-exact");
  }
  std::optional<int32_t> destination;
  if (barrier_id_flag->value()) {
    if (!retarget || list) {
      return reject("--barrier-id requires a BarrierIdScope mutation");
    }
    const std::string &value = *barrier_id_flag->value();
    int32_t id = 0;
    const char *end = value.data() + value.size();
    const std::from_chars_result parsed_id = std::from_chars(value.data(), end, id);
    if (parsed_id.ec != std::errc{} || parsed_id.ptr != end) {
      return reject("expected signed decimal --barrier-id");
    }
    destination = id;
  }
  if (retarget && !list && (!exact || ordinal_flag->value() || !destination)) {
    return reject("BarrierIdScope requires --exact and --barrier-id without --ordinal");
  }
  if (destructive && (!physical || list)) {
    return reject("--allow-destructive requires physical Drop selection");
  }
  if (dry_run && ((!participants && !retarget && !physical) || list || output_flag->value())) {
    return reject("--dry-run requires physical Drop, BarrierParticipantCount or BarrierIdScope "
                  "without --list or --output");
  }
  if (companion && (kind != "DropBarrier" || !exact || list)) {
    return reject("--companion-exact requires a DropBarrier mutation with --exact");
  }
  if (input.empty() || kernel.empty() ||
      (list ? output_flag->value().has_value() || exact.has_value() ||
                  ordinal_flag->value().has_value()
            : !dry_run && output.empty())) {
    std::cerr << cli::format_help(command) << kMutationHelp;
    return reject("require input, exact kernel, and --list, --dry-run or --output");
  }
  if (!participants && !retarget && kind != "DropBarrier" && kind != "LdsWrongAddress" &&
      kind != "AtomicWrongAddress" && kind != "AtomicWeakenOrder" &&
      kind != "OrdinaryWrongAddress" && kind != "OrdinaryWeakenOrder") {
    return reject("unsupported mutation kind: " + kind);
  }
  if ((kind != "LdsWrongAddress" && address_vgpr) || (list && address_vgpr)) {
    return reject("--address-vgpr applies only to LdsWrongAddress mutation");
  }
  if (((kind != "AtomicWrongAddress" && kind != "OrdinaryWrongAddress") && address_delta) ||
      (list && address_delta)) {
    return reject(
        "--address-delta applies only to AtomicWrongAddress or OrdinaryWrongAddress mutation");
  }
  if ((kind != "AtomicWeakenOrder" && order_edge_flag->value()) ||
      (list && order_edge_flag->value())) {
    return reject("--order-edge applies only to AtomicWeakenOrder mutation");
  }
  AtomicOrderEdge order_edge = AtomicOrderEdge::Any;
  if (order_edge_flag->value()) {
    const std::string &edge_text = *order_edge_flag->value();
    if (edge_text == "any") {
      order_edge = AtomicOrderEdge::Any;
    } else if (edge_text == "release") {
      order_edge = AtomicOrderEdge::Release;
    } else if (edge_text == "acquire") {
      order_edge = AtomicOrderEdge::Acquire;
    } else {
      return reject("invalid --order-edge value (expected any, release, or acquire): " + edge_text);
    }
  }
  const util::FailureOr<std::vector<char>> bytes =
      detail::read_file_bytes(input.c_str(), kMaxImageBytes);
  if (bytes.failed() || bytes.value().empty()) {
    return reject("cannot read bounded input code object (regular file, 1..256 MiB)");
  }
  const FaultMutationContext context(
      std::span(reinterpret_cast<const uint8_t *>(bytes.value().data()), bytes.value().size()));
  FaultMutationError error;
  if (kind == "AtomicWrongAddress") {
    const FailureOr<AtomicInventory> inventory =
        discover_atomic_wrong_address(context, kernel, error);
    if (inventory.failed()) {
      return reject(error, "discovery");
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      size_t index = 0;
      for (const AtomicSite &site : inventory.value().sites()) {
        std::cout << "ordinal=" << index++ << " exact=" << site.offset
                  << " size=" << site.instruction_size << " byte_offset=";
        if (site.byte_offset) {
          std::cout << *site.byte_offset;
        } else {
          std::cout << "unknown";
        }
        std::cout << " address_supported=" << site.address_supported << " target=" << target->id
                  << " form=" << site.form << " affected_owners=" << site.affected_owners.size();
        for (const FaultMutationOwner &owner : site.affected_owners) {
          std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                    << owner.descriptor_file_offset;
        }
        std::cout << '\n';
      }
      return finish_stdout();
    }
    AtomicSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (exact) {
      const std::span<const AtomicSite> sites = inventory.value().sites();
      const std::span<const AtomicSite>::iterator found =
          std::ranges::find(sites, *exact, &AtomicSite::offset);
      if (found == sites.end()) {
        return reject({.code = FaultMutationErrorCode::InvalidParameters,
                       .offset = *exact,
                       .message = "no atomic site at the requested offset"},
                      "selection", exact);
      }
      selector.ordinal = static_cast<size_t>(found - sites.begin());
    }
    const FailureOr<AtomicSelection> selection =
        select_atomic_wrong_address(inventory.value(), selector, error);
    if (selection.failed()) {
      return reject(error, "selection");
    }
    const FailureOr<AtomicResult> mutant =
        apply_atomic_wrong_address(context, selection.value(), address_delta, error);
    if (mutant.failed()) {
      return reject(error, "mutation");
    }
    if (!write_new_file(output.c_str(), mutant.value().image)) {
      std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
      return 3;
    }
    std::cout << "kind=AtomicWrongAddress target=" << target->id
              << " exact=" << selection.value().site().offset << " address_delta=" << *address_delta
              << " logical_mutations=" << mutant.value().logical_mutation_count
              << " output_bytes=" << mutant.value().image.size()
              << " affected_owners=" << selection.value().site().affected_owners.size();
    for (const FaultMutationOwner &owner : selection.value().site().affected_owners) {
      std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                << owner.descriptor_file_offset;
    }
    std::cout << '\n';
    return finish_stdout();
  }
  if (kind == "AtomicWeakenOrder") {
    const FailureOr<AtomicOrderInventory> inventory =
        discover_atomic_weaken_order(context, kernel, error);
    if (inventory.failed()) {
      return reject(error, "discovery");
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      size_t index = 0;
      for (const AtomicOrderSite &site : inventory.value().sites()) {
        std::cout << "ordinal=" << index++ << " exact=" << site.offset
                  << " size=" << site.instruction_size
                  << " order_supported=" << site.order_supported << " target=" << target->id
                  << " form=" << site.form << " release_members=" << site.release_members.size()
                  << " acquire_members=" << site.acquire_members.size();
        for (const AtomicOrderMember &member : site.release_members) {
          std::cout << " release=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        for (const AtomicOrderMember &member : site.acquire_members) {
          std::cout << " acquire=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        std::cout << " affected_owners=" << site.affected_owners.size();
        for (const FaultMutationOwner &owner : site.affected_owners) {
          std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                    << owner.descriptor_file_offset;
        }
        std::cout << '\n';
      }
      return finish_stdout();
    }
    AtomicOrderSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (exact) {
      const std::span<const AtomicOrderSite> sites = inventory.value().sites();
      const std::span<const AtomicOrderSite>::iterator found =
          std::ranges::find(sites, *exact, &AtomicOrderSite::offset);
      if (found == sites.end()) {
        return reject({.code = FaultMutationErrorCode::InvalidParameters,
                       .offset = *exact,
                       .message = "no atomic site at the requested offset"},
                      "selection", exact);
      }
      selector.ordinal = static_cast<size_t>(found - sites.begin());
    }
    const FailureOr<AtomicOrderSelection> selection =
        select_atomic_weaken_order(inventory.value(), selector, error);
    if (selection.failed()) {
      return reject(error, "selection");
    }
    const FailureOr<AtomicOrderResult> mutant =
        apply_atomic_weaken_order(context, selection.value(), order_edge, error);
    if (mutant.failed()) {
      return reject(error, "mutation");
    }
    if (!write_new_file(output.c_str(), mutant.value().image)) {
      std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
      return 3;
    }
    const std::string_view applied_edge_name =
        mutant.value().applied_edge == AtomicOrderEdge::Release ? "release" : "acquire";
    std::cout << "kind=AtomicWeakenOrder target=" << target->id
              << " exact=" << selection.value().site().offset << " edge=" << applied_edge_name
              << " logical_mutations=" << mutant.value().logical_mutation_count
              << " physical_edits=" << mutant.value().physical_edit_count
              << " output_bytes=" << mutant.value().image.size()
              << " affected_owners=" << selection.value().site().affected_owners.size();
    for (const FaultMutationOwner &owner : selection.value().site().affected_owners) {
      std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                << owner.descriptor_file_offset;
    }
    std::cout << '\n';
    return finish_stdout();
  }
  if (kind == "OrdinaryWrongAddress") {
    const FailureOr<OrdinaryAcquireInventory> inventory =
        discover_ordinary_acquires(context, kernel, error);
    if (inventory.failed()) {
      return reject(error, "discovery");
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    const IsaTargetDescriptor *binding =
        default_isa_target_registry().find(context.source().target_id());
    if (!target || !binding) {
      return reject({.code = FaultMutationErrorCode::UnsupportedTarget,
                     .message = "missing ordinary target binding"},
                    "discovery");
    }
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      const Section &text = *context.source().text_sections().front();
      const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(
          context.image(), text.sectionOffset(), text.size(), text.sectionHeaderIndex());
      const std::vector<OrdinaryWrongAddressCapability> capabilities =
          ordinary_wrong_address_capabilities();
      size_t index = 0;
      for (const OrdinaryAcquireSite &site : inventory.value().sites()) {
        std::cout << "ordinal=" << index++ << " exact=" << site.offset
                  << " size=" << site.instruction_size << " byte_offset=" << site.byte_offset
                  << " address_supported="
                  << ordinary_address_supported(target->public_id, binding->family, site,
                                                capabilities, kernels)
                  << " target=" << target->id << " form=" << site.form
                  << " profile=" << ordinary_profile_name(site.profile) << " raw_scope=";
        if (site.raw_scope) {
          std::cout << *site.raw_scope;
        } else {
          std::cout << "implicit";
        }
        std::cout << " container=" << site.container_name << ':' << site.container_entry << ':'
                  << site.container_size << " cache_members=" << site.cache_members.size()
                  << " wait_members=" << site.wait_members.size();
        for (const OrdinaryAcquireMember &member : site.cache_members) {
          std::cout << " cache=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        for (const OrdinaryAcquireMember &member : site.wait_members) {
          std::cout << " wait=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        std::cout << " affected_owners=" << site.affected_owners.size();
        for (const FaultMutationOwner &owner : site.affected_owners) {
          std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                    << owner.descriptor_file_offset;
        }
        std::cout << '\n';
      }
      return finish_stdout();
    }
    OrdinaryAcquireSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (exact) {
      const std::span<const OrdinaryAcquireSite> sites = inventory.value().sites();
      const std::span<const OrdinaryAcquireSite>::iterator found =
          std::ranges::find(sites, *exact, &OrdinaryAcquireSite::offset);
      if (found == sites.end()) {
        return reject({.code = FaultMutationErrorCode::InvalidParameters,
                       .offset = *exact,
                       .message = "no qualified acquire load at the requested offset"},
                      "selection", exact);
      }
      selector.ordinal = static_cast<size_t>(found - sites.begin());
    }
    const FailureOr<OrdinaryAcquireSelection> selection =
        select_ordinary_acquire(inventory.value(), selector, error);
    if (selection.failed()) {
      return reject(error, "selection");
    }
    const FailureOr<OrdinaryWrongAddressResult> mutant =
        apply_ordinary_wrong_address(context, selection.value(), address_delta, error);
    if (mutant.failed()) {
      return reject(error, "mutation");
    }
    if (!write_new_file(output.c_str(), mutant.value().image)) {
      std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
      return 3;
    }
    const OrdinaryAcquireSite &site = selection.value().site();
    std::cout << "kind=OrdinaryWrongAddress target=" << target->id << " exact=" << site.offset
              << " address_delta=" << *address_delta
              << " profile=" << ordinary_profile_name(site.profile)
              << " logical_mutations=" << mutant.value().logical_mutation_count
              << " output_bytes=" << mutant.value().image.size()
              << " affected_owners=" << site.affected_owners.size();
    for (const FaultMutationOwner &owner : site.affected_owners) {
      std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                << owner.descriptor_file_offset;
    }
    std::cout << '\n';
    return finish_stdout();
  }
  if (kind == "OrdinaryWeakenOrder") {
    const FailureOr<OrdinaryAcquireInventory> inventory =
        discover_ordinary_weaken_order(context, kernel, error);
    if (inventory.failed()) {
      return reject(error, "discovery");
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target) {
      return reject({.code = FaultMutationErrorCode::UnsupportedTarget,
                     .message = "missing ordinary target binding"},
                    "discovery");
    }
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      size_t index = 0;
      for (const OrdinaryAcquireSite &site : inventory.value().sites()) {
        std::cout << "ordinal=" << index++ << " exact=" << site.offset
                  << " size=" << site.instruction_size << " order_supported=1"
                  << " target=" << target->id << " form=" << site.form
                  << " profile=" << ordinary_profile_name(site.profile) << " raw_scope=";
        if (site.raw_scope) {
          std::cout << *site.raw_scope;
        } else {
          std::cout << "implicit";
        }
        std::cout << " container=" << site.container_name << ':' << site.container_entry << ':'
                  << site.container_size << " cache_members=" << site.cache_members.size()
                  << " wait_members=" << site.wait_members.size();
        for (const OrdinaryAcquireMember &member : site.cache_members) {
          std::cout << " cache=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        for (const OrdinaryAcquireMember &member : site.wait_members) {
          std::cout << " wait=" << member.offset << ':' << member.instruction_size << ':'
                    << member.form;
        }
        std::cout << " affected_owners=" << site.affected_owners.size();
        for (const FaultMutationOwner &owner : site.affected_owners) {
          std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                    << owner.descriptor_file_offset;
        }
        std::cout << '\n';
      }
      return finish_stdout();
    }
    OrdinaryAcquireSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (exact) {
      const std::span<const OrdinaryAcquireSite> sites = inventory.value().sites();
      const std::span<const OrdinaryAcquireSite>::iterator found =
          std::ranges::find(sites, *exact, &OrdinaryAcquireSite::offset);
      if (found == sites.end()) {
        return reject({.code = FaultMutationErrorCode::InvalidParameters,
                       .offset = *exact,
                       .message = "no acquire load eligible for OrdinaryWeakenOrder "
                                  "at the requested offset"},
                      "selection", exact);
      }
      selector.ordinal = static_cast<size_t>(found - sites.begin());
    }
    const FailureOr<OrdinaryAcquireSelection> selection =
        select_ordinary_acquire(inventory.value(), selector, error);
    if (selection.failed()) {
      return reject(error, "selection");
    }
    const FailureOr<OrdinaryWeakenOrderResult> mutant =
        apply_ordinary_weaken_order(context, selection.value(), error);
    if (mutant.failed()) {
      return reject(error, "mutation");
    }
    if (!write_new_file(output.c_str(), mutant.value().image)) {
      std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
      return 3;
    }
    const OrdinaryAcquireSite &site = selection.value().site();
    std::cout << "kind=OrdinaryWeakenOrder target=" << target->id << " exact=" << site.offset
              << " profile=" << ordinary_profile_name(site.profile)
              << " logical_mutations=" << mutant.value().logical_mutation_count
              << " physical_edits=" << mutant.value().physical_edit_count
              << " cache_members=" << site.cache_members.size()
              << " output_bytes=" << mutant.value().image.size()
              << " affected_owners=" << site.affected_owners.size();
    for (const FaultMutationOwner &owner : site.affected_owners) {
      std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                << owner.descriptor_file_offset;
    }
    std::cout << '\n';
    return finish_stdout();
  }
  if (kind == "LdsWrongAddress") {
    const FailureOr<LdsInventory> inventory = discover_lds_wrong_address(context, kernel, error);
    if (inventory.failed()) {
      return reject(error, "discovery");
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      size_t index = 0;
      for (const LdsSite &site : inventory.value().sites()) {
        std::cout << "ordinal=" << index++ << " exact=" << site.offset
                  << " address_vgpr=" << site.address_vgpr << " address_bank=" << site.address_bank
                  << " target=" << target->id << " form=" << site.form
                  << " affected_owners=" << site.affected_owners.size();
        for (const FaultMutationOwner &owner : site.affected_owners) {
          std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                    << owner.descriptor_file_offset;
        }
        std::cout << '\n';
      }
      return finish_stdout();
    }
    LdsSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (exact) {
      const std::span<const LdsSite> sites = inventory.value().sites();
      const std::span<const LdsSite>::iterator found =
          std::ranges::find(sites, *exact, &LdsSite::offset);
      if (found == sites.end()) {
        return reject({.code = FaultMutationErrorCode::InvalidParameters,
                       .offset = *exact,
                       .message = "no LDS site at the requested offset"},
                      "selection", exact);
      }
      selector.ordinal = static_cast<size_t>(found - sites.begin());
    }
    const FailureOr<LdsSelection> selection =
        select_lds_wrong_address(inventory.value(), selector, error);
    if (selection.failed()) {
      return reject(error, "selection");
    }
    const FailureOr<LdsResult> mutant =
        apply_lds_wrong_address(context, selection.value(), address_vgpr, error);
    if (mutant.failed()) {
      return reject(error, "mutation");
    }
    if (!write_new_file(output.c_str(), mutant.value().image)) {
      std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
      return 3;
    }
    std::cout << "kind=LdsWrongAddress target=" << target->id
              << " exact=" << selection.value().site().offset << " address_vgpr=" << *address_vgpr
              << " logical_mutations=1 output_bytes=" << mutant.value().image.size()
              << " affected_owners=" << selection.value().site().affected_owners.size();
    for (const FaultMutationOwner &owner : selection.value().site().affected_owners) {
      std::cout << " owner=" << owner.entry << ':' << owner.entry_offset << ':'
                << owner.descriptor_file_offset;
    }
    std::cout << '\n';
    return finish_stdout();
  }
  if (participants) {
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target || (!target_assertion.empty() && target_assertion != target->id)) {
      return reject("target assertion does not match source ELF identity");
    }
    if (list) {
      const FailureOr<BarrierCountInventory> inventory =
          discover_barrier_participant_count(context, kernel, error);
      if (inventory.failed()) {
        return reject(error, "discovery");
      }
      for (const NamedBarrierLifecycle &run : inventory.value().lifecycles) {
        std::cout << "exact=" << run.pair.members.front().offset << " target=" << target->id
                  << " section=" << inventory.value().section.index
                  << " form=literal-m0 id=" << run.pair.barrier_id
                  << " count=" << run.count_setup->count << " setup=" << run.count_setup->mov.offset
                  << ":8 init=" << run.init.offset << " joins=";
        for (size_t index = 0; index < run.joins.size(); ++index) {
          std::cout << (index == 0 ? "" : ",") << run.joins[index].offset;
        }
        std::cout << " wait=" << run.pair.members.back().offset << " leave=" << run.leave.offset
                  << '\n';
      }
      return finish_stdout();
    }
    const FailureOr<BarrierCountPlan> selected = plan_barrier_participant_count(
        context, kernel, exact, count_flag->value(), error, mask_flag->value());
    if (selected.failed()) {
      return reject(error, "selection");
    }
    const BarrierCountPlan &plan = selected.value();
    const NamedBarrierLifecycle &run = plan.lifecycle();
    std::cerr << plan.warning()
              << "\nExecution and detector qualification have not been performed.\n";
    if (!std::cerr) {
      return 3;
    }
    size_t output_bytes = 0;
    if (!dry_run) {
      const FailureOr<BarrierCountResult> result =
          apply_barrier_participant_count(context, plan, error);
      if (result.failed()) {
        return reject(error, "mutation");
      }
      if (!write_new_file(output.c_str(), result.value().image)) {
        std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
        return 3;
      }
      output_bytes = result.value().image.size();
    }
    std::cout << "kind=BarrierParticipantCount target=" << target->id << " exact=" << *exact
              << " id=" << run.pair.barrier_id << " count=" << run.count_setup->count
              << " target_count=" << plan.target_count() << " setup=" << run.count_setup->mov.offset
              << ":8" << (dry_run ? " dry_run=true planned=1" : " logical_mutations=1")
              << " physical_edits=1 output_bytes=" << output_bytes << '\n';
    return finish_stdout();
  }
  if (retarget && !list) {
    const FailureOr<BarrierIdPlan> selected =
        plan_barrier_id_scope(context, kernel, exact, destination, error, id_profile);
    if (selected.failed()) {
      // Planning also runs discovery, whose failures can precede the offset lookup.
      return reject(error, "selection",
                    error.code == FaultMutationErrorCode::InvalidParameters ? exact : std::nullopt);
    }
    const IsaTargetBinding *target =
        default_isa_target_registry().find_target(context.source().target_id());
    if (!target_assertion.empty() && target_assertion != target->id) {
      return reject("target assertion does not match source ELF identity");
    }
    const BarrierIdPlan &plan = selected.value();
    const StaticBarrier &pair = plan.barrier();
    for (const std::string_view warning : plan.warnings()) {
      std::cerr << warning << '\n';
    }
    std::cerr << "Execution and detector qualification have not been performed.\n";
    if (!std::cerr) {
      return 3;
    }
    size_t output_bytes = 0;
    size_t physical_edits = plan.edits().size();
    if (!dry_run) {
      const FailureOr<BarrierIdResult> result = apply_barrier_id_scope(context, plan, error);
      if (result.failed()) {
        return reject(error, "mutation");
      }
      if (!write_new_file(output.c_str(), result.value().image)) {
        std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
        return 3;
      }
      physical_edits = result.value().physical_edit_count;
      output_bytes = result.value().image.size();
    }
    std::cout << "kind=BarrierIdScope target=" << target->id << " exact=" << *exact
              << " wait=" << pair.members.back().offset << " id=" << pair.barrier_id << " scope="
              << (pair.scope == StaticBarrierScope::Workgroup ? "workgroup" : "cluster")
              << " target_id=" << plan.destination().id << " target_scope="
              << (plan.destination().scope == StaticBarrierScope::Workgroup ? "workgroup"
                                                                            : "cluster")
              << (dry_run ? " dry_run=true planned=1" : " logical_mutations=1")
              << " members=" << plan.member_count();
    if (plan.lifecycle()) {
      std::cout << " named=true physical_edits=" << physical_edits << " edits=";
      for (const BarrierIdEdit &edit : plan.edits()) {
        std::cout << (edit.source.offset == plan.lifecycle()->init.offset ? "" : ",")
                  << edit.source.offset;
      }
      std::cout << " leave=" << plan.lifecycle()->leave.offset;
    }
    std::cout << " output_bytes=" << output_bytes << '\n';
    return finish_stdout();
  }
  const FailureOr<FaultBarrierInventory> inventory =
      retarget ? discover_barrier_id_scope(context, kernel, error, id_profile)
               : discover_drop_barriers(context, kernel, error,
                                        named      ? DropProfile::Named
                                        : physical ? DropProfile::Physical
                                                   : DropProfile::Logical);
  if (inventory.failed()) {
    return reject(error, "discovery");
  }
  const IsaTargetBinding *target =
      default_isa_target_registry().find_target(context.source().target_id());
  if (!target_assertion.empty() && target_assertion != target->id) {
    return reject("target assertion does not match source ELF identity");
  }
  if (list) {
    size_t named_ordinal = 0;
    for (const NamedBarrierLifecycle &run : inventory.value().named_lifecycles()) {
      const uint64_t signal = run.pair.members.front().offset;
      if (!retarget) {
        std::cout << "ordinal=" << named_ordinal++ << " ";
      }
      std::cout << "exact=" << signal << " target=" << target->id
                << " section=" << inventory.value().section().index
                << (retarget ? " form=named-lifecycle id=" : " form=named-pair id=")
                << run.pair.barrier_id << " scope=workgroup init=" << run.init.offset << " joins=";
      for (size_t index = 0; index < run.joins.size(); ++index) {
        std::cout << (index == 0 ? "" : ",") << run.joins[index].offset;
      }
      std::cout << " members=" << signal << ":4," << run.pair.members.back().offset
                << ":4 leave=" << run.leave.offset << '\n';
    }
    size_t physical_ordinal = 0;
    for (const PhysicalDropSite &site : inventory.value().physical_sites()) {
      std::cout << "ordinal=" << physical_ordinal++ << " exact=" << site.member.offset
                << " target=" << target->id << " section=" << inventory.value().section().index
                << " form="
                << (site.form == PhysicalDropForm::StandaloneWait ? "standalone-wait"
                    : site.form == PhysicalDropForm::Signal       ? "signal"
                                                                  : "wait")
                << " id=" << site.barrier_id;
      if (site.peer_offset) {
        std::cout << " peer=" << *site.peer_offset << " requires=--allow-destructive";
      }
      std::cout << '\n';
    }
    size_t logical_ordinal = 0;
    for (const StaticBarrier &barrier : inventory.value().barriers()) {
      if (!retarget) {
        std::cout << "ordinal=" << logical_ordinal++ << " ";
      }
      std::cout << "exact=" << barrier.members.front().offset << " target=" << target->id
                << " section=" << inventory.value().section().index << " form="
                << (barrier.form == StaticBarrierForm::BuiltinSplitPair ? "split-pair"
                                                                        : "full-singleton")
                << " id=" << barrier.barrier_id << " scope="
                << (barrier.scope == StaticBarrierScope::Workgroup ? "workgroup" : "cluster")
                << " members=";
      for (size_t index = 0; index < barrier.members.size(); ++index) {
        if (index) {
          std::cout << ',';
        }
        std::cout << barrier.members[index].offset << ':' << barrier.members[index].bytes.size();
      }
      std::cout << '\n';
    }
    return finish_stdout();
  }
  auto resolve = [&](std::optional<uint64_t> offset) -> FailureOr<DropBarrierSelection> {
    if (physical) {
      PhysicalDropSelector request = {
          .exact = std::nullopt, .ordinal = ordinal, .allow_destructive = destructive};
      if (offset) {
        const std::span<const PhysicalDropSite> sites = inventory.value().physical_sites();
        const std::span<const PhysicalDropSite>::iterator found = std::ranges::find(
            sites, *offset, [](const PhysicalDropSite &site) { return site.member.offset; });
        if (found == sites.end()) {
          error = {.code = FaultMutationErrorCode::InvalidParameters,
                   .offset = *offset,
                   .message = "no physical Drop site at this offset"};
          return Result::failure();
        }
        request.ordinal = static_cast<size_t>(found - sites.begin());
      }
      return select_physical_drop(inventory.value(), request, error);
    }
    DropBarrierSelector selector = {.exact = std::nullopt, .ordinal = ordinal};
    if (offset && named) {
      const std::span<const NamedBarrierLifecycle> runs = inventory.value().named_lifecycles();
      const std::span<const NamedBarrierLifecycle>::iterator found =
          std::ranges::find(runs, *offset, [](const NamedBarrierLifecycle &run) {
            return run.pair.members.front().offset;
          });
      if (found == runs.end()) {
        error = {.code = FaultMutationErrorCode::InvalidParameters,
                 .offset = *offset,
                 .message = "no named completing signal at this offset"};
        return Result::failure();
      }
      selector.ordinal = static_cast<size_t>(found - runs.begin());
    } else if (offset) {
      const std::span<const StaticBarrier> barriers = inventory.value().barriers();
      const std::span<const StaticBarrier>::iterator found =
          std::ranges::find_if(barriers, [&](const StaticBarrier &barrier) {
            return barrier.members.front().offset == *offset;
          });
      if (found == barriers.end()) {
        error = {.code = FaultMutationErrorCode::InvalidParameters,
                 .offset = *offset,
                 .message = "no complete barrier starts at .text offset " +
                            std::to_string(*offset) + " for this entry"};
        return Result::failure();
      }
      selector.ordinal = static_cast<size_t>(found - barriers.begin());
    }
    return select_drop_barrier(inventory.value(), selector, error);
  };
  FailureOr<DropBarrierSelection> selection = resolve(exact);
  if (selection.failed()) {
    return reject(error, "selection", exact);
  }
  if (companion) {
    const FailureOr<DropBarrierSelection> second = resolve(companion);
    if (second.failed()) {
      return reject(error, "selection", companion);
    }
    selection = select_drop_barrier_group(selection.value(), second.value(), error);
    if (selection.failed()) {
      return reject(error, "selection", companion);
    }
  }
  const std::optional<PhysicalDropSite> &site = selection.value().physical_site();
  if (dry_run) {
    if (site->peer_offset) {
      std::cerr << kDestructiveDropWarning << '\n';
    } else if (site->form == PhysicalDropForm::StandaloneWait) {
      std::cerr << kStandaloneWaitAssumption << '\n';
    }
    if (site->barrier_id == -3) {
      std::cerr << kClusterBarrierAssumption << '\n';
    }
    if (!std::cerr) {
      return 3;
    }
    std::cout << "kind=DropBarrier target=" << target->id
              << " physical=true exact=" << site->member.offset << " planned=1 members=1\n";
    return finish_stdout();
  }
  const FailureOr<DropBarrierResult> mutant = apply_drop_barrier(context, selection.value(), error);
  if (mutant.failed()) {
    return reject(error, "mutation");
  }
  if (!write_new_file(output.c_str(), mutant.value().image)) {
    std::cerr << "rj_code_mutate: cannot create/write/close new output file\n";
    return 3;
  }
  for (const std::string &assumption : mutant.value().assumptions) {
    std::cerr << "rj_code_mutate: assumption: " << assumption << '\n';
  }
  std::cerr.flush();
  if (!std::cerr) {
    return 3;
  }
  std::cout << "kind=DropBarrier target=" << target->id
            << (site    ? " physical=true"
                : named ? " named=true"
                        : "")
            << " exact="
            << (site ? site->member.offset : selection.value().barrier().members.front().offset);
  if (selection.value().companion()) {
    std::cout << " companion_exact=" << selection.value().companion()->members.front().offset;
  }
  std::cout << " logical_mutations=" << mutant.value().logical_mutation_count
            << " members=" << mutant.value().physical_edit_count
            << " output_bytes=" << mutant.value().image.size() << '\n';
  return finish_stdout();
}
} // namespace

int main(int argc, char **argv) {
  // Let EPIPE/EFBIG reach the checked stream and file paths, including cleanup.
#ifdef SIGPIPE
  if (std::signal(SIGPIPE, SIG_IGN) == SIG_ERR) {
    std::cerr << "rj_code_mutate: cannot ignore SIGPIPE\n";
    return 3;
  }
#endif
#ifdef SIGXFSZ
  if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR) {
    std::cerr << "rj_code_mutate: cannot ignore SIGXFSZ\n";
    return 3;
  }
#endif
  return run(argc, argv);
}
