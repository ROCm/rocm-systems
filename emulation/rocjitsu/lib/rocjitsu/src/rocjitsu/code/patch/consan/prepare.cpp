// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/patch/consan/prepare.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/basic_block.h"
#include "rocjitsu/code/consan/image/artifact.h"
#include "rocjitsu/code/consan/image/metadata.h"
#include "rocjitsu/code/kernel_scope.h"
#include "rocjitsu/code/patch/consan/probes.h"
#include "rocjitsu/code/patch/instrumentor.h"
#include "rocjitsu/code/patch/trampoline_builder.h"
#include "rocjitsu/code/scoped_cfg_edges.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/target_registry.h"
#include "util/diagnostic.h"
#include "util/utf8.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <unordered_set>

namespace rocjitsu::consan {
namespace {

uint32_t workgroup_id_scalar(const KernelDescriptorInfo &kernel, const TargetProfile &target) {
  const bool enabled = RJ_AMDHSA_BITS_GET(kernel.descriptor.compute_pgm_rsrc2,
                                          amdhsa::COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X);
  if (!enabled) {
    return UINT32_MAX;
  }
  if (isa_properties(target.arch).uses_ttmp_workgroup_ids) {
    return kWorkgroupIdTtmp9Selector;
  }
  return kernel_descriptor_user_sgpr_count(target.arch, kernel.descriptor);
}

uint32_t workgroup_id_scalar(const InputProgram &program) {
  return workgroup_id_scalar(program.kernel, *program.target);
}

ScopeKind program_scope(const InputProgram &program) {
  if (program.scope == ScopeKind::ExecutionTrace)
    return ScopeKind::ExecutionTrace;
  if (program.publication)
    return ScopeKind::DevicePublication;
  return program.barriers.empty() ? ScopeKind::NativeLdsNoSynchronization
                                  : (program.repeated ? ScopeKind::NativeLdsWorkgroupBarrierLoop
                                                      : ScopeKind::NativeLdsWorkgroupBarrier);
}

Result reject(InputError &error, std::string message) {
  error = {.code = InputErrorCode::ResourceLimit, .text_offset = {}, .message = std::move(message)};
  return Result::failure();
}

Result apply_selection(InputProgram &program, SiteSelection selection,
                       WorkgroupSelection workgroups, CellSelection cells, uint32_t quota,
                       InputError &error) {
  if (!workgroups.valid())
    return reject(
        error, "workgroup stride must be a power of two in 1..16777216 with offset below stride");
  if (!cells.valid())
    return reject(error,
                  "cell stride must be a power of two in 1..16777216 with offset below stride");
  program.cell_selection = cells;
  program.workgroup_selection = workgroups;
  if (!supported_address_quota(quota, program.wave_size))
    return reject(error, "address groups per site must be a power of two up to the wave size");
  program.address_groups_per_site = quota;
  if (selection.stride == 0 || selection.offset >= selection.stride)
    return reject(error, "site selection requires positive stride and offset below stride");
  program.site_selection = selection;
  if (selection == SiteSelection{})
    return Result::success();
  std::vector<NativeLdsAccess> selected;
  for (NativeLdsAccess &access : program.accesses) {
    if (access.site % selection.stride == selection.offset) {
      access.site = static_cast<uint32_t>(selected.size());
      selected.push_back(std::move(access));
    } else {
      program.excluded_sites.push_back(
          {.original_offset = access.original_offset, .original_size = access.guest_size});
    }
  }
  program.accesses = std::move(selected);
  return Result::success();
}

Result finish_manifest(const InputProgram &program, std::span<const uint8_t> image,
                       Manifest &manifest, uint32_t sgprs, uint32_t vgprs, InputError &error) {
  AmdGpuCodeObject object(image.data(), image.size());
  if (!object.is_valid() || object.text_sections().size() != 1) {
    return reject(error, "final instrumented text cannot be reparsed");
  }
  const Section &section = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels =
      scan_kernel_descriptors(image, section.sectionOffset(), section.size());
  const std::vector<KernelDescriptorInfo>::const_iterator found =
      std::ranges::find(kernels, program.kernel.kernel_name, &KernelDescriptorInfo::kernel_name);
  if (found == kernels.end()) {
    return reject(error, "final instrumented descriptor is unavailable");
  }
  const KernelDescriptorInfo &kernel = *found;
  manifest.original = program.identity;
  manifest.prepared = {digest(image), image.size()};
  manifest.scope = program_scope(program);
  manifest.options = profile_options_digest(manifest.scope, program.flat_policy);
  manifest.cell_selection = program.cell_selection;
  manifest.workgroup_selection = program.workgroup_selection;
  manifest.address_groups_per_site = program.address_groups_per_site;
  manifest.site_selection = program.site_selection;
  manifest.excluded_sites = program.excluded_sites;
  manifest.flat_exclusions = program.flat_exclusions;
  manifest.publication = program.publication;
  manifest.target = program.target->id;
  manifest.wave_size = program.wave_size;
  manifest.code_object_abi = program.code_object_abi;
  manifest.original_text_bytes = program.text_bytes;
  manifest.prepared_text_bytes = section.size();
  manifest.entry = {.name = program.kernel.kernel_name,
                    .original_descriptor_offset = program.kernel.descriptor_file_offset,
                    .prepared_descriptor_offset = kernel.descriptor_file_offset,
                    .original_entry_offset = program.kernel.entry_text_offset,
                    .prepared_entry_offset = kernel.entry_text_offset,
                    .original_kernarg_bytes = program.original_kernarg_bytes,
                    .kernarg_alignment = program.kernarg_alignment,
                    .original_group_bytes = program.kernel.descriptor.group_segment_fixed_size,
                    .prepared_group_bytes = program.kernel.descriptor.group_segment_fixed_size,
                    .prepared_sgprs = sgprs,
                    .prepared_vgprs = vgprs,
                    .maximum_workgroup_size = program.maximum_workgroup_size,
                    .workgroup_id_scalar = workgroup_id_scalar(program),
                    .required_workgroup_size = program.required_workgroup_size};
  util::StringDiagnostic diagnostic;
  if (validate_manifest(manifest, diagnostic.emitter()).failed()) {
    return reject(error, "invalid lowered facts: " + diagnostic.message());
  }
  return Result::success();
}

void add_program_points(Instrumentor &instrumentor, const InputProgram &program,
                        const AmdGpuCodeObject &probes, uint32_t stride) {
  const uint32_t workgroup_scalar = workgroup_id_scalar(program);
  ProbeArgValue workgroup_arg = probe_arg_imm(0);
  if (workgroup_scalar == kWorkgroupIdTtmp9Selector) {
    workgroup_arg = {.source = ProbeArgSource::EntryTtmp, .register_index = 9};
  } else if (workgroup_scalar != UINT32_MAX) {
    workgroup_arg = {.source = ProbeArgSource::EntrySgpr,
                     .register_index = static_cast<uint16_t>(workgroup_scalar)};
  }
  const std::vector<ProbeArgValue> context_args{
      {ProbeArgSource::LogBufferPtrLo},
      {ProbeArgSource::LogBufferPtrHi},
      {.source = ProbeArgSource::EntryVgprLane0, .register_index = 0},
      probe_arg_imm(stride),
      workgroup_arg};
  const bool trace = program.scope == ScopeKind::ExecutionTrace;
  auto add = [&](uint64_t offset, InstrumentationKind kind, const char *symbol,
                 std::vector<ProbeArgValue> args) {
    InstrumentationPoint point;
    point.anchor_offset = offset;
    point.kind = kind;
    point.probe_obj = &probes;
    point.probe_symbol = symbol;
    point.probe_args = std::move(args);
    // Lane zero publishes even at empty guest EXEC. A full-wave callback also
    // preserves every address needed by CDNA5 transpose reads. Each access
    // callback receives the original EXEC separately from its own execution mask.
    point.force_full_exec = true;
    instrumentor.add_point(point);
  };
  add(program.kernel.entry_text_offset, InstrumentationKind::KernelEntry,
      trace ? "rj_consan_trace_entry" : "rj_consan_entry", context_args);
  for (const NativeLdsAccess &access : program.accesses) {
    std::vector<ProbeArgValue> args = context_args;
    args.push_back(probe_arg_imm(access.site));
    if (is_tensor_transfer(access.origin)) {
      args.push_back(probe_arg_sgpr(access.tensor_d0));
      args.push_back(probe_arg_sgpr(access.tensor_d0 + 1));
      for (uint16_t word = 0; word < 5; ++word)
        args.push_back(probe_arg_sgpr(access.tensor_d1 + word));
      const bool store = access.origin == AccessOrigin::TensorFromLds;
      const bool extended = access.tensor_d2 != amdgpu::kModernNullSelector;
      uint32_t flags = access_probe_flags(program.address_groups_per_site, program.repeated);
      if (store)
        flags |= kTensorStoreBit;
      if (extended && access.tensor_d2 == access.tensor_d3)
        flags |= kTensorAliasBit;
      args.push_back(probe_arg_imm(flags));
      args.push_back(probe_arg_imm(program.cell_selection.stride - 1));
      args.push_back(probe_arg_imm(program.cell_selection.offset));
      if (extended) {
        for (uint16_t group : {access.tensor_d2, access.tensor_d3}) {
          for (uint16_t word = 0; word < 4; ++word)
            args.push_back(probe_arg_sgpr(group + word));
        }
      }
      add(access.original_offset, InstrumentationKind::BeforeInst,
          extended ? "rj_consan_tensor_extended" : "rj_consan_tensor", std::move(args));
      continue;
    }
    const bool direct = access.origin == AccessOrigin::DirectToLds;
    // Direct transfers share the ordinary callback signature. The device side
    // replaces the MUBUF vector offset with the physical-lane displacement.
    args.push_back(probe_arg_vgpr(access.address_vgpr));
    args.push_back(probe_arg_imm(access.immediate_bytes));
    args.push_back({ProbeArgSource::AnchorExecLo});
    args.push_back(program.wave_size == 64 ? ProbeArgValue{ProbeArgSource::AnchorExecHi}
                                           : probe_arg_imm(0));
    args.push_back(probe_arg_imm(access.width));
    args.push_back(
        probe_arg_imm(access_probe_flags(program.address_groups_per_site, program.repeated) |
                      (direct ? kDirectToLdsBit : 0u)));
    const char *symbol =
        is_transpose(access.lds_ranges.shape) ? "rj_consan_transpose" : "rj_consan_access";
    if (access.scalar_base) {
      symbol = "rj_consan_flat_scalar";
      args.push_back(probe_arg_sgpr(*access.scalar_base));
      args.push_back(probe_arg_imm(access.scaled_vector_offset ? access.width : 1u));
    }
    if (program.cell_selection != CellSelection{}) {
      args.push_back(probe_arg_imm(program.cell_selection.stride - 1));
      args.push_back(probe_arg_imm(program.cell_selection.offset));
      if (access.scalar_base) {
        symbol = "rj_consan_sampled_flat_scalar";
      } else if (is_transpose(access.lds_ranges.shape)) {
        symbol = "rj_consan_sampled_transpose";
      } else {
        symbol = "rj_consan_sampled_access";
        args.push_back(probe_arg_imm(access.lds_ranges.byte_offset(0, access.width)));
        args.push_back(probe_arg_imm(access.lds_ranges.byte_offset(1, access.width)));
      }
    }
    add(access.original_offset, InstrumentationKind::BeforeInst, symbol, std::move(args));
  }
  if (program.publication) {
    auto args = context_args;
    const auto address_arg = program.publication_scalar_base ? probe_arg_sgpr : probe_arg_vgpr;
    args.push_back(address_arg(program.publication_address));
    args.push_back(address_arg(program.publication_address + 1));
    args.push_back(probe_arg_vgpr(program.publication_result));
    args.push_back({ProbeArgSource::AnchorExecLo});
    args.push_back(program.wave_size == 64 ? ProbeArgValue{ProbeArgSource::AnchorExecHi}
                                           : probe_arg_imm(0));
    add(program.publication_ready_offset, InstrumentationKind::AfterInst, "rj_consan_publication",
        std::move(args));
  }
  // Advance phase only after the unchanged guest wait completes. Recording at
  // the signal or before the wait could certify ordering before synchronization.
  for (uint32_t group = 0; group < program.barriers.size(); ++group) {
    std::vector<ProbeArgValue> args = context_args;
    args.push_back(probe_arg_imm(group));
    args.push_back(probe_arg_imm(static_cast<uint32_t>(
        sync_offset(program.accesses.size(), program.address_groups_per_site))));
    args.push_back(probe_arg_imm(static_cast<uint32_t>(program.barriers.size())));
    add(program.barriers[group].original_wait, InstrumentationKind::AfterInst, "rj_consan_barrier",
        std::move(args));
  }
  for (const uint64_t offset : program.exit_offsets) {
    const std::vector<InputProgram::TerminalExit>::const_iterator terminal = std::ranges::find(
        program.terminal_exits, offset, &InputProgram::TerminalExit::original_exit);
    if (terminal != program.terminal_exits.end()) {
      add(terminal->deallocation, InstrumentationKind::KernelExit, "rj_consan_exit", context_args);
    } else {
      add(offset, InstrumentationKind::KernelExit,
          trace ? "rj_consan_trace_exit" : "rj_consan_exit", context_args);
    }
  }
}

Result append_program_facts(const InputProgram &program, const std::vector<InstrumentedSite> &sites,
                            Manifest &manifest, InputError &error) {
  if (program.scope == ScopeKind::ExecutionTrace) {
    const auto add_boundary = [&](InstrumentationKind kind, uint64_t offset) -> bool {
      const std::vector<InstrumentedSite>::const_iterator site =
          std::ranges::find_if(sites, [&](const InstrumentedSite &candidate) {
            return candidate.kind == kind && candidate.original_offset == offset;
          });
      if (site == sites.end())
        return false;
      manifest.boundaries.push_back({.kind = kind == InstrumentationKind::KernelEntry
                                                 ? BoundaryKind::Entry
                                                 : BoundaryKind::Exit,
                                     .original_offset = offset,
                                     .prepared_guest_offset = site->guest_offset,
                                     .prepared_guest_size = site->guest_size,
                                     .probe_offset = site->instrumentation_offset,
                                     .probe_size = site->instrumentation_size});
      return true;
    };
    if (!add_boundary(InstrumentationKind::KernelEntry, program.kernel.entry_text_offset))
      return reject(error, "SBI omitted the entry-owned trace boundary");
    for (const uint64_t offset : program.exit_offsets)
      if (!add_boundary(InstrumentationKind::KernelExit, offset))
        return reject(error, "SBI omitted an entry-owned trace exit");
    return Result::success();
  }
  if (program.publication) {
    const auto mapping = std::ranges::find_if(sites, [&](const InstrumentedSite &site) {
      return site.kind == InstrumentationKind::AfterInst &&
             site.original_offset == program.publication_ready_offset;
    });
    if (mapping == sites.end() || mapping->guest_size != 4 ||
        mapping->instrumentation_offset != mapping->guest_offset + 4 ||
        !mapping->instrumentation_size)
      return reject(error, "missing post-ready publication mapping");
  }
  for (const NativeLdsAccess &access : program.accesses) {
    const std::vector<InstrumentedSite>::const_iterator mapping =
        std::ranges::find_if(sites, [&](const auto &site) {
          return site.kind == InstrumentationKind::BeforeInst &&
                 site.original_offset == access.original_offset;
        });
    if (mapping == sites.end() || mapping->guest_size != access.guest_size) {
      return reject(error, "callable DBI lowering omitted an LDS site mapping");
    }
    manifest.sites.push_back({.id = access.site,
                              .analysis = AnalysisKind::LdsRaceDetection,
                              .access = access.kind,
                              .width = access.width,
                              .lds_ranges = access.lds_ranges,
                              .origin = access.origin,
                              .assumption = access.assumption,
                              .original_offset = access.original_offset,
                              .original_size = access.guest_size,
                              .prepared_guest_offset = mapping->guest_offset,
                              .prepared_guest_size = mapping->guest_size,
                              .probe_offset = mapping->instrumentation_offset,
                              .probe_size = mapping->instrumentation_size,
                              .first_slot = access.site * program.address_groups_per_site,
                              .uniform_store_proof = access.uniform_store_proof,
                              .original_completion_wait = access.original_completion_wait});
  }
  for (const InputProgram::TerminalExit &terminal : program.terminal_exits) {
    const std::vector<InstrumentedSite>::const_iterator mapping =
        std::ranges::find_if(sites, [&](const InstrumentedSite &site) {
          return site.kind == InstrumentationKind::KernelExit &&
                 site.original_offset == terminal.deallocation;
        });
    if (mapping == sites.end() || mapping->guest_size != 8)
      return reject(error, "callable DBI lowering omitted a terminal exit bundle");
  }
  for (const BarrierFacts &barrier : program.barriers) {
    const std::vector<InstrumentedSite>::const_iterator mapping =
        std::ranges::find_if(sites, [&](const auto &site) {
          return site.kind == InstrumentationKind::AfterInst &&
                 site.original_offset == barrier.original_wait;
        });
    if (mapping == sites.end() || mapping->guest_size != 4) {
      return reject(error, "callable DBI lowering omitted a barrier completion mapping");
    }
    BarrierFacts facts = barrier;
    // Split signals stay in original text. A legacy barrier both signals and
    // waits, so its two facts refer to the same relocated guest instruction.
    facts.prepared_signal = barrier.original_signal == barrier.original_wait
                                ? mapping->guest_offset
                                : barrier.original_signal;
    facts.prepared_wait = mapping->guest_offset;
    facts.completion_probe = mapping->instrumentation_offset;
    facts.probe_size = mapping->instrumentation_size;
    manifest.barriers.push_back(facts);
  }
  return Result::success();
}

FailureOr<PreparedArtifact> lower(const InputProgram &program, InputError &error) {
  const FailureOr<uint32_t> stride =
      lds_race_row_stride(program.accesses.size(), error, !program.barriers.empty(),
                          program.address_groups_per_site, program.publication.has_value());
  if (stride.failed()) {
    return Result::failure();
  }
  const std::span<const uint8_t> probe_image =
      lds_probe_image(program.target->id, program.wave_size);
  if (probe_image.empty()) {
    return reject(error, "no compiled callable probe for the selected target/wave mode");
  }
  AmdGpuCodeObject object(program.image.data(), program.image.size());
  AmdGpuCodeObject probes(probe_image.data(), probe_image.size());
  // Preserve overwritten guest registers even when liveness marks them dead.
  // This conservative client policy reduces reliance on liveness, at the cost
  // of extra backups, register growth, and trampoline bytes.
  const InstrumentationOptions options{
      .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
      .preservation = GuestStatePreservation::DeclaredRegisters,
      .register_growth = OriginalRegisterCounts{program.original_sgprs, program.original_vgprs},
      .cdna5_spacing = program.target->arch == rocjitsu::IsaFamily::Cdna5
                           ? Cdna5CallableSpacing::ConservativeKnownProducers
                           : Cdna5CallableSpacing::Default};
  Instrumentor instrumentor(object, program.target->arch, options);
  add_program_points(instrumentor, program, probes, stride.value());
  InstrumentedCodeObject output = instrumentor.patch();
  if (!output.errors.empty()) {
    (void)reject(error, "callable DBI lowering: " + output.errors.front());
    if (output.callable_capability_error) {
      error.code = InputErrorCode::UnsupportedInstruction;
      error.recovery = InputErrorRecovery::NativeCallableCapability;
    }
    return Result::failure();
  }
  PreparedArtifact artifact;
  artifact.image = std::move(output.elf_bytes);
  if (append_program_facts(program, output.sites, artifact.manifest, error).failed()) {
    return Result::failure();
  }
  if (finish_manifest(program, artifact.image, artifact.manifest, output.resources.sgprs,
                      output.resources.vgprs, error)
          .failed()) {
    return Result::failure();
  }
  return artifact;
}

bool same_original_fixup(const IndirectCallFixup &original, const IndirectCallFixup &prepared) {
  return !original.source_incomplete && !prepared.source_incomplete &&
         original.source_getpc_offset == prepared.source_getpc_offset &&
         original.source_recovery_begin_offset == prepared.source_recovery_begin_offset &&
         original.source_recovery_end_offset == prepared.source_recovery_end_offset &&
         original.source_call_offset == prepared.source_call_offset &&
         original.source_target_offset == prepared.source_target_offset &&
         original.source_call_sreg == prepared.source_call_sreg &&
         original.source_builder_sreg == prepared.source_builder_sreg &&
         original.source_is_call == prepared.source_is_call &&
         original.source_return_sreg == prepared.source_return_sreg &&
         original.source_recovery_contiguous == prepared.source_recovery_contiguous &&
         original.source_requires_xcnt_drain == prepared.source_requires_xcnt_drain &&
         !original.consumer_replaced_by_window && !prepared.consumer_replaced_by_window;
}

// This binds the original proof to unchanged original instructions, not to the
// appended callback bodies. Generated probe calls retain their existing rules.
FailureOr<std::unordered_set<uint64_t>> preserved_original_pc_transfers(
    const InputProgram &program, const Manifest &manifest, const Section &prepared_section,
    std::span<const uint8_t> prepared_text,
    const std::vector<std::unique_ptr<BasicBlock>> &prepared_blocks, InputError &error) {
  std::unordered_set<uint64_t> preserved;
  if (program.scope != ScopeKind::ExecutionTrace)
    return preserved;
  AmdGpuCodeObject original(program.image.data(), program.image.size());
  const Section &original_section = *original.text_sections().front();
  const std::span<const uint8_t> original_text(
      reinterpret_cast<const uint8_t *>(original_section.data()), original_section.size());
  const std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), program.target->public_id);
  if (decoder == nullptr)
    return reject(error, "original PC-flow decoder is unavailable");
  const std::array<uint64_t, 1> entry = {program.kernel.entry_text_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> built =
      BasicBlock::build_reachable(original, *decoder, program.target->arch, entry);
  if (built.failed() || built.value().empty())
    return reject(error, "original PC-flow provenance cannot be decoded");
  std::vector<BasicBlock *> original_scope;
  bool computed = false;
  for (const std::unique_ptr<BasicBlock> &block : built.value()) {
    original_scope.push_back(block.get());
    for (const Instruction &inst : block->instructions())
      computed |= (inst.flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) != 0;
  }
  if (!computed)
    return preserved;
  const std::vector<BasicBlock *>::const_iterator original_entry = std::ranges::find(
      original_scope, program.kernel.entry_text_offset, &BasicBlock::start_offset);
  const std::vector<KernelDescriptorInfo> descriptors = scan_kernel_descriptors(
      program.image, original_section.sectionOffset(), original_section.size());
  std::vector<uint64_t> hardware_entries;
  for (const KernelDescriptorInfo &descriptor : descriptors)
    hardware_entries.push_back(descriptor.entry_text_offset);
  util::StringDiagnostic diagnostic;
  if (original_entry == original_scope.end() ||
      qualify_closed_kernel_pc_flow(original_scope, **original_entry, hardware_entries,
                                    program.target->public_id, diagnostic.emitter())
          .failed())
    return reject(error,
                  "original computed-flow provenance is not qualified: " + diagnostic.message());
  if (original_section.vaddr() != prepared_section.vaddr())
    return reject(error, "original computed-flow body changed its virtual address");
  std::map<uint64_t, const Instruction *> prepared_instructions;
  std::map<uint64_t, const BasicBlock *> prepared_transfers;
  std::vector<BasicBlock *> prepared_scope;
  for (const std::unique_ptr<BasicBlock> &block : prepared_blocks) {
    prepared_scope.push_back(block.get());
    for (const Instruction &inst : block->instructions())
      prepared_instructions.emplace(inst.src_loc(), &inst);
    if (block->terminator() != nullptr)
      prepared_transfers.emplace(block->terminator()->src_loc(), block.get());
  }
  const std::unordered_set<const BasicBlock *> prepared_allowed(prepared_scope.begin(),
                                                                prepared_scope.end());
  const std::unordered_set<uint64_t> original_returns =
      scoped_call_return_offsets(original_scope, original_text);
  const std::unordered_set<uint64_t> prepared_returns =
      scoped_call_return_offsets(prepared_scope, prepared_text);
  const auto successor_offsets = [](const BasicBlock &block) {
    std::vector<uint64_t> offsets;
    for (const BasicBlock *successor : block.successors())
      offsets.push_back(successor->start_offset());
    std::ranges::sort(offsets);
    return offsets;
  };
  const auto same_call = [&prepared_allowed](const BasicBlock::CallEdge &first,
                                             const BasicBlock::CallEdge &second) {
    return first.callee != nullptr && second.callee != nullptr && first.continuation != nullptr &&
           second.continuation != nullptr && prepared_allowed.contains(second.callee) &&
           prepared_allowed.contains(second.continuation) && first.kind == second.kind &&
           first.source_call_offset == second.source_call_offset &&
           first.return_sreg == second.return_sreg &&
           first.callee->start_offset() == second.callee->start_offset() &&
           first.continuation->start_offset() == second.continuation->start_offset();
  };
  for (const std::unique_ptr<BasicBlock> &block : built.value()) {
    for (const Instruction &inst : block->instructions()) {
      const uint64_t offset = inst.src_loc();
      const std::map<uint64_t, const Instruction *>::const_iterator current =
          prepared_instructions.find(offset);
      if (current == prepared_instructions.end() || current->second->size() != inst.size() ||
          offset > prepared_text.size() ||
          static_cast<uint64_t>(inst.size()) > prepared_text.size() - offset)
        return reject(error, "prepared body lost an original computed-flow instruction boundary");
      if (std::ranges::find(program.exit_offsets, offset) != program.exit_offsets.end()) {
        const size_t exits =
            std::ranges::count_if(manifest.boundaries, [&](const BoundaryFacts &boundary) {
              return boundary.kind == BoundaryKind::Exit && boundary.original_offset == offset;
            });
        if (inst.mnemonic() != "s_endpgm" || inst.size() != sizeof(uint32_t) || exits != 1)
          return reject(error, "computed-flow body has an unbound exit edit");
      } else if (std::memcmp(original_text.data() + offset, prepared_text.data() + offset,
                             inst.size()) != 0) {
        return reject(error, "prepared body changed original computed-flow instruction bytes");
      }
    }
    const Instruction *term = block->terminator();
    if (term == nullptr || (term->flags() & (INDIRECT_BRANCH | INDIRECT_CALL)) == 0)
      continue;
    const std::map<uint64_t, const BasicBlock *>::const_iterator current =
        prepared_transfers.find(term->src_loc());
    if (current == prepared_transfers.end())
      return reject(error, "prepared CFG lost an original computed transfer");
    const BasicBlock &prepared = *current->second;
    const std::vector<IndirectCallFixup> &expected_fixups = block->static_indirect_call_fixups();
    const std::vector<IndirectCallFixup> &actual_fixups = prepared.static_indirect_call_fixups();
    const std::vector<BasicBlock::CallEdge> &expected_calls = block->call_edges();
    const std::vector<BasicBlock::CallEdge> &actual_calls = prepared.call_edges();
    if (expected_fixups.size() != actual_fixups.size() ||
        expected_calls.size() != actual_calls.size() ||
        successor_offsets(*block) != successor_offsets(prepared))
      return reject(error,
                    "prepared computed target/continuation set differs from its original proof");
    std::vector<bool> matched_fixups(actual_fixups.size(), false);
    for (const IndirectCallFixup &expected : expected_fixups) {
      size_t index = 0;
      for (; index < actual_fixups.size(); ++index)
        if (!matched_fixups[index] && same_original_fixup(expected, actual_fixups[index]))
          break;
      if (index == actual_fixups.size())
        return reject(error, "prepared computed fixup differs from its original proof");
      matched_fixups[index] = true;
    }
    std::vector<bool> matched_calls(actual_calls.size(), false);
    for (const BasicBlock::CallEdge &expected : expected_calls) {
      size_t index = 0;
      for (; index < actual_calls.size(); ++index)
        if (!matched_calls[index] && same_call(expected, actual_calls[index]))
          break;
      if (index == actual_calls.size())
        return reject(error, "prepared computed call/link differs from its original proof");
      matched_calls[index] = true;
    }
    if (expected_fixups.empty() && (!original_returns.contains(term->src_loc()) ||
                                    !prepared_returns.contains(term->src_loc())))
      return reject(error, "prepared original return has no proven call context");
    preserved.insert(term->src_loc());
  }
  return preserved;
}

Result validate_image_entry_cfg(const InputProgram &program, const Manifest &manifest,
                                std::span<const uint8_t> image, InputError &error) {
  AmdGpuCodeObject object(image.data(), image.size());
  const Section &text = *object.text_sections().front();
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), program.target->public_id);
  if (decoder == nullptr) {
    return reject(error, "final target decoder is unavailable");
  }
  const std::array<uint64_t, 1> entries = {manifest.entry.prepared_entry_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(object, *decoder, program.target->arch, entries);
  if (blocks.failed()) {
    return reject(error, "final executable CFG cannot be decoded");
  }
  std::vector<BasicBlock *> scope;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    scope.push_back(block.get());
  }
  const std::span<const uint8_t> prepared_text = image.subspan(text.sectionOffset(), text.size());
  const FailureOr<std::unordered_set<uint64_t>> original_transfers =
      preserved_original_pc_transfers(program, manifest, text, prepared_text, blocks.value(),
                                      error);
  if (original_transfers.failed())
    return Result::failure();
  const std::unordered_set<uint64_t> returns = scoped_call_return_offsets(scope, prepared_text);
  const std::unordered_set<BasicBlock *> allowed(scope.begin(), scope.end());
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    const Instruction *terminator = block->terminator();
    const bool call_return =
        terminator && returns.contains(terminator->src_loc()) &&
        block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow;
    const std::vector<BasicBlock::CallEdge> &calls = block->call_edges();
    const bool resolved_call =
        terminator && (terminator->flags() & INDIRECT_CALL) && calls.size() == 1 &&
        calls.front().source_call_offset == terminator->src_loc() &&
        allowed.contains(calls.front().callee) && allowed.contains(calls.front().continuation) &&
        block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow;
    const bool original_transfer =
        terminator && original_transfers.value().contains(terminator->src_loc()) &&
        block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow;
    if (block->has_implicit_terminator() ||
        (block->successor_issue() != BasicBlock::SuccessorIssue::None && !call_return &&
         !resolved_call && !original_transfer)) {
      return reject(error, "final CFG has an invalid successor or implicit terminator");
    }
  }
  if (program.scope == ScopeKind::ExecutionTrace) {
    if (manifest.boundaries.size() != program.exit_offsets.size() + 1)
      return reject(error, "trace boundary attribution differs from original exits");
    for (size_t index = 1; index < manifest.boundaries.size(); ++index) {
      const BoundaryFacts &boundary = manifest.boundaries[index];
      if (boundary.original_offset != program.exit_offsets[index - 1] ||
          boundary.prepared_guest_size != sizeof(uint32_t) ||
          boundary.prepared_guest_offset >= prepared_text.size() ||
          prepared_text.size() - boundary.prepared_guest_offset < sizeof(uint32_t))
        return reject(error, "trace exit mapping differs from original program");
      uint32_t terminal = 0;
      std::memcpy(&terminal, prepared_text.data() + boundary.prepared_guest_offset,
                  sizeof(terminal));
      const DecodeResult decoded = decoder->decode_window(std::span(&terminal, 1));
      if (!decoded.succeeded() || decoded.value()->mnemonic() != "s_endpgm")
        return reject(error, "trace mapped exit is not the original kernel terminator");
    }
    return Result::success();
  }
  return validate_lds_race_accesses(program, manifest, scope, prepared_text, error);
}

FailureOr<PreparedImageArtifact> finalize_image(PreparedImageArtifact artifact,
                                                std::span<const uint8_t> original,
                                                std::span<const InputProgram> programs,
                                                InputError &error) {
  util::StringDiagnostic contract_error;
  if (verify_artifact_images(artifact.facts, original, artifact.image, contract_error.emitter())
          .failed()) {
    return reject(error, contract_error.message());
  }
  for (const InputProgram &program : programs) {
    const Manifest *manifest =
        selected_manifest(artifact.facts, program.kernel.descriptor_file_offset);
    if (manifest == nullptr ||
        validate_image_entry_cfg(program, *manifest, artifact.image, error).failed()) {
      return Result::failure();
    }
  }
  return artifact;
}

FailureOr<PreparedImageArtifact>
lower_image(std::span<const uint8_t> original, const TargetProfile &target,
            std::span<const std::string_view> entries, InputError &error, FlatPolicy flat_policy,
            ScopeKind requested_scope, SiteSelection site_selection, WorkgroupSelection workgroups,
            CellSelection cells, uint32_t quota) {
  if (requested_scope == ScopeKind::ExecutionTrace) {
    if (site_selection != SiteSelection{})
      return reject(error, "site selection applies only to the LDS profile");
    if (workgroups != WorkgroupSelection{})
      return reject(error, "workgroup selection applies only to the LDS profile");
    if (cells != CellSelection{})
      return reject(error, "cell selection applies only to the LDS profile");
    if (quota != kAddressGroupsPerSite)
      return reject(error, "address groups per site apply only to the LDS profile");
  }
  const InputLimits limits;
  // Each selected program owns a copy of the image. Divide to bound their total
  // bytes without overflowing a size * count product; the empty check must stay
  // before the division so short-circuit evaluation prevents division by zero.
  if (entries.empty() || entries.size() > kImageEntryLimit ||
      original.size() > limits.image_bytes / entries.size()) {
    return reject(error, "selected input copies exceed bounded image analysis budget");
  }
  std::unordered_set<std::string_view> names;
  std::vector<InputProgram> programs;
  for (const std::string_view name : entries) {
    if (!util::is_valid_utf8(name)) {
      error = {.code = InputErrorCode::UnsupportedEntry,
               .text_offset = {},
               .message = "entry name is not valid UTF-8 for JSON output"};
      return Result::failure();
    }
    if (!names.insert(name).second) {
      error = {.code = InputErrorCode::UnsupportedEntry,
               .text_offset = {},
               .message = "duplicate selected entry name"};
      return Result::failure();
    }
    FailureOr<InputProgram> program = build_image_entry_program(
        original, target, name, error, limits, flat_policy, requested_scope);
    if (program.failed() ||
        apply_selection(program.value(), site_selection, workgroups, cells, quota, error)
            .failed()) {
      return Result::failure();
    }
    programs.push_back(std::move(program.value()));
  }
  std::ranges::sort(programs, {}, [](const InputProgram &program) {
    return program.kernel.descriptor_file_offset;
  });
  const InputProgram &first = programs.front();
  if (first.has_local_helper) {
    // This call was qualified in an image with exactly one kernel descriptor.
    // The per-entry DBI planner only admits disjoint, call-free kernels.
    FailureOr<PreparedArtifact> single = lower(first, error);
    if (single.failed()) {
      return Result::failure();
    }
    std::string metadata_error;
    const FailureOr<MetadataResources> metadata =
        inspect_metadata(original, first.kernel, &metadata_error);
    if (metadata.failed()) {
      return reject(error, metadata_error);
    }
    return finalize_image(
        {.facts = single_entry_image_facts(single.value().manifest, metadata.value().sgprs,
                                           metadata.value().vgprs),
         .image = std::move(single.value().image)},
        original, programs, error);
  }
  for (const InputProgram &program : programs) {
    if (program.wave_size != first.wave_size) {
      return reject(error, "selected entries have inconsistent wave modes");
    }
  }
  const std::span<const uint8_t> probe_image = lds_probe_image(first.target->id, first.wave_size);
  if (probe_image.empty()) {
    return reject(error, "no compiled callable probe for selected target/wave mode");
  }
  AmdGpuCodeObject object(original.data(), original.size());
  AmdGpuCodeObject probes(probe_image.data(), probe_image.size());
  std::vector<EntryInstrumentationOptions> requests;
  for (const InputProgram &program : programs) {
    requests.push_back({.descriptor_file_offset = program.kernel.descriptor_file_offset,
                        .kernarg_binding = DbiKernargBinding::CallerSuppliedWrapper,
                        .preservation = GuestStatePreservation::DeclaredRegisters,
                        .register_growth = OriginalRegisterCounts{.sgprs = program.original_sgprs,
                                                                  .vgprs = program.original_vgprs},
                        .cdna5_spacing = program.target->arch == rocjitsu::IsaFamily::Cdna5
                                             ? Cdna5CallableSpacing::ConservativeKnownProducers
                                             : Cdna5CallableSpacing::Default});
  }
  const InstrumentationOptions options = {.kernarg_binding = DbiKernargBinding::None,
                                          .preservation = GuestStatePreservation::LiveRegisters,
                                          .register_growth = std::nullopt,
                                          .entries = std::move(requests)};
  Instrumentor instrumentor(object, first.target->arch, options);
  for (const InputProgram &program : programs) {
    const FailureOr<uint32_t> stride =
        program.scope == ScopeKind::ExecutionTrace
            ? FailureOr<uint32_t>(kRowHeaderBytes)
            : lds_race_row_stride(program.accesses.size(), error, !program.barriers.empty(),
                                  program.address_groups_per_site, program.publication.has_value());
    if (stride.failed()) {
      return Result::failure();
    }
    add_program_points(instrumentor, program, probes, stride.value());
  }
  InstrumentedCodeObject output = instrumentor.patch();
  if (!output.errors.empty() || output.entries.size() != programs.size()) {
    (void)reject(error, "whole-image callable DBI lowering: " +
                            (output.errors.empty() ? std::string("missing entry attribution")
                                                   : output.errors.front()));
    if (!output.errors.empty() &&
        output.trampoline_error == TrampolineBuildErrorCode::UnsupportedControlTransferRange) {
      error.code = InputErrorCode::UnsupportedControlTransferRange;
    }
    if (!output.errors.empty() && output.callable_capability_error) {
      error.code = InputErrorCode::UnsupportedInstruction;
      error.recovery = InputErrorRecovery::NativeCallableCapability;
    }
    return Result::failure();
  }
  PreparedImageArtifact artifact;
  artifact.image = std::move(output.elf_bytes);
  AmdGpuCodeObject prepared(artifact.image.data(), artifact.image.size());
  if (!prepared.is_valid() || prepared.text_sections().size() != 1) {
    return reject(error, "final whole image cannot be reparsed");
  }
  const Section &original_text = *object.text_sections().front();
  const Section &prepared_text = *prepared.text_sections().front();
  const std::vector<KernelDescriptorInfo> original_kernels =
      scan_kernel_descriptors(original, original_text.sectionOffset(), original_text.size(),
                              original_text.sectionHeaderIndex());
  const std::vector<KernelDescriptorInfo> prepared_kernels =
      scan_kernel_descriptors(artifact.image, prepared_text.sectionOffset(), prepared_text.size(),
                              prepared_text.sectionHeaderIndex());
  if (original_kernels.size() != prepared_kernels.size()) {
    return reject(error, "whole-image entry inventory changed during lowering");
  }
  ImageFacts &facts = artifact.facts;
  facts.original = first.identity;
  facts.prepared = {.sha256 = digest(artifact.image), .bytes = artifact.image.size()};
  facts.target = first.target->id;
  facts.wave_size = first.wave_size;
  facts.code_object_abi = first.code_object_abi;
  facts.original_text_bytes = original_text.size();
  facts.prepared_text_bytes = prepared_text.size();
  for (const KernelDescriptorInfo &kernel : original_kernels) {
    // Native names also appear in the image-level JSON disposition table.
    if (!util::is_valid_utf8(kernel.kernel_name)) {
      error = {.code = InputErrorCode::UnsupportedEntry,
               .text_offset = {},
               .message = "entry name is not valid UTF-8 for JSON output"};
      return Result::failure();
    }
    const std::vector<InputProgram>::const_iterator selected =
        std::ranges::find_if(programs, [&](const InputProgram &program) {
          return program.kernel.descriptor_file_offset == kernel.descriptor_file_offset;
        });
    std::string metadata_error;
    const FailureOr<MetadataResources> metadata = inspect_metadata(
        original, kernel, &metadata_error,
        selected == programs.end() ? MetadataPolicy::Native : MetadataPolicy::Selected);
    if (metadata.failed()) {
      return reject(error, metadata_error);
    }
    const std::vector<KernelDescriptorInfo>::const_iterator final_kernel =
        std::ranges::find(prepared_kernels, kernel.kernel_name, &KernelDescriptorInfo::kernel_name);
    if (final_kernel == prepared_kernels.end()) {
      return reject(error, "prepared image lost an original kernel");
    }
    ImageEntryFacts row;
    row.key = kernel.descriptor_file_offset;
    row.original_sgprs = metadata.value().sgprs;
    row.original_vgprs = metadata.value().vgprs;
    if (selected != programs.end()) {
      row.disposition = EntryDisposition::Selected;
      const std::vector<InstrumentedEntry>::const_iterator mapping = std::ranges::find(
          output.entries, row.key, &InstrumentedEntry::original_descriptor_offset);
      if (mapping == output.entries.end() ||
          mapping->prepared_descriptor_offset != final_kernel->descriptor_file_offset ||
          mapping->original_entry_offset != kernel.entry_text_offset ||
          mapping->prepared_entry_offset != final_kernel->entry_text_offset) {
        return reject(error, "SBI entry attribution differs from final image");
      }
      Manifest manifest;
      if (append_program_facts(*selected, mapping->sites, manifest, error).failed()) {
        return Result::failure();
      }
      if (finish_manifest(*selected, artifact.image, manifest, mapping->resources.sgprs,
                          mapping->resources.vgprs, error)
              .failed()) {
        return Result::failure();
      }
      row.binding = manifest.entry;
      row.selected = std::move(manifest);
    } else {
      row.binding = {.name = kernel.kernel_name,
                     .original_descriptor_offset = row.key,
                     .prepared_descriptor_offset = final_kernel->descriptor_file_offset,
                     .original_entry_offset = kernel.entry_text_offset,
                     .prepared_entry_offset = final_kernel->entry_text_offset,
                     .original_kernarg_bytes = metadata.value().kernarg_bytes,
                     .kernarg_alignment = metadata.value().kernarg_alignment,
                     .original_group_bytes = kernel.descriptor.group_segment_fixed_size,
                     .prepared_group_bytes = final_kernel->descriptor.group_segment_fixed_size,
                     .original_private_bytes = kernel.descriptor.private_segment_fixed_size,
                     .prepared_private_bytes = final_kernel->descriptor.private_segment_fixed_size,
                     .prepared_sgprs = metadata.value().sgprs,
                     .prepared_vgprs = metadata.value().vgprs,
                     .maximum_workgroup_size = metadata.value().maximum_workgroup_size,
                     .workgroup_id_scalar = workgroup_id_scalar(kernel, *first.target),
                     .required_workgroup_size = metadata.value().required_workgroup_size};
      std::unique_ptr<Decoder> decoder =
          Decoder::create(default_isa_target_registry(), first.target->public_id);
      if (decoder == nullptr) {
        return reject(error, "native ownership decoder is unavailable");
      }
      const std::array<uint64_t, 1> entry_offsets = {kernel.entry_text_offset};
      const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
          BasicBlock::build_reachable(object, *decoder, target.arch, entry_offsets);
      if (blocks.failed() || blocks.value().empty()) {
        return reject(error, "native reachable code cannot be enumerated");
      }
      for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
        // Text growth can move data sections while these native bytes stay fixed.
        // Reject PC readers until their data references can be relocated.
        for (const Instruction &instruction : block->instructions()) {
          if (instruction.reads_pc()) {
            error = {.code = InputErrorCode::UnsupportedInstruction,
                     .text_offset = instruction.src_loc(),
                     .message = "native entry '" + kernel.kernel_name +
                                "' reads PC; PC-relative data references are not preserved"};
            return Result::failure();
          }
        }
        row.native_code.push_back({.original_offset = block->start_offset(),
                                   .prepared_offset = block->start_offset(),
                                   .bytes = block->end_offset() - block->start_offset()});
      }
      std::ranges::sort(row.native_code, {}, &NativeCodeRange::original_offset);
    }
    facts.entries.push_back(std::move(row));
  }
  std::ranges::sort(facts.entries, {}, &ImageEntryFacts::key);
  facts.selection_profile = image_selection_profile_digest(facts);
  return finalize_image(std::move(artifact), original, programs, error);
}

} // namespace

Result validate_prepared(std::span<const uint8_t> original, const PreparedArtifact &artifact,
                         InputError &error) {
  // Shared framing, executable mapping and resource checks precede decoding.
  util::StringDiagnostic diagnostic;
  if (verify_artifact_images(artifact.manifest, original, artifact.image, diagnostic.emitter())
          .failed()) {
    return reject(error, diagnostic.message());
  }
  const TargetProfile *target = target_profile(artifact.manifest.target);
  const rocjitsu::IsaFamily arch = target->arch;
  FailureOr<InputProgram> program = build_input_program(
      original, *target, artifact.manifest.entry.name, error, {},
      saved_flat_policy(artifact.manifest.options).value_or(FlatPolicy::Strict));
  if (program.failed() ||
      apply_selection(program.value(), artifact.manifest.site_selection,
                      artifact.manifest.workgroup_selection, artifact.manifest.cell_selection,
                      artifact.manifest.address_groups_per_site, error)
          .failed()) {
    return Result::failure();
  }
  // Re-lowering detects inconsistencies/tampering; it cannot establish that
  // the emitter's algorithm preserves state. Simulator/physical regressions
  // provide independent execution evidence for that property.
  const FailureOr<PreparedArtifact> canonical = lower(program.value(), error);
  if (canonical.failed()) {
    return Result::failure();
  }
  if (canonical.value().image != artifact.image ||
      canonical.value().manifest != artifact.manifest) {
    return reject(error, "prepared bytes/facts do not match the canonical preservation plan");
  }
  AmdGpuCodeObject object(artifact.image.data(), artifact.image.size());
  const Section &text = *object.text_sections().front();
  const std::vector<KernelDescriptorInfo> kernels = scan_kernel_descriptors(
      artifact.image, text.sectionOffset(), text.size(), text.sectionHeaderIndex());
  if (kernels.size() != 1 ||
      kernels.front().entry_text_offset != artifact.manifest.entry.prepared_entry_offset) {
    return reject(error, "final entry/descriptor placement mismatch");
  }
  std::string metadata_error;
  const FailureOr<MetadataResources> metadata =
      inspect_metadata(artifact.image, kernels.front(), &metadata_error);
  if (metadata.failed() || metadata.value().sgprs != artifact.manifest.entry.prepared_sgprs ||
      metadata.value().vgprs != artifact.manifest.entry.prepared_vgprs) {
    return reject(error, "final AMDHSA resource mismatch: " + metadata_error);
  }
  std::unique_ptr<Decoder> decoder =
      Decoder::create(default_isa_target_registry(), target->public_id);
  if (decoder == nullptr) {
    return reject(error, "final target decoder is unavailable");
  }
  const std::array<uint64_t, 1> entries{kernels.front().entry_text_offset};
  const FailureOr<std::vector<std::unique_ptr<BasicBlock>>> blocks =
      BasicBlock::build_reachable(object, *decoder, arch, entries);
  if (blocks.failed()) {
    return reject(error, "final executable CFG cannot be decoded");
  }
  std::vector<BasicBlock *> scope;
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    scope.push_back(block.get());
  }
  const std::span<const uint8_t> prepared_text =
      std::span(artifact.image).subspan(text.sectionOffset(), text.size());
  const std::unordered_set<uint64_t> returns = scoped_call_return_offsets(scope, prepared_text);
  const std::unordered_set<BasicBlock *> allowed(scope.begin(), scope.end());
  for (const std::unique_ptr<BasicBlock> &block : blocks.value()) {
    const Instruction *terminator = block->terminator();
    const bool call_return =
        terminator && returns.contains(terminator->src_loc()) &&
        block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow;
    const std::vector<BasicBlock::CallEdge> &calls = block->call_edges();
    const bool resolved_call =
        terminator && (terminator->flags() & INDIRECT_CALL) && calls.size() == 1 &&
        calls.front().source_call_offset == terminator->src_loc() &&
        allowed.contains(calls.front().callee) && allowed.contains(calls.front().continuation) &&
        block->successor_issue() == BasicBlock::SuccessorIssue::IndirectControlFlow;
    if (block->has_implicit_terminator() ||
        (block->successor_issue() != BasicBlock::SuccessorIssue::None && !call_return &&
         !resolved_call)) {
      return reject(error, "final CFG has an invalid successor or implicit terminator");
    }
  }
  return validate_lds_race_accesses(
      program.value(), artifact.manifest, scope,
      std::span(artifact.image).subspan(text.sectionOffset(), text.size()), error);
}

FailureOr<PreparedArtifact> prepare(std::span<const uint8_t> original, const TargetProfile &target,
                                    std::string_view entry, InputError &error,
                                    FlatPolicy flat_policy, SiteSelection site_selection,
                                    WorkgroupSelection workgroups, CellSelection cells,
                                    uint32_t quota) {
  FailureOr<InputProgram> program =
      build_input_program(original, target, entry, error, {}, flat_policy);
  if (program.failed() ||
      apply_selection(program.value(), site_selection, workgroups, cells, quota, error).failed()) {
    return Result::failure();
  }
  if (!util::is_valid_utf8(program.value().kernel.kernel_name)) {
    error = {.code = InputErrorCode::UnsupportedEntry,
             .text_offset = {},
             .message = "entry name is not valid UTF-8 for JSON output"};
    return Result::failure();
  }
  FailureOr<PreparedArtifact> artifact = lower(program.value(), error);
  if (artifact.failed() || validate_prepared(original, artifact.value(), error).failed()) {
    return Result::failure();
  }
  return artifact;
}

FailureOr<PreparedImageArtifact>
prepare_image(std::span<const uint8_t> original, const TargetProfile &target,
              std::span<const std::string_view> entries, InputError &error, FlatPolicy flat_policy,
              ScopeKind scope, SiteSelection site_selection, WorkgroupSelection workgroups,
              CellSelection cells, uint32_t quota) {
  FailureOr<PreparedImageArtifact> artifact =
      lower_image(original, target, entries, error, flat_policy, scope, site_selection, workgroups,
                  cells, quota);
  if (artifact.failed()) {
    return Result::failure();
  }
  const FailureOr<PreparedImageArtifact> canonical =
      lower_image(original, target, entries, error, flat_policy, scope, site_selection, workgroups,
                  cells, quota);
  if (canonical.failed()) {
    return Result::failure();
  }
  if (artifact.value().image != canonical.value().image ||
      artifact.value().facts != canonical.value().facts) {
    return reject(error, "whole prepared image/facts differ from canonical plan");
  }
  return artifact;
}

} // namespace rocjitsu::consan
