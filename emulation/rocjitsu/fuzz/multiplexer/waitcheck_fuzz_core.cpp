// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "waitcheck_fuzz_core.h"

#include "code_object_fuzz_core.h"
#include "execution_fuzz_core.h"

#include "rocjitsu/code/amdgpu_code_object.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/target_registry.h"

#include <initializer_list>
#include <optional>
#include <string>

namespace rocjitsu::waitcheck_fuzz {
namespace {

amdhsa::kernel_descriptor_t make_descriptor(IsaFamily arch, bool wave64) {
  using namespace amdhsa;
  kernel_descriptor_t descriptor{};
  const auto properties = isa_properties(arch);
  const auto wave = wave64 ? properties.wave_size_max : properties.wave_size;
  RJ_AMDHSA_BITS_SET(descriptor.kernel_code_properties,
                     KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, wave == 32);
  const auto granule = descriptor_vgpr_granularity_for_wavefront(arch, wave);
  uint32_t vgprs = properties.max_addressable_vgprs_per_wf;
  if (arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4) {
    // Allocate both 256-register banks with accumulators above the ordinary VGPRs.
    descriptor.compute_pgm_rsrc3 = COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET;
    vgprs *= 2;
  }
  RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     vgprs / granule - 1);
  if (properties.descriptor_sgpr_count_encoded) {
    RJ_AMDHSA_BITS_SET(descriptor.compute_pgm_rsrc1,
                       COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 128 / 8 - 1);
  }
  return descriptor;
}

std::vector<uint8_t> waitcheck_seed(execution_fuzz::FuzzTarget gpu,
                                    std::initializer_list<uint32_t> words, uint8_t control = 0) {
  std::vector<uint8_t> seed{static_cast<uint8_t>(gpu), control};
  for (uint32_t word : words) {
    for (unsigned byte = 0; byte < sizeof(word); ++byte) {
      seed.push_back(static_cast<uint8_t>(word >> (8 * byte)));
    }
  }
  return seed;
}

} // namespace

util::Result check_waits(amdgpu::WaitcntModel model, std::span<const WaitcheckDiagnostic> hazards,
                         std::span<const execution_fuzz::WaitRequirement> observed,
                         util::DiagnosticEmitter diagnostic) {
  for (const auto &wait : observed) {
    // One wait field covers all producers and registers for its counter.
    // At a join the strongest static requirement may come from another path.
    std::optional<uint32_t> required;
    for (const auto &hazard : hazards) {
      if (hazard.kind == WaitcheckDiagnosticKind::WaitCounter &&
          hazard.section_offset == wait.consumer_offset && hazard.counter == wait.counter &&
          (!required || hazard.required_count < *required)) {
        required = hazard.required_count;
      }
    }
    if (!required || *required > wait.required_count) {
      return diagnostic.emit() << "runtime requires " << wait_counter_name(wait.counter, model)
                               << " <= " << wait.required_count << " at .text+"
                               << wait.consumer_offset << " for producer .text+"
                               << wait.producer_offset << ", static threshold "
                               << (required ? std::to_string(*required) : "missing");
    }
  }
  return util::Result::success();
}

util::FailureOr<WaitcheckReport> run_input(std::span<const uint8_t> payload,
                                           util::DiagnosticEmitter diagnostic, Analyze analyze) {
  WaitcheckReport skipped;
  skipped.supported = false;
  if (payload.size() < execution_fuzz::kHeaderSize + sizeof(uint32_t) ||
      payload.size() > execution_fuzz::kHeaderSize + kMaxProgramSize) {
    return skipped;
  }
  const auto gpu = execution_fuzz::indexed_target(payload.front() & execution_fuzz::kTargetMask);
  if (!gpu) {
    return skipped;
  }
  const auto target = execution_fuzz::target_id(*gpu);
  const auto arch = waitcheck_arch_for_target(target);
  if (arch == IsaFamily::Invalid) {
    return skipped;
  }

  const auto *binding = default_isa_target_registry().find_target(target);
  if (!binding) {
    return diagnostic.emit() << "missing waitcheck target binding";
  }
  const auto descriptor = make_descriptor(arch, payload[1] & kWave64Bit);
  const auto bytes = payload.subspan(execution_fuzz::kHeaderSize);
  const auto text = bytes.first(bytes.size() - bytes.size() % sizeof(uint32_t));
  const auto elf = code_object_fuzz::make_device_elf(binding->elf_machine, text, &descriptor);
  const AmdGpuCodeObject object(elf.data(), elf.size());
  if (!object.is_valid() || object.target_id() != target) {
    return diagnostic.emit() << "invalid waitcheck fuzz code object";
  }
  const WaitcheckImage image(object, arch);
  if (!image.complete() || image.kernels().size() != 1 ||
      image.kernels().front().entry_offset != 0) {
    return diagnostic.emit() << "missing waitcheck fuzz kernel";
  }

  WaitcheckOptions options;
  options.check_counter_parity = true;
  options.max_diagnostics = 128;
  options.max_counter_parity_diagnostics = 16;
  options.max_cfg_event_bytes = 1u << 20;
  const auto run_analysis = [&] {
    return analyze ? analyze(image, options) : image.analyze(options);
  };
  WaitcheckReport report = run_analysis();
  // Auditing emitted waits must leave ordinary hazard detection unchanged.
  std::optional<WaitcheckReport> plain;
  if (report.counter_parity_wait_groups != 0) {
    options.check_counter_parity = false;
    plain = run_analysis();
    if (plain->supported != report.supported || plain->complete != report.complete ||
        plain->instructions_analyzed != report.instructions_analyzed ||
        plain->diagnostics_observed != report.diagnostics_observed) {
      return diagnostic.emit() << "counter parity changed waitcheck hazard analysis";
    }
  }
  if (report.supported && report.complete &&
      (!report.diagnostics_truncated || (plain && !plain->diagnostics_truncated))) {
    const auto observed =
        execution_fuzz::observe_waits(*gpu, text, image.kernels().front().wavefront_size,
                                      payload[1] & kInitialSccBit, diagnostic);
    if (observed.failed()) {
      return util::Result::failure();
    }
    const auto model = amdgpu::waitcnt_model(arch);
    if (model.failed()) {
      return diagnostic.emit() << "missing wait counter model for supported target";
    }
    const auto misses_wait = [&](const WaitcheckReport &candidate) {
      return !candidate.diagnostics_truncated &&
             check_waits(model.value(), candidate.diagnostics, observed.value(), diagnostic)
                 .failed();
    };
    if (misses_wait(report) || (plain && misses_wait(*plain))) {
      return util::Result::failure();
    }
  }
  return report;
}

std::vector<std::vector<uint8_t>> seed_corpus() {
  std::vector<std::vector<uint8_t>> seeds;
  // Load v0 and read it with v_mov_b32 v1, v0. Exercise a missing wait,
  // a weak legacy vmcnt(1), and an exact split-counter s_wait_loadcnt 0.
  seeds.push_back(
      waitcheck_seed(execution_fuzz::FuzzTarget::Gfx942, {0xdc508000u, 0x007f0008u, 0x7e020300u}));
  seeds.push_back(waitcheck_seed(execution_fuzz::FuzzTarget::Gfx1100,
                                 {0xdc520000u, 0x007c0008u, 0xbf8907f7u, 0x7e020300u}));
  seeds.push_back(waitcheck_seed(execution_fuzz::FuzzTarget::Gfx1250,
                                 {0xee05007cu, 0u, 8u, 0xbfc00000u, 0x7e020300u}));

  // gfx1250: s_cbranch_scc0 skips s_wait_loadcnt on one path to the read of v0.
  seeds.push_back(
      waitcheck_seed(execution_fuzz::FuzzTarget::Gfx1250,
                     {0xee05007cu, 0u, 8u, 0xbfa10001u, 0xbfc00000u, 0x7e020300u, 0xbfb00000u}));
  // gfx942: s_cbranch_scc0 carries a pending load back to the read at entry.
  seeds.push_back(
      waitcheck_seed(execution_fuzz::FuzzTarget::Gfx942, {0x7e020300u, 0xdc508000u, 0x007f0008u,
                                                          0xbf84fffcu, 0xbf8c0f70u, 0xbf810000u}));
  // gfx1100: s_call_b64 s[30:31] reaches a helper that waits for the caller's load.
  seeds.push_back(waitcheck_seed(
      execution_fuzz::FuzzTarget::Gfx1100,
      {0xdc520000u, 0x007c0008u, 0xba1e0002u, 0x7e020300u, 0xbfb00000u, 0xbf8903f7u, 0xbe80481eu}));
  // gfx1100 wave64: vmcnt(1) suffices for v0 while the younger load to v2 is pending.
  seeds.push_back(waitcheck_seed(execution_fuzz::FuzzTarget::Gfx1100,
                                 {0xdc520000u, 0x007c0008u, 0xdc520000u, 0x027c0008u, 0x7e020300u},
                                 kWave64Bit));
  return seeds;
}

} // namespace rocjitsu::waitcheck_fuzz
