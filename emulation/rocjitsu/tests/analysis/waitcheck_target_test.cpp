// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/gfx12_cache_flags.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

namespace rocjitsu::waitcheck_detail {
namespace {

using Target = WaitcheckTarget;
using amdgpu::MemoryAddressing;
using amdgpu::MemoryKind;
using amdgpu::Operation;

std::unique_ptr<Instruction> decode(std::span<const uint32_t> words, rocjitsu::IsaFamily arch) {
  auto decoder = Decoder::create(arch);
  if (!decoder) {
    ADD_FAILURE() << "missing model decoder";
    return nullptr;
  }
  util::StringDiagnostic error;
  auto result = decoder->decode_window(words, 0, error.emitter());
  if (result.failed()) {
    ADD_FAILURE() << error.message();
    return nullptr;
  }
  return std::move(result).value();
}

TEST(WaitcheckTarget, ExpertWideComparisonsUseTheDoublePrecisionPipe) {
  // LLVM VOPC_F64/I64 and VOPCX_F64/I64 have IsDPMACCInstruction; the
  // CLASS_F64 forms currently do not. Words are LLVM MC gfx1250 encodings.
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const auto &[word, expected] : {
             std::pair{0x7c420500u, WaitEventKind::ValuDp},   // v_cmp_lt_f64
             std::pair{0x7ca20500u, WaitEventKind::ValuDp},   // v_cmp_lt_i64
             std::pair{0x7cb20500u, WaitEventKind::ValuDp},   // v_cmp_lt_u64
             std::pair{0x7d420500u, WaitEventKind::ValuDp},   // v_cmpx_lt_f64
             std::pair{0x7da20500u, WaitEventKind::ValuDp},   // v_cmpx_lt_i64
             std::pair{0x7db20500u, WaitEventKind::ValuDp},   // v_cmpx_lt_u64
             std::pair{0x7cfe0500u, WaitEventKind::ValuCore}, // v_cmp_class_f64
             std::pair{0x7dfe0500u, WaitEventKind::ValuCore}, // v_cmpx_class_f64
             std::pair{0x7c220300u, WaitEventKind::ValuCore}, // v_cmp_lt_f32
         }) {
      SCOPED_TRACE(testing::Message() << arch << '/' << std::hex << word);
      const std::array words{word};
      auto inst = decode(words, arch);
      ASSERT_NE(inst, nullptr);
      EXPECT_EQ(Target::expert_valu_kind(*inst, arch), expected);
    }
  }
}

TEST(WaitcheckTarget, Cdna5ExpertVaTracksF64TranscendentalsAsTrans) {
  // The expert VA hardware event classification includes f64 forms even
  // though S_DELAY_ALU classifies their delay as ordinary VALU.
  for (const auto &[word, expected] : {
           std::pair{0x7e10690au, WaitEventKind::ValuTrans}, // v_sqrt_f64 v[8:9], v[10:11]
           std::pair{0x7e105f0au, WaitEventKind::ValuTrans}, // v_rcp_f64 v[8:9], v[10:11]
           std::pair{0x7e10670au, WaitEventKind::ValuTrans}, // v_sqrt_f32 v8, v10
           std::pair{0x7e104b0au, WaitEventKind::ValuTrans}, // v_exp_f32 v8, v10
       }) {
    const std::array words{word};
    auto inst = decode(words, rocjitsu::IsaFamily::Cdna5);
    ASSERT_NE(inst, nullptr);
    EXPECT_TRUE(inst->is_transcendental());
    EXPECT_EQ(Target::expert_valu_kind(*inst, rocjitsu::IsaFamily::Cdna5), expected);
  }
}

TEST(WaitcheckTarget, Rdna1VmemReadsAreProtectedFromScalarWritesInOrdinaryMode) {
  const std::array<uint32_t, 2> load{0xdc308000, 0x02180000}; // global_load_dword v2, v0, s[24:25]
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto producer = decode(load, arch);
    ASSERT_NE(producer, nullptr);
    const auto events = Target::classify_events(*producer, arch).value();
    const auto source =
        std::ranges::find(events, WaitEventKind::Gfx10ScalarSource, &ClassifiedEvent::kind);
    if (arch == rocjitsu::IsaFamily::Rdna2) {
      EXPECT_EQ(source, events.end());
      continue;
    }
    ASSERT_NE(source, events.end());
    EXPECT_EQ(source->counter, WaitCounterKind::VmVsrc);
    EXPECT_FALSE(source->requires_expert_scheduling());
    EXPECT_FALSE(source->check_uses);
    EXPECT_TRUE(source->check_defs);
    EXPECT_TRUE(source->check_exec_defs);
    EXPECT_EQ(source->registers, TrackedRegisterSource::Uses);
    const std::array<uint32_t, 2> smem{0xf4000602, 0xfa000000}; // s_load_dword s24, s[4:5], 0
    auto writer = decode(smem, arch);
    ASSERT_NE(writer, nullptr);
    EXPECT_TRUE(Target::checks_scalar_source(source->kind, *writer));
  }
}

TEST(WaitcheckTarget, Rdna1VectorAluAndPackedWaitZeroReleaseScalarSources) {
  for (auto [word, releases] : {std::pair{0x7e080280u, true},  // v_mov_b32 v4, 0
                                std::pair{0xbf8c0000u, true},  // full S_WAITCNT
                                std::pair{0xbf8c3f70u, false}, // vmcnt(0) alone
                                std::pair{0xbe980387u, false}, // s_mov_b32 s24, 7
                                std::pair{0xbf800000u, false}}) {
    const std::array<uint32_t, 1> words{word};
    auto inst = decode(words, rocjitsu::IsaFamily::Rdna1);
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(Target::releases_gfx10_scalar_sources(*inst, rocjitsu::IsaFamily::Rdna1), releases);
    EXPECT_FALSE(Target::releases_gfx10_scalar_sources(*inst, rocjitsu::IsaFamily::Rdna2));
    // An implicit hardware separation does not add an encoded DEPCTR field.
    EXPECT_FALSE(Target::embedded_wait_fields(*inst, rocjitsu::IsaFamily::Rdna1).value());
  }
}

TEST(WaitcheckTarget, SplitWaitCarriesOnlyItsActiveCounter) {
  const std::array<uint32_t, 1> words{0xbfc00003}; // s_wait_loadcnt 3.
  auto inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  auto fields_result = Target::explicit_wait_fields(*inst, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(fields_result.succeeded());
  auto fields = std::move(fields_result).value();
  ASSERT_TRUE(fields);
  EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::Load)], 3u);
  EXPECT_EQ(std::ranges::count_if(*fields, [](auto field) { return field.has_value(); }), 1);
}

TEST(WaitcheckTarget, NoWaitSentinelIsNotAWait) {
  const std::array<uint32_t, 1> words{0xbfc0003f};
  auto inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  auto fields_result = Target::explicit_wait_fields(*inst, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(fields_result.succeeded());
  auto fields = std::move(fields_result).value();
  ASSERT_TRUE(fields);
  EXPECT_TRUE(std::ranges::none_of(*fields, [](auto field) { return field.has_value(); }));
}

TEST(WaitcheckTarget, LegacyWaitSeparatesPackedCounters) {
  const std::array<uint32_t, 1> words{0xbf8c0072}; // vmcnt(2), lgkmcnt(0), expcnt(7).
  auto inst = decode(words, rocjitsu::IsaFamily::Cdna4);
  ASSERT_NE(inst, nullptr);
  auto fields_result = Target::explicit_wait_fields(*inst, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(fields_result.succeeded());
  auto fields = std::move(fields_result).value();
  ASSERT_TRUE(fields);
  EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::Load)], 2u);
  EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::Ds)], 0u);
  EXPECT_FALSE((*fields)[Target::counter_index(WaitCounterKind::Exp)]);
}

TEST(WaitcheckTarget, CdnaBufferWbl2TracksTheLegacyVmcntAck) {
  for (const auto &[arch, opcode] : {std::pair{rocjitsu::IsaFamily::Cdna2, 0xE0A00000u},
                                     std::pair{rocjitsu::IsaFamily::Cdna3, 0xE0A0C000u},
                                     std::pair{rocjitsu::IsaFamily::Cdna4, 0xE0A0C000u}}) {
    SCOPED_TRACE(arch);
    const std::array<uint32_t, 2> words{opcode, 0u};
    auto inst = decode(words, arch);
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->mnemonic(), "buffer_wbl2");
    const auto events = Target::classify_events(*inst, arch).value();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].counter, WaitCounterKind::Load);
    EXPECT_EQ(events[0].kind, WaitEventKind::GlobalWb);
    EXPECT_TRUE(events[0].check_counter_parity_order);
    EXPECT_EQ(Target::normalized_hardware_event_kind(WaitCounterKind::Load, WaitEventKind::GlobalWb,
                                                     amdgpu::waitcnt_model(arch).value()),
              WaitEventKind::VmemNoSamplerLoad);
  }
}

TEST(WaitcheckTarget, Rdna3DependencyWaitDecodesBothFieldsAndSentinels) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    const std::array<uint32_t, 1> words{0xbf882fe7u};
    auto inst = decode(words, arch);
    ASSERT_NE(inst, nullptr);
    ASSERT_EQ(inst->mnemonic(), "s_waitcnt_depctr");
    auto fields_result = Target::explicit_wait_fields(*inst, arch);
    ASSERT_TRUE(fields_result.succeeded());
    auto fields = std::move(fields_result).value();
    ASSERT_TRUE(fields);
    EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::VaVdst)], 2u);
    EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::VmVsrc)], 1u);

    const std::array<uint32_t, 1> no_wait_words{0xbf88ffffu};
    auto no_wait = decode(no_wait_words, arch);
    ASSERT_NE(no_wait, nullptr);
    fields_result = Target::explicit_wait_fields(*no_wait, arch);
    ASSERT_TRUE(fields_result.succeeded());
    fields = std::move(fields_result).value();
    ASSERT_TRUE(fields);
    EXPECT_TRUE(std::ranges::none_of(*fields, [](auto field) { return field.has_value(); }));
  }
}

TEST(WaitcheckTarget, DependencyWaitExpressionsUseTheTargetMnemonic) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    EXPECT_EQ(wait_expression(WaitCounterKind::VaVdst, 2, arch).value(),
              "s_waitcnt_depctr depctr_va_vdst(2)");
    EXPECT_EQ(wait_expression(WaitCounterKind::VmVsrc, 1, arch).value(),
              "s_waitcnt_depctr depctr_vm_vsrc(1)");
  }
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    EXPECT_EQ(wait_expression(WaitCounterKind::VaVdst, 2, arch).value(),
              "s_wait_alu depctr_va_vdst(2)");
    EXPECT_EQ(wait_expression(WaitCounterKind::VmVsrc, 1, arch).value(),
              "s_wait_alu depctr_vm_vsrc(1)");
  }
}

TEST(WaitcheckTarget, SplitCounterWaitExpressionsAreAssemblable) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    EXPECT_EQ(wait_expression(WaitCounterKind::Load, 0, arch).value(), "s_wait_loadcnt 0");
    EXPECT_EQ(wait_expression(WaitCounterKind::Store, 1, arch).value(), "s_wait_storecnt 1");
    EXPECT_EQ(wait_expression(WaitCounterKind::Ds, 2, arch).value(), "s_wait_dscnt 2");
    EXPECT_EQ(wait_expression(WaitCounterKind::Km, 0, arch).value(), "s_wait_kmcnt 0");
  }
}

TEST(WaitcheckTarget, Cdna5RejectsDirectAndParameterLdsInstructions) {
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna5);
  for (auto opcode : {rdna4::kDsDirectLoadVdsdir, rdna4::kDsParamLoadVdsdir}) {
    const auto words = rdna4::build_vdsdir(opcode, {.vdst = 2});
    util::StringDiagnostic error;
    EXPECT_TRUE(decoder->decode_window(words, 0, error.emitter()).failed());
  }
}

TEST(WaitcheckTarget, Rdna3LdsDirectLoadsProduceExportEvents) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t word : {0xce000000u, 0xce100000u}) {
      const std::array<uint32_t, 1> words{word};
      auto inst = decode(words, arch);
      ASSERT_NE(inst, nullptr);
      ASSERT_TRUE(inst->mnemonic() == "lds_param_load" || inst->mnemonic() == "lds_direct_load");
      EXPECT_TRUE(inst->is_memory_wait_producer());
      auto events_result = Target::classify_events(*inst, arch);
      ASSERT_TRUE(events_result.succeeded());
      const auto events = std::move(events_result).value();
      ASSERT_EQ(events.size(), 1u);
      EXPECT_EQ(events[0].counter, WaitCounterKind::Exp);
      EXPECT_EQ(events[0].kind, WaitEventKind::LdsDirect);
      EXPECT_EQ(events[0].registers, TrackedRegisterSource::Defs);
      auto fields_result = Target::embedded_wait_fields(*inst, arch);
      ASSERT_TRUE(fields_result.succeeded());
      const auto fields = std::move(fields_result).value();
      ASSERT_TRUE(fields);
      EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::VaVdst)], 0u);
      EXPECT_FALSE((*fields)[Target::counter_index(WaitCounterKind::VmVsrc)]);
    }
  }
}

TEST(WaitcheckTarget, LdsDirectEmbeddedWaitFieldsFollowTheirEncodingGeneration) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    const bool legacy = amdgpu::uses_legacy_waitcnt(amdgpu::waitcnt_model(arch).value());
    for (uint32_t opcode : {0xce000000u, 0xce100000u}) {
      for (uint32_t count : {0u, 3u, 15u}) {
        // WAITVDST/WAIT_VA_VDST occupies bits 16-19 on both generations.
        // Bit 23 is reserved on GFX11 and is WAIT_VM_VSRC on GFX12.
        const std::array<uint32_t, 1> words{opcode | (count << 16) | (legacy ? 0u : (1u << 23))};
        auto inst = decode(words, arch);
        ASSERT_NE(inst, nullptr);
        auto fields_result = Target::embedded_wait_fields(*inst, arch);
        ASSERT_TRUE(fields_result.succeeded());
        const auto fields = std::move(fields_result).value();
        if (count == 15) {
          EXPECT_FALSE(fields);
        } else {
          ASSERT_TRUE(fields);
          EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::VaVdst)], count);
          EXPECT_FALSE((*fields)[Target::counter_index(WaitCounterKind::VmVsrc)]);
        }
        if (legacy) {
          EXPECT_FALSE(Target::dsdir_wait_vm_vsrc(*inst));
        } else {
          EXPECT_EQ(Target::dsdir_wait_vm_vsrc(*inst), 1u);
        }
      }
    }
  }
}

TEST(WaitcheckTarget, DependencyBoundsExcludeTheNoWaitEncoding) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (size_t i = 0; i < kCounterCount; ++i) {
      const auto counter = static_cast<WaitCounterKind>(i);
      auto sentinel_result = Target::counter_no_wait_value(arch, counter);
      ASSERT_TRUE(sentinel_result.succeeded());
      const auto sentinel = std::move(sentinel_result).value();
      if (sentinel) {
        EXPECT_EQ(Target::maximum_dependency_wait(arch, counter).value() + 1, *sentinel)
            << static_cast<int>(arch) << ' ' << amdgpu::wait_counter_name(counter);
      }
    }
  }
}

TEST(WaitcheckTarget, OrdinaryAluDoesNotEmitEventsOrWaits) {
  const std::array<uint32_t, 1> words{0xbf800000};
  auto inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  EXPECT_TRUE(Target::classify_events(*inst, rocjitsu::IsaFamily::Rdna4).value().empty());
  EXPECT_FALSE(Target::explicit_wait_fields(*inst, rocjitsu::IsaFamily::Rdna4).value());
  EXPECT_FALSE(Target::embedded_wait_fields(*inst, rocjitsu::IsaFamily::Rdna4).value());
}

TEST(WaitcheckTarget, Rdna4LoadTracksResultAndSourceLifetimes) {
  const std::array<uint32_t, 3> words{0xee05007c, 0, 2}; // global_load_b32 v0, v[2:3], off.
  auto inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  auto events_result = Target::classify_events(*inst, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(events[0].registers, TrackedRegisterSource::Defs);
  EXPECT_TRUE(events[0].check_uses);
  EXPECT_TRUE(events[0].check_defs);
  EXPECT_EQ(events[1].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(events[1].registers, TrackedRegisterSource::VectorUses);
  EXPECT_FALSE(events[1].check_uses);
  EXPECT_TRUE(events[1].check_defs);
}

TEST(WaitcheckTarget, Rdna4StoreSeparatesCompletionAndDataLifetime) {
  const std::array<uint32_t, 3> words{0xee06807c, 0, 2}; // global_store_b32 v[2:3], v0, off.
  auto inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  auto events_result = Target::classify_events(*inst, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_GE(events.size(), 2u);
  auto store = std::ranges::find(events, WaitCounterKind::Store, &ClassifiedEvent::counter);
  ASSERT_NE(store, events.end());
  EXPECT_EQ(store->registers, TrackedRegisterSource::None);
  auto data = std::ranges::find(events, WaitCounterKind::VmVsrc, &ClassifiedEvent::counter);
  ASSERT_NE(data, events.end());
  EXPECT_EQ(data->registers, TrackedRegisterSource::VectorUses);
  EXPECT_FALSE(data->check_uses);
  EXPECT_TRUE(data->check_defs);
}

// Classification consumes decoded facts; this fixture intentionally gives every
// instruction the same display name so names cannot supply missing metadata.
class MetadataInstruction : public Instruction {
public:
  explicit MetadataInstruction(Operation operation,
                               MemoryAddressing addressing = MemoryAddressing::None,
                               MemoryKind kind = MemoryKind::None, uint64_t flags = 0)
      : Instruction("metadata-test", nullptr) {
    flags_ = flags;
    set_amdgpu_operation(operation);
    set_amdgpu_memory(addressing, kind);
  }
};

TEST(WaitcheckTarget, AsyncLoadCompletesOnAsyncAndTracksReplay) {
  MetadataInstruction inst(Operation::GLOBAL_LOAD_ASYNC_TO_LDS_B32);
  auto events_result = Target::classify_events(inst, rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[0].counter, WaitCounterKind::Async);
  EXPECT_TRUE(events[0].check_memory_order);
  EXPECT_FALSE(events[0].check_program_end);
  EXPECT_EQ(events[1].counter, WaitCounterKind::X);
}

TEST(WaitcheckTarget, TensorOperationsHaveOnlyTensorEvents) {
  for (Operation operation : {Operation::TENSOR_LOAD_TO_LDS, Operation::TENSOR_STORE_FROM_LDS}) {
    MetadataInstruction inst(operation);
    auto events_result = Target::classify_events(inst, rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(events_result.succeeded());
    const auto events = std::move(events_result).value();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].counter, WaitCounterKind::Tensor);
    EXPECT_TRUE(events[0].check_memory_order);
    EXPECT_FALSE(events[0].check_program_end);
  }
}

TEST(WaitcheckTarget, UnsupportedArchitecturesDoNotInheritSplitCounters) {
  MetadataInstruction inst(Operation::S_NOP);
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Rv32i, rocjitsu::IsaFamily::Rv64i, rocjitsu::IsaFamily::Invalid}) {
    EXPECT_TRUE(amdgpu::waitcnt_model(arch).failed());
    EXPECT_TRUE(Target::maximum_dependency_wait(arch, WaitCounterKind::Load).failed());
    EXPECT_TRUE(wait_expression(WaitCounterKind::Load, 0, arch).failed());
    EXPECT_TRUE(Target::classify_events(inst, arch).failed());
    EXPECT_TRUE(Target::counter_no_wait_value(arch, WaitCounterKind::Load).failed());
    // Each entry point validates independently, even for a non-wait mnemonic.
    EXPECT_TRUE(Target::explicit_wait_fields(inst, arch).failed());
    EXPECT_TRUE(Target::embedded_wait_fields(inst, arch).failed());
  }
  EXPECT_FALSE(
      Target::counter_no_wait_value(rocjitsu::IsaFamily::Rdna4, WaitCounterKind::X).value());
  EXPECT_FALSE(
      Target::counter_no_wait_value(rocjitsu::IsaFamily::Rdna4, WaitCounterKind::Async).value());
  EXPECT_FALSE(
      Target::counter_no_wait_value(rocjitsu::IsaFamily::Rdna4, WaitCounterKind::Tensor).value());
}

TEST(WaitcheckTarget, AtomicsDistinguishRegisterResultsFromMemoryDestinations) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool returns : {false, true}) {
      std::vector<uint32_t> words;
      if (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4) {
        words = {returns ? 0xdd098000u : 0xdd088000u, 0x007f0102u};
      } else if (arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5) {
        words = {returns ? 0xdcd64000u : 0xdcd60000u, 0x007c0102u};
      } else {
        words = {0xee0d4000u, returns ? 0x011c0000u : 0x010c0000u, 1u};
      }
      std::unique_ptr<Instruction> inst = decode(words, arch);
      ASSERT_NE(inst, nullptr);
      auto events_result = Target::classify_events(*inst, arch);
      ASSERT_TRUE(events_result.succeeded());
      const auto events = std::move(events_result).value();
      ASSERT_FALSE(events.empty()) << static_cast<int>(arch);
      EXPECT_EQ(events[0].counter,
                returns ? WaitCounterKind::Load
                        : amdgpu::vmem_store_wait_counter(amdgpu::waitcnt_model(arch).value()));
      EXPECT_EQ(events[0].kind,
                returns ? WaitEventKind::VmemNoSamplerLoad : WaitEventKind::VmemStore);
      EXPECT_EQ(events[0].registers,
                returns ? TrackedRegisterSource::Defs : TrackedRegisterSource::None);
      EXPECT_EQ(events[0].check_uses, returns);
    }
  }
}

TEST(WaitcheckTarget, ImageAtomicsUseTheEncodedReturnControl) {
  constexpr uint8_t kDeviceScope = 2;
  struct Case {
    rocjitsu::IsaFamily arch;
    uint32_t opcode;
    unsigned glc_bit;
  };
  for (const auto &c : {Case{rocjitsu::IsaFamily::Cdna1, 0xf0480100u, 13},
                        Case{rocjitsu::IsaFamily::Rdna1, 0xf0440100u, 13},
                        Case{rocjitsu::IsaFamily::Rdna2, 0xf0440100u, 13},
                        Case{rocjitsu::IsaFamily::Rdna3, 0xf0300100u, 14},
                        Case{rocjitsu::IsaFamily::Rdna3_5, 0xf0300100u, 14},
                        Case{rocjitsu::IsaFamily::Rdna4, 0xd0430000u, 0}}) {
    const bool split = c.arch == rocjitsu::IsaFamily::Rdna4;
    for (uint8_t return_control = 0; return_control < (split ? 8 : 2); ++return_control) {
      const uint8_t th = split ? return_control : 0;
      const bool returns = split ? (th & amdgpu::GFX12_TH_ATOMIC_RETURN) != 0 : return_control != 0;
      SCOPED_TRACE(static_cast<int>(c.arch));
      SCOPED_TRACE(return_control);
      const std::array<uint32_t, 3> words{
          c.opcode | (returns && !split ? 1u << c.glc_bit : 0u),
          split ? (uint32_t{th} << 20) | (uint32_t{kDeviceScope} << 18) : 1u, split ? 1u : 0u};
      auto inst = decode(words, c.arch);
      ASSERT_NE(inst, nullptr);
      EXPECT_TRUE(inst->is_memory_wait_producer());
      auto events_result = Target::classify_events(*inst, c.arch);
      ASSERT_TRUE(events_result.succeeded());
      const auto events = std::move(events_result).value();
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events[0].counter,
                returns ? WaitCounterKind::Load
                        : amdgpu::vmem_store_wait_counter(amdgpu::waitcnt_model(c.arch).value()));
      EXPECT_EQ(events[0].check_uses, returns);
      EXPECT_TRUE(std::ranges::none_of(
          events, [](const auto &event) { return event.counter == WaitCounterKind::Exp; }));
    }
  }
}

TEST(WaitcheckTarget, ScalarMemoryFamiliesAccountForCounterOnlyOperations) {
  for (rocjitsu::IsaFamily arch :
       {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    struct Case {
      Operation operation;
      MemoryAddressing addressing;
      MemoryKind kind;
    };
    const Case cases[] = {
        {Operation::S_ATOMIC_ADD, MemoryAddressing::Scalar, MemoryKind::Atomic},
        {Operation::S_BUFFER_ATOMIC_SWAP, MemoryAddressing::Scalar, MemoryKind::Atomic},
        {Operation::S_SCRATCH_LOAD_DWORD, MemoryAddressing::Scratch, MemoryKind::Load},
        {Operation::S_SCRATCH_STORE_DWORD, MemoryAddressing::Scratch, MemoryKind::Store},
        {Operation::S_DCACHE_DISCARD, MemoryAddressing::Scalar, MemoryKind::Cache},
        {Operation::S_DCACHE_WB, MemoryAddressing::Scalar, MemoryKind::Cache},
        {Operation::S_GL1_INV, MemoryAddressing::Scalar, MemoryKind::Cache},
        {Operation::S_MEMTIME, MemoryAddressing::Scalar, MemoryKind::Load},
        {Operation::S_MEMREALTIME, MemoryAddressing::Scalar, MemoryKind::Load},
        {Operation::S_GET_BARRIER_STATE, MemoryAddressing::None, MemoryKind::None},
        {Operation::S_GET_WAVEID_IN_WORKGROUP, MemoryAddressing::None, MemoryKind::None},
    };
    for (const Case &entry : cases) {
      SCOPED_TRACE(static_cast<unsigned>(entry.operation));
      MetadataInstruction inst(entry.operation, entry.addressing, entry.kind, SMEM);
      auto events_result = Target::classify_events(inst, arch);
      ASSERT_TRUE(events_result.succeeded());
      const auto events = std::move(events_result).value();
      ASSERT_FALSE(events.empty());
      EXPECT_EQ(events[0].counter, amdgpu::smem_wait_counter(amdgpu::waitcnt_model(arch).value()));
      EXPECT_EQ(events[0].kind, WaitEventKind::Smem);
      EXPECT_EQ(events[0].registers, TrackedRegisterSource::None);
    }
  }
}

TEST(WaitcheckTarget, DecodedProducerFlagsCoverAllAmdArchitectures) {
  struct Case {
    rocjitsu::IsaFamily arch;
    std::vector<uint32_t> words;
    WaitCounterKind counter;
  };
  // Encoded by LLVM MC for gfx908/90a/942/950/1250/1010/1030/1100/1151/1200.
  const Case cases[] = {
      {rocjitsu::IsaFamily::Cdna1,
       {0xd87a0000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Cdna1,
       {0xd87e0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Cdna1, {0xd8280000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Cdna1,
       {0xc0020100u, 0x0u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Cdna1,
       {0xdc508000u, 0x27f0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Cdna1,
       {0xdc708000u, 0x7f0200u},
       WaitCounterKind::Load}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Cdna2,
       {0xd87a0000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Cdna2,
       {0xd87e0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Cdna2, {0xd8280000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Cdna2,
       {0xc0020100u, 0x0u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Cdna2,
       {0xdc508000u, 0x27f0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Cdna2,
       {0xdc708000u, 0x7f0200u},
       WaitCounterKind::Load}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Cdna3,
       {0xd87a0000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Cdna3,
       {0xd87e0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Cdna3, {0xd8280000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Cdna3,
       {0xc0020100u, 0x0u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Cdna3,
       {0xdc508000u, 0x27f0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Cdna3,
       {0xdc708000u, 0x7f0200u},
       WaitCounterKind::Load}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Cdna4,
       {0xd87a0000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Cdna4,
       {0xd87e0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Cdna4, {0xd8280000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Cdna4,
       {0xc0020100u, 0x0u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Cdna4,
       {0xdc508000u, 0x27f0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Cdna4,
       {0xdc708000u, 0x7f0200u},
       WaitCounterKind::Load}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Cdna5,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Cdna5,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Cdna5, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Cdna5,
       {0xf4000100u, 0xf8000000u},
       WaitCounterKind::Km}, // s_load_b32 s4, s[0:1], 0
      {rocjitsu::IsaFamily::Cdna5,
       {0xee05007cu, 0x2u, 0x0u},
       WaitCounterKind::Load}, // global_load_b32 v2, v[0:1], off
      {rocjitsu::IsaFamily::Cdna5,
       {0xee06807cu, 0x1000000u, 0x0u},
       WaitCounterKind::Store}, // global_store_b32 v[0:1], v2, off
      {rocjitsu::IsaFamily::Cdna5,
       {0xbe844c80u},
       WaitCounterKind::Km}, // s_sendmsg_rtn_b32 s4, 0x80
      {rocjitsu::IsaFamily::Rdna1,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Rdna1,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Rdna1, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Rdna1,
       {0xf4000100u, 0xfa000000u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Rdna1,
       {0xdc308000u, 0x27d0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Rdna1,
       {0xdc708000u, 0x7d0200u},
       WaitCounterKind::Store}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Rdna1,
       {0xf4a80100u, 0x0u},
       WaitCounterKind::Ds}, // s_get_waveid_in_workgroup s4
      {rocjitsu::IsaFamily::Rdna2,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Rdna2,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Rdna2, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Rdna2,
       {0xf4000100u, 0xfa000000u},
       WaitCounterKind::Ds}, // s_load_dword s4, s[0:1], 0
      {rocjitsu::IsaFamily::Rdna2,
       {0xdc308000u, 0x27d0000u},
       WaitCounterKind::Load}, // global_load_dword v2, v[0:1], off
      {rocjitsu::IsaFamily::Rdna2,
       {0xdc708000u, 0x7d0200u},
       WaitCounterKind::Store}, // global_store_dword v[0:1], v2, off
      {rocjitsu::IsaFamily::Rdna3,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Rdna3,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Rdna3, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Rdna3,
       {0xf4000100u, 0xf8000000u},
       WaitCounterKind::Ds}, // s_load_b32 s4, s[0:1], 0
      {rocjitsu::IsaFamily::Rdna3,
       {0xdc520000u, 0x27c0000u},
       WaitCounterKind::Load}, // global_load_b32 v2, v[0:1], off
      {rocjitsu::IsaFamily::Rdna3,
       {0xdc6a0000u, 0x7c0200u},
       WaitCounterKind::Store}, // global_store_b32 v[0:1], v2, off
      {rocjitsu::IsaFamily::Rdna3,
       {0xbe844c80u},
       WaitCounterKind::Ds}, // s_sendmsg_rtn_b32 s4, 0x80
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Rdna3_5, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xf4000100u, 0xf8000000u},
       WaitCounterKind::Ds}, // s_load_b32 s4, s[0:1], 0
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xdc520000u, 0x27c0000u},
       WaitCounterKind::Load}, // global_load_b32 v2, v[0:1], off
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xdc6a0000u, 0x7c0200u},
       WaitCounterKind::Store}, // global_store_b32 v[0:1], v2, off
      {rocjitsu::IsaFamily::Rdna3_5,
       {0xbe844c80u},
       WaitCounterKind::Ds}, // s_sendmsg_rtn_b32 s4, 0x80
      {rocjitsu::IsaFamily::Rdna4,
       {0xd8d40000u, 0x2000001u},
       WaitCounterKind::Ds}, // ds_swizzle_b32 v2, v1
      {rocjitsu::IsaFamily::Rdna4,
       {0xdacc0000u, 0x2000100u},
       WaitCounterKind::Ds}, // ds_bpermute_b32 v2, v0, v1
      {rocjitsu::IsaFamily::Rdna4, {0xd8500000u, 0x0u}, WaitCounterKind::Ds}, // ds_nop
      {rocjitsu::IsaFamily::Rdna4,
       {0xf4000100u, 0xf8000000u},
       WaitCounterKind::Km}, // s_load_b32 s4, s[0:1], 0
      {rocjitsu::IsaFamily::Rdna4,
       {0xee05007cu, 0x2u, 0x0u},
       WaitCounterKind::Load}, // global_load_b32 v2, v[0:1], off
      {rocjitsu::IsaFamily::Rdna4,
       {0xee06807cu, 0x1000000u, 0x0u},
       WaitCounterKind::Store}, // global_store_b32 v[0:1], v2, off
      {rocjitsu::IsaFamily::Rdna4,
       {0xbe844c80u},
       WaitCounterKind::Km}, // s_sendmsg_rtn_b32 s4, 0x80
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(static_cast<int>(c.arch));
    auto inst = decode(c.words, c.arch);
    ASSERT_NE(inst, nullptr);
    SCOPED_TRACE(inst->mnemonic());
    EXPECT_TRUE(inst->is_memory_wait_producer());
    auto events = Target::classify_events(*inst, c.arch);
    ASSERT_TRUE(events.succeeded());
    ASSERT_FALSE(events.value().empty());
    EXPECT_EQ(events.value().front().counter, c.counter);
  }
}

TEST(WaitcheckTarget, PrefetchesDoNotContributeCompletionEntries) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2, rocjitsu::IsaFamily::Cdna3,
        rocjitsu::IsaFamily::Cdna4, rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna1,
        rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
        rocjitsu::IsaFamily::Rdna4}) {
    for (Operation operation :
         {Operation::S_PREFETCH_INST, Operation::S_PREFETCH_DATA, Operation::S_BUFFER_PREFETCH_DATA,
          Operation::GLOBAL_PREFETCH_B8, Operation::FLAT_PREFETCH_B8}) {
      SCOPED_TRACE(static_cast<unsigned>(operation));
      MetadataInstruction inst(
          operation,
          operation == Operation::GLOBAL_PREFETCH_B8 ? MemoryAddressing::Global
          : operation == Operation::FLAT_PREFETCH_B8 ? MemoryAddressing::Flat
                                                     : MemoryAddressing::Scalar,
          MemoryKind::Prefetch,
          operation == Operation::GLOBAL_PREFETCH_B8 || operation == Operation::FLAT_PREFETCH_B8
              ? VMEM
              : SMEM);
      auto events = Target::classify_events(inst, arch);
      ASSERT_TRUE(events.succeeded());
      if (arch == rocjitsu::IsaFamily::Cdna5 &&
          inst.amdgpu_memory_addressing() == MemoryAddressing::Scalar) {
        ASSERT_EQ(events.value().size(), 1u) << inst.mnemonic();
        EXPECT_EQ(events.value()[0].counter, WaitCounterKind::X);
      } else {
        // GFX10.1 tracks VMEM scalar-source lifetime independently of completion.
        for (const auto &event : events.value()) {
          EXPECT_EQ(arch, rocjitsu::IsaFamily::Rdna1);
          EXPECT_EQ(event.kind, WaitEventKind::Gfx10ScalarSource);
        }
      }
    }
  }
}

TEST(WaitcheckTarget, ImageQueriesUseTheirLoadOrSampleQueue) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2, rocjitsu::IsaFamily::Rdna3,
        rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    MetadataInstruction resinfo(Operation::IMAGE_GET_RESINFO);
    auto loads = Target::classify_events(resinfo, arch);
    ASSERT_TRUE(loads.succeeded());
    ASSERT_FALSE(loads.value().empty());
    EXPECT_EQ(loads.value()[0].counter, WaitCounterKind::Load);
    MetadataInstruction lod(Operation::IMAGE_GET_LOD);
    auto samples = Target::classify_events(lod, arch);
    ASSERT_TRUE(samples.succeeded());
    ASSERT_FALSE(samples.value().empty());
    EXPECT_EQ(samples.value()[0].counter,
              arch == rocjitsu::IsaFamily::Rdna4 ? WaitCounterKind::Sample : WaitCounterKind::Load);
  }
}

TEST(WaitcheckTarget, Gfx10LegacyLgkmUsesAllSixBits) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    const std::array<uint32_t, 1> words{0xbf8ce07fu}; // vmcnt(63), expcnt(7), lgkmcnt(32).
    auto inst = decode(words, arch);
    ASSERT_NE(inst, nullptr);
    auto fields = Target::explicit_wait_fields(*inst, arch);
    ASSERT_TRUE(fields.succeeded());
    ASSERT_TRUE(fields.value());
    EXPECT_EQ((*fields.value())[Target::counter_index(WaitCounterKind::Ds)], 32u);
    EXPECT_FALSE((*fields.value())[Target::counter_index(WaitCounterKind::Load)]);
    EXPECT_EQ(Target::counter_no_wait_value(arch, WaitCounterKind::Ds).value(), 63u);
  }
}

TEST(WaitcheckTarget, OlderInterpolationHasNoEmbeddedExportWait) {
  for (auto arch :
       {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    // v_interp_p1_f32 v0, v0, attr0.x, with architecture-specific format bits.
    const std::array<uint32_t, 1> words{arch == rocjitsu::IsaFamily::Cdna1 ? 0xd4000000u
                                                                           : 0xc8000000u};
    auto inst = decode(words, arch);
    ASSERT_NE(inst, nullptr);
    auto fields = Target::embedded_wait_fields(*inst, arch);
    ASSERT_TRUE(fields.succeeded());
    EXPECT_FALSE(fields.value());
  }
}

TEST(WaitcheckTarget, LegacyExportAndMessagesContributeEvents) {
  const std::array<uint32_t, 2> exp_words{0xf800080fu, 0x03020100u};
  std::unique_ptr<Instruction> exp = decode(exp_words, rocjitsu::IsaFamily::Rdna3);
  ASSERT_NE(exp, nullptr);
  auto events_result = Target::classify_events(*exp, rocjitsu::IsaFamily::Rdna3);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].counter, WaitCounterKind::Exp);
  EXPECT_TRUE(events[0].check_exec_defs);
  for (Operation operation : {Operation::S_SENDMSG, Operation::S_SENDMSGHALT}) {
    MetadataInstruction message(operation);
    auto messages_result = Target::classify_events(message, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(messages_result.succeeded());
    const auto messages = std::move(messages_result).value();
    ASSERT_EQ(messages.size(), 1u);
    EXPECT_EQ(messages[0].counter, WaitCounterKind::Ds);
    EXPECT_EQ(messages[0].kind, WaitEventKind::SqMessage);
    EXPECT_EQ(messages[0].registers, TrackedRegisterSource::None);
  }
}

TEST(WaitcheckTarget, ShaderExportTargetsSelectSeparateCompletionFifos) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    const auto depth =
        arch == rocjitsu::IsaFamily::Rdna4 ? WaitEventKind::ExportMrt : WaitEventKind::ExportZ;
    const auto blend = arch == rocjitsu::IsaFamily::Rdna4 ? WaitEventKind::ExportDualSourceBlend
                                                          : WaitEventKind::ExportMrt;
    for (const auto &[target, kind] : std::array{
             std::pair{0u, WaitEventKind::ExportMrt}, std::pair{7u, WaitEventKind::ExportMrt},
             std::pair{8u, depth}, std::pair{12u, WaitEventKind::ExportPosition},
             std::pair{16u, WaitEventKind::ExportPosition},
             std::pair{20u, WaitEventKind::ExportPrimitive}, std::pair{21u, blend},
             std::pair{22u, blend}}) {
      SCOPED_TRACE(target);
      const auto words = arch == rocjitsu::IsaFamily::Rdna4
                             ? rdna4::build_vexport({.en = 15,
                                                     .tgt = static_cast<uint8_t>(target),
                                                     .done = 1,
                                                     .vsrc1 = 1,
                                                     .vsrc2 = 2,
                                                     .vsrc3 = 3})
                             : std::array<uint32_t, 2>{0xf800080fu | (target << 4), 0x03020100u};
      auto inst = decode(words, arch);
      ASSERT_NE(inst, nullptr);
      auto events = Target::classify_events(*inst, arch);
      ASSERT_TRUE(events.succeeded());
      ASSERT_EQ(events.value().size(), 1u);
      EXPECT_EQ(events.value().front().kind, kind);
    }
    MetadataInstruction opaque(Operation::EXP);
    const auto events = Target::classify_events(opaque, arch);
    ASSERT_TRUE(events.succeeded());
    ASSERT_EQ(events.value().size(), 1u);
    EXPECT_EQ(events.value().front().kind, WaitEventKind::Export);
  }
}

TEST(WaitcheckTarget, FlatAndOrdinaryStoresUseTheSameHardwareCompletionEvent) {
  for (auto model : {WaitcntModel::LegacyVscnt, WaitcntModel::SplitGfx12}) {
    const auto ordinary = Target::normalized_hardware_event_kind(WaitCounterKind::Store,
                                                                 WaitEventKind::VmemStore, model);
    for (auto kind : {WaitEventKind::FlatStore, WaitEventKind::GlobalWb}) {
      EXPECT_EQ(Target::normalized_hardware_event_kind(WaitCounterKind::Store, kind, model),
                ordinary);
    }
  }
}

TEST(WaitcheckTarget, FlatStoresKeepTheirIdentityOnBothCounters) {
  MetadataInstruction inst(Operation::FLAT_STORE_DWORD, MemoryAddressing::Flat, MemoryKind::Store);
  auto events_result = Target::classify_events(inst, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_GE(events.size(), 2u);
  EXPECT_EQ(events[0].kind, WaitEventKind::FlatStore);
  EXPECT_EQ(events[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(events[1].kind, WaitEventKind::FlatStore);
}

TEST(WaitcheckTarget, LegacyUnknownFlatRouteKeepsBothResultWaitObligations) {
  // Offline analysis has no lane address, so it cannot infer that a private
  // address is out of range and suppress either possible completion route.
  for (auto arch : {rocjitsu::IsaFamily::Cdna1, rocjitsu::IsaFamily::Cdna2,
                    rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    SCOPED_TRACE(arch);
    // LLVM MC's GFX9 and GFX10 flat_load_dword encodings.
    const std::array<uint32_t, 2> words =
        arch == rocjitsu::IsaFamily::Rdna1 || arch == rocjitsu::IsaFamily::Rdna2
            ? std::array<uint32_t, 2>{0xDC300000u, 0x007D0000u}
            : std::array<uint32_t, 2>{0xDC500000u, 0x08000002u};
    auto load = decode(words, arch);
    ASSERT_NE(load, nullptr);
    const auto result = Target::classify_events(*load, arch);
    ASSERT_TRUE(result.succeeded());
    for (auto counter : {WaitCounterKind::Load, WaitCounterKind::Ds}) {
      const auto &events = result.value();
      const auto event = std::ranges::find_if(events, [&](const ClassifiedEvent &item) {
        return item.counter == counter && item.kind == WaitEventKind::FlatLoad &&
               item.registers == TrackedRegisterSource::Defs && item.check_uses;
      });
      EXPECT_NE(event, events.end());
    }
  }
}

TEST(WaitcheckTarget, DirectToLdsIsNotAVgprResultOnBothCdnaTargets) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    // CDNA3 supports buffer_load_dword lds. CDNA4 also supports buffer_load_dwordx4 lds.
    const uint32_t load = arch == rocjitsu::IsaFamily::Cdna3 ? 0xe0511000u : 0xe05d1000u;
    const std::array<uint32_t, 2> words{load, 0x80100008u};
    std::unique_ptr<Instruction> inst = decode(words, arch);
    ASSERT_NE(inst, nullptr);
    auto events_result = Target::classify_events(*inst, arch);
    ASSERT_TRUE(events_result.succeeded());
    const auto events = std::move(events_result).value();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].kind, WaitEventKind::LdsDirect);
    EXPECT_EQ(events[0].registers, TrackedRegisterSource::None);
    EXPECT_TRUE(events[0].check_counter_parity_order);
  }
}

TEST(WaitcheckTarget, GdsProtectsAddressAndDataSourcesUntilExpcnt) {
  for (const std::array<uint32_t, 2> words :
       {std::array<uint32_t, 2>{0xd8da0000u, 1u},        // ds_load_b32 v0, v1 gds.
        std::array<uint32_t, 2>{0xd8360000u, 0x201u},    // ds_store_b32 v1, v2 gds.
        std::array<uint32_t, 2>{0xd8020000u, 0x201u}}) { // ds_add_u32 v1, v2 gds.
    std::unique_ptr<Instruction> inst = decode(words, rocjitsu::IsaFamily::Rdna3);
    ASSERT_NE(inst, nullptr);
    auto events_result = Target::classify_events(*inst, rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(events_result.succeeded());
    const auto events = std::move(events_result).value();
    ASSERT_EQ(events.size(), 2u);
    EXPECT_EQ(events[0].counter, WaitCounterKind::Ds);
    EXPECT_EQ(events[0].kind, WaitEventKind::Gds);
    EXPECT_EQ(events[1].counter, WaitCounterKind::Exp);
    EXPECT_EQ(events[1].registers, TrackedRegisterSource::VectorUses);
    EXPECT_TRUE(events[1].check_defs);
  }
  MetadataInstruction always_gds(Operation::DS_ORDERED_COUNT, MemoryAddressing::Gds,
                                 MemoryKind::Other);
  auto events_result = Target::classify_events(always_gds, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(events_result.succeeded());
  const auto events = std::move(events_result).value();
  ASSERT_EQ(events.size(), 2u);
  EXPECT_EQ(events[1].counter, WaitCounterKind::Exp);
  EXPECT_EQ(events[1].registers, TrackedRegisterSource::VectorUses);
  EXPECT_TRUE(events[1].check_defs);
  EXPECT_TRUE(events[1].check_exec_defs);
}

TEST(WaitcheckTarget, Cdna4GdsUsesOnlyLgkmcnt) {
  auto expect_ds_only = [](const Instruction &inst) {
    SCOPED_TRACE(inst.mnemonic());
    auto events_result = Target::classify_events(inst, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(events_result.succeeded());
    const auto events = std::move(events_result).value();
    ASSERT_EQ(events.size(), 1u);
    EXPECT_EQ(events[0].counter, WaitCounterKind::Ds);
    EXPECT_EQ(events[0].kind, WaitEventKind::Gds);
    EXPECT_EQ(events[0].registers, TrackedRegisterSource::Defs);
  };
  // CDNA4 reserves GDS=1 (ISA Table 57). Exercise defensive classification,
  // not supported executable GDS instructions.
  for (const std::array<uint32_t, 2> words :
       {std::array<uint32_t, 2>{0xd86d0000u, 1u},        // ds_read_b32 v0, v1 gds.
        std::array<uint32_t, 2>{0xd81b0000u, 0x201u},    // ds_write_b32 v1, v2 gds.
        std::array<uint32_t, 2>{0xd8010000u, 0x201u}}) { // ds_add_u32 v1, v2 gds.
    std::unique_ptr<Instruction> inst = decode(words, rocjitsu::IsaFamily::Cdna4);
    ASSERT_NE(inst, nullptr);
    expect_ds_only(*inst);
  }
  // This synthetic operation is absent from the CDNA4 instruction set; it
  // exercises implicit GDS without consulting a GDS bit.
  MetadataInstruction always_gds(Operation::DS_ORDERED_COUNT, MemoryAddressing::Gds,
                                 MemoryKind::Other);
  expect_ds_only(always_gds);
}

TEST(WaitcheckTarget, TimestampAndBarrierStateHaveScalarResults) {
  const std::array<uint32_t, 2> timestamp{0xc0900000u, 0u};
  std::unique_ptr<Instruction> legacy = decode(timestamp, rocjitsu::IsaFamily::Cdna3);
  ASSERT_NE(legacy, nullptr);
  auto old_events_result = Target::classify_events(*legacy, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(old_events_result.succeeded());
  const auto old_events = std::move(old_events_result).value();
  ASSERT_FALSE(old_events.empty());
  EXPECT_EQ(old_events[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(old_events[0].registers, TrackedRegisterSource::Defs);
  const std::array<uint32_t, 1> barrier{0xbe805080u};
  std::unique_ptr<Instruction> modern = decode(barrier, rocjitsu::IsaFamily::Cdna5);
  ASSERT_NE(modern, nullptr);
  auto new_events_result = Target::classify_events(*modern, rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(new_events_result.succeeded());
  const auto new_events = std::move(new_events_result).value();
  ASSERT_EQ(new_events.size(), 1u);
  EXPECT_EQ(new_events[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(new_events[0].registers, TrackedRegisterSource::Defs);
}

TEST(WaitcheckTarget, AluWaitIncludesVectorDestinationField) {
  const std::array<uint32_t, 1> words{0xbf880fffu};
  std::unique_ptr<Instruction> inst = decode(words, rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(inst, nullptr);
  auto fields_result = Target::explicit_wait_fields(*inst, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(fields_result.succeeded());
  const auto fields = std::move(fields_result).value();
  ASSERT_TRUE(fields);
  EXPECT_EQ((*fields)[Target::counter_index(WaitCounterKind::VaVdst)], 0u);
  EXPECT_FALSE((*fields)[Target::counter_index(WaitCounterKind::VmVsrc)]);
}

} // namespace
} // namespace rocjitsu::waitcheck_detail
