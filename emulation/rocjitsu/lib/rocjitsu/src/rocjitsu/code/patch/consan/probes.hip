// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/code/consan/contract.h"
#include "rocjitsu/code/patch/consan/probes.h"
#include "rocjitsu/code/patch/consan/tensor_layout.h"
#include "rocjitsu/code/patch/consan/wave_state.h"

using u32 = unsigned int;
using u64 = unsigned long long;
using GlobalWords = volatile u32 __attribute__((address_space(1))) *;
namespace wire = rocjitsu::consan::wire;

namespace {

__device__ __attribute__((always_inline)) u32 uniform(u32 value) {
  return __builtin_amdgcn_readfirstlane(value);
}

__device__ __attribute__((always_inline)) u32 lane_id() {
  const u32 low = __builtin_amdgcn_mbcnt_lo(~0u, 0);
#if CONSAN_PROBE_WAVE_SIZE == 64
  return __builtin_amdgcn_mbcnt_hi(~0u, low);
#else
  return low;
#endif
}

__device__ __attribute__((always_inline)) GlobalWords context(u32 low, u32 high) {
  return reinterpret_cast<GlobalWords>(u64{uniform(low)} | (u64{uniform(high)} << 32));
}

__device__ __attribute__((always_inline)) bool excluded(GlobalWords dispatch, u32 workgroup) {
  return (uniform(dispatch[wire::kContextExcludedWorkgroups / 4]) >> uniform(workgroup)) & 1u;
}

__device__ __attribute__((always_inline)) GlobalWords row(GlobalWords dispatch, u32 id, u32 stride,
                                                          u32 workgroup) {
  const u32 waves =
      (dispatch[wire::kContextWorkgroup / 4] + CONSAN_PROBE_WAVE_SIZE - 1) / CONSAN_PROBE_WAVE_SIZE;
  const u64 report = u64{dispatch[wire::kContextReportPointer / 4]} |
                     (u64{dispatch[wire::kContextReportPointer / 4 + 1]} << 32);
  const u64 offset = rocjitsu::consan::kReportHeaderBytes +
                     (u64{uniform(workgroup)} * waves + uniform(id)) * uniform(stride);
  return reinterpret_cast<GlobalWords>(report + offset);
}

__device__ __attribute__((always_inline)) void publish(GlobalWords destination, u32 value) {
  __atomic_store_n(destination, value, __ATOMIC_RELEASE);
}

__device__ __attribute__((always_inline)) rocjitsu::consan::DeviceWaveState
wave_state(GlobalWords output) {
  return {output + wire::kRowFinalSequence / 4, output + wire::kRowLoss / 4,
          output + wire::kRowCounterExhausted / 4};
}

} // namespace

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_entry(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup) {
  GlobalWords dispatch = context(low, high);
  const u32 wave = uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE;
  GlobalWords output = row(dispatch, wave, stride, workgroup);
  wave_state(output).initialize(lane_id());
  if (lane_id() == 0) {
    output[wire::kRowSerial / 4] = dispatch[wire::kContextSerial / 4];
    output[wire::kRowSerial / 4 + 1] = dispatch[wire::kContextSerial / 4 + 1];
    output[wire::kRowEntry / 4] = 0;
    output[wire::kRowWave / 4] = wave;
    output[wire::kRowWorkgroupX / 4] = uniform(workgroup);
    output[wire::kRowSyncLoss / 4] = 0;
    output[wire::kRowAddressLoss / 4] = 0;
    output[wire::kRowFinalPhase / 4] = 0;
    publish(output + wire::kRowStatus / 4, wire::kRowEntered);
  }
}

template <bool ScalarBase>
static __device__ __attribute__((always_inline)) u64 effective_address(u32 address, u32 immediate,
                                                                      u32 scalar, u32 scale) {
  // VFLAT sign-extends the immediate and its scaled vector index.
  long long relative = address;
  if constexpr (ScalarBase) {
    relative = static_cast<long long>(static_cast<int>(address)) * uniform(scale) + uniform(scalar);
  }
  return relative + static_cast<int>(uniform(immediate));
}

template <bool Transpose, bool ScalarBase = false, bool SampleCells = false, bool Tensor = false>
static __device__ __attribute__((always_inline)) void
record_access(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
              u32 address, u32 immediate, u32 mask_low, u32 mask_high, u32 width, u32 access_flags,
              u32 scalar = 0, u32 scale = 1, u32 cell_mask = 0, u32 cell_offset = 0,
              u32 first_delta = 0, u32 second_delta = 0) {
  GlobalWords dispatch = context(low, high);
  if (excluded(dispatch, workgroup)) {
    return;
  }
  GlobalWords output =
      row(dispatch, uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE, stride, workgroup);
  const u64 anchor_exec = u64{uniform(mask_low)} | (u64{uniform(mask_high)} << 32);
  u64 remaining = anchor_exec;
  u32 flags = uniform(access_flags);
#if defined(__gfx942__) || defined(__gfx950__)
  if constexpr (!Transpose && !ScalarBase) {
    // The callback executes with full EXEC. Number every physical lane before
    // applying the saved guest mask or selecting the sampled cells.
    if (flags & rocjitsu::consan::kDirectToLdsBit) {
      address = lane_id() * uniform(width);
    }
    flags &= ~rocjitsu::consan::kDirectToLdsBit;
  }
#endif
#if CONSAN_PROBE_WAVE_SIZE == 32
  // CDNA5 transpose instructions fetch every physical source lane, including
  // at empty EXEC. The full-EXEC envelope copied every pre-guest ADDR lane.
  if constexpr (Transpose) {
    remaining = 0xffffffffu;
  }
#endif
  if constexpr (SampleCells) {
    // Choose eligible lanes before enumerating distinct bases. A DS pair
    // shares its base reservation when either effective element is selected.
    const u32 base = static_cast<u32>(effective_address<ScalarBase>(address, immediate, scalar, scale));
    const u32 mask = uniform(cell_mask);
    const u32 offset = uniform(cell_offset);
    const bool selected = (((base + uniform(first_delta)) >> 2) & mask) == offset ||
                          (((base + uniform(second_delta)) >> 2) & mask) == offset;
#if CONSAN_PROBE_WAVE_SIZE == 64
    remaining &= __builtin_amdgcn_ballot_w64(selected);
#else
    remaining &= __builtin_amdgcn_ballot_w32(selected);
#endif
  }
  const u64 selected_requests = remaining;
  if (remaining == 0) {
    return;
  }
  const u32 sequence = wave_state(output).next_sequence(lane_id());
  const bool repeated = (flags & rocjitsu::consan::kRepeatedSiteBit) != 0;
  const u32 bank_mask = flags >> rocjitsu::consan::kBankMaskShift;
  const u32 groups_per_site = bank_mask + 1;
  for (u32 group = 0; sequence != 0 && group < groups_per_site && remaining; ++group) {
    const u32 first_lane = __builtin_ctzll(remaining);
    const u32 selected = __builtin_amdgcn_readlane(address, first_lane);
#if CONSAN_PROBE_WAVE_SIZE == 64
    const u64 matching = __builtin_amdgcn_ballot_w64(address == selected) & remaining;
#else
    const u64 matching = __builtin_amdgcn_ballot_w32(address == selected) & remaining;
#endif
    remaining &= ~matching;
    // At repeated sites the first active lane selects an immutable bank.
    // Lanes separated by groups_per_site map to the same bank.
    const u32 bank = repeated ? (first_lane & bank_mask) : group;
    const u32 slot = uniform(site) * groups_per_site + bank;
    GlobalWords record =
        output +
        (rocjitsu::consan::kRowHeaderBytes + slot * rocjitsu::consan::kAccessRecordBytes) / 4;
    // This wave owns its row. The committed bank itself is the persistent
    // occupancy bit, so a later invocation cannot overwrite its representative.
    if (repeated && uniform(record[wire::kRecordCommit / 4]) != 0) {
      wave_state(output).record_loss(lane_id());
    } else if (lane_id() == 0) {
      const u64 offset = effective_address<ScalarBase>(selected, immediate, scalar, scale);
      record[wire::kRecordAnalysis / 4] = u32(rocjitsu::consan::AnalysisKind::LdsRaceDetection);
      record[wire::kRecordKind / 4] = u32(rocjitsu::consan::RecordKind::Access);
      record[wire::kRecordSite / 4] = uniform(site);
      record[wire::kRecordRange / 4] = 0;
      record[wire::kRecordSequence / 4] = sequence;
      record[wire::kRecordPhase / 4] = output[wire::kRowFinalPhase / 4];
      record[wire::kRecordLdsOffset / 4] = u32(offset);
      record[wire::kRecordWidth / 4] = uniform(width);
      record[wire::kRecordGuestMask / 4] = u32(matching);
      record[wire::kRecordGuestMask / 4 + 1] = u32(matching >> 32);
      if constexpr (Transpose) {
        if constexpr (SampleCells) {
          record[wire::kRecordSelectedRequestMask / 4] = u32(selected_requests);
          record[wire::kRecordSelectedRequestMask / 4 + 1] = u32(selected_requests >> 32);
        }
        record[wire::kRecordAnchorExec / 4] = u32(anchor_exec);
        record[wire::kRecordAnchorExec / 4 + 1] = u32(anchor_exec >> 32);
      }
      constexpr u32 mask_kind = Tensor      ? wire::kTensorSampleMask
                                : Transpose ? wire::kExactTransposeRequestMask
                                            : wire::kExactGuestMask;
      record[wire::kRecordFlags / 4] = mask_kind | (offset >> 32 ? 2u : 0u);
      publish(record + wire::kRecordCommit / 4, wire::kAccessCommitted);
    }
  }
  // Remaining addresses count as one address-group exhaustion event; occupied
  // banks were counted individually above. If sequence allocation failed, no
  // groups were inspected, so count total loss without claiming address exhaustion.
  if (sequence != 0 && remaining && repeated) {
    wave_state(output).advance(output + wire::kRowAddressLoss / 4, lane_id());
  }
  if (remaining) {
    wave_state(output).record_loss(lane_id());
  }
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_access(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
                 u32 address, u32 immediate, u32 mask_low, u32 mask_high, u32 width,
                 u32 access_flags) {
  record_access<false>(low, high, first_workitem, stride, workgroup, site, address, immediate,
                       mask_low, mask_high, width, access_flags);
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_sampled_access(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup,
                         u32 site, u32 address, u32 immediate, u32 mask_low, u32 mask_high,
                         u32 width, u32 access_flags, u32 cell_mask, u32 cell_offset,
                         u32 first_delta, u32 second_delta) {
  record_access<false, false, true>(low, high, first_workitem, stride, workgroup, site, address,
                                    immediate, mask_low, mask_high, width, access_flags, 0, 1,
                                    cell_mask, cell_offset, first_delta, second_delta);
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_sampled_transpose(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup,
                            u32 site, u32 address, u32 immediate, u32 mask_low, u32 mask_high,
                            u32 width, u32 access_flags, u32 cell_mask, u32 cell_offset) {
  record_access<true, false, true>(low, high, first_workitem, stride, workgroup, site, address,
                                   immediate, mask_low, mask_high, width, access_flags, 0, 1,
                                   cell_mask, cell_offset);
}
__device__ auto rj_consan_sampled_access_keepalive = &rj_consan_sampled_access;
__device__ auto rj_consan_sampled_transpose_keepalive = &rj_consan_sampled_transpose;

#if defined(__gfx1250__)
static __device__ __attribute__((always_inline)) void
record_tensor(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
              const rocjitsu::consan::TensorFields &fields, u32 flags, u32 cell_mask,
              u32 cell_offset) {
  GlobalWords dispatch = context(low, high);
  if (excluded(dispatch, workgroup)) {
    return;
  }
  const u32 wave = uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE;
  GlobalWords output = row(dispatch, wave, stride, workgroup);
  const rocjitsu::consan::TensorLayout layout =
      rocjitsu::consan::tensor_layout(fields, uniform(dispatch[wire::kContextGroupBytes / 4]));
  const u32 status = uniform(layout.status);
  if (status == wire::kTensorSampled) {
    const u32 serial_lo = uniform(dispatch[wire::kContextSerial / 4]);
    const u32 serial_hi = uniform(dispatch[wire::kContextSerial / 4 + 1]);
    const u32 phase = uniform(output[wire::kRowFinalPhase / 4]);
    // Mix the dispatch and workgroup separately to decorrelate from workgroup
    // selection. Mix the wave before XORing the lane to avoid permuting the same
    // 32 samples across neighboring waves.
    const u32 seed = (serial_lo * 0x9e3779b9u) ^ (serial_hi * 0x7feb352du) ^
                     (uniform(workgroup) * 0x165667b1u) ^ (wave * 0xc2b2ae35u) ^
                     (uniform(site) * 0x85ebca6bu) ^ (phase * 0x27d4eb2fu);
    u32 hash = (seed ^ lane_id()) * 0x9e3779b9u;
    hash ^= hash >> 16;
    const u32 index = (u64{hash} * layout.elements) >> 32;
    const u32 iteration_hash = hash * 0x85ebca6bu + 0x9e3779b9u;
    const u32 iteration = (u64{iteration_hash} * layout.iterations) >> 32;
    const bool valid =
        !fields.store || rocjitsu::consan::tensor_store_sample(fields, layout, index);
    const u32 samples = __builtin_amdgcn_ballot_w32(valid);
    const u32 address =
        fields.base + static_cast<u32>(rocjitsu::consan::tensor_byte(layout, index, iteration));
    record_access<false, false, true, true>(
        low, high, first_workitem, stride, workgroup, site, address, 0, samples, 0, layout.width,
        flags & ~(rocjitsu::consan::kTensorStoreBit | rocjitsu::consan::kTensorAliasBit), 0, 1,
        cell_mask, cell_offset);
  }
  if (lane_id() == 0) {
    output[wire::kRowTensorStatus / 4] |= status;
  }
}
extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_tensor(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
                 u32 descriptor, u32 base, u32 control, u32 bounds_low, u32 bounds_middle,
                 u32 bounds_tile, u32 tile, u32 flags, u32 cell_mask, u32 cell_offset) {
  // Geometry is uniform, but keep the descriptor word in its incoming VGPR.
  // With every word scalar, the compiler can move the whole layout computation
  // to SGPRs and leave too few free for saving the guest's live SGPRs.
  const rocjitsu::consan::TensorFields fields = {
      .descriptor = descriptor,
      .base = uniform(base),
      .control = uniform(control),
      .bounds_low = uniform(bounds_low),
      .bounds_middle = uniform(bounds_middle),
      .bounds_tile = uniform(bounds_tile),
      .tile = uniform(tile),
      .d2 = {},
      .d3 = {},
      .store = (uniform(flags) & rocjitsu::consan::kTensorStoreBit) != 0,
      .alias = false};
  record_tensor(low, high, first_workitem, stride, workgroup, site, fields, flags, cell_mask,
                cell_offset);
}
__device__ auto rj_consan_tensor_keepalive = &rj_consan_tensor;
extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_tensor_extended(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup,
                          u32 site, u32 descriptor, u32 base, u32 control, u32 bounds_low,
                          u32 bounds_middle, u32 bounds_tile, u32 tile, u32 flags, u32 cell_mask,
                          u32 cell_offset, u32 d2_0, u32 d2_1, u32 d2_2, u32 d2_3, u32 d3_0,
                          u32 d3_1, u32 d3_2, u32 d3_3) {
  // Geometry is uniform. Keep the descriptor and gather-only index words in
  // their incoming VGPRs so the recorder and the saved guest SGPRs fit in one
  // wave.
  const rocjitsu::consan::TensorFields fields = {
      .descriptor = descriptor,
      .base = uniform(base),
      .control = uniform(control),
      .bounds_low = uniform(bounds_low),
      .bounds_middle = uniform(bounds_middle),
      .bounds_tile = uniform(bounds_tile),
      .tile = uniform(tile),
      .d2 = {uniform(d2_0), uniform(d2_1), d2_2, uniform(d2_3)},
      .d3 = {d3_0, uniform(d3_1), uniform(d3_2), d3_3},
      .store = (uniform(flags) & rocjitsu::consan::kTensorStoreBit) != 0,
      .alias = (uniform(flags) & rocjitsu::consan::kTensorAliasBit) != 0};
  record_tensor(low, high, first_workitem, stride, workgroup, site, fields, flags, cell_mask,
                cell_offset);
}
__device__ auto rj_consan_tensor_extended_keepalive = &rj_consan_tensor_extended;
extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_flat_scalar(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
                      u32 address, u32 immediate, u32 mask_low, u32 mask_high, u32 width,
                      u32 access_flags, u32 scalar, u32 scale) {
  record_access<false, true>(low, high, first_workitem, stride, workgroup, site, address, immediate,
                             mask_low, mask_high, width, access_flags, scalar, scale);
}
extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_sampled_flat_scalar(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup,
                              u32 site, u32 address, u32 immediate, u32 mask_low, u32 mask_high,
                              u32 width, u32 access_flags, u32 scalar, u32 scale, u32 cell_mask,
                              u32 cell_offset) {
  record_access<false, true, true>(low, high, first_workitem, stride, workgroup, site, address,
                                   immediate, mask_low, mask_high, width, access_flags, scalar,
                                   scale, cell_mask, cell_offset);
}
__device__ auto rj_consan_sampled_flat_scalar_keepalive = &rj_consan_sampled_flat_scalar;
__device__ auto rj_consan_flat_scalar_keepalive = &rj_consan_flat_scalar;
#endif

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_transpose(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 site,
                    u32 address, u32 immediate, u32 mask_low, u32 mask_high, u32 width,
                    u32 access_flags) {
  record_access<true>(low, high, first_workitem, stride, workgroup, site, address, immediate,
                      mask_low, mask_high, width, access_flags);
}

#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx1100__) || defined(__gfx1201__) || defined(__gfx1250__)
extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_publication(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup,
                      u32 address_lo, u32 address_hi, u32 old, u32 exec_low, u32 exec_high) {
  GlobalWords output = row(context(low, high), uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE, stride, workgroup);
  GlobalWords record = output + (uniform(stride) - rocjitsu::consan::kPublicationBytes) / 4;
  if (lane_id() == 0) {
    if (record[wire::kPublicationCommit / 4]) {
      publish(record, wire::kPublicationOverflow);
    } else {
      record[wire::kPublicationMask / 4] = exec_high ? 0 : exec_low;
      record[wire::kPublicationAddress / 4] = address_lo;
      record[wire::kPublicationAddress / 4 + 1] = address_hi;
      record[wire::kPublicationOld / 4] = old;
      record[wire::kPublicationNew / 4] = old + 1;
      record[wire::kPublicationSequence / 4] = output[wire::kRowFinalSequence / 4];
      record[wire::kPublicationOccurrence / 4] = 1;
      publish(record, wire::kPublicationRecorded);
    }
  }
}
__device__ auto rj_consan_publication_keepalive = &rj_consan_publication;
#endif

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_barrier(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup, u32 group,
                  u32 journal_offset, u32 group_count) {
  GlobalWords dispatch = context(low, high);
  if (excluded(dispatch, workgroup)) {
    return;
  }
  GlobalWords output =
      row(dispatch, uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE, stride, workgroup);
  if (lane_id() == 0) {
    // Phase follows guest completions after the journal fills. Keep the first
    // kSyncCapacity witnesses immutable and count later completions as loss,
    // without wrapping to an earlier slot. Zero from advance() means counter
    // exhaustion, and must never publish a new witness.
    const u32 phase = wave_state(output).advance(output + wire::kRowFinalPhase / 4, 0);
    if (phase == 0 || phase > rocjitsu::consan::kSyncCapacity) {
      wave_state(output).advance(output + wire::kRowSyncLoss / 4, 0);
    } else {
      GlobalWords record =
          output + (uniform(journal_offset) + (phase - 1) * rocjitsu::consan::kSyncRecordBytes) / 4;
      record[wire::kSyncGroup / 4] = uniform(group);
      // All groups execute once per qualified loop cycle. Compute only retained
      // occurrences; the bounded ordinal cannot wrap or recreate a lost witness.
      // Runtime integer division can lower to FP operations, which would alter
      // guest exception state. Four integer steps suffice for a numerator < 16.
      static_assert(rocjitsu::consan::kSyncCapacity <= 16);
      const u32 groups = uniform(group_count);
      u32 remainder = phase - 1;
      u32 occurrence = 1;
#pragma unroll
      for (u32 shift = 4; shift != 0; --shift) {
        const u32 bit = 1u << (shift - 1);
        const u32 multiple = groups << (shift - 1);
        if (remainder >= multiple) {
          remainder -= multiple;
          occurrence += bit;
        }
      }
      record[wire::kSyncOccurrence / 4] = occurrence;
      record[wire::kSyncParticipants / 4] =
          (dispatch[wire::kContextWorkgroup / 4] + CONSAN_PROBE_WAVE_SIZE - 1) /
          CONSAN_PROBE_WAVE_SIZE;
      record[wire::kSyncSequence / 4] = output[wire::kRowFinalSequence / 4];
      record[wire::kSyncPhase / 4] = phase;
      publish(record + wire::kSyncCommit / 4, wire::kBarrierCompleted);
    }
  }
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_exit(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup) {
  GlobalWords dispatch = context(low, high);
  GlobalWords output =
      row(dispatch, uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE, stride, workgroup);
  if (lane_id() == 0) {
    publish(output + wire::kRowStatus / 4,
            wire::kRowEntered | wire::kRowExited |
                ((wave_state(output).has_loss() || output[wire::kRowSyncLoss / 4] ||
                  output[wire::kRowCounterExhausted / 4])
                     ? wire::kRowExhausted
                     : 0u));
  }
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_trace_entry(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup) {
  GlobalWords dispatch = context(low, high);
  const u32 threads = uniform(dispatch[wire::kContextWorkgroup / 4]);
  if (threads == 0 || uniform(workgroup) >= rocjitsu::consan::kTraceMaxWorkgroups ||
      uniform(workgroup) * threads >= dispatch[wire::kContextGrid / 4]) {
    return;
  }
  const u32 waves = (threads + CONSAN_PROBE_WAVE_SIZE - 1) / CONSAN_PROBE_WAVE_SIZE;
  const u32 local_wave = uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE;
  if (local_wave >= waves) {
    return;
  }
  const u32 index = uniform(workgroup) * waves + local_wave;
  GlobalWords output = row(dispatch, local_wave, stride, workgroup);
  wave_state(output).initialize(lane_id());
  if (lane_id() == 0) {
    output[wire::kRowSerial / 4] = dispatch[wire::kContextSerial / 4];
    output[wire::kRowSerial / 4 + 1] = dispatch[wire::kContextSerial / 4 + 1];
    output[wire::kRowEntry / 4] = 0;
    output[wire::kRowWave / 4] = index;
    output[wire::kTraceRowWorkgroup / 4] = uniform(workgroup);
    output[wire::kTraceRowLocalWave / 4] = local_wave;
    output[wire::kTraceRowEntries / 4] = output[wire::kTraceRowEntries / 4] + 1;
    publish(output + wire::kRowStatus / 4, output[wire::kRowStatus / 4] | wire::kRowEntered);
  }
}

extern "C" __device__ __attribute__((noinline, used, visibility("default"))) void
rj_consan_trace_exit(u32 low, u32 high, u32 first_workitem, u32 stride, u32 workgroup) {
  GlobalWords dispatch = context(low, high);
  const u32 threads = uniform(dispatch[wire::kContextWorkgroup / 4]);
  if (threads == 0 || uniform(workgroup) >= rocjitsu::consan::kTraceMaxWorkgroups ||
      uniform(workgroup) * threads >= dispatch[wire::kContextGrid / 4]) {
    return;
  }
  const u32 waves = (threads + CONSAN_PROBE_WAVE_SIZE - 1) / CONSAN_PROBE_WAVE_SIZE;
  const u32 local_wave = uniform(first_workitem) / CONSAN_PROBE_WAVE_SIZE;
  if (local_wave >= waves) {
    return;
  }
  GlobalWords output = row(dispatch, local_wave, stride, workgroup);
  if (lane_id() == 0) {
    output[wire::kTraceRowExits / 4] = output[wire::kTraceRowExits / 4] + 1;
    publish(output + wire::kRowStatus / 4, output[wire::kRowStatus / 4] | wire::kRowExited);
  }
}

// Retain standalone functions through HIP device internalization and linking.
__device__ auto rj_consan_entry_keepalive = &rj_consan_entry;
__device__ auto rj_consan_access_keepalive = &rj_consan_access;
__device__ auto rj_consan_transpose_keepalive = &rj_consan_transpose;
__device__ auto rj_consan_exit_keepalive = &rj_consan_exit;

__device__ auto rj_consan_barrier_keepalive = &rj_consan_barrier;
__device__ decltype(&rj_consan_trace_entry) rj_consan_trace_entry_keepalive =
    &rj_consan_trace_entry;
__device__ decltype(&rj_consan_trace_exit) rj_consan_trace_exit_keepalive = &rj_consan_trace_exit;
