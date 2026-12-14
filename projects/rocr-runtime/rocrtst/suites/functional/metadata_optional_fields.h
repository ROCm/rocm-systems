/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef ROCRTST_SUITES_FUNCTIONAL_METADATA_OPTIONAL_FIELDS_H_
#define ROCRTST_SUITES_FUNCTIONAL_METADATA_OPTIONAL_FIELDS_H_

#include <cstdint>
#include <functional>

#include "common/base_rocr.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "suites/test_common/test_base.h"

// The event_id of a metadata prefetch packet is a performance hint. The completion signal in the
// AQL packet carries the same event_id, so the CP must still raise the completion interrupt when
// the metadata packet's event_id is left empty.
//
// Each subtest submits packets with a metadata packet whose fields are filled except for one,
// and then blocks on the packet's completion signal, which can only wake through the completion
// interrupt. The subtest fails if the interrupt is missed, or if the kernel's output is wrong.
//
// Skipped on a queue without a metadata prefetch ring buffer.
class MetadataOptionalFields : public TestBase {
 public:
  // Field of the metadata packet that is left empty (zero)
  enum class EmptyField {
    kNone,     // Control: every field is filled
    kEventId,  // event_id of the completion signal
  };

  MetadataOptionalFields(void);

  virtual ~MetadataOptionalFields(void);

  virtual void SetUp(void);

  virtual void Run(void);

  virtual void Close(void);

  virtual void DisplayResults(void) const;

  virtual void DisplayTestInfo(void);

  // Kernel dispatch packets with the metadata packet's |field| left empty
  void DispatchWithEmptyField(EmptyField field);

  // Barrier-AND packets with the metadata packet's |field| left empty (kNone or kEventId)
  void BarrierWithEmptyField(EmptyField field);

 private:
  // Blocks on |signal| from a waiter thread until the CP's completion interrupt wakes it, after
  // |submit| has released the work, and reports whether the wake came before the timeout
  bool WaitForInterrupt(hsa_signal_t signal, const std::function<void()>& submit);

  // Packet slots the CP has consumed are expected to have their metadata headers invalidated
  static bool MetadataConsumed(const hsa_amd_metadata_kernel_dispatch_packet_t* packet);

  uint64_t timeout_ticks_ = 0;
  uint8_t barrier_version_major_ = 0;
  uint8_t barrier_version_minor_ = 0;
  void* src_buffer_ = nullptr;
  void* dst_buffer_ = nullptr;
  // Filled metadata packet of the kernel dispatch; each subtest copies it and clears a field
  hsa_amd_metadata_kernel_dispatch_packet_t full_metadata_ = {};
};

#endif  // ROCRTST_SUITES_FUNCTIONAL_METADATA_OPTIONAL_FIELDS_H_
