// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Listing of KFD processes, defined in amd_smi_utils.cc, and the listing scope
// and the process lists' test hooks, defined in amd_smi_gpu_device.cc. Kept out of the
// installed amd_smi_utils.h because it needs the rocm_smi headers, which are
// not installed; this header is not installed either.

#ifndef AMD_SMI_INCLUDE_AMD_SMI_KFD_PROCESS_LIST_H_
#define AMD_SMI_INCLUDE_AMD_SMI_KFD_PROCESS_LIST_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_test_overrides.h"
#include "rocm_smi/rocm_smi.h"

/**
 *  @brief Lists KFD processes into a buffer the way amd::smi::GetProcessInfo()
 *  does: fills up to num_allocated entries, sets how many processes it found,
 *  and returns 0 or an errno.
 */
using SmiKfdProcessLister =
    std::function<int(rsmi_process_info_t* procs, uint32_t num_allocated, uint32_t* num_found)>;
// A plain function pointer, so that the test override fits in a std::atomic.
using SmiKfdProcessListerFn = int (*)(rsmi_process_info_t* procs, uint32_t num_allocated,
                                      uint32_t* num_found);

/**
 *  @brief List the KFD processes by PID, listing again with more room while
 *  processes that start during a listing make it longer than the buffer.
 *
 *  @param[in] list Lists the processes; amd::smi::GetProcessInfo() outside tests.
 *  @param[in] expected How many processes the last listing found; sizes the
 *  first buffer.
 *  @param[out] procs The processes found, with only process_id set. Empty when
 *  KFD has no process directory (the listing returns ENOENT).
 *  @return ::AMDSMI_STATUS_SUCCESS, ::AMDSMI_STATUS_RETRY if processes kept
 *  starting through every listing, or the status for the listing's errno.
 */
auto smi_amdgpu_list_kfd_processes(const SmiKfdProcessLister& list, uint32_t expected,
                                   std::vector<rsmi_process_info_t>* procs) -> amdsmi_status_t;

/**
 *  @brief While one lives on a thread, the GPU process lists that the thread
 *  builds share the first listing of KFD processes that succeeds, so that a
 *  call over several GPUs lists the processes once. A failed listing is not
 *  shared. Only the list of the GPU that listed is kept for the cache period.
 *  A scope made inside another starts without a listing. Make one on
 *  the stack: it must end on the thread that made it, and before any scope
 *  made after it on that thread.
 */
class SmiKfdListingScope {
 public:
  SmiKfdListingScope();
  ~SmiKfdListingScope();
  SmiKfdListingScope(const SmiKfdListingScope&) = delete;
  SmiKfdListingScope& operator=(const SmiKfdListingScope&) = delete;

  // The innermost scope of the calling thread, or nullptr.
  static SmiKfdListingScope* Current();

  // The shared listing, once one has succeeded.
  std::optional<std::vector<rsmi_process_info_t>> listing;

 private:
  SmiKfdListingScope* outer_;
};

// Test-only: GPU process lists list KFD processes with `lister` instead of
// amd::smi::GetProcessInfo(); nullptr restores it.
AMDSMI_TEST_HOOK void smi_amdgpu_set_kfd_process_lister_for_testing(SmiKfdProcessListerFn lister);

// Test-only: each GPU's process list is reused for `ms` milliseconds instead of
// AMDSMI_PROCESS_INFO_CACHE_MS's, and the lists kept so far are dropped; a
// negative value restores that period.
AMDSMI_TEST_HOOK void smi_amdgpu_set_process_list_cache_ms_for_testing(int64_t ms);

#endif  // AMD_SMI_INCLUDE_AMD_SMI_KFD_PROCESS_LIST_H_
