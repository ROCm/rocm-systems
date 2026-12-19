/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

// C++ linkage, matching rocmwrap.h / librccl.so.
extern int ncclCuMemRuntimeSupported();

namespace RCCLTestGuards {

// Returns a skip reason when NCCL_CUMEM_ENABLE requests symmetric memory but the
// current kernel/runtime cannot provide cuMem (dma-buf / P2PDMA). Empty => OK.
inline std::string symmetricMemEnvAndRuntimeSkipReason() {
  const char* cumem = std::getenv("NCCL_CUMEM_ENABLE");
  if (!cumem || cumem[0] == '\0')
    return "Symmetric memory required (set NCCL_CUMEM_ENABLE to a non-zero value)";
  errno = 0;
  if (std::strtoll(cumem, nullptr, 0) == 0 && errno == 0)
    return "Symmetric memory required (NCCL_CUMEM_ENABLE must be non-zero)";
  if (!ncclCuMemRuntimeSupported())
    return "Symmetric memory not supported on this platform (cuMem requires kernel dma-buf/P2PDMA support)";
  return "";
}

inline std::string ginAllGatherWindowSkipReason(const char* archName, int64_t minimumBytes,
                                               int64_t maximumBytes, size_t requiredMaximumBytes,
                                               bool spansTrays) {
  if (archName == nullptr || std::strncmp(archName, "gfx1250", 7) != 0)
    return "";
  if (spansTrays)
    return "RailRing AllGather is withdrawn across gfx1250 trays";
  if (minimumBytes != 0 || maximumBytes < 0 ||
      static_cast<uint64_t>(maximumBytes) < requiredMaximumBytes)
    return "gfx1250 RailRing coverage requires RCCL_SYM_K_MIN_BYTES=0 and "
           "RCCL_SYM_K_MAX_BYTES covering the largest total receive size in the launch environment";
  return "";
}

inline std::string ginReduceScatterWindowSkipReason(const char* archName, int64_t minimumBytes,
                                                   int64_t maximumBytes, size_t requiredMaximumBytes) {
  if (archName == nullptr || std::strncmp(archName, "gfx1250", 7) != 0)
    return "";
  if (minimumBytes != 0 || maximumBytes < 0 ||
      static_cast<uint64_t>(maximumBytes) < requiredMaximumBytes)
    return "gfx1250 RailA2A ReduceScatter coverage requires RCCL_SYM_K_MIN_BYTES=0 and "
           "RCCL_SYM_K_MAX_BYTES covering the largest total send size in the launch environment";
  return "";
}

}  // namespace RCCLTestGuards
