/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Helpers shared by the tuner_v5/v6 adapter microtests. The core's constants hold five compute-capability rows and
// v5/v6 plugins see four, so the adapters drop the last row on the way in and leave it alone on the way back.

#ifndef RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_
#define RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>

#include "nccl_tuner.h"

namespace tuner_adapter_test {

constexpr int kLegacyCompCaps = NCCL_NUM_COMPCAPS_V5;
constexpr int kCoreCompCaps = NCCL_NUM_COMPCAPS_V7;
constexpr int kExtraRow = kCoreCompCaps - 1;  // the row a v5/v6 plugin never sees
static_assert(kCoreCompCaps == kLegacyCompCaps + 1, "the adapters assume exactly one extra core row");

// Every member of the constants struct is a double, so the struct is a flat array of them.
template <typename Constants>
void FillDistinct(Constants* c, double first) {
  static_assert(sizeof(Constants) % sizeof(double) == 0, "constants are all doubles");
  for (size_t i = 0; i < sizeof(Constants) / sizeof(double); i++) {
    const double value = first + static_cast<double>(i);
    std::memcpy(reinterpret_cast<char*>(c) + i * sizeof(double), &value, sizeof(value));
  }
}

// What a v5/v6 plugin must see for the core constants `core`: every array equal, the compcap arrays cut to four rows.
template <typename LegacyConstants>
void ExpectLegacyViewOf(const ncclTunerConstants_v7_t& core, const LegacyConstants& seen) {
  EXPECT_EQ(0, std::memcmp(seen.baseLatencies, core.baseLatencies, sizeof(seen.baseLatencies)));
  EXPECT_EQ(0, std::memcmp(seen.hwLatencies, core.hwLatencies, sizeof(seen.hwLatencies)));
  EXPECT_EQ(0, std::memcmp(seen.llMaxBws, core.llMaxBws, sizeof(seen.llMaxBws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxRingLL128Bws, core.perChMaxRingLL128Bws, sizeof(seen.perChMaxRingLL128Bws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxTreeLL128Bws, core.perChMaxTreeLL128Bws, sizeof(seen.perChMaxTreeLL128Bws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxTreeBws, core.perChMaxTreeBws, sizeof(seen.perChMaxTreeBws)));
  EXPECT_EQ(0, std::memcmp(seen.perChMaxNVLSTreeBws, core.perChMaxNVLSTreeBws, sizeof(seen.perChMaxNVLSTreeBws)));
  EXPECT_EQ(0, std::memcmp(seen.bwRatio, core.bwRatio, sizeof(seen.bwRatio)));
}

// The extra core row of every compcap-indexed array must still hold `before`'s values.
inline void ExpectExtraRowUntouched(const ncclTunerConstants_v7_t& before, const ncclTunerConstants_v7_t& after) {
  const size_t row = sizeof(before.llMaxBws[0]);
  EXPECT_EQ(0, std::memcmp(before.llMaxBws[kExtraRow], after.llMaxBws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxRingLL128Bws[kExtraRow], after.perChMaxRingLL128Bws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxTreeLL128Bws[kExtraRow], after.perChMaxTreeLL128Bws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxTreeBws[kExtraRow], after.perChMaxTreeBws[kExtraRow], row));
  EXPECT_EQ(0, std::memcmp(before.perChMaxNVLSTreeBws[kExtraRow], after.perChMaxNVLSTreeBws[kExtraRow], row));
}

}  // namespace tuner_adapter_test

#endif  // RCCL_TEST_HOST_PLUGIN_TUNER_ADAPTER_COMMON_H_
