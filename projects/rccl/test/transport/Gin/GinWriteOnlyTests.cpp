/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include <gtest/gtest.h>

#include "net_ib_gin_wo_inspect.h"

namespace {

TEST(GinWriteOnly, KeyRoundTrip) {
  uint32_t ordinal = 0;
  uint64_t offset = 0;
  ASSERT_EQ(ncclGinIbWoTestKey(7, 4096 + 8, &ordinal, &offset), 1);
  EXPECT_EQ(ordinal, 7u);
  EXPECT_EQ(offset, 4096u + 8u);
  ASSERT_EQ(ncclGinIbWoTestKey(65535, (1ULL << 51) - 8, &ordinal, &offset), 1);
  EXPECT_EQ(ordinal, 65535u);
  EXPECT_EQ(offset, (1ULL << 51) - 8);
}

TEST(GinWriteOnly, KeyRejectsOutOfRange) {
  uint32_t ordinal = 0;
  uint64_t offset = 0;
  EXPECT_EQ(ncclGinIbWoTestKey(0, 4, &ordinal, &offset), 0);
  EXPECT_EQ(ncclGinIbWoTestKey(65536, 0, &ordinal, &offset), 0);
  EXPECT_EQ(ncclGinIbWoTestKey(0, 1ULL << 51, &ordinal, &offset), 0);
}

TEST(GinWriteOnly, SignalsWithoutAtomics) {
  struct ncclGinIbWoTestResult r;
  ASSERT_EQ(ncclGinIbWoTestSignalPath(&r), ncclSuccess);
  EXPECT_EQ(r.atomicsPosted, 0);
  EXPECT_EQ(r.readsPosted, 0);
  EXPECT_EQ(r.signalWordWrittenEarly, 0);
  EXPECT_EQ(r.putDataOk, 1);
  EXPECT_EQ(r.idSignal, 3u);
  EXPECT_EQ(r.vaSignal, 12u);
  EXPECT_EQ(r.wrapSignal, r.wrapExpected);
  EXPECT_EQ(r.igetResult, ncclInvalidUsage);
  EXPECT_EQ(r.iflushNull, 1);
}

}  // namespace
