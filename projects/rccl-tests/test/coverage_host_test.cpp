#include <gtest/gtest.h>

#include "coverage.h"

#ifdef RCCL_TEST_EXPORT_COVERAGE
static int writerStatus = 0;
static int writerCalls = 0;

extern "C" int rcclCoverageWriteFile() {
  ++writerCalls;
  return writerStatus;
}

TEST(CoverageHost, CallsAvailableWriter) {
  writerStatus = 0;
  writerCalls = 0;
  EXPECT_EQ(flushRcclCoverage(), 0);
  EXPECT_EQ(writerCalls, 1);
}

TEST(CoverageHost, PropagatesWriteFailure) {
  for (int status : {-1, 1, 2}) {
    writerStatus = status;
    writerCalls = 0;
    EXPECT_EQ(flushRcclCoverage(), 1);
    EXPECT_EQ(writerCalls, 1);
  }
}
#else
TEST(CoverageHost, WorksWithoutCoverageLibrary) {
  EXPECT_EQ(flushRcclCoverage(), 0);
}
#endif
