/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// The metadata record of a dump. It carries the count of collectives the Inspector cannot
// complete, because a log message is filtered out unless the run raised NCCL_DEBUG, while those
// collectives are absent from the records either way.

#include <gtest/gtest.h>

#include <cstdarg>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "inspector_event_pool.h"

// The unit under test is static; include the file, as the host microtests do.
#include "inspector_json.cc"

// Stand-ins for the parts of the plugin a dump's metadata does not need. The record writers in the
// same file reach the rest of them, so they have to link; nothing below is reached by these tests.
uint64_t inspectorGetTime() { return 1234567890ull; }
const char* get_git_version_info() { return "test-rev"; }
bool inspectorIsDumpVerboseEnabled() { return false; }
const char* inspectorErrorString(inspectorResult_t) { return "unused"; }
const char* inspectorTimingSourceToString(inspectorTimingSource_t) { return "unused"; }
const char* ncclFuncToString(ncclFunc_t) { return "unused"; }
inspectorResult_t inspectorLockRd(pthread_rwlock_t*) { return inspectorSuccess; }
inspectorResult_t inspectorLockWr(pthread_rwlock_t*) { return inspectorSuccess; }
inspectorResult_t inspectorUnlockRWLock(pthread_rwlock_t*) { return inspectorSuccess; }
static void testLogFn(ncclDebugLogLevel, unsigned long, const char*, int, const char*, ...) {}
ncclDebugLogger_t logFn = testLogFn;

namespace {

std::string WriteMetaHeader() {
  char path[] = "/tmp/inspector_meta_XXXXXX";
  int fd = mkstemp(path);
  if (fd < 0) return "";
  close(fd);

  jsonFileOutput* jfo = nullptr;
  if (jsonInitFileOutput(&jfo, path) != jsonSuccess) return "";
  if (inspectorCommInfoMetaHeader(jfo) != inspectorSuccess) return "";
  jsonFlushOutput(jfo);
  jsonFinalizeFileOutput(jfo);

  std::ifstream in(path);
  std::stringstream out;
  out << in.rdbuf();
  std::remove(path);
  return out.str();
}

class InspectorMetaHeader : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_EQ(inspectorEventPoolInit(8, 8, 8), inspectorSuccess); }
  void TearDown() override { inspectorEventPoolFinalize(); }

  void StartColl(uint32_t reported) {
    struct inspectorCollInfo* coll = inspectorEventPoolAllocColl();
    ASSERT_NE(coll, nullptr);
    inspectorCollInfoSetChannels(coll, reported);
  }
};

TEST_F(InspectorMetaHeader, ReportsNoUnreportedCollectivesWhenNoneAreHeld) {
  ASSERT_NO_FATAL_FAILURE(StartColl(8));
  const std::string meta = WriteMetaHeader();
  ASSERT_FALSE(meta.empty());
  EXPECT_NE(meta.find("\"unreported_colls_capped_nchannels\":0"), std::string::npos) << meta;
}

TEST_F(InspectorMetaHeader, CountsTheCollectivesItCannotComplete) {
  for (int i = 0; i < 2; i++) ASSERT_NO_FATAL_FAILURE(StartColl(DESCR_NCHANNELS_CAP));
  const std::string meta = WriteMetaHeader();
  ASSERT_FALSE(meta.empty());
  EXPECT_NE(meta.find("\"unreported_colls_capped_nchannels\":2"), std::string::npos) << meta;
}

// Consumers key on this, so it moves when the record's shape does.
TEST_F(InspectorMetaHeader, CarriesTheOutputFormatVersion) {
  const std::string meta = WriteMetaHeader();
  ASSERT_FALSE(meta.empty());
  EXPECT_NE(meta.find("\"inspector_output_format_version\":\"v4.4\""), std::string::npos) << meta;
}

}  // namespace
