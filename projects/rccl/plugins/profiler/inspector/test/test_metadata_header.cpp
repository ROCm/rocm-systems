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
  if (inspectorCommInfoMetaHeader(jfo, inspectorEventPoolHeldCollCount()) != inspectorSuccess)
    return "";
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

// The dump itself, which writes nothing for a communicator with no records and nothing new. A
// collective held because its channel count was only a lower bound never becomes a record, so
// without its own trigger here the run it went missing from would say so nowhere.
class InspectorDump : public ::testing::Test {
 protected:
  // A communicator that has recorded nothing, which is all the dump path needs here.
  struct inspectorCommInfo comm_ = {};

  void SetUp() override {
    ASSERT_EQ(inspectorEventPoolInit(8, 8, 8), inspectorSuccess);
    comm_ = {};
    ASSERT_EQ(pthread_rwlock_init(&comm_.guard, nullptr), 0);
  }
  void TearDown() override {
    pthread_rwlock_destroy(&comm_.guard);
    inspectorEventPoolFinalize();
  }

  // One dump of this communicator, returning what it wrote.
  std::string Dump() {
    char path[] = "/tmp/inspector_dump_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return "";
    close(fd);

    jsonFileOutput* jfo = nullptr;
    if (jsonInitFileOutput(&jfo, path) != jsonSuccess) return "";
    bool needsWriting = false;
    if (inspectorCommInfoDump(jfo, &comm_, &needsWriting) != inspectorSuccess) return "";
    jsonFlushOutput(jfo);
    jsonFinalizeFileOutput(jfo);

    std::ifstream in(path);
    std::stringstream out;
    out << in.rdbuf();
    std::remove(path);
    return out.str();
  }

  void HoldOneColl() {
    struct inspectorCollInfo* coll = inspectorEventPoolAllocColl();
    ASSERT_NE(coll, nullptr);
    inspectorCollInfoSetChannels(coll, DESCR_NCHANNELS_CAP);
  }
};

TEST_F(InspectorDump, WritesNothingWithNoRecordsAndNothingHeld) {
  EXPECT_EQ(Dump(), "");
}

TEST_F(InspectorDump, WritesAStatsRecordForACollectiveItCannotComplete) {
  ASSERT_NO_FATAL_FAILURE(HoldOneColl());
  const std::string dump = Dump();
  EXPECT_NE(dump.find("\"dump_stats\""), std::string::npos) << dump;
  EXPECT_NE(dump.find("\"unreported_colls_capped_nchannels\":1"), std::string::npos) << dump;
}

// Reported once per change, so a run of idle dumps does not repeat it.
TEST_F(InspectorDump, DoesNotRepeatAnUnchangedCount) {
  ASSERT_NO_FATAL_FAILURE(HoldOneColl());
  ASSERT_FALSE(Dump().empty());
  EXPECT_EQ(Dump(), "");

  ASSERT_NO_FATAL_FAILURE(HoldOneColl());
  const std::string dump = Dump();
  EXPECT_NE(dump.find("\"unreported_colls_capped_nchannels\":2"), std::string::npos) << dump;
}

// A held record released after a dump reported it leaves the output stale until the next dump
// says so, so the drop has to be reported like any other change.
TEST_F(InspectorDump, ReportsACountThatDropsAfterItWasWritten) {
  struct inspectorCollInfo* first = inspectorEventPoolAllocColl();
  ASSERT_NE(first, nullptr);
  inspectorCollInfoSetChannels(first, DESCR_NCHANNELS_CAP);
  ASSERT_NO_FATAL_FAILURE(HoldOneColl());
  ASSERT_NE(Dump().find("\"unreported_colls_capped_nchannels\":2"), std::string::npos);

  inspectorEventPoolReleaseColl(first);
  const std::string dump = Dump();
  EXPECT_NE(dump.find("\"unreported_colls_capped_nchannels\":1"), std::string::npos) << dump;
  EXPECT_EQ(Dump(), "");
}

// What the record carried is what gets acknowledged. Acknowledging today's count instead would
// mark a count that moved after the decision as already reported, and the output would keep a
// value it never wrote for the rest of the run.
TEST_F(InspectorDump, AcknowledgesTheCountItWroteNotTheCurrentOne) {
  ASSERT_NO_FATAL_FAILURE(HoldOneColl());
  const uint32_t written = inspectorEventPoolHeldCollCount();
  ASSERT_TRUE(inspectorEventPoolHeldCollNeedsReport(written));

  ASSERT_NO_FATAL_FAILURE(HoldOneColl());  // moves on after the decision was made
  inspectorEventPoolAckHeldCollReport(written);
  EXPECT_TRUE(inspectorEventPoolHeldCollNeedsReport(inspectorEventPoolHeldCollCount()));
}

}  // namespace
