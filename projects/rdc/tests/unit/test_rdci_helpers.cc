/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Helpers rdci uses for what rdcd sends: rdc_escape_text() and rdc_is_clean_text()
// (rdc_lib/rdc_common.h) keep terminal control characters out of rdci's output and out of new
// group and field group names; GpuPartitions() (common/rdc_utils.h) gives each GPU index the
// socket and partition that RDC's partition IDs (gS.P) name. is_field_id_valid(),
// get_field_id_from_number() (common/rdc_fields_supported.h) and rdc_field_id_number()
// check a field ID as a number, before it becomes an rdc_field_t.

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "common/rdc_fields_supported.h"
#include "common/rdc_utils.h"
#include "rdc_lib/rdc_common.h"

namespace {

std::string escape(const std::string& text) { return rdc_escape_text(text, false); }
std::string escape_json(const std::string& text) { return rdc_escape_text(text, true); }
bool clean(const std::string& text) { return rdc_is_clean_text(text.data(), text.size()); }

// Text that is not valid UTF-8 (RFC 3629) or that holds a control character.
const std::vector<std::string> kUnclean = {
    "\x1b[31mred",           // ESC
    "tab\there",             // C0
    std::string("a\0b", 3),  // NUL
    "x\x7f",                 // DEL
    "\xc2\x9b"
    "31m",  // U+009B, the 8-bit CSI
    "\x9b"
    "31m",               // a lone continuation byte
    "latin1 \xe9t\xe9",  // Latin-1, not UTF-8
    "\xff",              // never in UTF-8
    "\xc0\x80",          // overlong NUL
    "\xe0\x80\x9b",      // overlong CSI
    "\xf0\x8f\xbf\xbf",  // overlong U+FFFF
    "\xed\xa0\x80",      // a UTF-16 surrogate
    "\xf4\x90\x80\x80",  // above U+10FFFF
    "\xf5\x80\x80\x80",  // a lead byte past U+10FFFF
    "ok\xe2\x82",        // truncated at the end
};

TEST(RdcEscapeText, KeepsPrintableText) {
  EXPECT_EQ(escape("GPU group 1 (rack A)"), "GPU group 1 (rack A)");
  EXPECT_EQ(escape("calf\xc3\xa9"), "calf\xc3\xa9");          // U+00E9, two bytes
  EXPECT_EQ(escape("\xc2\xa0"), "\xc2\xa0");                  // U+00A0 is no control
  EXPECT_EQ(escape("\xe2\x82\xac 5"), "\xe2\x82\xac 5");      // U+20AC, three bytes
  EXPECT_EQ(escape("\xf0\x9f\x98\x80"), "\xf0\x9f\x98\x80");  // U+1F600, four bytes
  EXPECT_EQ(escape("\xf0\x90\x80\x80"), "\xf0\x90\x80\x80");  // U+10000, the first of them
  EXPECT_EQ(escape("\xf4\x8f\xbf\xbf"), "\xf4\x8f\xbf\xbf");  // U+10FFFF, the last
  EXPECT_EQ(escape("a\"b\\c"), "a\"b\\c");  // quotes and backslashes are text outside JSON
}

TEST(RdcEscapeText, EscapesC0ControlsAndDelete) {
  EXPECT_EQ(escape("\x1b[31mred"), "\\x1b[31mred");
  EXPECT_EQ(escape("a\tb\nc\rd"), "a\\x09b\\x0ac\\x0dd");
  EXPECT_EQ(escape("bell\x07"), "bell\\x07");
  EXPECT_EQ(escape(std::string("a\0b", 3)), "a\\x00b");
  EXPECT_EQ(escape("x\x7f"), "x\\x7f");
}

TEST(RdcEscapeText, EscapesC1ControlsAndEachByteOfInvalidUtf8) {
  EXPECT_EQ(escape("\xc2\x9b"
                   "31m"),
            "\\xc2\\x9b31m");
  EXPECT_EQ(escape("\xc2\x80"), "\\xc2\\x80");
  EXPECT_EQ(escape("\x9b"
                   "31m"),
            "\\x9b31m");
  EXPECT_EQ(escape("latin1 \xe9t\xe9"), "latin1 \\xe9t\\xe9");
  EXPECT_EQ(escape("\xff"), "\\xff");
  EXPECT_EQ(escape("\xc0\x80"), "\\xc0\\x80");
  EXPECT_EQ(escape("\xe0\x80\x9b"), "\\xe0\\x80\\x9b");
  EXPECT_EQ(escape("\xf0\x8f\xbf\xbf"), "\\xf0\\x8f\\xbf\\xbf");
  EXPECT_EQ(escape("\xed\xa0\x80"), "\\xed\\xa0\\x80");
  EXPECT_EQ(escape("\xf4\x90\x80\x80"), "\\xf4\\x90\\x80\\x80");
  EXPECT_EQ(escape("\xf5\x80\x80\x80"), "\\xf5\\x80\\x80\\x80");
  EXPECT_EQ(escape("ok\xe2\x82"), "ok\\xe2\\x82");
  EXPECT_EQ(escape("\xe2\x82"
                   "A"),
            "\\xe2\\x82A");
}

TEST(RdcEscapeText, JsonFormEscapesEachCharacterOnce) {
  EXPECT_EQ(escape_json("\x1b[31m"), "\\u001b[31m");
  EXPECT_EQ(escape_json("a\tb"), "a\\u0009b");
  EXPECT_EQ(escape_json("x\x7f"), "x\\u007f");
  EXPECT_EQ(escape_json("\xc2\x9b"), "\\u009b");  // one C1 character, one escape
  EXPECT_EQ(escape_json("\x9b"), "\\u009b");      // an invalid byte reads as U+00HH
  EXPECT_EQ(escape_json("a\"b\\c"), "a\\\"b\\\\c");
  EXPECT_EQ(escape_json("calf\xc3\xa9"), "calf\xc3\xa9");
}

TEST(RdcIsCleanText, AcceptsPrintableUtf8) {
  EXPECT_TRUE(clean(""));
  EXPECT_TRUE(clean("rdci-dmon-group"));
  EXPECT_TRUE(clean("calf\xc3\xa9 \xc2\xa0 \xe2\x82\xac \xf0\x9f\x98\x80"));
  EXPECT_TRUE(clean("\xf0\x90\x80\x80 \xf4\x8f\xbf\xbf"));  // U+10000 and U+10FFFF
  EXPECT_TRUE(clean("a\"b\\c"));
}

TEST(RdcIsCleanText, RejectsControlsAndInvalidUtf8) {
  for (const std::string& text : kUnclean) {
    EXPECT_FALSE(clean(text)) << escape(text);
  }
}

TEST(RdcIsCleanText, ChecksOnlyTheGivenLength) {
  EXPECT_TRUE(rdc_is_clean_text("ab\x1b", 2));
  EXPECT_FALSE(rdc_is_clean_text("ab\x1b", 3));
  EXPECT_TRUE(rdc_is_clean_text("calf\xc3\xa9", 6));
  EXPECT_FALSE(rdc_is_clean_text("calf\xc3\xa9", 5));  // the cut leaves half a character
}

// GpuPartitions() takes, for each GPU index, the partition count rdc_get_num_partition()
// reports (its socket's count from an older rdcd, 1 for each partition from this one, 1 for a
// partitionable GPU in SPX mode, UINT16_MAX for a GPU that cannot be partitioned) and whether AMD
// SMI identifies it, and reads a socket's count when it needs it.
using Slots = std::vector<std::pair<uint32_t, int32_t>>;  // (socket, partition or -1)
constexpr uint16_t kNotPartitionable = UINT16_MAX;
constexpr uint16_t kUnread = 0;  // the count of a GPU index that AMD SMI cannot identify

// What a socket's count reads as
struct Socket {
  rdc_status_t status;
  uint16_t count;
};
constexpr Socket kNoGpu = {RDC_ST_NOT_FOUND, 0};  // a socket with no identified GPU

// Each GPU index's (socket, partition) when the sockets' counts read as `sockets`, and as an
// older rdcd fails them (RDC_ST_UNKNOWN_ERROR) past those, and AMD SMI cannot identify the GPU
// indexes in `unidentified`.
Slots slots(const std::vector<uint16_t>& counts, const std::vector<Socket>& sockets = {},
            const std::vector<uint32_t>& unidentified = {}) {
  std::vector<bool> available(counts.size(), true);
  for (uint32_t index : unidentified) {
    available.at(index) = false;
  }
  auto socket_count = [&sockets](uint32_t socket, uint16_t* count) {
    if (socket >= sockets.size()) {
      return RDC_ST_UNKNOWN_ERROR;
    }
    *count = sockets[socket].count;
    return sockets[socket].status;
  };
  Slots out;
  for (const amd::rdc::GpuPartition& p : amd::rdc::GpuPartitions(counts, available, socket_count)) {
    out.emplace_back(p.socket, p.partition);
  }
  return out;
}

TEST(GpuPartitions, OneCpxSocketThenSpxSockets) {
  // The MI350X of F27's run: socket 0 in CPX holds GPU indexes 0-7, sockets 1-7 one each.
  std::vector<uint16_t> counts(8, 8);
  counts.insert(counts.end(), 7, 1);
  Slots want;
  for (int32_t k = 0; k < 8; ++k) {
    want.emplace_back(0, k);
  }
  for (uint32_t s = 1; s <= 7; ++s) {
    want.emplace_back(s, -1);
  }
  EXPECT_EQ(slots(counts), want);
}

TEST(GpuPartitions, SpxSocketThenPartitionedSockets) {
  EXPECT_EQ(slots({1, 2, 2, 4, 4, 4, 4}),
            (Slots{{0, -1}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {2, 2}, {2, 3}}));
}

TEST(GpuPartitions, GpusWithoutPartitions) {
  EXPECT_EQ(slots({kNotPartitionable, kNotPartitionable, 0, 1}),
            (Slots{{0, -1}, {1, -1}, {2, -1}, {3, -1}}));
}

TEST(GpuPartitions, ACountPastTheListsEnd) { EXPECT_EQ(slots({4, 4}), (Slots{{0, 0}, {0, 1}})); }

TEST(GpuPartitions, AnotherCountEndsASocket) {
  EXPECT_EQ(slots({2, 4, 4, 4, 4, 2, 2}),
            (Slots{{0, 0}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 0}, {2, 1}}));
}

TEST(GpuPartitions, NoGpus) { EXPECT_TRUE(slots({}).empty()); }

// This rdcd counts each partition it lists 1: a socket's count is read.
TEST(GpuPartitions, ThePartitionsThisRdcdLists) {
  EXPECT_EQ(slots({1, 1, 1, 1, 1}, {{RDC_ST_OK, 2}, {RDC_ST_OK, 1}, {RDC_ST_OK, 2}}),
            (Slots{{0, 0}, {0, 1}, {1, -1}, {2, 0}, {2, 1}}));
}

// A partition that AMD SMI cannot identify keeps its place in its socket, so the GPU indexes
// after it keep their sockets.
TEST(GpuPartitions, AnUnidentifiedPartitionKeepsItsPlace) {
  const Slots want = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
  EXPECT_EQ(slots({1, kUnread, 1, 1}, {{RDC_ST_OK, 2}, {RDC_ST_OK, 2}}, {1}), want);
  EXPECT_EQ(slots({2, kUnread, 2, 2}, {}, {1}), want);  // an older rdcd
}

// The GPU indexes of a GPU that AMD SMI cannot identify at all take one socket.
TEST(GpuPartitions, AnUnidentifiedGpuTakesOneSocket) {
  EXPECT_EQ(slots({kUnread, kUnread, 1, 1}, {kNoGpu, {RDC_ST_OK, 2}}, {0, 1}),
            (Slots{{0, -1}, {0, -1}, {1, 0}, {1, 1}}));
  EXPECT_EQ(slots({1, 1, kUnread, kUnread, 1, 1}, {{RDC_ST_OK, 2}, kNoGpu, {RDC_ST_OK, 2}}, {2, 3}),
            (Slots{{0, 0}, {0, 1}, {1, -1}, {1, -1}, {2, 0}, {2, 1}}));
}

// A socket without an identified GPU is passed: the GPU index belongs to a later socket.
TEST(GpuPartitions, ASocketWithoutAGpuIsPassed) {
  EXPECT_EQ(slots({1, 1}, {kNoGpu, {RDC_ST_OK, 2}}), (Slots{{1, 0}, {1, 1}}));
}

// A socket listed once, with its count, then a socket of the same count: this rdcd counts the
// second socket's partitions 1, which tells the two apart. An older rdcd gives them all the
// count, and the first socket reads as one with the second.
TEST(GpuPartitions, ASocketListedOnceThenOneOfTheSameCount) {
  EXPECT_EQ(slots({2, 1, 1}, {{RDC_ST_OK, 2}, {RDC_ST_OK, 2}}), (Slots{{0, 0}, {1, 0}, {1, 1}}));
  EXPECT_EQ(slots({2, 2, 2}), (Slots{{0, 0}, {0, 1}, {1, 0}}));
}

TEST(FieldIds, TheFieldTablesIdsAreValid) {
  EXPECT_TRUE(amd::rdc::is_field_id_valid(RDC_FI_GPU_CLOCK));
  EXPECT_TRUE(amd::rdc::is_field_id_valid(RDC_FI_GPU_MEMORY_USAGE));
}

TEST(FieldIds, OtherIdsAreNot) {
  for (const uint32_t id : {0u, 99999u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
    EXPECT_FALSE(amd::rdc::is_field_id_valid(id)) << id;
  }
}

TEST(FieldIds, ADecimalNumberOfAKnownField) {
  rdc_field_t field = RDC_FI_INVALID;
  ASSERT_TRUE(amd::rdc::get_field_id_from_number("100", &field));
  EXPECT_EQ(field, RDC_FI_GPU_CLOCK);
}

TEST(FieldIds, TextThatIsNoKnownFieldsNumber) {
  for (const char* text : {"", "0", "99999", "4294967295", "4294967296", "99999999999999999999999",
                           "-1", "+100", " 100", "100 ", "1e2", "0x64"}) {
    rdc_field_t field = RDC_FI_GPU_CLOCK;
    EXPECT_FALSE(amd::rdc::get_field_id_from_number(text, &field)) << '"' << text << '"';
    EXPECT_EQ(field, RDC_FI_GPU_CLOCK) << '"' << text << '"';
  }
}

TEST(FieldIds, AFieldIdIsReadAsANumber) {
  // A caller can hand RDC any 32-bit value as an rdc_field_t.
  for (const uint32_t id : {100u, 99999u, 0xffffffffu}) {
    rdc_field_t field;
    std::memcpy(&field, &id, sizeof(field));
    EXPECT_EQ(rdc_field_id_number(field), id);
  }
}

}  // namespace
