/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-only microtests for src/ras/diagnostics_xid.cc: Xid/SXid log collection, parsing, scan windows, guidance
// and the cross-host summary.

#include <gtest/gtest.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "ScopedHook.h"
#include "alloc.h"
#include "comm.h"
#include "fakes/diagnostics_fakes.h"
#include "fakes/libc_fakes.h"
#include "fakes/nccl_fakes.h"
#include "fakes/ras_diagnostics_test_support.h"
#include "ras/diagnostics.h"

uint64_t getHostHash() { return 0x1234; }
ncclResult_t getHostName(char* name, int bytes, const char) {
  snprintf(name, bytes, "xid-test-host");
  return ncclSuccess;
}

// Redirect only the included collector's I/O; the tests never read the host kernel log.
#include "fakes/libc_seam.h"
#include RAS_DIAGNOSTICS_XID_CC_PATH
#include "fakes/libc_seam_undef.h"

namespace {

using ras_test::MakeReporter;
using ras_test::ReporterState;

constexpr int kKmsgFd = 123;

int64_t Bdf(unsigned domain, unsigned bus, unsigned device, unsigned function) {
  return ((int64_t)domain << 20) | ((int64_t)bus << 12) | ((int64_t)device << 4) | function;
}

rasDiagnosticsXidEvent Parse(const char* line, bool* ok) {
  rasDiagnosticsXidEvent event;
  *ok = rasDiagnosticsXidParseLine(line, &event);
  return event;
}

rasDiagnosticsXidWindow MonotonicWindow(uint64_t startUsec, uint64_t endUsec) {
  rasDiagnosticsXidWindow window{};
  window.monotonicStartUsec = startUsec;
  window.monotonicEndUsec = endUsec;
  return window;
}

// ---------------------------------------------------------------------------------------------------------------
// Line parsing
// ---------------------------------------------------------------------------------------------------------------

TEST(RasDiagnosticsXidMicrotest, BdfAcceptsBothPciFormsAndTrimsWhitespace) {
  const char* texts[] = {"0000:3b:00.1", " PCI:0000:3b:00.1\t", "pci:0000:3b:00.1"};
  for (const char* text : texts) {
    int64_t bdf = -1;
    EXPECT_TRUE(rasDiagnosticsXidParseBdf(text, text + strlen(text), &bdf)) << text;
    EXPECT_EQ(Bdf(0, 0x3b, 0, 1), bdf) << text;
  }
  const char* noFunction = "0001:3b:1f";
  int64_t bdf = -1;
  EXPECT_TRUE(rasDiagnosticsXidParseBdf(noFunction, noFunction + strlen(noFunction), &bdf));
  EXPECT_EQ(Bdf(1, 0x3b, 0x1f, 0), bdf);
}

TEST(RasDiagnosticsXidMicrotest, BdfRejectsOutOfRangeFieldsAndJunk) {
  for (const char* text : {"0000:3b:20.0", "0000:3b:00.8", "10000:3b:00.0", "0000:100:00.0", "0000:3b", "gpu0",
                           "0000:3b:00.0z", "", "PCI:"}) {
    int64_t bdf = -1;
    EXPECT_FALSE(rasDiagnosticsXidParseBdf(text, text + strlen(text), &bdf)) << text;
  }
  int64_t bdf;
  EXPECT_FALSE(rasDiagnosticsXidParseBdf(nullptr, nullptr, &bdf));
}

TEST(RasDiagnosticsXidMicrotest, XidLineWithBdfYieldsCodeAndBdf) {
  bool ok;
  rasDiagnosticsXidEvent e = Parse("NVRM: Xid (PCI:0000:3b:00): 79, pid=1234, GPU has fallen off the bus.", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(RAS_DIAG_EVENT_XID, e.type);
  EXPECT_EQ(79u, e.code);
  EXPECT_TRUE(e.bdfValid);
  EXPECT_EQ(Bdf(0, 0x3b, 0, 0), e.bdf);
  EXPECT_EQ(-1, e.link);
  EXPECT_EQ(RAS_DIAG_SXID_CLASS_UNKNOWN, e.sxidClass);
}

TEST(RasDiagnosticsXidMicrotest, XidLineWithoutUsableBdfStillYieldsTheCode) {
  bool ok;
  rasDiagnosticsXidEvent e = Parse("NVRM: Xid 13, Graphics Exception", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(13u, e.code);
  EXPECT_FALSE(e.bdfValid);
  e = Parse("NVRM: Xid (GPU-1): 31, MMU fault", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(31u, e.code);
  EXPECT_FALSE(e.bdfValid);
}

TEST(RasDiagnosticsXidMicrotest, XidLineWithoutCodeIsRejected) {
  bool ok;
  for (const char* line : {"NVRM: Xid (PCI:0000:3b:00): pid=1", "NVRM: Xid (PCI:0000:3b:00", "NVRM: Xid none",
                           "kernel: eth0 link up"}) {
    Parse(line, &ok);
    EXPECT_FALSE(ok) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, SxidSummaryLineCarriesClassAndLink) {
  bool ok;
  rasDiagnosticsXidEvent e =
    Parse("nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Non-fatal, Link 32 egress non-posted PRIV error", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(RAS_DIAG_EVENT_SXID, e.type);
  EXPECT_EQ(12028u, e.code);
  EXPECT_EQ(RAS_DIAG_SXID_CLASS_NON_FATAL, e.sxidClass);
  EXPECT_EQ(32, e.link);
  EXPECT_TRUE(e.bdfValid);
  EXPECT_EQ(Bdf(0, 5, 0, 0), e.bdf);

  e = Parse("nvidia-nvswitch0: SXid (PCI:0000:05:00.0): 20034, fatal , Link 2", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(RAS_DIAG_SXID_CLASS_FATAL, e.sxidClass);
  EXPECT_EQ(2, e.link);
}

TEST(RasDiagnosticsXidMicrotest, SxidDetailAndMalformedLinesAreRejected) {
  bool ok;
  for (const char* line : {"nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Severity 1 Engine instance 32",
                           "nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Non-fatal",
                           "nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Non-fatal, Linked 3",
                           "nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Non-fatal, Link -1",
                           "nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028, Non-fatal, Link 40000",
                           "nvidia-nvswitch3: SXid (PCI:0000:05:00.0): 12028 Non-fatal, Link 3",
                           "nvidia-nvswitch3: SXid 12028, Non-fatal, Link 3"}) {
    Parse(line, &ok);
    EXPECT_FALSE(ok) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, AmdgpuFaultLinesYieldTheKindAndBdf) {
  struct {
    const char* line;
    uint32_t kind;
  } cases[] = {
    {"amdgpu 0000:08:00.0: amdgpu: GPU reset begin!. Source:  1", RAS_DIAG_AMDGPU_GPU_RESET},
    {"amdgpu 0000:08:00.0: amdgpu: GPU reset(2) failed with error -110", RAS_DIAG_AMDGPU_GPU_RESET_FAILED},
    {"amdgpu 0000:08:00.0: amdgpu: GPU Recovery Failed: -110", RAS_DIAG_AMDGPU_GPU_RESET_FAILED},
    {"amdgpu 0000:08:00.0: amdgpu: ring gfx_0.0.0 timeout, signaled seq=1, emitted seq=3",
     RAS_DIAG_AMDGPU_RING_TIMEOUT},
    {"amdgpu 0000:08:00.0: amdgpu: ring sdma0 timeout, but soft recovered", RAS_DIAG_AMDGPU_RING_TIMEOUT},
    {"amdgpu 0000:08:00.0: amdgpu: [gfxhub] no-retry page fault (src_id:0 ring:24 vmid:8 pasid:32769)",
     RAS_DIAG_AMDGPU_PAGE_FAULT},
    {"amdgpu 0000:08:00.0: amdgpu: [gfxhub0] retry page fault (src_id:0 ring:0 vmid:3 pasid:4337)",
     RAS_DIAG_AMDGPU_PAGE_FAULT},
    {"amdgpu 0000:08:00.0: amdgpu: {3}socket: 0, die: 1, 2 new uncorrectable hardware errors detected in umc block",
     RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR},
    {"amdgpu 0000:08:00.0: amdgpu: uncorrectable hardware error(ERREVENT_ATHUB_INTERRUPT) detected!",
     RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR},
    {"amdgpu 0000:08:00.0: amdgpu: {12}Uncorrectable hardware error(ERREVENT_ATHUB_INTERRUPT) detected!",
     RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR},
    {"amdgpu 0000:08:00.0: amdgpu: GPU reset for umc RAS poison consumption is issued!",
     RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR},
    {"amdgpu 0000:08:00.0: amdgpu: {7}Poison is created", RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR},
  };
  for (const auto& c : cases) {
    bool ok;
    rasDiagnosticsXidEvent e = Parse(c.line, &ok);
    ASSERT_TRUE(ok) << c.line;
    EXPECT_EQ(RAS_DIAG_EVENT_AMDGPU, e.type) << c.line;
    EXPECT_EQ(c.kind, e.code) << c.line;
    EXPECT_TRUE(e.bdfValid) << c.line;
    EXPECT_EQ(Bdf(0, 8, 0, 0), e.bdf) << c.line;
    EXPECT_EQ(-1, e.link) << c.line;
    EXPECT_EQ(RAS_DIAG_SXID_CLASS_UNKNOWN, e.sxidClass) << c.line;
  }
}

TEST(RasDiagnosticsXidMicrotest, AmdgpuLineWithoutDevicePrefixStillYieldsTheKind) {
  bool ok;
  rasDiagnosticsXidEvent e =
    Parse("[drm:amdgpu_job_timedout [amdgpu]] *ERROR* ring gfx timeout, signaled seq=10, emitted seq=12", &ok);
  ASSERT_TRUE(ok);
  EXPECT_EQ(RAS_DIAG_EVENT_AMDGPU, e.type);
  EXPECT_EQ((uint32_t)RAS_DIAG_AMDGPU_RING_TIMEOUT, e.code);
  EXPECT_FALSE(e.bdfValid);
}

TEST(RasDiagnosticsXidMicrotest, AmdgpuSetupAndNonFaultLinesAreRejected) {
  bool ok;
  for (const char* line :
       {"amdgpu 0000:08:00.0: amdgpu: RAS INFO: ras initialized successfully, hardware ability[65bff] ras_mask[65bff]",
        "amdgpu 0000:98:00.0: amdgpu: RAS WARNING: ras status = 0xA002",
        "amdgpu 0000:98:00.0: amdgpu: Failed to query RAS physical address for 0xffffffffffff",
        "amdgpu 0000:08:00.0: amdgpu: GPU reset(2) succeeded!",
        "amdgpu 0000:08:00.0: amdgpu: {3}socket: 0, die: 1, 5 uncorrectable hardware errors detected in total in umc "
        "block",
        "amdgpu 0000:08:00.0: amdgpu: 3 correctable hardware errors detected in umc block",
        "amdgpu 0000:08:00.0: amdgpu: SMU timeout during ring buffer setup",
        "amdgpu 0000:08:00.0: amdgpu: Wiring gfx timeout",
        "[drm] amdgpu kernel modesetting enabled.",
        "mlx5_core 0000:3b:00.0: ring 3 timeout, resetting",
        "amdgpu: Virtual CRAT table created for CPU",
        // Continuation lines of one page fault report; only its first line is an event.
        "amdgpu 0000:f9:00.0: amdgpu: for process fault pid 3903338 thread fault pid 3903338)",
        "amdgpu 0000:f9:00.0: amdgpu: in page starting at address 0x0000000000001000 from IH client 0x1b (UTCL2)",
        "amdgpu 0000:f9:00.0: amdgpu: cookie node_id 1 fault from die AID0.XCD0",
        "amdgpu 0000:f9:00.0: amdgpu: VM_L2_PROTECTION_FAULT_STATUS:0x00341050",
        "amdgpu 0000:f9:00.0: amdgpu: \t Faulty UTCL2 client ID: TCP (0x8)"}) {
    Parse(line, &ok);
    EXPECT_FALSE(ok) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, AmdgpuProcessDetailsAreNotEvents) {
  bool ok;
  for (const char* line : {"amdgpu 0000:08:00.0: amdgpu: for process GPU reset( pid 42 thread ) failed pid 43)",
                           "amdgpu 0000:08:00.0: amdgpu:   for process worker pid 42 thread ring a timeout pid 43)",
                           "amdgpu 0000:08:00.0: for process Xid 13 pid 42 thread worker pid 43)",
                           "[drm:amdgpu_job_timedout [amdgpu]] *ERROR* Process information: process GPU reset( pid 42 "
                           "thread ) failed pid 43",
                           "amdgpu 0000:08:00.0:  Process worker pid 42 thread ring a timeout pid 43"}) {
    Parse(line, &ok);
    EXPECT_FALSE(ok) << line;
  }
}

// A process name is at most 15 characters, so a segfault line can carry amdgpu text only after its own prefix.
TEST(RasDiagnosticsXidMicrotest, AmdgpuTextAfterAProcessNameIsRejected) {
  bool ok;
  for (const char* line :
       {"amdgpu 0000:08:[4242]: segfault at 0 error 4 in amdgpu 0000:08:00.0: GPU Recovery Failed[400000+1000]",
        // "abcdef[1234]" has the length of a PCI address and is followed by the same ": " delimiter.
        "amdgpu abcdef[1234]: segfault at 0 error 4 in GPU Recovery Failed[400000+1000]",
        "amdgpu 0:0:0: [4242]: segfault at 0 ip 0 sp 0 error 4 in amdgpu: ring gfx timeout[400000+1000]",
        "[drm:[amdgpu]] [4242]: segfault at 0 ip 0 sp 0 error 4 in ring gfx timeout[400000+1000]",
        "a.out[4242]: segfault at 0 ip 0 sp 0 error 4 in amdgpu 0000:08:00.0: GPU reset begin![400000+1000]"}) {
    Parse(line, &ok);
    EXPECT_FALSE(ok) << line;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Event accumulation and timestamps
// ---------------------------------------------------------------------------------------------------------------

TEST(RasDiagnosticsXidMicrotest, AddEventCountsRepeatsOfTheSameEvent) {
  rasDiagnosticsXidScan scan{};
  bool ok;
  rasDiagnosticsXidEvent a = Parse("Xid (PCI:0000:3b:00): 79", &ok);
  rasDiagnosticsXidEvent otherGpu = Parse("Xid (PCI:0000:3c:00): 79", &ok);
  rasDiagnosticsXidAddEvent(&scan, &a);
  rasDiagnosticsXidAddEvent(&scan, &a);
  rasDiagnosticsXidAddEvent(&scan, &otherGpu);
  ASSERT_EQ(2, scan.nStored);
  EXPECT_EQ(2, scan.events[0].count);
  EXPECT_EQ(1, scan.events[1].count);
  EXPECT_FALSE(scan.truncated);
}

TEST(RasDiagnosticsXidMicrotest, AddEventSaturatesTheCountAndTruncatesPastTheTable) {
  rasDiagnosticsXidScan scan{};
  rasDiagnosticsXidEvent e{};
  e.type = RAS_DIAG_EVENT_XID;
  e.link = -1;
  rasDiagnosticsXidAddEvent(&scan, &e);
  scan.events[0].count = UINT16_MAX;
  rasDiagnosticsXidAddEvent(&scan, &e);
  EXPECT_EQ(UINT16_MAX, scan.events[0].count);
  EXPECT_TRUE(scan.events[0].countSaturated);

  for (uint32_t code = 1; code < RAS_DIAG_XID_MAX_EVENTS; code++) {
    e.code = code;
    rasDiagnosticsXidAddEvent(&scan, &e);
  }
  EXPECT_EQ(RAS_DIAG_XID_MAX_EVENTS, scan.nStored);
  EXPECT_FALSE(scan.truncated);
  e.code = RAS_DIAG_XID_MAX_EVENTS;
  rasDiagnosticsXidAddEvent(&scan, &e);
  EXPECT_EQ(RAS_DIAG_XID_MAX_EVENTS, scan.nStored);
  EXPECT_TRUE(scan.truncated);
}

TEST(RasDiagnosticsXidMicrotest, KmsgWindowIsHalfOpen) {
  rasDiagnosticsXidScan scan{};
  rasDiagnosticsXidWindow window = MonotonicWindow(1000, 2000);
  rasDiagnosticsXidScanKmsgLine("3,10,999,-;NVRM: Xid (PCI:0000:3b:00): 13", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,11,1000,-;NVRM: Xid (PCI:0000:3b:00): 31", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,12,1999,-,caller=T1;NVRM: Xid (PCI:0000:3b:00): 43", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,13,2000,-;NVRM: Xid (PCI:0000:3b:00): 48", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,14,abc,-;NVRM: Xid (PCI:0000:3b:00): 62", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("NVRM: Xid (PCI:0000:3b:00): 63", &window, &scan);
  ASSERT_EQ(2, scan.nStored);
  EXPECT_EQ(31u, scan.events[0].code);
  EXPECT_EQ(43u, scan.events[1].code);
}

TEST(RasDiagnosticsXidMicrotest, KmsgHeaderParsesTheSequenceNumber) {
  uint64_t seq = 0;
  uint64_t usec = 0;
  const char* message = nullptr;
  ASSERT_TRUE(rasDiagnosticsXidKmsgHeader("6,42,1500,-,caller=T1;hello", &seq, &usec, &message));
  EXPECT_EQ(42u, seq);
  EXPECT_EQ(1500u, usec);
  EXPECT_STREQ("hello", message);
  ASSERT_TRUE(rasDiagnosticsXidKmsgHeader("3,18446744073709551614,1,-;x", &seq, &usec, &message));
  EXPECT_EQ(UINT64_MAX - 1, seq);
  // UINT64_MAX would leave no next sequence number, and the others are not decimal numbers.
  for (const char* line : {"3,18446744073709551615,1,-;x", "3,18446744073709551616,1,-;x", "3,-1,1,-;x",
                           "3,,1,-;x", "3, 5,1,-;x", "3,5a,1,-;x", "3,5,1;x"}) {
    EXPECT_FALSE(rasDiagnosticsXidKmsgHeader(line, &seq, &usec, &message)) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, KmsgSequenceWindowIgnoresTimestampsAndMalformedRecords) {
  rasDiagnosticsXidScan scan{};
  rasDiagnosticsXidWindow window = MonotonicWindow(1000, 2000);
  window.kmsgStartSeq = 20;
  window.kmsgStartSeqValid = true;
  rasDiagnosticsXidScanKmsgLine("3,19,1500,-;NVRM: Xid (PCI:0000:3b:00): 13", &window, &scan);
  EXPECT_FALSE(scan.kmsgNextSeqValid);
  rasDiagnosticsXidScanKmsgLine("3,20,10,-;NVRM: Xid (PCI:0000:3b:00): 31", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,x,1500,-;NVRM: Xid (PCI:0000:3b:00): 43", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,30,abc,-;NVRM: Xid (PCI:0000:3b:00): 48", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("NVRM: Xid (PCI:0000:3b:00): 62", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,18446744073709551615,1500,-;NVRM: Xid (PCI:0000:3b:00): 63", &window, &scan);
  rasDiagnosticsXidScanKmsgLine("3,22,999999999,-;NVRM: Xid (PCI:0000:3b:00): 31", &window, &scan);
  ASSERT_EQ(1, scan.nStored);
  EXPECT_EQ(31u, scan.events[0].code);
  EXPECT_EQ(2, scan.events[0].count);
  ASSERT_TRUE(scan.kmsgNextSeqValid);
  EXPECT_EQ(23u, scan.kmsgNextSeq);
  EXPECT_FALSE(scan.truncated);

  // The largest accepted sequence number still has a successor, so the cursor never wraps to zero.
  rasDiagnosticsXidScan last{};
  window.kmsgStartSeq = UINT64_MAX - 2;
  rasDiagnosticsXidScanKmsgLine("3,18446744073709551614,1,-;x", &window, &last);
  ASSERT_TRUE(last.kmsgNextSeqValid);
  EXPECT_EQ(UINT64_MAX, last.kmsgNextSeq);
}

TEST(RasDiagnosticsXidMicrotest, DmesgTimestampScalesToMicroseconds) {
  uint64_t usec = 0;
  const char* message = nullptr;
  ASSERT_TRUE(rasDiagnosticsXidDmesgTimestamp("[  12.345678] NVRM: hi", &usec, &message));
  EXPECT_EQ(12345678u, usec);
  EXPECT_STREQ(" NVRM: hi", message);
  ASSERT_TRUE(rasDiagnosticsXidDmesgTimestamp("[5.5] x", &usec, &message));
  EXPECT_EQ(5500000u, usec);
  ASSERT_TRUE(rasDiagnosticsXidDmesgTimestamp("[7] x", &usec, &message));
  EXPECT_EQ(7000000u, usec);
  ASSERT_TRUE(rasDiagnosticsXidDmesgTimestamp("[1.1234567] x", &usec, &message));
  EXPECT_EQ(1123456u, usec);
  for (const char* line : {"no bracket", "[abc] x", "[1.5 x", "[18446744073709551615] x"}) {
    EXPECT_FALSE(rasDiagnosticsXidDmesgTimestamp(line, &usec, &message)) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, DmesgTextKeepsAmdgpuEvents) {
  rasDiagnosticsXidScan scan{};
  rasDiagnosticsXidWindow window = MonotonicWindow(10000000, 20000000);
  rasDiagnosticsXidScanDmesgText("[   11.000000] amdgpu 0000:08:00.0: amdgpu: GPU reset begin!. Source:  1", &window,
                                 &scan);
  ASSERT_EQ(1, scan.nStored);
  EXPECT_EQ(RAS_DIAG_EVENT_AMDGPU, scan.events[0].type);
  EXPECT_EQ(Bdf(0, 8, 0, 0), scan.events[0].bdf);
}

TEST(RasDiagnosticsXidMicrotest, DmesgTextKeepsInWindowEventsAndFlagsOverlongLines) {
  rasDiagnosticsXidScan scan{};
  rasDiagnosticsXidWindow window = MonotonicWindow(10000000, 20000000);
  std::string text = "[    9.999999] NVRM: Xid (PCI:0000:3b:00): 13\n"
                     "[   10.000000] NVRM: Xid (PCI:0000:3b:00): 31\n"
                     "[   15.000000] eth0: link up\n"
                     "[   19.999999] NVRM: Xid (PCI:0000:3b:00): 31\n"
                     "[   20.000000] NVRM: Xid (PCI:0000:3b:00): 48";
  rasDiagnosticsXidScanDmesgText(text.c_str(), &window, &scan);
  ASSERT_EQ(1, scan.nStored);
  EXPECT_EQ(31u, scan.events[0].code);
  EXPECT_EQ(2, scan.events[0].count);
  EXPECT_FALSE(scan.truncated);

  // Exactly the copy buffer's size: no room for the terminator.
  std::string longLine = "[   11.000000] ";
  longLine += std::string(RAS_DIAG_XID_LINE_BYTES - longLine.size(), 'x') + "\n";
  rasDiagnosticsXidScanDmesgText(longLine.c_str(), &window, &scan);
  EXPECT_TRUE(scan.truncated);
}

// ---------------------------------------------------------------------------------------------------------------
// Regular-log wall-clock timestamps
// ---------------------------------------------------------------------------------------------------------------

struct tm Tm(int year, int mon, int day, int hour, int min, int sec) {
  struct tm t {};
  t.tm_year = year - 1900;
  t.tm_mon = mon - 1;
  t.tm_mday = day;
  t.tm_hour = hour;
  t.tm_min = min;
  t.tm_sec = sec;
  return t;
}

time_t Utc(int year, int mon, int day, int hour, int min, int sec) {
  struct tm t = Tm(year, mon, day, hour, min, sec);
  return timegm(&t);
}

constexpr time_t kZoneOffsetSec = 5 * 3600 + 30 * 60;

// Local time in the FixedZone below.
time_t Local(int year, int mon, int day, int hour, int min, int sec) {
  return Utc(year, mon, day, hour, min, sec) - kZoneOffsetSec;
}

// Pin the time zone and restore it afterward. The default distinguishes local parsing from UTC without DST.
class FixedZone {
 public:
  explicit FixedZone(const char* name = "XST-05:30") {
    const char* tz = getenv("TZ");
    hadTz_ = tz != nullptr;
    if (hadTz_) savedTz_ = tz;
    setenv("TZ", name, 1);
    tzset();
  }
  ~FixedZone() {
    if (hadTz_) setenv("TZ", savedTz_.c_str(), 1);
    else unsetenv("TZ");
    tzset();
  }

 private:
  bool hadTz_;
  std::string savedTz_;
};

TEST(RasDiagnosticsXidMicrotest, IsoWallTimeHonorsUtcAndOffsets) {
  FixedZone zone;
  const time_t utc = Utc(2026, 11, 12, 10, 0, 0);
  time_t t = 0;
  ASSERT_TRUE(rasDiagnosticsXidParseIsoWallTime("2026-11-12T10:00:00Z host kernel: x", &t));
  EXPECT_EQ(utc, t);
  ASSERT_TRUE(rasDiagnosticsXidParseIsoWallTime("2026-11-12T10:00:00.123456Z x", &t));
  EXPECT_EQ(utc, t);
  ASSERT_TRUE(rasDiagnosticsXidParseIsoWallTime("2026-11-12T15:30:00+05:30 x", &t));
  EXPECT_EQ(utc, t);
  ASSERT_TRUE(rasDiagnosticsXidParseIsoWallTime("2026-11-12T08:00:00-0200 x", &t));
  EXPECT_EQ(utc, t);
  ASSERT_TRUE(rasDiagnosticsXidParseIsoWallTime("2026-11-12 10:00:00 x", &t));
  EXPECT_EQ(Local(2026, 11, 12, 10, 0, 0), t);
}

TEST(RasDiagnosticsXidMicrotest, IsoWallTimeRejectsBadTimesAndOffsets) {
  time_t t;
  for (const char* line : {"Nov 12 10:00:00 host", "2026-11-12T10:00:00+5", "2026-11-12T10:00:00+24:00",
                           "2026-11-12T10:00:00+05:60", "2026-11-12T10:00:00+05x30"}) {
    EXPECT_FALSE(rasDiagnosticsXidParseIsoWallTime(line, &t)) << line;
  }
}

TEST(RasDiagnosticsXidMicrotest, SyslogWallTimeTakesTheYearFromNow) {
  FixedZone zone;
  const time_t now = Local(2026, 11, 12, 12, 0, 0);
  time_t t = 0;
  ASSERT_TRUE(rasDiagnosticsXidParseSyslogWallTime("Nov 12 10:00:00 host kernel: x", now, &t));
  EXPECT_EQ(Local(2026, 11, 12, 10, 0, 0), t);
  ASSERT_TRUE(rasDiagnosticsXidParseSyslogWallTime("nov  2 03:04:05 host kernel: x", now, &t));
  EXPECT_EQ(Local(2026, 11, 2, 3, 4, 5), t);
}

TEST(RasDiagnosticsXidMicrotest, SyslogWallTimeRollsBackAYearAcrossNewYear) {
  FixedZone zone;
  const time_t now = Local(2027, 1, 1, 0, 30, 0);
  time_t t = 0;
  ASSERT_TRUE(rasDiagnosticsXidParseSyslogWallTime("Dec 31 23:59:00 host kernel: x", now, &t));
  EXPECT_EQ(Local(2026, 12, 31, 23, 59, 0), t);
}

TEST(RasDiagnosticsXidMicrotest, SyslogWallTimeRejectsMalformedStamps) {
  FixedZone zone;
  const time_t now = Local(2026, 11, 12, 12, 0, 0);
  time_t t;
  for (const char* line : {"Foo 12 10:00:00 host kernel", "Nov 32 10:00:00 host kernel", "Nov 12 24:00:00 host kern",
                           "Nov 12 10:60:00 host kernel", "Nov 12 10:00", "Nov 12 10:00:61 host kernel"}) {
    EXPECT_FALSE(rasDiagnosticsXidParseSyslogWallTime(line, now, &t)) << line;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Log-file scan
// ---------------------------------------------------------------------------------------------------------------

class RasDiagnosticsXidLogFileMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    path_ = ::testing::TempDir() + "xid-log-XXXXXX";
    int fd = mkstemp(&path_[0]);
    ASSERT_NE(-1, fd);
    close(fd);
  }
  void TearDown() override { unlink(path_.c_str()); }

  void Write(const std::string& text) {
    FILE* f = fopen(path_.c_str(), "w");
    ASSERT_NE(nullptr, f);
    fputs(text.c_str(), f);
    fclose(f);
  }

  std::string path_;
  HookOf<decltype(g_fopen)> open_{g_fopen, ::fopen};
};

TEST_F(RasDiagnosticsXidLogFileMicrotest, KeepsEventsInsideTheInclusiveWallClockWindow) {
  Write("2026-11-12T09:59:59Z host kernel: NVRM: Xid (PCI:0000:3b:00): 13\n"
        "2026-11-12T10:00:00Z host kernel: NVRM: Xid (PCI:0000:3b:00): 31\n"
        "kernel: NVRM: Xid (PCI:0000:3b:00): 43\n"
        "2026-11-12T10:05:00Z host kernel: NVRM: Xid (PCI:0000:3b:00): 31\n"
        "2026-11-12T10:05:01Z host kernel: NVRM: Xid (PCI:0000:3b:00): 48\n");
  rasDiagnosticsXidWindow window{};
  window.realtimeStartSec = Utc(2026, 11, 12, 10, 0, 0);
  window.realtimeEndSec = Utc(2026, 11, 12, 10, 5, 0);
  rasDiagnosticsXidScan scan{};
  ASSERT_TRUE(rasDiagnosticsXidScanLogFile(path_.c_str(), &window, &scan));
  EXPECT_TRUE(scan.scanned);
  EXPECT_FALSE(scan.truncated);
  ASSERT_EQ(1, scan.nStored);
  EXPECT_EQ(31u, scan.events[0].code);
  EXPECT_EQ(2, scan.events[0].count);
}

TEST_F(RasDiagnosticsXidLogFileMicrotest, AmdgpuLinesAreMatchedAfterTheSyslogPrefix) {
  Write("2026-11-12T10:00:00Z host kernel: amdgpu 0000:08:00.0: amdgpu: GPU reset begin!. Source:  1\n"
        "2026-11-12T10:00:01Z host kernel: [ 1234.567890] amdgpu 0000:18:00.0: amdgpu: GPU reset begin!. Source:  1\n"
        "2026-11-12T10:00:02Z host kernel: a.out[4242]: segfault at 0 ip 0 sp 0 error 4 in amdgpu 0000:28:00.0: GPU "
        "reset begin![400000+1000]\n");
  rasDiagnosticsXidWindow window{};
  window.realtimeStartSec = Utc(2026, 11, 12, 10, 0, 0);
  window.realtimeEndSec = Utc(2026, 11, 12, 10, 5, 0);
  rasDiagnosticsXidScan scan{};
  ASSERT_TRUE(rasDiagnosticsXidScanLogFile(path_.c_str(), &window, &scan));
  ASSERT_EQ(2, scan.nStored);
  EXPECT_EQ(Bdf(0, 0x08, 0, 0), scan.events[0].bdf);
  EXPECT_EQ(Bdf(0, 0x18, 0, 0), scan.events[1].bdf);
}

TEST_F(RasDiagnosticsXidLogFileMicrotest, OverlongLineIsSkippedAndMarksTruncation) {
  Write("2026-11-12T10:00:00Z " + std::string(RAS_DIAG_XID_LINE_BYTES * 2, 'x') +
        "\n2026-11-12T10:00:00Z host kernel: NVRM: Xid (PCI:0000:3b:00): 31\n");
  rasDiagnosticsXidWindow window{};
  window.realtimeStartSec = Utc(2026, 11, 12, 10, 0, 0);
  window.realtimeEndSec = window.realtimeStartSec;
  rasDiagnosticsXidScan scan{};
  ASSERT_TRUE(rasDiagnosticsXidScanLogFile(path_.c_str(), &window, &scan));
  EXPECT_TRUE(scan.truncated);
  ASSERT_EQ(1, scan.nStored);
  EXPECT_EQ(31u, scan.events[0].code);
}

TEST_F(RasDiagnosticsXidLogFileMicrotest, MissingFileIsNotScanned) {
  rasDiagnosticsXidWindow window{};
  rasDiagnosticsXidScan scan{};
  EXPECT_FALSE(rasDiagnosticsXidScanLogFile((path_ + ".missing").c_str(), &window, &scan));
}

// ---------------------------------------------------------------------------------------------------------------
// Guidance
// ---------------------------------------------------------------------------------------------------------------

TEST(RasDiagnosticsXidMicrotest, XidGuidanceFollowsTheCatalog) {
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_NO_USER_ACTION, rasDiagnosticsXidClassify(63));
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_RESTART_APPLICATION, rasDiagnosticsXidClassify(13));
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_RESTART_APPLICATION, rasDiagnosticsXidClassify(139));
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_RESET_GPU, rasDiagnosticsXidClassify(46));
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_RESET_GPU, rasDiagnosticsXidClassify(158));
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_CHECK_DOCUMENTATION, rasDiagnosticsXidClassify(79));
}

TEST(RasDiagnosticsXidMicrotest, SxidGuidanceNeedsANonFatalCatalogCode) {
  rasDiagnosticsXidEvent e{};
  e.type = RAS_DIAG_EVENT_SXID;
  e.code = 11012;
  e.sxidClass = RAS_DIAG_SXID_CLASS_NON_FATAL;
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_NO_USER_ACTION, rasDiagnosticsSxidClassify(&e));
  e.sxidClass = RAS_DIAG_SXID_CLASS_FATAL;
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_CHECK_DOCUMENTATION, rasDiagnosticsSxidClassify(&e));
  e.sxidClass = RAS_DIAG_SXID_CLASS_NON_FATAL;
  e.code = 12028;
  EXPECT_EQ(RAS_DIAG_XID_GUIDANCE_CHECK_DOCUMENTATION, rasDiagnosticsSxidClassify(&e));
}

// ---------------------------------------------------------------------------------------------------------------
// Summary across hosts
// ---------------------------------------------------------------------------------------------------------------

class RasDiagnosticsXidSummarizeMicrotest : public ::testing::Test {
 protected:
  void Host(uint64_t hostHash, const char* name, bool scanned = true, bool truncated = false, bool preAmpere = false) {
    rasDiagnosticsXidData d{};
    d.kind = RAS_DIAG_XID_RECORD_SCAN_STATUS;
    d.scan.hostHash = hostHash;
    snprintf(d.scan.hostName, sizeof(d.scan.hostName), "%s", name);
    d.scan.scanned = scanned;
    d.scan.truncated = truncated;
    d.scan.preAmpere = preAmpere;
    records_.push_back(d);
  }
  void Xid(uint64_t hostHash, uint32_t code, uint16_t count, int64_t bdf = 0) {
    rasDiagnosticsXidData d{};
    d.kind = RAS_DIAG_XID_RECORD_EVENT;
    d.event.hostHash = hostHash;
    d.event.value.type = RAS_DIAG_EVENT_XID;
    d.event.value.code = code;
    d.event.value.count = count;
    d.event.value.link = -1;
    d.event.value.bdf = bdf;
    d.event.value.bdfValid = true;
    records_.push_back(d);
  }
  void Sxid(uint64_t hostHash, uint32_t code, uint8_t sxidClass, int16_t link) {
    rasDiagnosticsXidData d{};
    d.kind = RAS_DIAG_XID_RECORD_EVENT;
    d.event.hostHash = hostHash;
    d.event.value.type = RAS_DIAG_EVENT_SXID;
    d.event.value.code = code;
    d.event.value.count = 1;
    d.event.value.sxidClass = sxidClass;
    d.event.value.link = link;
    records_.push_back(d);
  }

  void Amdgpu(uint64_t hostHash, uint32_t kind, uint16_t count, int64_t bdf) {
    rasDiagnosticsXidData d{};
    d.kind = RAS_DIAG_XID_RECORD_EVENT;
    d.event.hostHash = hostHash;
    d.event.value.type = RAS_DIAG_EVENT_AMDGPU;
    d.event.value.code = kind;
    d.event.value.count = count;
    d.event.value.link = -1;
    d.event.value.bdf = bdf >= 0 ? bdf : 0;
    d.event.value.bdfValid = bdf >= 0;  // -1: the line did not name the device
    records_.push_back(d);
  }

  ncclResult_t Summarize() {
    rasDiagnosticsReporter reporter = MakeReporter(&state_);
    return rasDiagnosticsXidSummarize(nullptr, &reporter, reinterpret_cast<const char*>(records_.data()),
                                      (int)(records_.size() * sizeof(rasDiagnosticsXidData)));
  }
  ::testing::AssertionResult AnyLineContains(const std::string& text) {
    std::string all;
    for (const std::string& line : state_.lines) {
      if (line.find(text) != std::string::npos) return ::testing::AssertionSuccess();
      all += "\n  " + line;
    }
    return ::testing::AssertionFailure() << "no line has \"" << text << "\" in:" << all;
  }

  std::vector<rasDiagnosticsXidData> records_;
  ReporterState state_;
};

TEST_F(RasDiagnosticsXidSummarizeMicrotest, RejectsAMissingReporterOrMalformedSizeAndAcceptsEmptyData) {
  EXPECT_EQ(ncclInternalError, rasDiagnosticsXidSummarize(nullptr, nullptr, nullptr, 0));
  rasDiagnosticsReporter reporter = MakeReporter(&state_);
  EXPECT_EQ(ncclSuccess, rasDiagnosticsXidSummarize(nullptr, &reporter, nullptr, 0));
  char byte = 0;
  EXPECT_EQ(ncclInternalError, rasDiagnosticsXidSummarize(nullptr, &reporter, &byte, 1));
  EXPECT_TRUE(state_.lines.empty());
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, CleanScanReportsOk) {
  Host(1, "h1");
  Host(2, "h2");
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_EQ("[OK]   Xid/SXid: no events requiring immediate attention across 2 hosts", state_.lines[0]);
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, HostsWithoutLogSourcesCountDistinctHosts) {
  Host(0x10, "hostA", false);
  Host(0x10, "hostA", false);
  Host(0x20, "hostB");
  Host(0x30, "hostC", false);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_EQ("[INFO] Xid/SXid: no kernel-log source was available on 2/3 hosts", state_.lines[0]);
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, SingleHostWithoutLogSourceUsesSingular) {
  Host(0x10, "hostA", false);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_EQ("[INFO] Xid/SXid: no kernel-log source was available on 1/1 host", state_.lines[0]);
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, TruncatedScansRemainPerHost) {
  Host(0x10, "hostA", true, true);
  Host(0x20, "hostB", true, true);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(2u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("[INFO] Xid/SXid: recent-event scan was truncated on host hostA"));
  EXPECT_TRUE(AnyLineContains("[INFO] Xid/SXid: recent-event scan was truncated on host hostB"));
  EXPECT_FALSE(AnyLineContains("kernel-log source"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, UnscannedOrTruncatedHostsAreIncomplete) {
  Host(1, "h1", /*scanned=*/false);
  Host(2, "h2", /*scanned=*/true, /*truncated=*/true);
  ASSERT_EQ(ncclSuccess, Summarize());
  EXPECT_TRUE(AnyLineContains("no kernel-log source was available on 1/2 hosts"));
  EXPECT_TRUE(AnyLineContains("recent-event scan was truncated on host h2"));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, XidFindingCarriesCountAndGuidance) {
  Host(1, "h1");
  Xid(1, 13, 2, 0x100);
  Xid(1, 13, 1, 0x200);  // another GPU: same finding
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("Xid 13 detected 3 times on host h1"));
  EXPECT_TRUE(AnyLineContains("Restart the affected application"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, SaturatedCountIsReportedAsALowerBound) {
  Host(1, "h1");
  Xid(1, 13, UINT16_MAX);
  records_.back().event.value.countSaturated = true;
  ASSERT_EQ(ncclSuccess, Summarize());
  EXPECT_TRUE(AnyLineContains("Xid 13 detected at least 65535 times on host h1"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, DuplicateReportsOfOneEventCountOnce) {
  // Two ranks on the same host report the same scan.
  Host(1, "h1");
  Host(1, "h1");
  Xid(1, 63, 2, 0x100);
  Xid(1, 63, 2, 0x100);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("Xid 63 detected 2 times"));
  EXPECT_TRUE(AnyLineContains("No user action"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, PreAmpereHostsPointAtTheArchive) {
  Host(1, "h1", /*scanned=*/true, /*truncated=*/false, /*preAmpere=*/true);
  Xid(1, 13, 1);
  ASSERT_EQ(ncclSuccess, Summarize());
  EXPECT_TRUE(AnyLineContains("detected 1 time on host h1"));
  EXPECT_TRUE(AnyLineContains("pre-Ampere"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, SxidLinksAreGroupedPerFinding) {
  Host(1, "h1");
  Sxid(1, 12028, RAS_DIAG_SXID_CLASS_NON_FATAL, 5);
  Sxid(1, 12028, RAS_DIAG_SXID_CLASS_NON_FATAL, 3);
  Sxid(1, 12028, RAS_DIAG_SXID_CLASS_NON_FATAL, 5);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("SXid 12028 detected 2 times"));
  EXPECT_TRUE(AnyLineContains("Non-fatal, link(s) {3,5}"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuFindingsAreGroupedPerHostAndKind) {
  Host(1, "h1");
  Host(2, "h2");
  Amdgpu(1, RAS_DIAG_AMDGPU_GPU_RESET, 1, 0x100);
  Amdgpu(1, RAS_DIAG_AMDGPU_GPU_RESET, 2, 0x200);  // another GPU: same finding
  Amdgpu(2, RAS_DIAG_AMDGPU_PAGE_FAULT, 1, 0x100);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(2u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("[INFO] amdgpu: GPU reset detected 3 times on host h1 (GPUs 0000:00:10.0,0000:00:20.0). "
                              "Restart the affected"));
  EXPECT_TRUE(AnyLineContains("amdgpu: GPU page fault detected 1 time on host h2 (GPU 0000:00:10.0). "));
  EXPECT_FALSE(AnyLineContains("[OK]"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuFindingsCarryTheAdviceOfTheirKind) {
  Host(1, "h1");
  Amdgpu(1, RAS_DIAG_AMDGPU_GPU_RESET_FAILED, 1, 0x100);
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 1, 0x100);
  Amdgpu(1, RAS_DIAG_AMDGPU_UNCORRECTABLE_ERROR, 4, 0x100);
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(3u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("GPU reset failed 1 time on host h1 (GPU 0000:00:10.0). The GPU may stay unusable"));
  EXPECT_TRUE(AnyLineContains("GPU ring timeout (hang) detected 1 time on host h1 (GPU 0000:00:10.0). Restart the "
                              "affected"));
  EXPECT_TRUE(AnyLineContains("uncorrectable hardware error reported 4 times on host h1 (GPU 0000:00:10.0). Check the "
                              "GPU with amd-smi metric --ecc"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuFindingsListEachGpuOnceInBdfOrder) {
  Host(1, "h1");
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 1, Bdf(0, 0x18, 0, 0));
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 2, Bdf(0, 0x08, 0, 0));
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 1, Bdf(0, 0x18, 0, 0));
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 1, Bdf(1, 0xc1, 0, 1));
  ASSERT_EQ(ncclSuccess, Summarize());
  ASSERT_EQ(1u, state_.lines.size());
  EXPECT_TRUE(AnyLineContains("on host h1 (GPUs 0000:08:00.0,0000:18:00.0,0001:c1:00.1). Restart"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuFindingWithoutABdfNamesNoGpu) {
  Host(1, "h1");
  Amdgpu(1, RAS_DIAG_AMDGPU_GPU_RESET, 1, -1);
  ASSERT_EQ(ncclSuccess, Summarize());
  EXPECT_TRUE(AnyLineContains("GPU reset detected 1 time on host h1. Restart the affected"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuEventsKeepTheirAdviceOnPreAmpereHosts) {
  Host(1, "h1", /*scanned=*/true, /*truncated=*/false, /*preAmpere=*/true);
  Amdgpu(1, RAS_DIAG_AMDGPU_RING_TIMEOUT, 1, 0x100);
  ASSERT_EQ(ncclSuccess, Summarize());
  EXPECT_TRUE(AnyLineContains("GPU ring timeout"));
  EXPECT_FALSE(AnyLineContains("pre-Ampere"));
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, AmdgpuEventWithAnUnknownKindIsAnError) {
  for (uint32_t kind : {0u, (uint32_t)RAS_DIAG_AMDGPU_EVENT_MAX + 1}) {
    records_.clear();
    Host(1, "h1");
    Amdgpu(1, kind, 1, 0x100);
    EXPECT_EQ(ncclInternalError, Summarize()) << kind;
  }
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, EventWithoutItsHostRecordIsAnError) {
  Host(1, "h1");
  Xid(2, 13, 1);
  EXPECT_EQ(ncclInternalError, Summarize());
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, MalformedEventIsAnError) {
  Host(1, "h1");
  Xid(1, 13, 0);  // a zero count never comes from a scan
  EXPECT_EQ(ncclInternalError, Summarize());
}

TEST_F(RasDiagnosticsXidSummarizeMicrotest, ReporterFailureIsReturned) {
  Host(1, "h1");
  Xid(1, 13, 1);
  state_.emitResult = ncclRemoteError;
  EXPECT_EQ(ncclRemoteError, Summarize());
}

// Models /dev/kmsg: one record per read(), a position per fd, and EPIPE when overwrites pass that position.
class FakeKmsg {
 public:
  static constexpr int kFirstFd = 200;

  void Log(uint64_t timestampUsec, const std::string& text) { records_.push_back({nextSeq_++, timestampUsec, text}); }
  // Mimics more records than the buffer holds: everything through `seq` is overwritten.
  void OverwriteThrough(uint64_t seq) {
    while (!records_.empty() && records_.front().seq <= seq) records_.pop_front();
  }
  uint64_t NextSeq() const { return nextSeq_; }

  std::function<void(int fd, uint64_t position)> beforeRead;
  std::vector<int> closed;

  HookOf<decltype(g_open)> open{g_open, [this](const char* path, int flags, mode_t) {
    EXPECT_STREQ("/dev/kmsg", path);
    EXPECT_EQ(O_RDONLY | O_NONBLOCK | O_CLOEXEC, flags);
    int fd = kFirstFd + (int)positions_.size();
    positions_[fd] = FirstSeq();
    return fd;
  }};
  HookOf<decltype(g_lseek)> seek{g_lseek, [this](int fd, off_t offset, int whence) -> off_t {
    EXPECT_EQ(1u, positions_.count(fd));
    EXPECT_EQ(0, offset);
    EXPECT_TRUE(whence == SEEK_SET || whence == SEEK_END);
    positions_[fd] = whence == SEEK_END ? nextSeq_ : FirstSeq();
    return 0;
  }};
  HookOf<decltype(g_read)> read{g_read, [this](int fd, void* buffer, size_t bytes) -> ssize_t {
    EXPECT_EQ(1u, positions_.count(fd));
    if (beforeRead) beforeRead(fd, positions_[fd]);
    uint64_t& position = positions_[fd];
    if (position >= nextSeq_ || records_.empty()) {
      errno = EAGAIN;
      return -1;
    }
    if (position < FirstSeq()) {
      position = FirstSeq();
      errno = EPIPE;
      return -1;
    }
    const Record& record = records_[position - FirstSeq()];
    std::string line = "3," + std::to_string(record.seq) + "," + std::to_string(record.timestampUsec) + ",-;" +
                       record.text + "\n";
    if (line.size() > bytes) {
      errno = EINVAL;
      return -1;
    }
    memcpy(buffer, line.data(), line.size());
    position++;
    return (ssize_t)line.size();
  }};
  HookOf<decltype(g_close)> close{g_close, [this](int fd) {
    EXPECT_EQ(1u, positions_.count(fd));
    closed.push_back(fd);
    return 0;
  }};

 private:
  struct Record {
    uint64_t seq;
    uint64_t timestampUsec;
    std::string text;
  };
  uint64_t FirstSeq() const { return records_.empty() ? nextSeq_ : records_.front().seq; }

  std::deque<Record> records_;
  uint64_t nextSeq_ = 0;
  std::map<int, uint64_t> positions_;
};

constexpr const char* kXid13 = "NVRM: Xid (PCI:0000:3b:00): 13";
constexpr const char* kXid31 = "NVRM: Xid (PCI:0000:3b:00): 31";
constexpr const char* kXid43 = "NVRM: Xid (PCI:0000:3b:00): 43";
constexpr const char* kFiller = "eth0: link up";

class RasDiagnosticsXidCollectMicrotest : public ::testing::Test {
 protected:
  void SetUp() override {
    ras_test::ResetNcclComms();
    ResetNcclFakes();
    rasDiagnosticsXidCursor = {};
    rasDiagnosticsInit();
    now_ = 20;
    comm_.comm->compCap = 94;
    ras_test::InstallNcclComms({comm_.comm.get()});
  }

  void TearDown() override {
    free(data_.records);
    ras_test::ResetNcclComms();
    ResetNcclFakes();
    ResetLibcFakes();
    ResetDiagnosticsFakes();
    rasDiagnosticsXidCursor = {};
  }

  void Collect(int events, bool scanned = true, bool truncated = false, bool preAmpere = false) {
    ASSERT_EQ(ncclSuccess, rasDiagnosticsXidCollectLocal(&ctx_, &data_));
    ASSERT_NE(nullptr, data_.records);
    ASSERT_EQ(1 + events, data_.nRecords);
    ASSERT_EQ(sizeof(rasDiagnosticsXidData), static_cast<size_t>(data_.recordStride));
    ASSERT_EQ(data_.nRecords * data_.recordStride, data_.recordsBytes);
    const auto& status = Record(0);
    EXPECT_EQ(RAS_DIAG_XID_RECORD_SCAN_STATUS, status.kind);
    EXPECT_EQ(0x1234u, status.scan.hostHash);
    EXPECT_STREQ("xid-test-host", status.scan.hostName);
    EXPECT_EQ(scanned, status.scan.scanned);
    EXPECT_EQ(truncated, status.scan.truncated);
    EXPECT_EQ(preAmpere, status.scan.preAmpere);
  }

  const rasDiagnosticsXidData& Record(int index) {
    return *reinterpret_cast<const rasDiagnosticsXidData*>(data_.records + index * data_.recordStride);
  }

  // RAS initialization at monotonic time `nowSec`.
  void Reinit(int nowSec) {
    now_ = nowSec;
    rasDiagnosticsInit();
  }

  // Next collection at monotonic time `nowSec`.
  void CollectAt(int nowSec, int events, bool truncated = false) {
    free(data_.records);
    data_ = {};
    now_ = nowSec;
    Collect(events, true, truncated);
  }

  FixedZone zone_{"UTC"};
  ras_test::OwnedComm comm_{1, 2, 3, 0};
  rasDiagnosticsContext ctx_{};
  rasDiagnosticsLocalData data_{};
  static constexpr int kRealtimeOffset = 3600;
  int now_ = 10;
  std::vector<std::string> logs_;
  HookOf<decltype(g_open)> open_{g_open, [](const char* path, int flags, mode_t) {
    EXPECT_STREQ("/dev/kmsg", path);
    EXPECT_EQ(O_RDONLY | O_NONBLOCK | O_CLOEXEC, flags);
    errno = EACCES;
    return -1;
  }};
  HookOf<decltype(g_read)> read_{g_read, [](int, void*, size_t) -> ssize_t {
    ADD_FAILURE() << "Unexpected kernel-log read";
    return 0;
  }};
  HookOf<decltype(g_close)> close_{g_close, [](int fd) {
    EXPECT_EQ(kKmsgFd, fd);
    return 0;
  }};
  HookOf<decltype(g_lseek)> seek_{g_lseek, [](int fd, off_t offset, int whence) -> off_t {
    EXPECT_EQ(kKmsgFd, fd);
    EXPECT_EQ(0, offset);
    EXPECT_EQ(SEEK_SET, whence);
    return 0;
  }};
  HookOf<decltype(g_clockGettime)> clock_{g_clockGettime, [this](clockid_t clock, timespec* time) {
    EXPECT_TRUE(clock == CLOCK_MONOTONIC || clock == CLOCK_REALTIME);
    time->tv_sec = now_ + (clock == CLOCK_REALTIME ? kRealtimeOffset : 0);
    time->tv_nsec = 0;
    return 0;
  }};
  HookOf<decltype(g_fopen)> log_{g_fopen, [this](const char* path, const char* mode) -> FILE* {
    EXPECT_STREQ("r", mode);
    logs_.emplace_back(path);
    errno = EACCES;
    return nullptr;
  }};
  HookOf<decltype(g_ncclDiagChildRun)> child_{g_ncclDiagChildRun, [](const char*, int, char*, int, bool*) { return 1; }};
};

TEST_F(RasDiagnosticsXidCollectMicrotest, NoMatchingCommunicatorDoesNotScanOrAdvanceCursor) {
  ctx_.hasCommFilter = true;
  ctx_.commFilter = {1, 2, 4};  // Same communicator hash and host, different root process.
  EXPECT_EQ(ncclSuccess, rasDiagnosticsXidCollectLocal(&ctx_, &data_));
  EXPECT_EQ(nullptr, data_.records);
  EXPECT_EQ(0, data_.nRecords);
  EXPECT_EQ(10000000u, rasDiagnosticsXidCursor.monotonicUsec);
  EXPECT_EQ(kRealtimeOffset + 10, rasDiagnosticsXidCursor.realtimeSec);
  EXPECT_EQ(2, clock_.calls);  // Initialization only.
  EXPECT_EQ(1, open_.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, UnreadyAndNullCommunicatorsDoNotScan) {
  comm_.comm->peerInfoValid = false;
  ras_test::InstallNcclComms({nullptr, comm_.comm.get()});
  EXPECT_EQ(ncclSuccess, rasDiagnosticsXidCollectLocal(&ctx_, &data_));
  EXPECT_EQ(nullptr, data_.records);
  EXPECT_EQ(1, open_.calls);  // Initialization only.
}

TEST_F(RasDiagnosticsXidCollectMicrotest, UnreadableSourcesProduceOneHostStatusForMultipleRanks) {
  ras_test::OwnedComm second(1, 2, 3, 1);
  second.comm->compCap = 94;
  ras_test::InstallNcclComms({comm_.comm.get(), second.comm.get()});
  ASSERT_NO_FATAL_FAILURE(Collect(0, false));
  EXPECT_EQ(2, open_.calls);  // Initialization and one scan.
  EXPECT_EQ(1, child_.calls);
  EXPECT_EQ((std::vector<std::string>{"/var/log/kern.log", "/var/log/messages", "/var/log/syslog"}), logs_);
  EXPECT_EQ(20000000u, rasDiagnosticsXidCursor.monotonicUsec);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, ClockFailureReturnsErrorWithoutScanningOrAdvancing) {
  ScopedHook clock(g_clockGettime, [](clockid_t, timespec*) { errno = EIO; return -1; });
  EXPECT_EQ(ncclSystemError, rasDiagnosticsXidCollectLocal(&ctx_, &data_));
  EXPECT_EQ(nullptr, data_.records);
  EXPECT_EQ(10000000u, rasDiagnosticsXidCursor.monotonicUsec);
  EXPECT_EQ(1, open_.calls);  // Initialization only.
}

TEST_F(RasDiagnosticsXidCollectMicrotest, OnePreAmpereCommunicatorMarksTheHost) {
  comm_.comm->compCap = 79;
  ras_test::OwnedComm second(1, 2, 3, 1);
  second.comm->compCap = 94;
  ras_test::InstallNcclComms({comm_.comm.get(), second.comm.get()});
  ASSERT_NO_FATAL_FAILURE(Collect(0, false, false, true));
}

TEST_F(RasDiagnosticsXidCollectMicrotest, AmpereBoundaryDoesNotMarkTheHostAsOlder) {
  comm_.comm->compCap = 80;
  ASSERT_NO_FATAL_FAILURE(Collect(0, false));
}

TEST_F(RasDiagnosticsXidCollectMicrotest, EmptyKmsgIsScannedWithoutFallingBack) {
  ScopedHook open(g_open, [](const char*, int, mode_t) { return kKmsgFd; });
  ScopedHook read(g_read, [](int, void*, size_t) -> ssize_t { errno = EAGAIN; return -1; });
  ASSERT_NO_FATAL_FAILURE(Collect(0));
  EXPECT_EQ(1, close_.calls);
  EXPECT_EQ(0, child_.calls);
  EXPECT_TRUE(logs_.empty());
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgRetriesInterruptedReadsAndKeepsRepeatedEvents) {
  ScopedHook open(g_open, [](const char*, int, mode_t) { return kKmsgFd; });
  int calls = 0;
  ScopedHook read(g_read, [&](int fd, void* buffer, size_t bytes) -> ssize_t {
    EXPECT_EQ(kKmsgFd, fd);
    if (++calls == 1) { errno = EINTR; return -1; }
    if (calls > 3) { errno = EAGAIN; return -1; }
    const char* line = "3,10,15000000,-;NVRM: Xid (PCI:0000:3b:00): 31";
    EXPECT_GT(bytes, strlen(line));
    memcpy(buffer, line, strlen(line));
    return strlen(line);
  });
  ASSERT_NO_FATAL_FAILURE(Collect(1));
  EXPECT_EQ(RAS_DIAG_XID_RECORD_EVENT, Record(1).kind);
  EXPECT_EQ(0x1234u, Record(1).event.hostHash);
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(2, Record(1).event.value.count);
  EXPECT_EQ(4, calls);
  EXPECT_EQ(1, close_.calls);
  EXPECT_EQ(0, child_.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgAmdgpuFaultBecomesAnEventRecord) {
  ScopedHook open(g_open, [](const char*, int, mode_t) { return kKmsgFd; });
  int calls = 0;
  ScopedHook read(g_read, [&](int, void* buffer, size_t) -> ssize_t {
    static const char* lines[] = {
      "6,900,12000000,-;amdgpu 0000:08:00.0: amdgpu: RAS INFO: ras initialized successfully",
      "3,901,15000000,-;amdgpu 0000:18:00.0: amdgpu: ring gfx_0.0.0 timeout, signaled seq=1, emitted seq=3",
      "6,902,15500000,-;amdgpu 0000:18:00.0: amdgpu: GPU reset begin!. Source:  1",
    };
    if (calls >= 3) { errno = EAGAIN; return -1; }
    const char* line = lines[calls++];
    memcpy(buffer, line, strlen(line));
    return strlen(line);
  });
  ASSERT_NO_FATAL_FAILURE(Collect(2));
  EXPECT_EQ(RAS_DIAG_EVENT_AMDGPU, Record(1).event.value.type);
  EXPECT_EQ((uint32_t)RAS_DIAG_AMDGPU_RING_TIMEOUT, Record(1).event.value.code);
  EXPECT_EQ(Bdf(0, 0x18, 0, 0), Record(1).event.value.bdf);
  EXPECT_EQ((uint32_t)RAS_DIAG_AMDGPU_GPU_RESET, Record(2).event.value.code);
  EXPECT_EQ(0, child_.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgOverrunMarksTruncationWithoutFallingBack) {
  ScopedHook open(g_open, [](const char*, int, mode_t) { return kKmsgFd; });
  ScopedHook read(g_read, [](int, void*, size_t) -> ssize_t { errno = EPIPE; return -1; });
  ASSERT_NO_FATAL_FAILURE(Collect(0, true, true));
  EXPECT_EQ(1, close_.calls);
  EXPECT_EQ(0, child_.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, FailedKmsgDiscardsPartialEventsBeforeDmesgFallback) {
  ScopedHook open(g_open, [](const char*, int, mode_t) { return kKmsgFd; });
  int calls = 0;
  ScopedHook read(g_read, [&](int, void* buffer, size_t) -> ssize_t {
    if (++calls > 1) { errno = EIO; return -1; }
    const char* line = "3,10,15000000,-;NVRM: Xid (PCI:0000:3b:00): 13";
    memcpy(buffer, line, strlen(line));
    return strlen(line);
  });
  ScopedHook child(g_ncclDiagChildRun, [](const char* command, int timeout, char* output, int bytes, bool*) {
    EXPECT_STREQ("dmesg --color=never --since='1970-01-01 01:00:10' --until='1970-01-01 01:00:21'", command);
    EXPECT_EQ(1, timeout);
    snprintf(output, bytes, "[15.000000] NVRM: Xid (PCI:0000:3b:00): 31\n");
    return 0;
  });
  ASSERT_NO_FATAL_FAILURE(Collect(1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(1, child.calls);
  EXPECT_EQ(1, close_.calls);
  EXPECT_TRUE(logs_.empty());
}

TEST_F(RasDiagnosticsXidCollectMicrotest, FailedDmesgFallsBackToFirstReadableRegularLog) {
  ScopedHook child(g_ncclDiagChildRun, [](const char*, int, char* output, int bytes, bool*) {
    snprintf(output, bytes, "[15.000000] NVRM: Xid (PCI:0000:3b:00): 13\n");
    return 1;
  });
  ScopedHook log(g_fopen, [&](const char* path, const char*) -> FILE* {
    logs_.emplace_back(path);
    if (strcmp(path, "/var/log/messages") != 0) return nullptr;
    FILE* file = tmpfile();
    EXPECT_NE(nullptr, file);
    if (file) {
      fputs("1970-01-01T01:00:15Z host kernel: NVRM: Xid (PCI:0000:3b:00): 31\n", file);
      rewind(file);
    }
    return file;
  });
  ASSERT_NO_FATAL_FAILURE(Collect(1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ((std::vector<std::string>{"/var/log/kern.log", "/var/log/messages"}), logs_);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, ConsecutiveCollectionsReportBoundaryEventOnce) {
  ScopedHook child(g_ncclDiagChildRun, [](const char*, int, char* output, int bytes, bool*) {
    snprintf(output, bytes, "[15.000000] NVRM: Xid (PCI:0000:3b:00): 13\n"
                            "[20.000000] NVRM: Xid (PCI:0000:3b:00): 31\n");
    return 0;
  });
  ASSERT_NO_FATAL_FAILURE(Collect(1));
  EXPECT_EQ(13u, Record(1).event.value.code);
  free(data_.records);
  data_ = {};
  now_ = 30;
  ASSERT_NO_FATAL_FAILURE(Collect(1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(30000000u, rasDiagnosticsXidCursor.monotonicUsec);
  EXPECT_EQ(kRealtimeOffset + 30, rasDiagnosticsXidCursor.realtimeSec);
}

// Printk timestamp of a record logged at monotonic time `sec` on a host whose printk clock is 5.5 s behind.
uint64_t PrintkLagging(double sec) { return (uint64_t)((sec - 5.5) * 1000000); }

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgFirstScanStartsAtTheFirstRecordLoggedAfterInitDespiteClockLag) {
  FakeKmsg kmsg;
  kmsg.Log(PrintkLagging(8), kXid13);
  Reinit(10);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgFdOpen);
  // Its printk timestamp (6.5 s) is older than the RAS initialization time (10 s).
  kmsg.Log(PrintkLagging(12), kXid31);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(1, Record(1).event.value.count);
  EXPECT_EQ((std::vector<int>{FakeKmsg::kFirstFd, FakeKmsg::kFirstFd + 1}), kmsg.closed);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgSeqValid);
  EXPECT_EQ(kmsg.NextSeq(), rasDiagnosticsXidCursor.kmsgSeq);
  EXPECT_EQ(0, child_.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgFirstScanSkipsOlderRecordsWithTimestampsAheadOfInit) {
  FakeKmsg kmsg;
  kmsg.Log(12000000, kXid13);  // Logged before initialization by a printk clock that runs ahead.
  Reinit(10);
  kmsg.Log(15000000, kXid31);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgLaterScansFollowTheSequenceCursorDespiteClockLag) {
  FakeKmsg kmsg;
  kmsg.Log(PrintkLagging(8), kFiller);
  Reinit(10);
  kmsg.Log(PrintkLagging(12), kXid13);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_EQ(13u, Record(1).event.value.code);

  // Logged 1 s after the previous scan, with a printk timestamp (15.5 s) inside the already scanned 10-20 s.
  kmsg.Log(PrintkLagging(21), kXid31);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(1, Record(1).event.value.count);

  // Nothing new: neither event is reported again.
  ASSERT_NO_FATAL_FAILURE(CollectAt(40, 0));
  kmsg.Log(PrintkLagging(41), kXid43);
  ASSERT_NO_FATAL_FAILURE(CollectAt(50, 1));
  EXPECT_EQ(43u, Record(1).event.value.code);
  EXPECT_EQ(kmsg.NextSeq(), rasDiagnosticsXidCursor.kmsgSeq);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgAfterADmesgFallbackDoesNotReportItsEventsAgain) {
  FakeKmsg kmsg;
  ScopedHook child(g_ncclDiagChildRun, [](const char*, int, char* output, int bytes, bool*) {
    snprintf(output, bytes, "[25.000000] NVRM: Xid (PCI:0000:3b:00): 31\n");
    return 0;
  });
  Reinit(10);
  kmsg.Log(12000000, kXid13);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_EQ(13u, Record(1).event.value.code);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgSeqValid);

  kmsg.Log(25000000, kXid31);
  {
    ScopedHook open(g_open, [](const char*, int, mode_t) { errno = EACCES; return -1; });
    ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  }
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(1, child.calls);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgSeqValid);

  kmsg.Log(35000000, kXid43);
  ASSERT_NO_FATAL_FAILURE(CollectAt(40, 1));
  EXPECT_EQ(43u, Record(1).event.value.code);
  EXPECT_EQ(1, child.calls);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgSeqValid);
  EXPECT_EQ(kmsg.NextSeq(), rasDiagnosticsXidCursor.kmsgSeq);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgAfterAFirstScanFallbackDoesNotReportItsEventsAgain) {
  FakeKmsg kmsg;
  ScopedHook child(g_ncclDiagChildRun, [](const char*, int, char* output, int bytes, bool*) {
    snprintf(output, bytes, "[15.000000] NVRM: Xid (PCI:0000:3b:00): 13\n");
    return 0;
  });
  Reinit(10);
  kmsg.Log(15000000, kXid13);
  {
    // The init descriptor still reads the first record since initialization; the scan descriptor cannot be opened.
    ScopedHook open(g_open, [](const char*, int, mode_t) { errno = EACCES; return -1; });
    ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  }
  EXPECT_EQ(13u, Record(1).event.value.code);
  EXPECT_EQ(1, child.calls);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgFdOpen);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgSeqValid);

  kmsg.Log(25000000, kXid31);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(1, child.calls);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgWithoutRecordsSinceInitKeepsTheInitDescriptor) {
  FakeKmsg kmsg;
  kmsg.Log(PrintkLagging(8), kXid13);
  Reinit(10);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 0));
  EXPECT_TRUE(kmsg.closed.empty());
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgFdOpen);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgSeqValid);
  EXPECT_EQ(0, child_.calls);

  kmsg.Log(PrintkLagging(21), kXid31);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgFdOpen);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgOverrunDuringTheScanKeepsReadingNewerRecords) {
  FakeKmsg kmsg;
  Reinit(10);
  kmsg.Log(11000000, kXid13);  // seq 0
  for (int i = 0; i < 5; i++) kmsg.Log(12000000 + i, kFiller);  // seq 1-5
  kmsg.Log(15000000, kXid31);  // seq 6
  bool overwritten = false;
  kmsg.beforeRead = [&](int fd, uint64_t position) {
    if (fd != FakeKmsg::kFirstFd + 1 || position != 2 || overwritten) return;
    overwritten = true;
    kmsg.OverwriteThrough(3);
    kmsg.Log(16000000, kXid43);  // seq 7
  };
  // Records 2-3 were inside the window, so the scan is marked truncated, but the newer events are still reported.
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 3, true));
  EXPECT_TRUE(overwritten);
  EXPECT_EQ(13u, Record(1).event.value.code);
  EXPECT_EQ(31u, Record(2).event.value.code);
  EXPECT_EQ(43u, Record(3).event.value.code);
  EXPECT_EQ(kmsg.NextSeq(), rasDiagnosticsXidCursor.kmsgSeq);

  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 0));
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgOverrunOfAlreadyScannedRecordsIsNotATruncation) {
  FakeKmsg kmsg;
  for (int i = 0; i < 10; i++) kmsg.Log(1000000 + i, kFiller);  // seq 0-9
  Reinit(10);
  kmsg.Log(11000000, kXid13);  // seq 10
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  kmsg.Log(21000000, kXid31);  // seq 11
  bool overwritten = false;
  kmsg.beforeRead = [&](int fd, uint64_t position) {
    if (fd != FakeKmsg::kFirstFd + 2 || position != 2 || overwritten) return;
    overwritten = true;
    kmsg.OverwriteThrough(5);
  };
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  EXPECT_TRUE(overwritten);
  EXPECT_EQ(31u, Record(1).event.value.code);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgCursorOverwrittenBetweenScansReportsNewerRecordsAndTruncation) {
  FakeKmsg kmsg;
  Reinit(10);
  kmsg.Log(11000000, kXid13);  // seq 0
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  kmsg.Log(21000000, kXid43);  // seq 1, lost below
  for (int i = 0; i < 5; i++) kmsg.Log(22000000 + i, kFiller);
  kmsg.Log(25000000, kXid31);
  kmsg.OverwriteThrough(3);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1, true));
  EXPECT_EQ(31u, Record(1).event.value.code);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgFirstScanAfterRecordsSinceInitWereOverwrittenReportsTruncation) {
  FakeKmsg kmsg;
  Reinit(10);
  kmsg.Log(11000000, kXid13);  // seq 0, lost below
  for (int i = 0; i < 5; i++) kmsg.Log(12000000 + i, kFiller);
  kmsg.Log(15000000, kXid31);
  kmsg.OverwriteThrough(2);
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1, true));
  EXPECT_EQ(31u, Record(1).event.value.code);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 0));
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgTimeWindowFallbackLeavesRecordsPastTheWindowEndForTheNextScan) {
  // SetUp() could not open /dev/kmsg, so the first scan selects records by timestamp in [10 s, 20 s).
  FakeKmsg kmsg;
  kmsg.Log(5000000, kXid43);
  kmsg.Log(15000000, kXid13);
  kmsg.Log(25000000, kXid31);  // A printk clock ahead of CLOCK_MONOTONIC.
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_EQ(13u, Record(1).event.value.code);
  EXPECT_EQ(2u, rasDiagnosticsXidCursor.kmsgSeq);
  ASSERT_NO_FATAL_FAILURE(CollectAt(30, 1));
  EXPECT_EQ(31u, Record(1).event.value.code);
  ASSERT_NO_FATAL_FAILURE(CollectAt(40, 0));
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgTimeWindowOverrunBeforeTheWindowIsNotATruncation) {
  FakeKmsg kmsg;
  for (int i = 1; i <= 3; i++) kmsg.Log(i * 1000000, kFiller);  // seq 0-2
  kmsg.Log(11000000, kFiller);                                // seq 3
  kmsg.Log(15000000, kXid31);                                 // seq 4
  bool overwritten = false;
  kmsg.beforeRead = [&](int, uint64_t position) {
    if (position != 1 || overwritten) return;
    overwritten = true;
    kmsg.OverwriteThrough(1);
  };
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1));
  EXPECT_TRUE(overwritten);
  EXPECT_EQ(31u, Record(1).event.value.code);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgTimeWindowOverrunInsideTheWindowIsATruncation) {
  FakeKmsg kmsg;
  for (int i = 1; i <= 3; i++) kmsg.Log(i * 1000000, kFiller);  // seq 0-2
  kmsg.Log(11000000, kXid13);                                 // seq 3, lost below
  kmsg.Log(15000000, kXid31);                                 // seq 4
  bool overwritten = false;
  kmsg.beforeRead = [&](int, uint64_t position) {
    if (position != 1 || overwritten) return;
    overwritten = true;
    kmsg.OverwriteThrough(3);
  };
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1, true));
  EXPECT_TRUE(overwritten);
  EXPECT_EQ(31u, Record(1).event.value.code);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, KmsgInitDescriptorOverrunCapFallsBackToTheTimeWindowAsTruncated) {
  FakeKmsg kmsg;
  Reinit(10);
  kmsg.Log(15000000, kXid31);
  auto fakeRead = g_read;
  int initReads = 0;
  ScopedHook read(g_read, [&](int fd, void* buffer, size_t bytes) -> ssize_t {
    if (fd != FakeKmsg::kFirstFd) return fakeRead(fd, buffer, bytes);
    initReads++;
    errno = EPIPE;
    return -1;
  });
  ASSERT_NO_FATAL_FAILURE(CollectAt(20, 1, true));
  EXPECT_EQ(31u, Record(1).event.value.code);
  EXPECT_EQ(17, initReads);  // The first read and 16 retries.
  EXPECT_EQ(FakeKmsg::kFirstFd, kmsg.closed.front());
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgFdOpen);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgSeqValid);
  EXPECT_EQ(kmsg.NextSeq(), rasDiagnosticsXidCursor.kmsgSeq);
}

TEST_F(RasDiagnosticsXidCollectMicrotest, ReinitializationReplacesTheInitDescriptor) {
  FakeKmsg kmsg;
  Reinit(10);
  EXPECT_TRUE(kmsg.closed.empty());
  Reinit(15);
  EXPECT_EQ((std::vector<int>{FakeKmsg::kFirstFd}), kmsg.closed);
  EXPECT_TRUE(rasDiagnosticsXidCursor.kmsgFdOpen);
  EXPECT_EQ(FakeKmsg::kFirstFd + 1, rasDiagnosticsXidCursor.kmsgFd);

  // A descriptor that cannot be positioned at the end of the log is not kept.
  ScopedHook seek(g_lseek, [](int, off_t, int) -> off_t { errno = ESPIPE; return -1; });
  Reinit(20);
  EXPECT_FALSE(rasDiagnosticsXidCursor.kmsgFdOpen);
  EXPECT_EQ((std::vector<int>{FakeKmsg::kFirstFd, FakeKmsg::kFirstFd + 1, FakeKmsg::kFirstFd + 2}), kmsg.closed);
}

}  // namespace
